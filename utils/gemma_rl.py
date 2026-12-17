"""GRPO and PPO for Gemma 4 E4B or E2B, or Gemma 3 1B, on MASSIVE en-US, starting from the Bitext SFT adapter.

Both methods are online: every step samples `samples_per_prompt` completions for
`prompts_per_step` prompts of the MASSIVE `train` pool from the current policy (pure
sampling, temperature only), scores them with the strict scorer, and updates the LoRA
policy. They share the rollouts, the reference, the evaluation, and the checkpoints, and
differ only in how the advantage is estimated:

- GRPO: the advantage of a completion is its reward standardized within its group of
  samples for the same prompt. A k3 KL penalty to the reference is added to the loss.
- PPO: a value head on the policy's final hidden state is the critic. Every token gets a
  KL penalty -kl_coef * (log pi_old - log pi_ref) as reward, and the strict reward is added
  at the last token. Advantages come from GAE and are whitened per rollout batch. The
  policy loss and the value loss are clipped, and each rollout batch gets `ppo_epochs`
  optimizer updates. By default the critic does not backpropagate into the backbone, so
  only the policy loss moves the LoRA weights.

The policy and the reference are two adapters on one base model: the trainable "default"
adapter and a frozen copy of the SFT adapter named "reference". The first rollout checks
that the reference differs from the base model, so it cannot silently fall back to it.

The run saves a checkpoint (adapter, optimizer, value head, history) every `save_every`
steps and resumes from it, so a long run can span several Colab sessions. The policy is
evaluated with greedy decoding on the first 256 dev messages every `eval_every` steps, and
the best step is saved as `best_adapter`. `evaluate_full` then runs the baseline runner on
the full dev split and compares the result row by row with the SFT adapter.

From the project root on a CUDA machine with bfloat16 support:

    python -m utils.gemma_rl --method grpo --model e2b \
        --sft-adapter train/sft/Gemma4_E2B/outputs/gemma4_e2b_sft_full/best_adapter
    python -m utils.gemma_rl --method ppo --model e2b --sft-adapter ...
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import time

from utils import gemma_baseline as hb
from utils import gemma_dpo as gd
from utils import gemma_sft as gs
from utils import massive_baseline as rme
from utils import massive_utils as mu
from utils.baseline_utils import METRICS, score_output, write_json

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("grpo", "ppo")
POOL = gd.POOL
POLICY = "default"        # PEFT saves the default adapter at the top of the folder
REFERENCE = "reference"


def output_root(method, model):
    return ROOT / "train" / method / hb.MODELS[model]["dir"] / "outputs"


@dataclass
class RLConfig:
    method: str = "grpo"
    model: str = "e2b"
    seed: int = 42
    max_prompts: int | None = None   # use a prefix of the train pool (the same prefix for every arm)
    max_steps: int | None = None     # stop early, e.g. for a smoke test
    # Rollouts.
    samples_per_prompt: int = 8
    prompts_per_step: int = 8
    temperature: float = 1.0
    epochs: int = 1                  # passes over the prompts
    # Optimization (policy).
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    warmup_steps: int = 10
    max_grad_norm: float = 1.0
    micro_batch_size: int = 8        # sequences per forward/backward
    gradient_checkpointing: bool = False
    clip_eps: float = 0.2
    # GRPO.
    beta: float = 0.04               # k3 KL penalty weight
    grpo_iterations: int = 1         # updates per rollout batch; 1 makes the clip inactive
    # PPO.
    kl_coef: float = 0.05            # per-token KL penalty in the reward
    gamma: float = 1.0
    lam: float = 0.95
    ppo_epochs: int = 2              # updates per rollout batch
    value_clip: float = 0.2
    vf_coef: float = 0.5
    value_lr: float = 1e-4
    value_hidden: int = 256
    value_backbone_grad: bool = False
    critic_warmup_steps: int = 20    # first steps train only the value head
    # Evaluation and checkpoints.
    val_subset_size: int = 256
    eval_every: int = 100
    eval_batch_size: int = 16
    save_every: int = 25
    log_every: int = 5

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if self.samples_per_prompt < 2 and self.method == "grpo":
            raise ValueError("GRPO needs at least two samples per prompt")

    def run_name(self):
        suffix = (f"_n{self.max_prompts}" if self.max_prompts else "") + (f"_s{self.max_steps}" if self.max_steps else "")
        middle = f"b{self.beta:g}" if self.method == "grpo" else f"kl{self.kl_coef:g}"
        return (f"{hb.MODELS[self.model]['slug']}_{self.method}_g{self.samples_per_prompt}_p{self.prompts_per_step}_{middle}"
                f"_lr{self.learning_rate:g}_{self.epochs}ep{suffix}")

    def steps_per_epoch(self, prompts):
        return math.ceil(prompts / self.prompts_per_step)

    def total_steps(self, prompts):
        total = self.steps_per_epoch(prompts) * self.epochs
        return min(total, self.max_steps) if self.max_steps else total


# --------------------------------------------------------------------------- batches and forward passes


def step_prompts(config, prompts, step):
    """Prompt indices for a 1-based step: one fixed permutation per epoch."""
    import torch
    per_epoch = config.steps_per_epoch(prompts)
    epoch, within = divmod(step - 1, per_epoch)
    order = torch.randperm(prompts, generator=torch.Generator().manual_seed(config.seed + epoch)).tolist()
    return epoch + 1, order[within * config.prompts_per_step:(within + 1) * config.prompts_per_step]


def make_batch(records, indices, pad_id, device):
    batch = gs.collate([records[i] for i in indices], pad_id)
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


@contextmanager
def active_adapter(model, name):
    """Run with another adapter active, then restore the trainable policy adapter."""
    model.set_adapter(name)
    try:
        yield
    finally:
        model.set_adapter(POLICY)
        # set_adapter marks the active adapter trainable; keep the reference frozen.
        for parameter_name, parameter in model.named_parameters():
            if f".{REFERENCE}." in parameter_name:
                parameter.requires_grad_(False)


def token_terms(model, batch, temperature, value_head=None, backbone_grad=True, detach_hidden=True,
                entropy=False):
    """Per-token log-probabilities of the completion tail (right-aligned), plus values and entropy."""
    import torch
    tail = batch["tail"]
    captured = []
    handle = None
    if value_head is not None:
        # The output layer receives the final hidden states of the kept positions only.
        handle = model.get_output_embeddings().register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        with torch.set_grad_enabled(backbone_grad and torch.is_grad_enabled()):
            outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            position_ids=batch["position_ids"], logits_to_keep=tail + 1, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()
    logits = outputs.logits[:, :-1].float() / temperature
    labels = batch["labels"].to(logits.device)
    mask = labels.ne(-100)
    log_probs = logits.log_softmax(-1)
    logps = torch.gather(log_probs, 2, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1) * mask
    result = {"logps": logps, "mask": mask}
    if entropy:
        with torch.no_grad():
            result["entropy"] = -(log_probs.exp() * log_probs).sum(-1) * mask
    if value_head is not None:
        hidden = captured[-1][:, :-1]
        if detach_hidden:
            hidden = hidden.detach()
        result["values"] = value_head(hidden.float()).squeeze(-1) * mask
    return result


def score_rows(model, records, pad_id, batch_size, temperature, value_head=None, adapter=None):
    """Per-row completion log-probabilities (and values) without gradients, as 1-D CPU tensors."""
    import torch
    logps, values = [], []
    with (active_adapter(model, adapter) if adapter else nullcontext()), torch.no_grad():
        for start in range(0, len(records), batch_size):
            indices = list(range(start, min(start + batch_size, len(records))))
            terms = token_terms(model, make_batch(records, indices, pad_id, model.device), temperature, value_head)
            for row, index in enumerate(indices):
                length = records[index]["length"]
                logps.append(terms["logps"][row, -length:].float().cpu())
                if value_head is not None:
                    values.append(terms["values"][row, -length:].float().cpu())
    return logps, values


def right_aligned(rows, tail, device):
    """Stack 1-D per-row tensors into [rows, tail], aligned to the right like the completions."""
    import torch
    out = torch.zeros(len(rows), tail)
    for index, values in enumerate(rows):
        out[index, tail - len(values):] = values
    return out.to(device)


def make_value_head(hidden_size, width):
    import torch
    head = torch.nn.Sequential(torch.nn.Linear(hidden_size, width), torch.nn.GELU(), torch.nn.Linear(width, 1))
    torch.nn.init.zeros_(head[2].weight)
    torch.nn.init.zeros_(head[2].bias)
    return head


# --------------------------------------------------------------------------- advantages


def group_advantages(rewards, group_size, valid=None, eps=1e-4):
    """GRPO: standardize rewards within each group of samples for one prompt.

    Rows marked invalid (cut short by a non-finite score) are left out of the group statistics
    and get advantage 0; a group with fewer than two valid rows gets std 0.
    """
    import torch
    rewards = torch.tensor(rewards, dtype=torch.float32).view(-1, group_size)
    valid = torch.ones_like(rewards, dtype=torch.bool) if valid is None else torch.tensor(valid).view(-1, group_size)
    advantages, stds = torch.zeros_like(rewards), torch.zeros(rewards.shape[0])
    for group in range(rewards.shape[0]):
        kept = rewards[group][valid[group]]
        if len(kept) >= 2:
            stds[group] = kept.std()
            advantages[group][valid[group]] = (kept - kept.mean()) / (stds[group] + eps)
    return advantages.view(-1), stds


def gae(rewards, values, gamma, lam):
    """Generalized advantage estimation over one completion; the episode ends after the last token."""
    import torch
    advantages = torch.zeros_like(values)
    running = 0.0
    for t in reversed(range(len(values))):
        next_value = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_value - values[t]
        running = delta + gamma * lam * running
        advantages[t] = running
    return advantages, advantages + values


def ppo_targets(config, scores, old_logps, ref_logps, old_values):
    """Per-token rewards (KL penalty plus the terminal reward), GAE advantages, and returns.

    An optional `config.critic_lam` gives the value targets their own GAE lambda (decoupled GAE): the policy
    advantages keep `config.lam`, and the returns the critic regresses on use `critic_lam` (1.0: the Monte Carlo
    return, with no bootstrapping from the critic's own estimates). Unset or equal to `lam`, nothing changes.
    """
    import torch
    critic_lam = getattr(config, "critic_lam", None)
    advantages, returns, kls = [], [], []
    for score, old, ref, value in zip(scores, old_logps, ref_logps, old_values):
        kl = old - ref
        rewards = -config.kl_coef * kl
        rewards[-1] += score["reward"]
        advantage, target = gae(rewards, value, config.gamma, config.lam)
        if critic_lam is not None and critic_lam != config.lam:
            target = gae(rewards, value, config.gamma, critic_lam)[1]
        advantages.append(advantage)
        returns.append(target)
        kls.append(kl.sum().item())
    flat = torch.cat(advantages)
    mean, std = flat.mean(), flat.std() if len(flat) > 1 else torch.tensor(1.0)
    advantages = [(advantage - mean) / (std + 1e-8) for advantage in advantages]
    flat_returns, flat_values = torch.cat(returns), torch.cat(old_values)
    variance = flat_returns.var().item() if len(flat_returns) > 1 else 0.0
    explained = 1 - (flat_returns - flat_values).var().item() / variance if variance > 0 else float("nan")
    return advantages, returns, {"sequence_kl": sum(kls) / len(kls), "explained_variance": explained,
                                 "mean_value": flat_values.mean().item(), "mean_return": flat_returns.mean().item()}


# --------------------------------------------------------------------------- reference check


def check_reference(model, records, pad_id, temperature, fresh, count=8):
    """The reference adapter must differ from the base model; a fresh policy must equal it."""
    import torch
    indices = list(range(min(count, len(records))))
    batch = make_batch(records, indices, pad_id, model.device)
    with torch.no_grad():
        policy = token_terms(model, batch, temperature)["logps"].sum(-1).float().cpu()
        with active_adapter(model, REFERENCE):
            reference = token_terms(model, batch, temperature)["logps"].sum(-1).float().cpu()
        with model.disable_adapter():
            base = token_terms(model, batch, temperature)["logps"].sum(-1).float().cpu()
    vs_base = (reference - base).abs().mean().item()
    vs_policy = (reference - policy).abs().max().item()
    if vs_base < 1e-3:
        raise RuntimeError("Reference log-probabilities equal the base model's; the SFT adapter is not active")
    if fresh and vs_policy > 1e-3:
        raise RuntimeError(f"A fresh policy differs from the reference (max |diff| {vs_policy:.4f})")
    return {"sequences_checked": len(indices), "mean_abs_logp_difference_vs_base": vs_base,
            "max_abs_logp_difference_policy_vs_reference": vs_policy, "fresh_policy": fresh}


# --------------------------------------------------------------------------- checkpoints


def find_checkpoint(out):
    for name in ("checkpoint", "checkpoint.old"):
        if (out / name / "state.json").exists() and (out / name / "trainer_state.pt").exists():
            return out / name
    return None


def save_checkpoint(out, model, value_head, optimizer, scheduler, state):
    """Write to a temporary folder, then swap it in, so an interrupted save keeps the last one."""
    import torch
    temporary, final, previous = out / "checkpoint.tmp", out / "checkpoint", out / "checkpoint.old"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary / "adapter", selected_adapters=[POLICY])
    torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "value_head": value_head.state_dict() if value_head is not None else None},
               temporary / "trainer_state.pt")
    write_json(temporary / "state.json", state)
    if previous.exists():
        shutil.rmtree(previous)
    if final.exists():
        final.rename(previous)
    temporary.rename(final)
    if previous.exists():
        shutil.rmtree(previous)


def truncate_rollouts(path, step):
    rows = [row for row in gd.read_jsonl(path) if row["step"] <= step]
    gd.write_jsonl(path, rows)


# --------------------------------------------------------------------------- one training step


def rollout(config, model, tokenizer, texts, prompt_ids, pool, taxonomy, indices, step, stop_ids,
            scorer=score_output):
    """Sample and score completions for the step's prompts; rows are grouped by prompt."""
    sampled = gd.sample_batch(model, tokenizer, [texts[i] for i in indices], stop_ids, config.samples_per_prompt,
                              config.temperature, config.seed * 1_000_003 + step)
    records, scores, outputs = [], [], []
    for index, group in zip(indices, sampled):
        for output in group:
            completion = output["completion_ids"]
            records.append({"input_ids": prompt_ids[index] + completion,
                            "labels": [-100] * len(prompt_ids[index]) + completion, "length": len(completion)})
            scores.append(scorer(output["text"], pool[index]["target"], taxonomy))
            outputs.append(output)
    return records, scores, outputs


def optimize(config, model, value_head, optimizer, params, records, targets, pad_id, step, train_policy):
    """Clipped policy loss (plus GRPO's KL term or PPO's value loss), accumulated over the batch."""
    import torch
    rows = len(records)
    iterations = config.grpo_iterations if config.method == "grpo" else config.ppo_epochs
    totals = {"policy_loss": 0.0, "kl": 0.0, "clip_fraction": 0.0, "entropy": 0.0, "value_loss": 0.0,
              "approx_kl_old": 0.0, "grad_norm": 0.0, "value_grad_norm": 0.0}
    generator = torch.Generator().manual_seed(config.seed * 7919 + step)
    model.train()  # dropout is disabled; train mode only enables gradient checkpointing
    for iteration in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(rows, generator=generator).tolist()
        for start in range(0, rows, config.micro_batch_size):
            indices = order[start:start + config.micro_batch_size]
            batch = make_batch(records, indices, pad_id, model.device)
            tail = batch["tail"]
            terms = token_terms(model, batch, config.temperature,
                                value_head if config.method == "ppo" else None,
                                backbone_grad=train_policy or config.value_backbone_grad,
                                detach_hidden=not config.value_backbone_grad, entropy=True)
            mask = terms["mask"].float()
            lengths = mask.sum(-1).clamp(min=1)
            logps = terms["logps"]
            align = lambda key: right_aligned([targets[key][i] for i in indices], tail, model.device)
            old = logps.detach() if targets.get("old_logps") is None else align("old_logps")
            advantages = align("advantages")
            ratio = torch.exp(logps - old)
            clipped = torch.clamp(ratio, 1 - config.clip_eps, 1 + config.clip_eps)
            policy_loss = torch.max(-advantages * ratio, -advantages * clipped)
            per_token = policy_loss if train_policy else torch.zeros_like(policy_loss)
            if config.method == "grpo":
                delta = align("ref_logps") - logps
                kl = torch.exp(delta) - delta - 1
                per_token = per_token + config.beta * kl
            else:
                kl = (old - align("ref_logps"))
                values, old_values, returns = terms["values"], align("old_values"), align("returns")
                values_clipped = old_values + torch.clamp(values - old_values, -config.value_clip, config.value_clip)
                value_loss = 0.5 * torch.max((values - returns) ** 2, (values_clipped - returns) ** 2)
                per_token = per_token + config.vf_coef * value_loss
                totals["value_loss"] += ((value_loss * mask).sum(-1) / lengths).sum().item()
            loss = ((per_token * mask).sum(-1) / lengths).sum() / rows
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite {config.method.upper()} loss at step {step}")
            if loss.requires_grad:
                loss.backward()
            per_row = lambda tensor: ((tensor.detach() * mask).sum(-1) / lengths).sum().item()
            totals["policy_loss"] += per_row(policy_loss)
            totals["kl"] += per_row(kl)
            totals["clip_fraction"] += per_row(((ratio - 1).abs() > config.clip_eps).float())
            totals["entropy"] += per_row(terms["entropy"])
            totals["approx_kl_old"] += per_row(old - logps)
        policy_params, value_params = params
        if train_policy:
            totals["grad_norm"] += torch.nn.utils.clip_grad_norm_(policy_params, config.max_grad_norm).item()
        if value_params:
            totals["value_grad_norm"] += torch.nn.utils.clip_grad_norm_(value_params, config.max_grad_norm).item()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    count = rows * iterations
    record = {key: value / count for key, value in totals.items() if key not in ("grad_norm", "value_grad_norm")}
    record["grad_norm"] = totals["grad_norm"] / iterations
    if config.method == "ppo":
        record["value_grad_norm"] = totals["value_grad_norm"] / iterations
    else:
        record.pop("value_loss")
    return record, iterations


# --------------------------------------------------------------------------- training


def train(config, sft_adapter, run_dir, sample_root=rme.SAMPLE_ROOT, task=None):
    """Train (or resume) once; a completed run is skipped on a rerun.

    `task` (a utils.gemma_dpo.Task) supplies the prompts, the selection set, and the scorer;
    it defaults to the MASSIVE `train` pool and dev[:256].
    """
    out = Path(run_dir)
    history_path = out / "training_history.json"
    if history_path.exists() and json.loads(history_path.read_text()).get("status") == "complete":
        print(f"Training already complete; best adapter at {out / 'best_adapter'}", flush=True)
        return json.loads(history_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    task = task or gd.massive_task(config, sample_root)
    pool, taxonomy = task.pool, task.taxonomy
    model_id, revision = rme.resolve_base(config.model, sft_adapter)
    check = asdict(config)
    for key in ("max_steps", "eval_every", "eval_batch_size", "save_every", "log_every", "gradient_checkpointing",
                "micro_batch_size"):
        check.pop(key)  # these may change between sessions without changing the run
    gd.check_or_write_config(out / "rl_config.json", {
        **check, **task.config, "pool": task.pool_name, "pool_size": len(pool),
        "pool_source_ids_sha256": hashlib.sha256(json.dumps([row["source_id"] for row in pool]).encode()).hexdigest(),
        "model_id": model_id, "model_revision": revision, "sft_adapter_sha256": hb.adapter_fingerprint(sft_adapter),
    })

    import torch
    from peft import PeftModel
    from transformers import get_constant_schedule_with_warmup, set_seed
    hb.require_bf16_cuda()
    set_seed(config.seed)
    tokenizer = hb.load_tokenizer(model_id, revision)
    texts = hb.render_prompts(tokenizer, pool)
    prompt_ids = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in texts]
    val_samples, val_taxonomy = task.load_validation()
    pad_id = tokenizer.pad_token_id

    checkpoint = find_checkpoint(out)
    base = hb.load_model(model_id, revision)
    stop_ids = hb.stop_token_ids(base.generation_config)
    start_adapter = checkpoint / "adapter" if checkpoint else Path(sft_adapter)
    model = PeftModel.from_pretrained(base, str(start_adapter), adapter_name=POLICY, is_trainable=True)
    model.load_adapter(str(sft_adapter), adapter_name=REFERENCE, is_trainable=False)
    model.set_adapter(POLICY)
    dropout_layers = gd.disable_dropout(model)
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    policy_params = [p for name, p in model.named_parameters() if p.requires_grad]
    if not policy_params or any(f".{REFERENCE}." in name for name, p in model.named_parameters() if p.requires_grad):
        raise RuntimeError("Expected only the policy adapter to be trainable")
    value_head = None
    groups = [{"params": policy_params, "lr": config.learning_rate}]
    if config.method == "ppo":
        value_head = make_value_head(model.get_output_embeddings().in_features, config.value_hidden).to(model.device)
        groups.append({"params": list(value_head.parameters()), "lr": config.value_lr})
    value_params = list(value_head.parameters()) if value_head is not None else []
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    scheduler = get_constant_schedule_with_warmup(optimizer, config.warmup_steps)
    total_steps = config.total_steps(len(pool))
    trainable = sum(p.numel() for p in policy_params)

    if checkpoint:
        state = json.loads((checkpoint / "state.json").read_text())
        saved = torch.load(checkpoint / "trainer_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if value_head is not None:
            value_head.load_state_dict(saved["value_head"])
        history = state["history"]
        history["sessions"] += 1
        truncate_rollouts(out / "rollouts.jsonl", state["step"])
        print(f"Resuming from {checkpoint.name} at step {state['step']}/{total_steps}", flush=True)
    else:
        state = {"step": 0}
        history = {"status": "running", "method": config.method, "steps": [], "evals": [], "best_step": None,
                   "best_score": None, "reference_check": None, "sessions": 1,
                   "cost": {"generation_seconds": 0.0, "update_seconds": 0.0, "eval_seconds": 0.0,
                            "generated_tokens": 0, "completions": 0, "optimizer_updates": 0}}
    write_json(out / "run_config.json", {
        **task.config,
        "model_id": model_id, "model_revision": revision, "dtype": "bfloat16",
        "attn_implementation": hb.attn_implementation(model_id), "method": config.method.upper(),
        "sft_adapter": str(sft_adapter), "sft_adapter_sha256": hb.adapter_fingerprint(sft_adapter),
        "reference": "Frozen copy of the Bitext SFT adapter, loaded as a second adapter on the same base model.",
        "dropout_layers_disabled": dropout_layers, "trainable_policy_parameters": trainable,
        "value_head_parameters": sum(p.numel() for p in value_params), "pool_size": len(pool),
        "total_steps": total_steps, "config": asdict(config),
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "accelerate", "huggingface_hub", "tokenizers", "safetensors")},
        "gpu": torch.cuda.get_device_name(0),
    })
    print(f"{config.method.upper()}: {len(pool)} prompts | {config.prompts_per_step} prompts x "
          f"{config.samples_per_prompt} samples per step | {total_steps} steps | trainable {trainable:,} | "
          f"lr {config.learning_rate:g}", flush=True)

    adapter_dir = out / "best_adapter"

    def run_eval(step):
        tick = time.perf_counter()
        metrics = gs.evaluate(model, tokenizer, val_samples, val_taxonomy, stop_ids, config.eval_batch_size,
                              task.scorer)
        history["cost"]["eval_seconds"] += time.perf_counter() - tick
        record = {"step": step, "eval_split": task.eval_split, "eval_size": len(val_samples),
                  "rates": metrics["rates"], "mean_reward": metrics["mean_reward"],
                  "length_limit_count": metrics["length_limit_count"]}
        history["evals"].append(record)
        label = "SFT adapter" if step == 0 else f"step {step}"
        print(f"Eval ({label}): dev[:{len(val_samples)}] all correct {metrics['rates']['all_correct']:.2%} | "
              f"mean reward {metrics['mean_reward']:.4f}", flush=True)
        score = metrics["rates"]["all_correct"] + 1e-4 * metrics["mean_reward"]
        if step > 0 and (task.select == "last" or history["best_score"] is None or score >= history["best_score"]):
            history["best_score"], history["best_step"] = score, step
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            model.save_pretrained(adapter_dir, selected_adapters=[POLICY])

    model.eval()
    if not history["evals"]:
        run_eval(0)
    rollout_path = out / "rollouts.jsonl"
    torch.cuda.reset_peak_memory_stats()
    window_start = time.perf_counter()
    for step in range(state["step"] + 1, total_steps + 1):
        epoch, indices = step_prompts(config, len(pool), step)
        tick = time.perf_counter()
        records, scores, outputs = rollout(config, model, tokenizer, texts, prompt_ids, pool, taxonomy, indices,
                                           step, stop_ids, task.scorer)
        history["cost"]["generation_seconds"] += time.perf_counter() - tick
        history["cost"]["generated_tokens"] += sum(output["generated_tokens"] for output in outputs)
        history["cost"]["completions"] += len(outputs)
        tick = time.perf_counter()
        # Completions cut short by a non-finite score are logged but left out of the update.
        valid = [not output["numerical_error"] for output in outputs]
        all_rewards = [score["reward"] for score in scores]
        keep = [index for index, ok in enumerate(valid) if ok]
        records, scores = [records[i] for i in keep], [scores[i] for i in keep]
        if not records:
            raise RuntimeError(f"Every completion at step {step} hit a non-finite score")
        if history["reference_check"] is None:
            history["reference_check"] = check_reference(model, records, pad_id, config.temperature,
                                                         fresh=checkpoint is None)
            print(f"Reference check: vs base mean |diff| "
                  f"{history['reference_check']['mean_abs_logp_difference_vs_base']:.3f}", flush=True)
        rewards = [score["reward"] for score in scores]
        extra_common = {"numerical_errors": len(outputs) - len(keep)}
        score_batch = 2 * config.micro_batch_size
        ref_logps, _ = score_rows(model, records, pad_id, score_batch, config.temperature, adapter=REFERENCE)
        targets = {"ref_logps": ref_logps, "old_logps": None}
        extra = {}
        if config.method == "grpo":
            advantages, stds = group_advantages(all_rewards, config.samples_per_prompt, valid)
            targets["advantages"] = [advantages[i].expand(record["length"]) for i, record in zip(keep, records)]
            if config.grpo_iterations > 1:
                targets["old_logps"], _ = score_rows(model, records, pad_id, score_batch, config.temperature)
            extra = {"mean_group_reward_std": stds.mean().item(), "zero_variance_group_rate": (stds == 0).float().mean().item()}
            train_policy = True
        else:
            old_logps, old_values = score_rows(model, records, pad_id, score_batch, config.temperature, value_head)
            targets["old_logps"], targets["old_values"] = old_logps, old_values
            targets["advantages"], targets["returns"], extra = ppo_targets(config, scores, old_logps, ref_logps, old_values)
            stds = group_advantages(all_rewards, config.samples_per_prompt, valid)[1] if config.samples_per_prompt > 1 else None
            if stds is not None:
                extra["zero_variance_group_rate"] = (stds == 0).float().mean().item()
            train_policy = step > config.critic_warmup_steps
        record, updates = optimize(config, model, value_head, optimizer, (policy_params, value_params), records,
                                   targets, pad_id, step, train_policy)
        scheduler.step()
        history["cost"]["update_seconds"] += time.perf_counter() - tick
        history["cost"]["optimizer_updates"] += updates
        record = {"step": step, "epoch": epoch, "mean_reward": sum(rewards) / len(rewards),
                  "all_correct_rate": sum(score["all_correct"] for score in scores) / len(scores),
                  "schema_rate": sum(score["schema_compliant"] for score in scores) / len(scores),
                  "mean_completion_tokens": sum(o["generated_tokens"] for o in outputs) / len(outputs),
                  "truncation_rate": sum(o["hit_length_limit"] for o in outputs) / len(outputs),
                  "thinking_markers": sum(o["thinking_marker"] for o in outputs),
                  "policy_updated": train_policy, **extra_common, **extra, **record, "lr": scheduler.get_last_lr()[0]}
        history["steps"].append(record)
        with rollout_path.open("a", encoding="utf-8") as stream:
            for offset, index in enumerate(indices):
                group = slice(offset * config.samples_per_prompt, (offset + 1) * config.samples_per_prompt)
                stream.write(json.dumps({"step": step, "source_id": pool[index]["source_id"],
                                         "outputs": [o["text"] for o in outputs[group]],
                                         "rewards": all_rewards[group],
                                         "numerical_error": valid[group].count(False)}, ensure_ascii=False) + "\n")
        if step % config.log_every == 0 or step == total_steps:
            elapsed = time.perf_counter() - window_start
            done = step - state["step"]
            kl_name = "kl" if config.method == "grpo" else "kl_old_ref"
            text = (f"  step {step}/{total_steps} | reward {record['mean_reward']:.3f} | "
                    f"all correct {record['all_correct_rate']:.1%} | zero-var groups "
                    f"{record.get('zero_variance_group_rate', float('nan')):.0%} | {kl_name} {record['kl']:.4f} | "
                    f"clip {record['clip_fraction']:.3f} | entropy {record['entropy']:.3f} | "
                    f"len {record['mean_completion_tokens']:.1f} | trunc {record['truncation_rate']:.1%}")
            if record["numerical_errors"]:
                text += f" | numerical errors {record['numerical_errors']}"
            if config.method == "ppo":
                text += (f" | value loss {record['value_loss']:.4f} | expl var {record['explained_variance']:.2f}"
                         + ("" if train_policy else " | critic warm-up"))
            print(text + f" | {elapsed / done:.1f}s/step | ETA {elapsed / done * (total_steps - step) / 60:.0f} min",
                  flush=True)
        if step % config.eval_every == 0 or step == total_steps:
            run_eval(step)
        history["peak_gpu_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if step % config.save_every == 0 or step == total_steps:
            save_checkpoint(out, model, value_head, optimizer, scheduler, {"step": step, "history": history})
            write_json(history_path, history)
    if history["best_step"] is None:
        raise RuntimeError("No evaluation after step 0; nothing was saved")
    history["status"] = "complete"
    write_json(history_path, history)
    print(f"Best step {history['best_step']}; adapter saved to {adapter_dir}", flush=True)
    del model, base, optimizer, scheduler, value_head
    gc.collect()
    torch.cuda.empty_cache()
    return history


# --------------------------------------------------------------------------- evaluation


def evaluate_full(config, run_dir, sample_root=rme.SAMPLE_ROOT, batch_size=16, sft_dev_dir=None):
    """Full MASSIVE dev evaluation of the best adapter with the baseline runner."""
    out = Path(run_dir)
    history = json.loads((out / "training_history.json").read_text())
    if history.get("status") != "complete":
        raise RuntimeError("Training has not completed")
    metrics, predictions = rme.evaluate(config.model, "dev", adapter_dir=out / "best_adapter", output_dir=out / "dev",
                                        sample_root=sample_root, batch_size=batch_size)
    summary = {
        "method": config.method, "best_step": history["best_step"], "cost": history["cost"],
        "selection_record": next(e for e in history["evals"] if e["step"] == history["best_step"]),
        "step_0_record": history["evals"][0], "dev_metrics": metrics,
    }
    if sft_dev_dir is not None and (Path(sft_dev_dir) / "predictions.jsonl").exists():
        sft_predictions = gd.read_jsonl(Path(sft_dev_dir) / "predictions.jsonl")
        sft_metrics = json.loads((Path(sft_dev_dir) / "metrics.json").read_text())
        if metrics["status"] == "complete" and sft_metrics["status"] == "complete":
            summary["vs_sft_adapter"] = {
                "sft_dev_dir": str(sft_dev_dir),
                "delta_pp": {key: round(100 * (metrics["rates"][key] - sft_metrics["rates"][key]), 2)
                             for key in METRICS},
                "paired": gd.paired_comparison(sft_predictions, predictions),
            }
    write_json(out / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- CLI


def run(config, sft_adapter, run_dir=None, sample_root=rme.SAMPLE_ROOT, sft_dev_dir=None, stages=("train", "eval")):
    run_dir = Path(run_dir) if run_dir else output_root(config.method, config.model) / config.run_name()
    if "train" in stages:
        train(config, sft_adapter, run_dir, sample_root)
    if "eval" in stages and not (config.max_prompts or config.max_steps):
        return evaluate_full(config, run_dir, sample_root, config.eval_batch_size, sft_dev_dir)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--model", choices=sorted(hb.MODELS), default="e2b")
    parser.add_argument("--sft-adapter", type=Path, required=True, help="Bitext SFT best_adapter folder")
    parser.add_argument("--run-dir", type=Path, help="Defaults to train/<method>/<model dir>/outputs/<run name>, e.g. Gemma4_E2B or Gemma3_1B")
    parser.add_argument("--sample-root", type=Path, default=rme.SAMPLE_ROOT)
    parser.add_argument("--sft-dev-dir", type=Path, help="MASSIVE dev run of the SFT adapter, for the paired comparison")
    parser.add_argument("--stages", default="train,eval")
    parser.add_argument("--max-prompts", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--samples-per-prompt", type=int, default=8)
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--beta", type=float, default=0.04, help="GRPO k3 KL weight")
    parser.add_argument("--kl-coef", type=float, default=0.05, help="PPO per-token KL penalty")
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    run(RLConfig(method=args.method, model=args.model, max_prompts=args.max_prompts, max_steps=args.max_steps,
                 samples_per_prompt=args.samples_per_prompt, prompts_per_step=args.prompts_per_step,
                 learning_rate=args.lr, epochs=args.epochs, beta=args.beta, kl_coef=args.kl_coef,
                 micro_batch_size=args.micro_batch_size, gradient_checkpointing=args.gradient_checkpointing),
        args.sft_adapter, run_dir=args.run_dir, sample_root=args.sample_root, sft_dev_dir=args.sft_dev_dir,
        stages=tuple(args.stages.split(",")))
