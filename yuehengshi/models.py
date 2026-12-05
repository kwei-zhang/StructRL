"""Model registry for the Hard experiments: GPT-2 (shared defaults) and Qwen2.5-0.5B-Instruct.

GPT-2 uses the raw prompt exactly as in utils/. Instruct models wrap the same prompt text as a single user
turn with the model's chat template; the target JSON is followed by the model's EOS (<|im_end|> for Qwen).
"""

import os

from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils.baseline_utils import MODEL_ID as GPT2_ID, MODEL_REVISION as GPT2_REVISION
from utils.sft_utils import _hf_cache_dir

MODELS = {
    "gpt2": {
        "model_id": GPT2_ID, "revision": GPT2_REVISION, "chat": False, "fan_in_fan_out": True,
        "targets": ("c_attn", "c_proj", "c_fc"),
    },
    "qwen0.5b": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "chat": True, "fan_in_fan_out": False, "grad_ckpt": True,  # 152k vocab: activations dominate on 16 GB
        "targets": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    },
}


def _kwargs(name):
    spec = MODELS[name]
    # Offline by default (pinned local cache); set STRUCTRL_ALLOW_DOWNLOAD=1 on Colab to fetch the pinned revision.
    local = os.environ.get("STRUCTRL_ALLOW_DOWNLOAD") != "1"
    return dict(revision=spec["revision"], local_files_only=local, cache_dir=_hf_cache_dir())


def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(MODELS[name]["model_id"], **_kwargs(name))
    tokenizer.pad_token = tokenizer.eos_token  # padding is always masked; matches the GPT-2 setup
    return tokenizer


def load_base(name, device):
    model = AutoModelForCausalLM.from_pretrained(MODELS[name]["model_id"], use_safetensors=True,
                                                 **_kwargs(name)).float()
    model.config.pad_token_id = model.config.eos_token_id
    return model.to(device)


def _maybe_ckpt(name, model):
    if MODELS[name].get("grad_ckpt"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()


def build_lora(name, device, r=8, alpha=16, dropout=0.05):
    spec = MODELS[name]
    base = load_base(name, "cpu")
    base.config.use_cache = False
    _maybe_ckpt(name, base)
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
                        target_modules=list(spec["targets"]), fan_in_fan_out=spec["fan_in_fan_out"])
    return get_peft_model(base, config).to(device)


def load_lora(name, adapter_dir, device, is_trainable=False):
    base = load_base(name, "cpu")
    if is_trainable:
        _maybe_ckpt(name, base)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=is_trainable)
    model.to(device)
    model.eval()
    return model


def apply_prompt_format(name, tokenizer, examples):
    """Rewrite example prompts in place for chat models (no-op for GPT-2)."""
    if not MODELS[name]["chat"]:
        return examples
    for ex in examples:
        ex["prompt"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": ex["prompt"]}], tokenize=False, add_generation_prompt=True)
    return examples
