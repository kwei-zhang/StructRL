#!/bin/zsh
# GPT-2 PPO-2A on MASSIVE: lam=1.0, kl_coef=0.01, critic_warmup_steps=60, value_hidden=512,
# value_clip=0.5, and value head output bias initialized to step-0 dev_subset mean reward.
#   zsh yuehengshi/run_ppo_massive_2a.sh
#   zsh yuehengshi/run_ppo_massive_2a.sh --max-steps 2 --skip-full-eval --run-name smoke_ppo_2a
set -eu -o pipefail
cd "${0:A:h}/.."
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5
W=yuehengshi/outputs/gpt2_sft_massive_warmup10
NAME=gpt2_ppo_2a_massive_warmup10
if (( $# == 0 )) && [[ -f yuehengshi/outputs/$NAME/summary.json ]]; then
    echo "Already finished: yuehengshi/outputs/$NAME/summary.json"; exit 0
fi
mkdir -p yuehengshi/outputs
LOG=yuehengshi/outputs/$NAME.log
(( $# == 0 )) || LOG=/dev/null
caffeinate -ims .venv/bin/python -u yuehengshi/train_ppo_massive.py \
    --sft-adapter $W/best_adapter --rl-split $W/split.json \
    --lam 1.0 --kl-coef 0.01 --critic-warmup-steps 60 \
    --value-hidden 512 --value-clip 0.5 --value-bias-init auto \
    --run-name $NAME "$@" \
    2>&1 | tee $LOG
