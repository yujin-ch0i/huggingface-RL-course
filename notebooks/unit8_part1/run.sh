#!/usr/bin/env bash
uv run python ppo.py \
    --env-id="LunarLander-v2" \
    --repo-id="yujin-choi/ppo-LunarLander-v2" \
    --total-timesteps 3000000 \
    --num-envs 16 \
    --num-steps 1024 \
    --num-minibatches 256 \
    --update-epochs 4 \
    --learning-rate 3e-4 \
    --anneal-lr True \
    --gamma 0.99 \
    --gae-lambda 0.98 \
    --ent-coef 0.001 \
    --clip-coef 0.2 \
    --max-grad-norm 0.5
