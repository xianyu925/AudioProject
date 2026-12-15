#!/bin/bash

source="${SOURCE_VOCAL:-prompts/syz.wav}"
accompany="${ACCOMPANIMENT:-}"
target="${TARGET_TIMBRE:-prompts/tp.wav}"
diffusion_step="${DIFFUSION_STEPS:-100}"
fp16="True"
config='./configs/YingMusic-SVC.yml'
default_checkpoint="checkpoints/YingMusic-SVC/YingMusic-SVC-full.pt"
if [ ! -f "$default_checkpoint" ] && [ -f "checkpoints/YingMusic-SVC-full.pt" ]; then
    default_checkpoint="checkpoints/YingMusic-SVC-full.pt"
fi
checkpoint="${SVC_CHECKPOINT:-$default_checkpoint}"
expname="${SVC_EXPNAME:-example}"
cuda="0"


python my_inference.py \
    --source "${source}" \
    --target "${target}" \
    --diffusion-steps "${diffusion_step}" \
    --checkpoint "${checkpoint}" \
    --expname "${expname}" \
    --cuda "${cuda}" \
    --fp16 "${fp16}" \
    --accompany "${accompany}" \
    --config "${config}" \
    "$@"





