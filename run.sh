#!/bin/bash

mkdir -p logs

nohup deepspeed --include localhost:0,1 --master_port 29640 src/deepspeed_clip_ance_train.py \
    --dataset fashionIQ \
    --clip-model-name "ViT-H/14" \
    --batch-size 8 \
    --num-epochs 8 \
    --learning-rate 5e-5 \
    --lora-learning-rate 5e-5 \
    --fusion-learning-rate 5e-5 \
    --ance-num-negatives 3 \
    --ance-weight 1.0 \
    --ref-ance-weight 1.0 \
    --partial-intent-num-negatives 3 \
    --partial-intent-weight 0.75 \
    --listwise-weight 0.5 \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --init-temperature 0.05 \
    --fusion-type sum \
    --fashioniq-val-split-mode original-split \
    --save-training \
    --save-best \
    --single-intent-queries-path outputs/fiq_single_intent_queries/single_intent_queries.json \
    --experiment-name contrastive_listwise_sum_fiq_gpu01 \
    --deepspeed-config ds_config_zero2.json > logs/contrastive_listwise_sum_fiq_gpu01.log 2>&1 &

nohup deepspeed --include localhost:0,1 --master_port 29641 src/deepspeed_clip_ance_train.py \
    --dataset fashionIQ \
    --clip-model-name "ViT-H/14" \
    --batch-size 16 \
    --num-epochs 8 \
    --learning-rate 5e-5 \
    --lora-learning-rate 5e-5 \
    --fusion-learning-rate 5e-5 \
    --ance-num-negatives 3 \
    --ance-weight 1.0 \
    --ref-ance-weight 1.0 \
    --partial-intent-num-negatives 3 \
    --partial-intent-weight 0.75 \
    --listwise-weight 0.5 \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --init-temperature 0.05 \
    --fusion-type cross_attention \
    --fusion-num-heads 8 \
    --fashioniq-val-split-mode original-split \
    --save-training \
    --save-best \
    --single-intent-queries-path outputs/fiq_single_intent_queries/single_intent_queries.json \
    --intent-consistency-weight 0.01 \
    --intent-orthogonality-weight 0.1 \
    --intent-global-consistency-weight 0.3 \
    --intent-global-consistency-temperature 0.2 \
    --intent-consistency-epsilon 0.1 \
    --experiment-name contrastive_listwise_crossattn_ic_counterfactual_orth_fiq \
    --deepspeed-config ds_config_zero2.json \
    > logs/contrastive_listwise_crossattn_ic_orth_fiq_gpu01.log 2>&1 &

mkdir -p logs

nohup setsid .conda/mulsetrank-cir/bin/deepspeed \
    --include localhost:0 \
    --master_port 32101 \
    src/deepspeed_clip_ance_train.py \
    --dataset fashionIQ \
    --clip-model-name "ViT-H/14" \
    --batch-size 16 \
    --num-epochs 7 \
    --validation-frequency 1 \
    --learning-rate 5e-5 \
    --lora-learning-rate 5e-5 \
    --fusion-learning-rate 5e-5 \
    --ance-num-negatives 3 \
    --ance-topk-candidates 100 \
    --ance-refresh-interval 1 \
    --ance-index-device cpu \
    --ance-weight 1.0 \
    --ref-ance-weight 1.0 \
    --partial-intent-num-negatives 3 \
    --partial-intent-weight 0.75 \
    --listwise-weight 0.5 \
    --intent-consistency-weight 0.1 \
    --intent-orthogonality-weight 0.3 \
    --intent-global-consistency-weight 1.0 \
    --intent-global-consistency-temperature 0.2 \
    --intent-consistency-epsilon 0.1 \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --init-temperature 0.05 \
    --fusion-type cross_attention \
    --fusion-num-heads 8 \
    --gradient-checkpointing \
    --single-intent-queries-path outputs/fiq_single_intent_queries_v3/single_intent_queries.json \
    --fashioniq-val-split-mode original-split \
    --save-training \
    --save-best \
    --seed 41 \
    --grad-accum-steps 2 \
    --num-workers 8 \
    --deepspeed-config ds_config_zero2.json \
    --experiment-name fiq_v3_single_intent_ep7_bs16_ic0p1_orth0p3_seed41 \
    > logs/fiq_v3_single_intent_ep7_bs16.log 2>&1 < /dev/null &

echo $!

nohup setsid .conda/mulsetrank-cir/bin/deepspeed \
    --include localhost:0 \
    --master_port 32102 \
    src/deepspeed_clip_ance_train.py \
    --dataset CIRR \
    --clip-model-name "ViT-H/14" \
    --batch-size 16 \
    --num-epochs 7 \
    --validation-frequency 1 \
    --learning-rate 5e-5 \
    --lora-learning-rate 5e-5 \
    --fusion-learning-rate 5e-5 \
    --ance-num-negatives 3 \
    --ance-topk-candidates 100 \
    --ance-refresh-interval 1 \
    --ance-index-device cpu \
    --ance-weight 1.0 \
    --ref-ance-weight 1.0 \
    --partial-intent-num-negatives 3 \
    --partial-intent-weight 0.75 \
    --listwise-weight 0.5 \
    --intent-consistency-weight 0.1 \
    --intent-orthogonality-weight 0.3 \
    --intent-global-consistency-weight 1.0 \
    --intent-global-consistency-temperature 0.2 \
    --intent-consistency-epsilon 0.1 \
    --use-lora \
    --lora-r 16 \
    --lora-alpha 32 \
    --init-temperature 0.05 \
    --fusion-type cross_attention \
    --fusion-num-heads 8 \
    --gradient-checkpointing \
    --single-intent-queries-path outputs/cirr_single_intent_queries_v3/single_intent_queries.json \
    --save-training \
    --save-best \
    --seed 41 \
    --grad-accum-steps 2 \
    --num-workers 8 \
    --deepspeed-config ds_config_zero2.json \
    --experiment-name cirr_v3_single_intent_ep7_bs16_ic0p1_orth0p3_seed41 \
    > logs/cirr_v3_single_intent_ep7_bs16.log 2>&1 < /dev/null &

echo $!