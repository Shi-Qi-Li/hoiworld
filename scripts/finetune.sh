#!/bin/bash
# Fine-tunes the released HOIWorld LoRA experts and attention gates on another dataset.
# Same recipe as scripts/train.sh, except that it starts from CKPT_ROOT, uses fewer steps and a
# lower learning rate, and trains the LoRA weights in float32. Run from the repo root.
#
#   WAN_ROOT=checkpoints/Wan2.2-Fun-A14B-Control \
#   DATA_ROOT=data/hoiworld_hoigen/train \
#   bash scripts/finetune.sh
set -e

WAN_ROOT=${WAN_ROOT:?set WAN_ROOT to the Wan2.2-Fun-A14B-Control directory}
DATA_ROOT=${DATA_ROOT:?set DATA_ROOT to the training split}
METADATA=${METADATA:-metadata.csv}    # file name inside DATA_ROOT
CKPT_ROOT=${CKPT_ROOT:-checkpoints/HOIWorld}
HIGH_CKPT=${HIGH_CKPT:-$CKPT_ROOT/high_noise_lora/step-40000.safetensors}
LOW_CKPT=${LOW_CKPT:-$CKPT_ROOT/low_noise_lora/step-40000.safetensors}
OUTPUT_ROOT=${OUTPUT_ROOT:-outputs/finetune}

EXPERTS=${EXPERTS:-"high low"}        # train one expert only with EXPERTS=high or EXPERTS=low
NUM_GPUS=${NUM_GPUS:-1}
MAX_STEPS=${MAX_STEPS:-1000}          # per expert; each step uses one clip per GPU
SAVE_STEPS=${SAVE_STEPS:-500}
HIGH_LR=${HIGH_LR:-2e-5}
LOW_LR=${LOW_LR:-1e-5}
NUM_WORKERS=${NUM_WORKERS:-2}

for f in "$DATA_ROOT/$METADATA" "$HIGH_CKPT" "$LOW_CKPT"; do
  [ -f "$f" ] || { echo "not found: $f"; exit 1; }
done

ACCEL_ARGS=(--num_processes="$NUM_GPUS" --mixed_precision=no)
if [ "$NUM_GPUS" -gt 1 ]; then
  ACCEL_ARGS+=(--multi_gpu --main_process_port="${MAIN_PROCESS_PORT:-29500}")
fi

for EXPERT in $EXPERTS; do
  case "$EXPERT" in
    high) CKPT=$HIGH_CKPT; LR=$HIGH_LR; MIN_T=0;     MAX_T=0.358 ;;   # timesteps [900, 1000]
    low)  CKPT=$LOW_CKPT;  LR=$LOW_LR;  MIN_T=0.358; MAX_T=1 ;;       # timesteps [0, 900)
    *) echo "unknown expert: $EXPERT (use high or low)"; exit 1 ;;
  esac

  accelerate launch "${ACCEL_ARGS[@]}" scripts/train_biased_attn.py \
    --dataset_base_path "$DATA_ROOT" \
    --dataset_metadata_path "$DATA_ROOT/$METADATA" \
    --data_file_keys "video,control_video,reference_image,foreground_mask" \
    --height 480 \
    --width 832 \
    --num_frames 49 \
    --dataset_repeat 1 \
    --dataset_num_workers "$NUM_WORKERS" \
    --model_paths "[
      \"$WAN_ROOT/${EXPERT}_noise_model/diffusion_pytorch_model.safetensors\",
      \"$WAN_ROOT/models_t5_umt5-xxl-enc-bf16.pth\",
      \"$WAN_ROOT/Wan2.1_VAE.pth\"
    ]" \
    --tokenizer_path "$WAN_ROOT/google/umt5-xxl" \
    --lora_checkpoint "$CKPT" \
    --learning_rate "$LR" \
    --max_steps "$MAX_STEPS" \
    --save_steps "$SAVE_STEPS" \
    --remove_prefix_in_ckpt "pipe.dit." \
    --output_path "$OUTPUT_ROOT/${EXPERT}_noise_lora" \
    --lora_base_model "dit" \
    --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
    --lora_rank 32 \
    --trainable_dtype float32 \
    --extra_inputs "control_video,reference_image,foreground_mask" \
    --max_timestep_boundary "$MAX_T" \
    --min_timestep_boundary "$MIN_T" \
    --attn_bias_mode "bg_to_fg" \
    --attn_bias_timestep "linear" \
    --attn_bias_learnable true \
    --attn_bias_backend sdpa \
    --prompt_dropout_prob 0.3 \
    --reference_dropout_prob 0.3
done
