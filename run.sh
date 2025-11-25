set -e

mkdir -p logs

# Recommended: Sweep over more (and finer) values and other important hyperparameters
EPOCHS=(20 40)
GRID_SIZES=(4 8 16)
BATCH_SIZES=(32 64 128)
LEARNING_RATES=(1e-04 5e-05 1e-05)
WEIGHT_DECAYS=(0.0 0.01)

# Reordered the outer-to-inner loop order for expected result: First sweep over epochs, then grid, batch, lr, patience, wd, wandb mode
for EPOCH in "${EPOCHS[@]}"; do
  for GRID_SIZE in "${GRID_SIZES[@]}"; do
    for BATCH_SIZE in "${BATCH_SIZES[@]}"; do
      for LR in "${LEARNING_RATES[@]}"; do
        for WD in "${WEIGHT_DECAYS[@]}"; do
          LOGNAME="g${GRID_SIZE}_bs${BATCH_SIZE}_lr${LR}_ep${EPOCH}_wd${WD}"
          mkdir -p ./ckpts/${LOGNAME}
          # NOTE: Update --image_root to point to your dataset directory
          # If not provided, the script will use placeholder images
          uv run deepspeed --num_gpus=8 train_pag.py \
            --num_samples=None \
            --image_root="/mnt/raid6/junkim100/datasets/gqa/images" \
            --deepspeed_config=deepspeed_config.json \
            --checkpoint_dir=./ckpts/${LOGNAME} \
            --epochs="${EPOCH}" \
            --grid_size="${GRID_SIZE}" \
            --batch_size="${BATCH_SIZE}" \
            --lr="${LR}" \
            --weight_decay="${WD}" \
            &> logs/${LOGNAME}.log 2>&1
        done
      done
    done
  done
done

