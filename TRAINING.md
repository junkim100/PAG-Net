# PAG-Net Training Guide

This guide explains how to train PAG-Net with DeepSpeed and Weights & Biases support.

## Basic Training

### Single GPU
```bash
python train_pag.py --batch_size=64 --lr=1e-4 --epochs=5
```

### Multi-GPU with PyTorch DDP
```bash
torchrun --nproc_per_node=4 train_pag.py --batch_size=64 --lr=1e-4 --epochs=5
```

### Multi-GPU with DeepSpeed
```bash
deepspeed --num_gpus=4 train_pag.py \
    --batch_size=64 \
    --lr=1e-4 \
    --epochs=5 \
    --deepspeed_config=deepspeed_config.json
```

## Weights & Biases Integration

Wandb is automatically initialized with:
- **Project name**: `PAG-Net` (default, configurable)
- **Run name**: Auto-generated from hyperparameters (e.g., `g4_bs64_lr1e-04_ep20_wd0.0`)

### Custom wandb settings
```bash
python train_pag.py \
    --wandb_project=my-project \
    --wandb_entity=my-team \
    --wandb_run_name=custom-run-name \
    --wandb_mode=online  # or "offline" or "disabled"
```

### Disable wandb
```bash
python train_pag.py --wandb_mode=disabled
```

## DeepSpeed Configuration

The included `deepspeed_config.json` provides:
- ZeRO Stage 2 optimization
- FP16 mixed precision training
- Gradient clipping
- Warmup learning rate scheduler

### Custom DeepSpeed Config

Create your own config file and specify it:
```bash
deepspeed --num_gpus=4 train_pag.py \
    --deepspeed_config=my_custom_config.json
```

## Environment Variables

For distributed training, DeepSpeed automatically sets:
- `RANK`: Global rank of the process
- `WORLD_SIZE`: Total number of processes
- `LOCAL_RANK`: Local rank on the node

## Checkpoints

- **Standard training**: Saves to `ckpts/pag_net_best.pt`
- **DeepSpeed training**: Saves both DeepSpeed checkpoints and standard PyTorch checkpoint

## Example: Full Training Run

```bash
deepspeed --num_gpus=8 train_pag.py \
    --epochs=10 \
    --num_samples=None \
    --deepspeed_config=deepspeed_config.json \
    --checkpoint_dir=./ckpts
```

