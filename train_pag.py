"""Training script for PAG-Net.

This script trains PAG-Net on the Visual-CoT dataset to predict 4x4 grid
localization scores for (Image, Text) pairs.

Supports:
- DeepSpeed for multi-GPU training
- Weights & Biases (wandb) for experiment tracking
- Standard PyTorch DDP for multi-GPU training
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Import ImageFile to ensure it's available for PIL operations in multiprocessing contexts
try:
    from PIL import ImageFile

    # Enable loading truncated images
    ImageFile.LOAD_TRUNCATED_IMAGES = True
except ImportError:
    # ImageFile may not be available in all PIL/Pillow versions
    # This is not critical, but some features may not work
    ImageFile = None

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm
from transformers import CLIPProcessor

# Import from pag_net package
from pag_net import (
    PAGNet,
    VisualCoTSample,
    box_to_grid_mask,
    load_visual_cot_samples,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Try to import DeepSpeed (optional)
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine

    DEEPSPEED_AVAILABLE = True
except ImportError:
    DEEPSPEED_AVAILABLE = False
    DeepSpeedEngine = None

# Try to import wandb (optional)
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class VisualCoTDataset(Dataset):
    """PyTorch Dataset for Visual-CoT samples."""

    def __init__(
        self,
        samples: list[VisualCoTSample],
        processor: CLIPProcessor,
        grid_size: int = 4,
        image_root: Optional[str] = None,
    ):
        """Initialize dataset.

        Args:
            samples: List of VisualCoTSample objects.
            processor: CLIP processor for image/text preprocessing.
            grid_size: Size of the output grid (grid_size x grid_size).
            image_root: Optional root directory for images.
        """
        self.samples = samples
        self.processor = processor
        self.grid_size = grid_size
        self.image_root = Path(image_root) if image_root else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Get a single sample.

        Returns:
            Dictionary with keys: pixel_values, input_ids, attention_mask, targets
        """
        sample = self.samples[idx]

        # Load image
        image = self._load_image(sample)

        # Prepare text (use question as prompt)
        text = sample.question

        # Process with CLIP processor
        # CLIP has max_position_embeddings=77, so we need to truncate long sequences
        inputs = self.processor(
            images=image,
            text=text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,  # CLIP's max_position_embeddings
        )

        # Extract tensors (remove batch dimension added by processor)
        pixel_values = inputs["pixel_values"].squeeze(0)  # [3, 224, 224]
        input_ids = inputs["input_ids"].squeeze(0)  # [L]
        attention_mask = inputs["attention_mask"].squeeze(0)  # [L]

        # Generate target: grid_size x grid_size grid mask from bounding box
        target = box_to_grid_mask(
            sample.raw_bbox,
            grid_size=self.grid_size,
            image_size=(sample.width, sample.height),
            use_soft_overlap=True,
        )  # [grid_size * grid_size]

        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets": target,
        }

    def _load_image(self, sample: VisualCoTSample):
        """Load image from disk or return placeholder."""
        # PIL.Image is imported at module level to avoid multiprocessing issues

        if self.image_root:
            # Try multiple candidate paths
            candidates = [
                self.image_root / sample.image_id,
                self.image_root / sample.dataset / sample.image_id,
                self.image_root / sample.dataset / sample.split / sample.image_id,
            ]
            for candidate in candidates:
                if candidate.exists():
                    try:
                        return Image.open(candidate).convert("RGB")
                    except Exception as exc:
                        logger.debug("Failed to load %s: %s", candidate, exc)

        # Fallback: create placeholder image
        logger.debug(
            "Using placeholder image for %s (dataset=%s). Provide --image-root for real images.",
            sample.image_id,
            sample.dataset,
        )
        return Image.new(
            "RGB", (sample.width or 224, sample.height or 224), color=(128, 128, 128)
        )


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Collate function for DataLoader.

    Handles variable-length sequences by padding.
    """
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    targets = torch.stack([item["targets"] for item in batch])

    # Pad sequences to same length
    input_ids_list = [item["input_ids"] for item in batch]
    attention_mask_list = [item["attention_mask"] for item in batch]

    max_len = max(ids.size(0) for ids in input_ids_list)
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attention_mask = torch.zeros(len(batch), max_len, dtype=torch.long)

    for i, (ids, mask) in enumerate(zip(input_ids_list, attention_mask_list)):
        seq_len = ids.size(0)
        input_ids[i, :seq_len] = ids
        attention_mask[i, :seq_len] = mask

    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "targets": targets,
    }


def _setup_distributed(use_deepspeed: bool = False):
    """Initialize distributed training if needed.

    Args:
        use_deepspeed: If True, don't initialize process group (DeepSpeed handles it).
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        if not use_deepspeed:
            # Only initialize process group if not using DeepSpeed
            # DeepSpeed will initialize it itself
            if not dist.is_initialized():
                dist.init_process_group(backend="nccl")

        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

        return True, rank, world_size, local_rank, device
    return False, 0, 1, 0, None


def _cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def _generate_run_name(
    batch_size: int,
    lr: float,
    epochs: int,
    grid_size: int = 4,
    weight_decay: float = 0.0,
    **kwargs,
) -> str:
    """Generate wandb run name from hyperparameters.

    Format matches log file name: g{grid_size}_bs{batch_size}_lr{lr}_ep{epochs}_wd{weight_decay}
    """
    # Format learning rate to match log format (e.g., 1e-04, 5e-05)
    # Use scientific notation, ensuring 2-digit exponent for negative exponents
    lr_formatted = f"{lr:.2e}"
    # Convert 1e-4 to 1e-04 format
    if "e-" in lr_formatted:
        parts = lr_formatted.split("e-")
        if len(parts) == 2:
            mantissa = parts[0].rstrip("0").rstrip(".")
            exp_num = parts[1]
            # Pad exponent to 2 digits if needed
            if len(exp_num) == 1:
                exp_num = "0" + exp_num
            lr_str = f"{mantissa}e-{exp_num}"
        else:
            lr_str = lr_formatted
    else:
        lr_str = lr_formatted

    # Format weight decay to match log format (0.0 or 0.01)
    if weight_decay == 0.0:
        wd_str = "0.0"
    elif weight_decay == 0.01:
        wd_str = "0.01"
    else:
        # For other values, format with up to 2 decimal places
        wd_str = f"{weight_decay:.2f}".rstrip("0").rstrip(".")
        if not wd_str:
            wd_str = "0.0"

    parts = [
        f"g{grid_size}",
        f"bs{batch_size}",
        f"lr{lr_str}",
        f"ep{epochs}",
        f"wd{wd_str}",
    ]
    return "_".join(parts)


def grid_alignment_iou_loss(
    logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Compute Grid Alignment IoU Loss (GA-IoU Loss).

    This loss measures how well predicted probabilities align with the expected
    normalized IoU distribution from bounding box overlap.

    Process:
    1. Convert logits to probabilities using sigmoid
    2. Normalize targets to sum to 1.0 (probability distribution)
    3. Compute MSE: mean((predicted_probs - normalized_targets)^2)

    Args:
        logits: Predicted logits [B, grid_size * grid_size]
        targets: Target overlap values [B, grid_size * grid_size] (IoU or overlap percentages)
        eps: Numerical stability constant

    Returns:
        Loss scalar tensor (lower is better, 0.0 is perfect alignment)
    """
    # Convert logits to probabilities
    probs = torch.sigmoid(logits)  # [B, grid_size * grid_size]

    # Normalize targets to probability distribution (sum to 1.0)
    # This converts overlap percentages/IoU values to a normalized distribution
    target_sums = targets.sum(dim=1, keepdim=True)  # [B, 1]
    normalized_targets = targets / (target_sums + eps)  # [B, grid_size * grid_size]

    # Compute MSE: mean squared difference between probabilities and normalized targets
    squared_diffs = (probs - normalized_targets) ** 2  # [B, grid_size * grid_size]
    loss = squared_diffs.mean()  # Scalar

    return loss


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    """Compute accuracy metrics for grid predictions.

    Args:
        logits: Predicted logits [B, grid_size * grid_size]
        targets: Target grid values [B, grid_size * grid_size] (overlap percentages)

    Returns:
        Dictionary with accuracy metrics: overlap_corr, overlap_mae, top1_acc, topk_acc
    """
    # Convert logits to probabilities
    probs = torch.sigmoid(logits)  # [B, grid_size * grid_size]

    # Since targets are overlap percentages, use metrics that measure distribution similarity

    # 1. Correlation: How well do predicted probabilities correlate with target overlap percentages?
    # Compute Pearson correlation for each sample, then average
    correlations = []
    for i in range(probs.size(0)):
        pred_vec = probs[i].flatten()
        target_vec = targets[i].flatten()
        # Center the vectors
        pred_centered = pred_vec - pred_vec.mean()
        target_centered = target_vec - target_vec.mean()
        # Compute correlation
        numerator = (pred_centered * target_centered).sum()
        pred_std = (pred_centered**2).sum().sqrt()
        target_std = (target_centered**2).sum().sqrt()
        denominator = pred_std * target_std + 1e-8
        corr = (numerator / denominator).item()
        correlations.append(corr)
    overlap_corr = sum(correlations) / len(correlations) if correlations else 0.0

    # 2. Mean Absolute Error (MAE): Average absolute difference between predictions and targets
    # This measures how close predicted overlap percentages are to target overlap percentages
    mae = (probs - targets).abs().mean().item()
    overlap_mae = mae

    # 3. Cosine Similarity: Measures similarity between predicted and target distributions
    # Normalize both to unit vectors and compute dot product
    probs_norm = F.normalize(probs, p=2, dim=1)
    targets_norm = F.normalize(targets, p=2, dim=1)
    cosine_sim = (probs_norm * targets_norm).sum(dim=1).mean().item()
    overlap_cosine = cosine_sim

    # Top-k accuracy: Check if top-k predicted cells match top-k target cells
    grid_size = int(targets.size(1) ** 0.5)
    k = max(1, grid_size // 2)  # Top-k where k is half the grid size

    # Get top-k indices for predictions and targets
    _, pred_topk = torch.topk(probs, k, dim=1)  # [B, k]
    _, target_topk = torch.topk(targets, k, dim=1)  # [B, k]

    # Check overlap between top-k sets
    topk_matches = 0
    for i in range(pred_topk.size(0)):
        pred_set = set(pred_topk[i].cpu().tolist())
        target_set = set(target_topk[i].cpu().tolist())
        if len(pred_set & target_set) > 0:
            topk_matches += 1
    topk_acc = topk_matches / pred_topk.size(0)

    # Top-1 accuracy: Check if highest predicted cell matches highest target cell
    pred_top1 = probs.argmax(dim=1)  # [B]
    target_top1 = targets.argmax(dim=1)  # [B]
    top1_acc = (pred_top1 == target_top1).float().mean().item()

    return {
        "overlap_corr": overlap_corr,  # Correlation between predicted and target overlap percentages
        "overlap_mae": overlap_mae,  # Mean absolute error
        "overlap_cosine": overlap_cosine,  # Cosine similarity
        "top1_acc": top1_acc,
        "topk_acc": topk_acc,
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    use_deepspeed: bool = False,
    is_distributed: bool = False,
) -> dict[str, float]:
    """Run validation and return metrics.

    Args:
        model: PAG-Net model
        dataloader: Validation dataloader
        criterion: Loss function (Grid Alignment IoU Loss)
        device: Device to run on
        use_deepspeed: Whether using DeepSpeed
        is_distributed: Whether using distributed training

    Returns:
        Dictionary with validation metrics: loss, overlap_corr, overlap_mae, overlap_cosine, top1_acc, topk_acc
    """
    model.eval()
    total_loss = 0.0
    all_logits = []
    all_targets = []
    num_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)

            # Forward pass
            logits = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # Compute loss
            loss = criterion(logits, targets)
            total_loss += loss.item()

            # Store for accuracy computation (move to CPU immediately to save GPU memory)
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.cpu())
            num_batches += 1

    # Aggregate predictions and targets on this rank
    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute accuracy metrics on this rank's data
    acc_metrics = compute_accuracy(all_logits, all_targets)
    num_samples = all_logits.size(0)

    # Aggregate metrics across processes if distributed
    if is_distributed and dist.is_initialized():
        # Aggregate loss (average across ranks)
        loss_tensor = torch.tensor(total_loss / num_batches, device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        avg_loss = (loss_tensor / dist.get_world_size()).item()

        # Aggregate accuracy metrics (weighted average by number of samples per rank)
        num_samples_tensor = torch.tensor(
            num_samples, device=device, dtype=torch.float32
        )
        dist.all_reduce(num_samples_tensor, op=dist.ReduceOp.SUM)
        total_samples = num_samples_tensor.item()

        # Weight metrics by number of samples and aggregate
        weighted_corr = acc_metrics["overlap_corr"] * num_samples
        weighted_mae = acc_metrics["overlap_mae"] * num_samples
        weighted_cosine = acc_metrics["overlap_cosine"] * num_samples
        weighted_top1 = acc_metrics["top1_acc"] * num_samples
        weighted_topk = acc_metrics["topk_acc"] * num_samples

        corr_tensor = torch.tensor(weighted_corr, device=device)
        mae_tensor = torch.tensor(weighted_mae, device=device)
        cosine_tensor = torch.tensor(weighted_cosine, device=device)
        top1_tensor = torch.tensor(weighted_top1, device=device)
        topk_tensor = torch.tensor(weighted_topk, device=device)

        dist.all_reduce(corr_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(mae_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(cosine_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(top1_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(topk_tensor, op=dist.ReduceOp.SUM)

        # Normalize by total samples across all ranks
        acc_metrics = {
            "overlap_corr": (corr_tensor.item() / total_samples),
            "overlap_mae": (mae_tensor.item() / total_samples),
            "overlap_cosine": (cosine_tensor.item() / total_samples),
            "top1_acc": (top1_tensor.item() / total_samples),
            "topk_acc": (topk_tensor.item() / total_samples),
        }
    else:
        avg_loss = total_loss / num_batches

    return {
        "loss": avg_loss,
        **acc_metrics,
    }


def train(
    batch_size: int = 64,
    lr: float = 1e-4,
    epochs: int = 5,
    grid_size: int = 4,
    num_samples: Optional[int] = None,
    split: str = "train",
    val_split: Optional[str] = None,
    dataset_filter: Optional[list[str]] = None,
    image_root: Optional[str] = None,
    checkpoint_dir: str = "ckpts",
    device: Optional[str] = None,
    deepspeed_config: Optional[str] = None,
    wandb_project: str = "PAG-Net",
    wandb_entity: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
    wandb_mode: str = "online",
    local_rank: Optional[int] = None,  # Ignored - DeepSpeed sets this via env vars
    max_checkpoints: int = 10,
    early_stop_patience: int = 5,
    early_stop_min_delta: float = 0.001,
    early_stop_monitor: str = "val_combined",
    weight_decay: float = 0.0,
):
    """Train PAG-Net on Visual-CoT dataset.

    Args:
        batch_size: Training batch size (per GPU if using multi-GPU).
        lr: Learning rate.
        epochs: Number of training epochs.
        grid_size: Size of the output grid (grid_size x grid_size). Default is 4.
        num_samples: Number of samples to use (None for all).
        split: Dataset split to use.
        val_split: Validation split name. If None, 5% of training data is used.
        dataset_filter: Optional list of dataset names to filter.
        image_root: Optional root directory for images. Uses placeholder images if not provided.
        checkpoint_dir: Directory to save checkpoints.
        device: Device to use (cuda/cpu). Auto-detected if None.
        deepspeed_config: Path to DeepSpeed config JSON file. If provided, uses DeepSpeed.
        wandb_project: Weights & Biases project name.
        wandb_entity: Weights & Biases entity/team name.
        wandb_run_name: Custom wandb run name. If None, auto-generated from hyperparameters.
        wandb_mode: Wandb mode: "online", "offline", or "disabled".
        local_rank: Local rank (ignored - DeepSpeed sets this via environment variables).
        max_checkpoints: Maximum number of checkpoints to keep (rolling). Default is 10.
        early_stop_patience: Number of validations without improvement before stopping. Default is 5. None to disable.
        early_stop_min_delta: Minimum change to qualify as improvement. Default is 0.001.
        early_stop_monitor: Metric to monitor for early stopping. Options: "val_combined", "val_overlap_corr",
            "val_overlap_mae", "val_top1_acc". Default is "val_combined".
        weight_decay: Weight decay (L2 regularization) for optimizer. Default is 0.0.
    """
    # Check if using DeepSpeed before setting up distributed
    use_deepspeed_flag = deepspeed_config is not None and DEEPSPEED_AVAILABLE

    # Setup distributed training
    # Don't initialize process group if using DeepSpeed (it handles it)
    is_distributed, rank, world_size, local_rank, dist_device = _setup_distributed(
        use_deepspeed=use_deepspeed_flag
    )

    # Setup device
    if is_distributed:
        device = dist_device
    elif device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device)
    else:
        device = torch.device(device)

    # Only log on rank 0
    is_main_process = rank == 0 if is_distributed else True

    if is_main_process:
        logger.info("Using device: %s", device)
        if is_distributed:
            logger.info(
                "Distributed training: rank=%d, world_size=%d", rank, world_size
            )
        if use_deepspeed_flag:
            logger.info("Using DeepSpeed config: %s", deepspeed_config)

    # Initialize wandb (only on main process)
    if WANDB_AVAILABLE and is_main_process:
        run_name = wandb_run_name or _generate_run_name(
            batch_size=batch_size,
            lr=lr,
            epochs=epochs,
            grid_size=grid_size,
            weight_decay=weight_decay,
        )
        wandb.init(
            project=wandb_project,
            entity=wandb_entity,
            name=run_name,
            mode=wandb_mode,
            config={
                "batch_size": batch_size,
                "lr": lr,
                "epochs": epochs,
                "grid_size": grid_size,
                "num_samples": num_samples,
                "split": split,
                "dataset_filter": dataset_filter,
                "world_size": world_size,
                "deepspeed": deepspeed_config is not None,
                "max_checkpoints": max_checkpoints,
                "early_stop_patience": early_stop_patience,
                "early_stop_min_delta": early_stop_min_delta,
                "early_stop_monitor": early_stop_monitor,
                "weight_decay": weight_decay,
            },
        )
        if is_main_process:
            logger.info(
                "Initialized wandb: project=%s, run=%s", wandb_project, run_name
            )

    # Load dataset
    if is_main_process:
        logger.info("Loading Visual-CoT samples...")

    # Load validation split if provided, otherwise will split training data
    if val_split:
        val_samples = load_visual_cot_samples(
            num_samples=None,
            split=val_split,
            dataset_filter=dataset_filter,
            grid_size=grid_size,
            streaming=True,
        )
        if is_main_process:
            logger.info(
                "Loaded %d validation samples from split '%s'",
                len(val_samples),
                val_split,
            )
    else:
        val_samples = None

    train_samples = load_visual_cot_samples(
        num_samples=num_samples,
        split=split,
        dataset_filter=dataset_filter,
        grid_size=grid_size,
        streaming=True,
    )
    if not train_samples:
        raise RuntimeError(
            "No training samples loaded. Check dataset connectivity or filters."
        )

    # Split training data if no validation split provided
    if val_samples is None:
        val_size = max(1, int(len(train_samples) * 0.05))  # 5% for validation
        val_samples = train_samples[:val_size]
        train_samples = train_samples[val_size:]
        if is_main_process:
            logger.info(
                "Split dataset: %d train, %d val (5%% of training data)",
                len(train_samples),
                len(val_samples),
            )

    if is_main_process:
        logger.info("Loaded %d training samples", len(train_samples))

    # Setup processor (explicitly use slow processor to avoid warnings)
    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32", use_fast=False
    )

    # Create datasets
    train_dataset = VisualCoTDataset(
        train_samples, processor, grid_size=grid_size, image_root=image_root
    )
    val_dataset = VisualCoTDataset(
        val_samples, processor, grid_size=grid_size, image_root=image_root
    )

    # Worker initialization function to ensure PIL is properly initialized in each worker
    def worker_init_fn(worker_id: int) -> None:
        """Initialize worker process - ensures PIL is properly imported.

        This is necessary because DataLoader workers spawn new processes that
        need to re-import all modules. PIL/Pillow can have issues with
        multiprocessing if not properly initialized in each worker.
        """
        # Import PIL at worker initialization to avoid multiprocessing issues
        try:
            # Import Image first (most important)
            import PIL.Image

            # Try to import ImageFile (may not be available in all PIL versions)
            try:
                from PIL import ImageFile

                # Enable loading truncated images
                ImageFile.LOAD_TRUNCATED_IMAGES = True
            except ImportError:
                # ImageFile is optional, continue without it
                pass
        except ImportError as e:
            # If PIL import fails, this is a critical error
            import sys
            import traceback

            print(f"Worker {worker_id}: Critical PIL import error:", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise

    # Setup distributed samplers if using multi-GPU
    if is_distributed:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        val_sampler = DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
        train_shuffle = False
    else:
        train_sampler = None
        val_sampler = None
        train_shuffle = True

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
        worker_init_fn=worker_init_fn,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
        worker_init_fn=worker_init_fn,
    )

    # Initialize model
    if is_main_process:
        logger.info("Initializing PAG-Net with grid_size=%d...", grid_size)
    model = PAGNet(model_name="openai/clip-vit-base-patch32", grid_size=grid_size)
    model.to(device)
    model.train()  # Set to train mode (downsampler needs gradients)

    # Loss function: Grid Alignment IoU Loss (GA-IoU Loss)
    # It measures alignment between predicted probabilities and the normalized IoU distribution from bounding box overlap.
    #
    # The loss:
    # 1. Converts logits to probabilities using sigmoid
    # 2. Normalizes targets to sum to 1.0 (probability distribution)
    # 3. Computes MSE: mean((predicted_probs - normalized_targets)^2)
    #
    # Lower loss is better (0.0 is perfect alignment).
    def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return grid_alignment_iou_loss(logits, targets)

    # Setup DeepSpeed or standard optimizer
    # Only optimize trainable parameters (adapter + logit_scale), not frozen CLIP weights
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    num_trainable = sum(p.numel() for p in trainable_params)
    if is_main_process:
        logger.info("Trainable parameters: %d", num_trainable)

    if use_deepspeed_flag:
        # DeepSpeed will handle optimizer and model wrapping
        # Load and modify config to include weight_decay if specified
        import json

        if isinstance(deepspeed_config, str):
            with open(deepspeed_config, "r") as f:
                ds_config = json.load(f)
        else:
            ds_config = deepspeed_config

        # Add weight_decay to optimizer params if not already present
        if "optimizer" in ds_config and "params" in ds_config["optimizer"]:
            if (
                weight_decay != 0.0
                and "weight_decay" not in ds_config["optimizer"]["params"]
            ):
                ds_config["optimizer"]["params"]["weight_decay"] = weight_decay
                if is_main_process:
                    logger.info(
                        "Added weight_decay=%.6f to DeepSpeed optimizer config",
                        weight_decay,
                    )
            elif "weight_decay" in ds_config["optimizer"]["params"]:
                # Override with command-line value if provided
                if weight_decay != ds_config["optimizer"]["params"]["weight_decay"]:
                    ds_config["optimizer"]["params"]["weight_decay"] = weight_decay
                    if is_main_process:
                        logger.info(
                            "Overrode weight_decay to %.6f in DeepSpeed config",
                            weight_decay,
                        )

        # Pass only trainable parameters to save memory
        model_engine, optimizer, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=trainable_params,
            config=ds_config,
        )
        use_deepspeed = True
        if is_main_process:
            logger.info("Initialized DeepSpeed engine")
    else:
        # Only optimize trainable parameters
        optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
        use_deepspeed = False
        # Wrap with DDP if using multi-GPU without DeepSpeed
        if is_distributed:
            model = DDP(model, device_ids=[local_rank], output_device=local_rank)
            if is_main_process:
                logger.info("Wrapped model with DDP")

    # Setup checkpoint directory
    checkpoint_path = Path(checkpoint_dir)
    if is_main_process:
        checkpoint_path.mkdir(parents=True, exist_ok=True)

    # Track best metrics for checkpoint saving
    best_metric = float("-inf")  # Higher is better (combined score)
    best_train_metrics = {}
    best_val_metrics = {}
    last_val_epoch_progress = (
        -0.5
    )  # Track last validation epoch progress (validate every 0.5 epochs)

    # Rolling checkpoint management
    checkpoint_history: list[tuple[float, Path]] = (
        []
    )  # List of (metric, checkpoint_path) tuples

    # Early stopping tracking
    early_stop_enabled = early_stop_patience is not None and early_stop_patience > 0
    if early_stop_enabled and is_main_process:
        logger.info(
            "Early stopping enabled: patience=%d, min_delta=%.6f, monitor=%s",
            early_stop_patience,
            early_stop_min_delta,
            early_stop_monitor,
        )
    early_stop_counter = 0
    best_monitored_metric = (
        float("-inf") if early_stop_monitor != "val_overlap_mae" else float("inf")
    )

    # Training loop
    if is_main_process:
        logger.info("Starting training...")

    # Get model for validation (unwrap DDP if needed)
    if use_deepspeed:
        val_model = model_engine
    elif isinstance(model, DDP):
        val_model = model.module
    else:
        val_model = model

    for epoch in range(epochs):
        if is_distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if use_deepspeed:
            model_engine.train()
        else:
            model.train()

        total_loss = 0.0
        all_train_logits = []
        all_train_targets = []
        num_batches = 0

        # Only show progress bar on main process
        if is_main_process:
            pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        else:
            pbar = train_dataloader

        for batch_idx, batch in enumerate(pbar):
            # Move to device
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = batch["targets"].to(device)

            # Forward pass
            if use_deepspeed:
                logits = model_engine(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            else:
                optimizer.zero_grad()
                logits = model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            # Compute loss
            loss = criterion(logits, targets)

            # Backward pass
            if use_deepspeed:
                model_engine.backward(loss)
                model_engine.step()
            else:
                loss.backward()
                optimizer.step()

            # Update metrics
            loss_value = loss.item()
            total_loss += loss_value
            num_batches += 1

            # Store predictions for accuracy computation
            all_train_logits.append(logits.detach().cpu())
            all_train_targets.append(targets.cpu())

            # Log to wandb
            if WANDB_AVAILABLE and is_main_process:
                wandb.log(
                    {
                        "train/loss": loss_value,
                        "train/avg_loss": total_loss / num_batches,
                        "train/epoch": epoch + 1,
                        "train/step": epoch * len(train_dataloader) + batch_idx + 1,
                    }
                )

            if is_main_process:
                pbar.set_postfix(
                    {"loss": loss_value, "avg_loss": total_loss / num_batches}
                )

            # Run validation every half epoch (0.5, 1.0, 1.5, 2.0, etc.)
            current_epoch_progress = epoch + (batch_idx + 1) / len(train_dataloader)
            # Check if we've crossed a half-epoch boundary
            should_validate = (
                current_epoch_progress >= last_val_epoch_progress + 0.5
                or batch_idx
                == len(train_dataloader) - 1  # Always validate at end of epoch
            )

            if should_validate:
                # Update last validation epoch progress to the next half-epoch boundary
                last_val_epoch_progress = (current_epoch_progress // 0.5) * 0.5
                current_step = epoch * len(train_dataloader) + batch_idx + 1

                if is_main_process:
                    logger.info(
                        "Running validation at step %d (epoch %.2f)...",
                        current_step,
                        current_epoch_progress,
                    )

                # Validation step
                val_metrics = validate(
                    val_model,
                    val_dataloader,
                    criterion,
                    device,
                    use_deepspeed=use_deepspeed,
                    is_distributed=is_distributed,
                )

                if is_main_process:
                    logger.info("Validation completed, computing training metrics...")

                # Compute training accuracy
                train_logits_cat = torch.cat(all_train_logits, dim=0)
                train_targets_cat = torch.cat(all_train_targets, dim=0)
                train_acc_metrics = compute_accuracy(
                    train_logits_cat, train_targets_cat
                )

                if is_main_process:
                    logger.info(
                        "Validation (epoch %.2f) - Train: loss=%.6f, corr=%.4f, mae=%.4f, top1=%.4f | "
                        "Val: loss=%.6f, corr=%.4f, mae=%.4f, top1=%.4f",
                        current_epoch_progress,
                        total_loss / num_batches,
                        train_acc_metrics["overlap_corr"],
                        train_acc_metrics["overlap_mae"],
                        train_acc_metrics["top1_acc"],
                        val_metrics["loss"],
                        val_metrics["overlap_corr"],
                        val_metrics["overlap_mae"],
                        val_metrics["top1_acc"],
                    )

                    if WANDB_AVAILABLE:
                        wandb.log(
                            {
                                "train/epoch_loss": total_loss / num_batches,
                                "train/overlap_corr": train_acc_metrics["overlap_corr"],
                                "train/overlap_mae": train_acc_metrics["overlap_mae"],
                                "train/overlap_cosine": train_acc_metrics[
                                    "overlap_cosine"
                                ],
                                "train/top1_acc": train_acc_metrics["top1_acc"],
                                "train/topk_acc": train_acc_metrics["topk_acc"],
                                "val/loss": val_metrics["loss"],
                                "val/overlap_corr": val_metrics["overlap_corr"],
                                "val/overlap_mae": val_metrics["overlap_mae"],
                                "val/overlap_cosine": val_metrics["overlap_cosine"],
                                "val/top1_acc": val_metrics["top1_acc"],
                                "val/topk_acc": val_metrics["topk_acc"],
                                "epoch": current_epoch_progress,
                            }
                        )

                # Compute combined metric: weighted combination of accuracy and loss
                # Higher is better: correlation + top1_acc - normalized_loss (lower MAE is better, so subtract it)
                train_combined = (
                    train_acc_metrics["overlap_corr"]
                    + train_acc_metrics["top1_acc"]
                    - train_acc_metrics["overlap_mae"]
                    - (total_loss / num_batches) / 10.0
                )
                val_combined = (
                    val_metrics["overlap_corr"]
                    + val_metrics["top1_acc"]
                    - val_metrics["overlap_mae"]
                    - val_metrics["loss"] / 10.0
                )
                combined_metric = (
                    0.4 * train_combined + 0.6 * val_combined
                )  # Weight validation more

                # Update best metric if improved
                is_best = combined_metric > best_metric
                if is_best:
                    best_metric = combined_metric
                    best_train_metrics = {
                        "loss": total_loss / num_batches,
                        **train_acc_metrics,
                    }
                    best_val_metrics = val_metrics.copy()

                # Get monitored metric for early stopping
                if early_stop_enabled:
                    if early_stop_monitor == "val_combined":
                        monitored_value = val_combined
                        is_better = monitored_value > best_monitored_metric
                    elif early_stop_monitor == "val_overlap_corr":
                        monitored_value = val_metrics["overlap_corr"]
                        is_better = monitored_value > best_monitored_metric
                    elif early_stop_monitor == "val_overlap_mae":
                        monitored_value = val_metrics["overlap_mae"]
                        is_better = (
                            monitored_value < best_monitored_metric
                        )  # Lower is better for MAE
                    elif early_stop_monitor == "val_top1_acc":
                        monitored_value = val_metrics["top1_acc"]
                        is_better = monitored_value > best_monitored_metric
                    else:
                        monitored_value = val_combined
                        is_better = monitored_value > best_monitored_metric

                    # Check if improvement is significant enough
                    if early_stop_monitor == "val_overlap_mae":
                        improvement = (
                            best_monitored_metric - monitored_value
                        )  # For MAE, improvement is decrease
                    else:
                        improvement = (
                            monitored_value - best_monitored_metric
                        )  # For others, improvement is increase

                    if is_better and improvement >= early_stop_min_delta:
                        best_monitored_metric = monitored_value
                        early_stop_counter = 0
                        if is_main_process:
                            logger.info(
                                "Early stopping: %s improved to %.6f (improvement=%.6f)",
                                early_stop_monitor,
                                monitored_value,
                                improvement,
                            )
                    else:
                        early_stop_counter += 1
                        if is_main_process:
                            logger.info(
                                "Early stopping: %s=%.6f, no improvement for %d validations (patience=%d)",
                                early_stop_monitor,
                                monitored_value,
                                early_stop_counter,
                                early_stop_patience,
                            )

                # Save checkpoint (rolling saves - always save, but keep only best + last N)
                if is_main_process:
                    # Get model state (works for both DeepSpeed and standard)
                    if use_deepspeed:
                        if hasattr(model_engine, "module"):
                            model_state = model_engine.module.state_dict()
                        else:
                            model_state = model_engine.state_dict()
                    else:
                        if isinstance(model, DDP):
                            model_state = model.module.state_dict()
                        else:
                            model_state = model.state_dict()

                    # Create checkpoint filename with epoch and metric
                    checkpoint_filename = f"checkpoint_epoch_{current_epoch_progress:.2f}_metric_{combined_metric:.4f}.pt"
                    checkpoint_file = checkpoint_path / checkpoint_filename

                    # Save checkpoint
                    torch.save(
                        {
                            "epoch": current_epoch_progress,
                            "model_state_dict": model_state,
                            "grid_size": grid_size,  # Save grid_size for inference
                            "train_metrics": {
                                "loss": total_loss / num_batches,
                                **train_acc_metrics,
                            },
                            "val_metrics": val_metrics,
                            "combined_metric": combined_metric,
                            "is_best": is_best,
                        },
                        checkpoint_file,
                    )

                    # Always create/update symbolic link to best checkpoint for easy access
                    # This saves disk space by not duplicating the checkpoint file
                    if is_best:
                        best_checkpoint_file = checkpoint_path / "pag_net_best.pt"
                        # Remove existing symlink or file if it exists
                        if (
                            best_checkpoint_file.exists()
                            or best_checkpoint_file.is_symlink()
                        ):
                            try:
                                best_checkpoint_file.unlink()
                            except Exception as e:
                                logger.warning(
                                    "Failed to remove existing best checkpoint link/file: %s",
                                    e,
                                )

                        # Create symbolic link pointing to the actual best checkpoint file
                        # Use relative path so the symlink works even if the directory is moved
                        try:
                            checkpoint_file_rel = checkpoint_file.relative_to(
                                checkpoint_path
                            )
                            best_checkpoint_file.symlink_to(checkpoint_file_rel)
                            logger.info(
                                "Created symlink: %s -> %s (combined_metric=%.4f, train_corr=%.4f, val_corr=%.4f)",
                                best_checkpoint_file,
                                checkpoint_file_rel,
                                best_metric,
                                best_train_metrics["overlap_corr"],
                                best_val_metrics["overlap_corr"],
                            )
                        except OSError as e:
                            # Fallback: if symlink creation fails (e.g., on Windows without admin),
                            # save a copy instead
                            logger.warning(
                                "Failed to create symlink (may need admin on Windows), saving copy instead: %s",
                                e,
                            )
                            torch.save(
                                {
                                    "epoch": current_epoch_progress,
                                    "model_state_dict": model_state,
                                    "grid_size": grid_size,
                                    "train_metrics": best_train_metrics,
                                    "val_metrics": best_val_metrics,
                                    "combined_metric": best_metric,
                                },
                                best_checkpoint_file,
                            )
                            logger.info(
                                "Saved best checkpoint copy to %s (combined_metric=%.4f)",
                                best_checkpoint_file,
                                best_metric,
                            )

                    # Add to checkpoint history
                    checkpoint_history.append((combined_metric, checkpoint_file))

                    # Keep only the best checkpoint + last (max_checkpoints - 1) checkpoints
                    if len(checkpoint_history) > max_checkpoints:
                        # Sort by metric (best first)
                        checkpoint_history.sort(key=lambda x: x[0], reverse=True)
                        # Keep best + last (max_checkpoints - 1)
                        keep_checkpoints = {
                            checkpoint_history[0][1]
                        }  # Always keep best
                        for metric, ckpt_path in checkpoint_history[
                            -(max_checkpoints - 1) :
                        ]:
                            keep_checkpoints.add(ckpt_path)

                        # Delete checkpoints not in keep set
                        for metric, ckpt_path in checkpoint_history:
                            if ckpt_path not in keep_checkpoints and ckpt_path.exists():
                                try:
                                    ckpt_path.unlink()
                                    logger.debug(
                                        "Deleted old checkpoint: %s", ckpt_path
                                    )
                                except Exception as e:
                                    logger.warning(
                                        "Failed to delete checkpoint %s: %s",
                                        ckpt_path,
                                        e,
                                    )

                        # Update history to only keep what we're keeping
                        checkpoint_history = [
                            (m, p)
                            for m, p in checkpoint_history
                            if p in keep_checkpoints
                        ]

                    logger.info(
                        "Saved checkpoint to %s (combined_metric=%.4f, %d checkpoints kept)",
                        checkpoint_file,
                        combined_metric,
                        len(checkpoint_history),
                    )

                # Early stopping check
                if early_stop_enabled and early_stop_counter >= early_stop_patience:
                    if is_main_process:
                        logger.info(
                            "Early stopping triggered: %s did not improve for %d validations. Best %s=%.6f",
                            early_stop_monitor,
                            early_stop_patience,
                            early_stop_monitor,
                            best_monitored_metric,
                        )
                    break

                    # No barrier needed - checkpoint saving is fast now and only on main process
                    # Other ranks continue training without waiting

                # Reset training metrics for next validation
                all_train_logits = []
                all_train_targets = []

                if is_main_process:
                    logger.info("Validation complete, resuming training...")

                # Set model back to train mode after validation
                if use_deepspeed:
                    model_engine.train()
                else:
                    model.train()

                # Synchronize all ranks after validation to prevent hanging
                if is_distributed and dist.is_initialized():
                    dist.barrier()

        # Final epoch summary
        if is_main_process:
            avg_loss = total_loss / num_batches
            logger.info(
                "Epoch %d/%d completed - Average Loss: %.6f",
                epoch + 1,
                epochs,
                avg_loss,
            )

    if is_main_process:
        if early_stop_enabled and early_stop_counter >= early_stop_patience:
            logger.info(
                "Training stopped early. Best combined metric: %.6f, Best %s: %.6f",
                best_metric,
                early_stop_monitor,
                best_monitored_metric,
            )
        else:
            logger.info("Training completed. Best combined metric: %.6f", best_metric)
        logger.info(
            "Total checkpoints saved: %d (max: %d)",
            len(checkpoint_history),
            max_checkpoints,
        )
        if WANDB_AVAILABLE:
            wandb.finish()

    # Cleanup distributed training (only if we initialized it, not DeepSpeed)
    if is_distributed and not use_deepspeed_flag:
        _cleanup_distributed()


if __name__ == "__main__":
    import fire

    # Fire will handle --local_rank argument (we accept it but ignore it)
    # DeepSpeed automatically passes --local_rank, but we use environment variables instead
    fire.Fire(train)
