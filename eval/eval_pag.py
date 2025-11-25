"""Evaluation script for PAG-Net.

This script evaluates a trained PAG-Net checkpoint on test/validation data and reports
metrics including Grid Alignment IoU Loss (GA-IoU Loss), overlap correlation, MAE,
cosine similarity, and top-k accuracy.

The evaluation uses the same Grid Alignment IoU Loss as training, computing a score
for each sample and then averaging across all samples.

Example usage:
    python eval/eval_pag.py \
        --checkpoint_path=ckpts/g4_bs32_lr1e-04_ep20_wd0.0/pag_net_best.pt \
        --split=validation \
        --batch_size=64 \
        --image_root=/path/to/images
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import fire
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path to import train_pag
sys.path.insert(0, str(Path(__file__).parent.parent))

from pag_net import PAGNet, VisualCoTSample, box_to_grid_mask, load_visual_cot_samples

# Import dataset and utilities from train_pag module
# Note: This imports from train_pag.py in the parent directory
import train_pag

VisualCoTDataset = train_pag.VisualCoTDataset
collate_fn = train_pag.collate_fn
compute_accuracy = train_pag.compute_accuracy
grid_alignment_iou_loss = train_pag.grid_alignment_iou_loss

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def evaluate(
    checkpoint_path: str,
    split: str = "validation",
    batch_size: int = 64,
    num_samples: Optional[int] = None,
    image_root: Optional[str] = None,
    device: Optional[str] = None,
    grid_size: Optional[int] = None,
) -> dict[str, float]:
    """Evaluate a trained PAG-Net checkpoint on test data.

    Args:
        checkpoint_path: Path to the checkpoint file (e.g., pag_net_best.pt).
        split: Dataset split to evaluate on. Default is "validation" (changed from "test").
        batch_size: Batch size for evaluation. Default is 64.
        num_samples: Number of samples to evaluate (None for all). Default is None.
        image_root: Root directory for images. Uses placeholder images if not provided.
        device: Device to use (cuda/cpu). Auto-detected if None.
        grid_size: Grid size for the model. If None, inferred from checkpoint.

    Returns:
        Dictionary with evaluation metrics: loss (Grid Alignment IoU Loss),
        overlap_corr, overlap_mae, overlap_cosine, top1_acc, topk_acc.
    """
    # Setup device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    logger.info("Using device: %s", device)

    # Load checkpoint
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading checkpoint from %s", checkpoint_path)
    checkpoint = torch.load(checkpoint_file, map_location=device)

    # Extract grid_size from checkpoint if not provided
    if grid_size is None:
        # Try to infer from model state dict or checkpoint metadata
        if "grid_size" in checkpoint:
            grid_size = checkpoint["grid_size"]
        else:
            # Infer from model state dict by checking downsampler output size
            # Default to 4 if we can't determine
            grid_size = 4
            logger.warning(
                "Could not infer grid_size from checkpoint, using default: %d",
                grid_size,
            )

    logger.info("Grid size: %d", grid_size)

    # Initialize model
    logger.info("Initializing PAG-Net with grid_size=%d...", grid_size)
    model = PAGNet(model_name="openai/clip-vit-base-patch32", grid_size=grid_size)
    model.to(device)

    # Load model state dict
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Loaded model state dict from checkpoint")
    else:
        # Assume checkpoint is just the state dict
        model.load_state_dict(checkpoint)
        logger.info("Loaded model state dict (checkpoint was state dict only)")

    model.eval()

    # Print checkpoint info if available
    if "epoch" in checkpoint:
        logger.info("Checkpoint epoch: %.2f", checkpoint["epoch"])
    if "val_metrics" in checkpoint:
        logger.info("Checkpoint validation metrics: %s", checkpoint["val_metrics"])

    # Load dataset
    logger.info("Loading dataset (split=%s)...", split)
    samples = list(load_visual_cot_samples(split=split, num_samples=num_samples))
    logger.info("Loaded %d samples", len(samples))

    # Create dataset and dataloader
    from transformers import CLIPProcessor

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    image_root_path = Path(image_root) if image_root else None
    dataset = VisualCoTDataset(
        samples, processor=processor, grid_size=grid_size, image_root=image_root_path
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True if device.type == "cuda" else False,
    )

    # Use Grid Alignment IoU Loss for evaluation (same as training)
    # We compute per-sample loss for detailed analysis, then average
    def compute_per_sample_ga_iou_loss(
        logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        """Compute Grid Alignment IoU Loss per sample.

        Returns per-sample losses [B] instead of scalar mean.
        """
        # Convert logits to probabilities
        probs = torch.sigmoid(logits)  # [B, grid_size * grid_size]

        # Normalize targets to probability distribution (sum to 1.0 per sample)
        target_sums = targets.sum(dim=1, keepdim=True)  # [B, 1]
        normalized_targets = targets / (target_sums + eps)  # [B, grid_size * grid_size]

        # Compute squared differences per sample
        squared_diffs = (probs - normalized_targets) ** 2  # [B, grid_size * grid_size]

        # Mean over grid cells for each sample (keep batch dimension)
        per_sample_loss = squared_diffs.mean(dim=1)  # [B]

        return per_sample_loss

    # Run evaluation
    logger.info("Running evaluation...")
    all_logits = []
    all_targets = []
    all_losses = []  # Store per-sample losses for detailed analysis

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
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

            # Compute per-sample Grid Alignment IoU Loss
            # This gives us a score for each sample, which we then average
            per_sample_losses = compute_per_sample_ga_iou_loss(logits, targets)
            all_losses.extend(per_sample_losses.cpu().tolist())

            # Store for accuracy computation
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.cpu())

    # Aggregate predictions and targets
    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    # Compute statistics on per-sample Grid Alignment IoU Loss
    import statistics

    avg_loss = statistics.mean(all_losses) if all_losses else 0.0
    std_loss = statistics.stdev(all_losses) if len(all_losses) > 1 else 0.0
    min_loss = min(all_losses) if all_losses else 0.0
    max_loss = max(all_losses) if all_losses else 0.0

    # Compute additional accuracy metrics
    acc_metrics = compute_accuracy(all_logits, all_targets)

    # Combine all metrics
    metrics = {
        "loss": avg_loss,
        **acc_metrics,
    }

    # Print results
    logger.info("=" * 60)
    logger.info("Evaluation Results")
    logger.info("=" * 60)
    logger.info("Dataset: %s", split)
    logger.info("Number of samples: %d", len(samples))
    logger.info("Batch size: %d", batch_size)
    logger.info("")
    logger.info("Metrics:")
    logger.info(
        "  Grid Alignment IoU Loss: %.6f (lower is better, 0.0 is perfect)",
        metrics["loss"],
    )
    logger.info("    - Mean: %.6f", avg_loss)
    logger.info("    - Std:  %.6f", std_loss)
    logger.info("    - Min:  %.6f", min_loss)
    logger.info("    - Max:  %.6f", max_loss)
    logger.info(
        "  Overlap Correlation: %.4f (higher is better)", metrics["overlap_corr"]
    )
    logger.info("  Overlap MAE: %.4f (lower is better)", metrics["overlap_mae"])
    logger.info(
        "  Overlap Cosine Similarity: %.4f (higher is better)",
        metrics["overlap_cosine"],
    )
    logger.info("  Top-1 Accuracy: %.4f (higher is better)", metrics["top1_acc"])
    logger.info("  Top-k Accuracy: %.4f (higher is better)", metrics["topk_acc"])
    logger.info("=" * 60)

    return metrics


if __name__ == "__main__":
    fire.Fire(evaluate)

