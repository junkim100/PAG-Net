"""Utilities for streaming the Visual-CoT dataset and transforming bounding boxes.

The data loader purposely works in streaming mode to avoid materializing the entire
dataset (which mixes multiple JSONL sources with slightly different schemas).  Each
sample keeps the raw bounding box, a normalized `[x, y, w, h]` tensor, and the
pre-computed guide-grid mask that will later be injected into the PAG attention
modules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import torch
from datasets import IterableDatasetDict, load_dataset

logger = logging.getLogger(__name__)


@dataclass
class VisualCoTSample:
    """Container for a single Visual-CoT example."""

    question: str
    answer: str
    full_answer: str
    image_id: str
    dataset: str
    split: str
    width: int
    height: int
    bbox_xywh: torch.Tensor
    grid_mask: torch.Tensor
    raw_bbox: Sequence[float]
    reasoning: Optional[Sequence[Dict[str, Any]]] = None
    thought: Optional[str] = None
    image_path: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


def _coerce_xywh(bbox: Sequence[float]) -> torch.Tensor:
    """Return a tensorised `[x, y, w, h]` box, accepting `[x1, y1, x2, y2]` inputs."""

    box = torch.as_tensor(bbox, dtype=torch.float32)
    if box.numel() != 4:
        raise ValueError(f"Expected 4 values for bbox, received {len(bbox)}")

    x, y, third, fourth = box.tolist()
    if third > x and fourth > y:
        # Treat as xyxy irrespective of absolute or normalized coordinates.
        w = third - x
        h = fourth - y
        return torch.tensor([x, y, w, h], dtype=torch.float32)
    return box


def _normalize_bbox(bbox: Sequence[float], width: int, height: int) -> torch.Tensor:
    """Convert pixel coordinates into `[0, 1]` normalized `[x, y, w, h]`."""

    xywh = _coerce_xywh(bbox)
    scale = torch.tensor([width, height, width, height], dtype=torch.float32).clamp_min(
        1.0
    )
    normalized = (xywh / scale).clamp(0.0, 1.0)
    normalized[2:] = normalized[2:].clamp(min=1e-6)  # ensure positive area
    return normalized


def box_to_grid_mask(
    bbox: Sequence[float],
    grid_size: int = 4,
    image_size: Optional[Sequence[int]] = None,
    use_soft_overlap: bool = True,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project a bounding box onto a flattened `grid_size x grid_size` mask.

    Args:
        bbox: Bounding box expressed either as `[x, y, w, h]` (relative to the image)
            or `[x1, y1, x2, y2]`. Pixel-space boxes should be accompanied by
            `image_size` so the routine can normalize them.
        grid_size: Number of guide cells along each spatial dimension.
        image_size: Optional `(width, height)` used when `bbox` is in pixels.
        use_soft_overlap: If True, each cell stores IoU with the bounding box;
            otherwise the mask becomes binary (1 for any intersection).
        eps: Numerical stability constant.
    """

    if image_size is None:
        normalized = _coerce_xywh(bbox)
    else:
        normalized = _normalize_bbox(bbox, width=image_size[0], height=image_size[1])

    x, y, w, h = normalized.unbind()
    x2 = (x + w).clamp(0.0, 1.0)
    y2 = (y + h).clamp(0.0, 1.0)
    x1 = x.clamp(0.0, 1.0)
    y1 = y.clamp(0.0, 1.0)
    bbox_area = (x2 - x1).clamp(min=0.0) * (y2 - y1).clamp(min=0.0)

    cell = 1.0 / grid_size
    mask = torch.zeros((grid_size, grid_size), dtype=torch.float32)
    for gy in range(grid_size):
        cy1 = gy * cell
        cy2 = cy1 + cell
        for gx in range(grid_size):
            cx1 = gx * cell
            cx2 = cx1 + cell
            inter_w = max(0.0, min(cx2, x2.item()) - max(cx1, x1.item()))
            inter_h = max(0.0, min(cy2, y2.item()) - max(cy1, y1.item()))
            inter_area = inter_w * inter_h
            if inter_area <= 0:
                continue
            if use_soft_overlap:
                cell_area = cell * cell
                union = cell_area + bbox_area.item() - inter_area
                mask[gy, gx] = inter_area / (union + eps)
            else:
                mask[gy, gx] = 1.0

    return mask.reshape(-1)


def _iter_visual_cot(
    split: str = "train",
    *,
    streaming: bool = True,
    dataset_repo: str = "deepcs233/Visual-CoT",
) -> Iterable[Dict[str, Any]]:
    """Yield raw Visual-CoT rows, defaulting to streaming mode."""

    dataset = load_dataset(dataset_repo, split=split, streaming=streaming)
    if isinstance(dataset, IterableDatasetDict):
        dataset = dataset[split]
    return dataset


def load_visual_cot_samples(
    num_samples: Optional[int] = 10,
    *,
    split: str = "train",
    dataset_filter: Optional[Sequence[str]] = None,
    grid_size: int = 4,
    streaming: bool = True,
) -> List[VisualCoTSample]:
    """Load a small subset of Visual-CoT rows with pre-computed PAG masks."""

    results: List[VisualCoTSample] = []
    dataset_iter = _iter_visual_cot(split=split, streaming=streaming)

    for example in dataset_iter:
        if dataset_filter and example.get("dataset") not in dataset_filter:
            continue

        bboxs = example.get("bboxs") or []
        if not bboxs:
            logger.debug("Skipping example without bbox: %s", example.get("image"))
            continue
        bbox = bboxs[0]

        width, height = example.get("width"), example.get("height")
        if width in (None, 0) or height in (None, 0):
            logger.debug(
                "Skipping example with invalid dimensions: %s", example.get("image")
            )
            continue

        normalized_bbox = _normalize_bbox(bbox, width=width, height=height)
        grid_mask = box_to_grid_mask(
            bbox, grid_size=grid_size, image_size=(width, height)
        )

        sample = VisualCoTSample(
            question=example.get("question", ""),
            answer=example.get("answer", ""),
            full_answer=example.get("full_answer", ""),
            image_id=example.get("image", ""),
            dataset=example.get("dataset", ""),
            split=example.get("split", split),
            width=width,
            height=height,
            bbox_xywh=normalized_bbox,
            grid_mask=grid_mask,
            raw_bbox=bbox,
            reasoning=example.get("reasoning"),
            thought=example.get("thought"),
            extras={
                "possible_answers": example.get("possible_answers"),
            },
        )
        results.append(sample)

        if num_samples is not None and len(results) >= num_samples:
            break

    if not results:
        logger.warning(
            "No Visual-CoT samples were collected. Check your filters or connectivity."
        )

    return results


__all__ = [
    "VisualCoTSample",
    "box_to_grid_mask",
    "load_visual_cot_samples",
]
