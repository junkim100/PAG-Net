"""PAG-Net package for spatial localization using CLIP features."""

# Use relative imports to avoid circular dependencies
from .pag_net import PAGNet
from .data_loader import (
    VisualCoTSample,
    box_to_grid_mask,
    load_visual_cot_samples,
)

__all__ = [
    "PAGNet",
    "VisualCoTSample",
    "box_to_grid_mask",
    "load_visual_cot_samples",
]
