"""PAG-Net: A lightweight Guide Network for spatial localization.

PAG-Net takes (Image, Text) pairs and outputs a grid of logits indicating
where in the image the answer to the text prompt is located. It uses a frozen
CLIP backbone to extract spatial patch features and fuses them with text embeddings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel


class PAGNet(nn.Module):
    """PAG-Net: Guide Network for spatial localization using CLIP features.

    Architecture:
    1. Frozen CLIP backbone (openai/clip-vit-base-patch32)
    2. Extract spatial patch features from vision encoder (7x7 patches)
    3. Extract text embeddings from text encoder
    4. Trainable visual adapter (1x1 conv) to adapt features for localization
    5. Dense fusion via dot product between text and adapted patches
    6. Learnable logit scale for temperature scaling
    7. Downsample 7x7 -> grid_size x grid_size using AdaptiveAvgPool2d
    8. Output: [B, grid_size * grid_size] logits
    """

    def __init__(
        self, model_name: str = "openai/clip-vit-base-patch32", grid_size: int = 4
    ):
        """Initialize PAG-Net with frozen CLIP backbone and trainable adapter.

        Args:
            model_name: HuggingFace model identifier for CLIP model.
            grid_size: Size of the output grid (grid_size x grid_size). Default is 4.
        """
        super().__init__()

        # 1. Load Backbone
        self.clip_model = CLIPModel.from_pretrained(model_name)

        # 2. Freeze Backbone (Crucial for stability/speed)
        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        # Get Hidden Sizes
        vision_config = self.clip_model.config.vision_config
        text_config = self.clip_model.config.text_config
        vision_hidden_size = vision_config.hidden_size  # 768 for ViT-B/32
        text_hidden_size = text_config.hidden_size  # May differ from vision

        # Verify patch configuration
        # CLIP ViT-B/32: 224x224 image, 32x32 patches -> 7x7 grid
        self.patch_size = vision_config.patch_size
        self.image_size = vision_config.image_size
        self.num_patches_per_side = self.image_size // self.patch_size  # Should be 7

        # Text-to-Vision projection (if dimensions differ)
        if text_hidden_size != vision_hidden_size:
            self.text_to_vision_proj = nn.Linear(
                text_hidden_size, vision_hidden_size, bias=False
            )
        else:
            self.text_to_vision_proj = None

        # 3. Trainable Adapter (The "Brain" of PAG-Net)
        # 1x1 Conv acts as a per-pixel MLP. It adapts visual features
        # to align with the text specifically for localization.
        self.visual_adapter = nn.Sequential(
            nn.Conv2d(vision_hidden_size, vision_hidden_size, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(vision_hidden_size, vision_hidden_size, kernel_size=1),
        )

        # 4. Logit Scale
        # Dot products of normalized vectors are small (-1 to 1).
        # We need a learnable scaler to map them to logits (-inf to inf) for BCE Loss.
        self.logit_scale = nn.Parameter(
            torch.ones([]) * 2.6592
        )  # Start ~ exp(2.65) = 14

        # 5. Downsampler
        self.grid_size = grid_size
        self.downsampler = nn.AdaptiveAvgPool2d((grid_size, grid_size))

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass through PAG-Net.

        Args:
            pixel_values: Preprocessed images [B, 3, 224, 224]
            input_ids: Tokenized text [B, L]
            attention_mask: Attention mask for text [B, L]

        Returns:
            Logits of shape [B, grid_size * grid_size] representing grid scores.
        """
        # --- Frozen Feature Extraction ---
        with torch.no_grad():
            vision_outputs = self.clip_model.vision_model(
                pixel_values=pixel_values,
                output_hidden_states=True,
            )
            # [B, 50, 768] -> Remove CLS -> [B, 49, 768]
            patch_features = vision_outputs.last_hidden_state[:, 1:, :]

            # Text Features
            text_outputs = self.clip_model.text_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            # Extract text embeddings from last_hidden_state (EOS token position)
            text_hidden = text_outputs.last_hidden_state  # [B, L, text_hidden_size]
            if attention_mask is not None:
                seq_lengths = attention_mask.sum(dim=1) - 1  # -1 because 0-indexed
                batch_indices = torch.arange(
                    text_hidden.size(0), device=text_hidden.device
                )
                text_embeds = text_hidden[
                    batch_indices, seq_lengths
                ]  # [B, text_hidden_size]
            else:
                text_embeds = text_hidden[:, -1, :]  # [B, text_hidden_size]

            # Normalize Text (Visual normalization happens after adapter)
            text_embeds = F.normalize(text_embeds, p=2, dim=1)

        # --- Trainable Processing ---

        # Reshape Visual: [B, 49, 768] -> [B, 768, 7, 7]
        B, N, C = patch_features.shape
        H = W = self.num_patches_per_side  # 7 for ViT-B/32
        patch_features = patch_features.permute(0, 2, 1).reshape(B, C, H, W)

        # Apply Adapter (Learnable)
        # This allows the model to figure out "Which features matter for this prompt?"
        adapted_vision = self.visual_adapter(patch_features)  # [B, 768, 7, 7]

        # Normalize Visual Features
        adapted_vision = F.normalize(adapted_vision, p=2, dim=1)

        # Project text embeddings to match vision dimension if needed
        if self.text_to_vision_proj is not None:
            text_embeds = self.text_to_vision_proj(text_embeds)

        # Expand Text for Broadcasting: [B, C] -> [B, C, 1, 1]
        text_embeds = text_embeds.view(B, C, 1, 1)

        # Dense Fusion (Cosine Sim)
        # [B, C, 7, 7] * [B, C, 1, 1] -> Sum dim 1 -> [B, 7, 7]
        sim_map = (adapted_vision * text_embeds).sum(dim=1)

        # Apply Temperature Scaling
        # Clamps prevent exploding gradients in mixed precision
        logit_scale = self.logit_scale.exp().clamp(max=100)
        sim_map = sim_map * logit_scale

        # Downsample to Target Grid (7x7 -> grid_size x grid_size)
        # [B, 7, 7] -> [B, 1, 7, 7] -> [B, 1, grid_size, grid_size]
        grid_logits = self.downsampler(sim_map.unsqueeze(1))

        # Flatten: [B, grid_size * grid_size]
        return grid_logits.flatten(1)


__all__ = ["PAGNet"]
