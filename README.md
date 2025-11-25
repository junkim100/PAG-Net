# PAG-Net: A Lightweight Guide Network for Spatial Localization

PAG-Net is a lightweight neural network that takes (Image, Text) pairs and outputs a spatial grid of logits indicating where in the image the answer to the text prompt is located. It leverages a frozen CLIP backbone for feature extraction and introduces minimal trainable parameters for efficient adaptation to the localization task.

## Overview

PAG-Net addresses the problem of **spatial localization** in vision-language tasks: given an image and a text query, predict which regions of the image are most relevant to answering the query. Unlike standard CLIP which pools image features into a single global vector (destroying spatial information), PAG-Net preserves and leverages spatial patch-level features to produce dense localization predictions.

## Architecture Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           INPUT                                         │
├─────────────────────────────────────────────────────────────────────────┤
│  Image: [B, 3, 224, 224]          Text: [B, L] (tokenized)              │
└──────────────┬──────────────────────────────┬───────────────────────────┘
               │                              │
               ▼                              ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│   CLIP Vision Encoder        │  │   CLIP Text Encoder          │
│   (FROZEN)                   │  │   (FROZEN)                   │
├──────────────────────────────┤  ├──────────────────────────────┤
│ • ViT-B/32 backbone          │  │ • Transformer encoder        │
│ • Patch size: 32×32          │  │ • Extract EOS token          │
│ • Output: [B, 50, 768]       │  │ • Output: [B, 768]           │
│   (1 CLS + 49 patches)       │  │   (pooled text embedding)    │
└──────────────┬───────────────┘  └──────────────┬───────────────┘
               │                                 │
               │ Remove CLS token                │ Normalize
               │ [B, 49, 768]                    │ [B, 768]
               │                                 │
               │ Reshape to spatial grid         │
               │ [B, 768, 7, 7]                  │
               │                                 │
               ▼                                 │
┌──────────────────────────────┐                 │
│   Visual Adapter             │                 │
│   (TRAINABLE)                │                 │
├──────────────────────────────┤                 │
│ • Conv2d(768→768, 1×1)       │                 │
│ • ReLU                       │                 │
│ • Conv2d(768→768, 1×1)       │                 │
│ • Output: [B, 768, 7, 7]     │                 │
└──────────────┬───────────────┘                 │
               │                                 │
               │ Normalize                       │
               │ [B, 768, 7, 7]                  │
               │                                 │
               │                                 │ Expand to [B, 768, 1, 1]
               │                                 │
               └─────────────────────────────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │   Dense Fusion       │
               │   (Element-wise)     │
               ├──────────────────────┤
               │ • Multiply:          │
               │   [B,768,7,7] ×      │
               │   [B,768,1,1]        │
               │ • Sum over dim=1     │
               │ • Output: [B, 7, 7]  │
               └──────────┬───────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │   Logit Scale        │
               │   (TRAINABLE)        │
               ├──────────────────────┤
               │ • Temperature param  │
               │ • Scale: [B, 7, 7]   │
               └──────────┬───────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │   Adaptive Pooling   │
               │   (Fixed operation)  │
               ├──────────────────────┤
               │ • 7×7 → grid_size×   │
               │   grid_size          │
               │ • Output: [B, 4, 4]  │
               └──────────┬───────────┘
                          │
                          ▼
               ┌──────────────────────┐
               │   Flatten            │
               │   Output: [B, 16]    │
               └──────────────────────┘
```

## Detailed Architecture Explanation

### 1. Input Processing

**Image Input**: `[B, 3, 224, 224]`
- **B**: Batch size (number of samples processed simultaneously)
- **3**: RGB channels
- **224×224**: Standard CLIP input resolution

**Text Input**: `[B, L]` (tokenized)
- **B**: Batch size
- **L**: Sequence length (variable, padded to max length in batch)

**Why this format?**
- Standard CLIP preprocessing ensures compatibility with pretrained weights
- Batch processing enables efficient GPU utilization

---

### 2. CLIP Vision Encoder (FROZEN ❄️)

**Component**: `CLIPModel.vision_model` (ViT-B/32)

**Process**:
1. Image is divided into 32×32 patches → 7×7 = 49 spatial patches
2. Each patch is embedded into 768-dimensional space
3. Adds a [CLS] token → Total: 50 tokens
4. Transformer processes patches → Output: `[B, 50, 768]`

**Key Operation**: Remove [CLS] token → `[B, 49, 768]` → Reshape to `[B, 768, 7, 7]`

**Why freeze?**
- CLIP is pretrained on 400M image-text pairs with strong visual understanding
- Freezing preserves these rich features while avoiding catastrophic forgetting
- Reduces memory footprint and training time (no gradients computed)
- Enables fast inference and transfer learning

**Why preserve spatial structure?**
- Standard CLIP pools all patches into a single vector, losing spatial information
- For localization, we need to know WHERE features are, not just WHAT they are
- The 7×7 grid preserves spatial relationships between image regions

---

### 3. CLIP Text Encoder (FROZEN ❄️)

**Component**: `CLIPModel.text_model` (Transformer)

**Process**:
1. Tokenized text is embedded and processed by transformer
2. Extract embedding at EOS (end-of-sequence) token position
3. Output: `[B, 768]` (global text representation)
4. Normalize to unit vector (L2 normalization)

**Why freeze?**
- Same reasoning as vision encoder: preserve pretrained language understanding
- Text encoder captures semantic meaning effectively without fine-tuning
- Freezing maintains consistency with vision encoder's feature space

**Why use EOS token?**
- CLIP's text encoder uses the EOS token as the final representation
- This captures the full semantic meaning of the entire text sequence
- Consistent with CLIP's original design for image-text matching

---

### 4. Visual Adapter (TRAINABLE 🔥)

**Component**: Two 1×1 Convolutional layers

**Architecture**:
```python
Conv2d(768 → 768, kernel_size=1)
ReLU()
Conv2d(768 → 768, kernel_size=1)
```

**Input**: `[B, 768, 7, 7]` (frozen CLIP visual features)
**Output**: `[B, 768, 7, 7]` (adapted features)

**Why this component?**
- **Problem**: CLIP features are general-purpose (object recognition, scene understanding, etc.)
- **Need**: Features optimized for localization task (answering "where is X?")
- **Solution**: Learnable adapter re-weights and transforms features per spatial location

**Why 1×1 convolutions?**
- Preserves spatial structure (no downsampling or upsampling)
- Acts as a per-pixel MLP: each of the 49 spatial locations gets its own transformation
- Lightweight: only ~1.2M parameters (vs. full fine-tuning which would be ~150M)
- Enables the model to learn "which visual features matter for this localization task"

**Why two layers with ReLU?**
- First layer: learns feature combinations
- ReLU: introduces non-linearity
- Second layer: refines the adapted features
- This two-layer design provides sufficient capacity for adaptation while remaining lightweight

---

### 5. Feature Normalization

**Process**: L2 normalization of adapted visual features

**Input**: `[B, 768, 7, 7]`
**Output**: `[B, 768, 7, 7]` (normalized)

**Why normalize?**
- CLIP relies heavily on normalized features for cosine similarity
- Normalization ensures features lie on a unit hypersphere
- Enables meaningful dot product computation (cosine similarity)
- Prevents feature magnitude from dominating similarity scores

---

### 6. Text Embedding Expansion

**Process**: Expand text embedding for broadcasting

**Input**: `[B, 768]`
**Output**: `[B, 768, 1, 1]`

**Why expand?**
- Enables element-wise multiplication with spatial visual features
- Broadcasting allows single text vector to interact with all 49 spatial locations
- Efficient computation: no need to replicate text embedding 49 times

---

### 7. Dense Fusion (Element-wise Dot Product)

**Process**:
1. Element-wise multiply: `[B, 768, 7, 7] × [B, 768, 1, 1]` → `[B, 768, 7, 7]`
2. Sum over feature dimension (dim=1) → `[B, 7, 7]`

**Output**: Spatial similarity map `[B, 7, 7]`

**Why this fusion method?**
- **Cosine similarity**: Dot product of normalized vectors = cosine similarity
- **Dense**: Every spatial location gets its own similarity score with the text
- **Interpretable**: Each value in the 7×7 map represents "how relevant is this image region to the text query"
- **Efficient**: Single operation computes all 49 similarities simultaneously

**Why not attention or cross-attention?**
- Simpler and more efficient: O(49) vs O(49²) for attention
- Sufficient for localization task: we just need similarity scores
- Avoids over-parameterization: keeps model lightweight

---

### 8. Logit Scale (TRAINABLE 🔥)

**Component**: Learnable temperature parameter

**Process**:
- Initialize: `exp(2.6592) ≈ 14.3`
- Apply: `similarity_map × logit_scale`
- Clamp: `max=100` (prevents exploding gradients in mixed precision)

**Input**: `[B, 7, 7]` (cosine similarities, range [-1, 1])
**Output**: `[B, 7, 7]` (scaled logits, range approximately [-14, 14])

**Why this component?**
- **Problem**: Cosine similarities are small values (typically -1 to 1)
- **Need**: Logits need larger range for effective training with sigmoid activation
- **Solution**: Learnable temperature scales similarities to appropriate logit range

**Why learnable (not fixed)?**
- Optimal temperature depends on the task and data distribution
- Allows model to learn the best scaling factor during training
- Single parameter, minimal overhead

**Why clamp at 100?**
- Prevents numerical instability in mixed precision training (FP16)
- Large logits can cause gradient overflow
- 100 is sufficiently large for BCE loss while maintaining stability

---

### 9. Adaptive Average Pooling (Fixed Operation)

**Component**: `nn.AdaptiveAvgPool2d((grid_size, grid_size))`

**Process**: Downsample 7×7 → grid_size×grid_size (default: 4×4)

**Input**: `[B, 7, 7]`
**Output**: `[B, 4, 4]` (when grid_size=4)

**Why downsample?**
- **Flexibility**: Allows configurable output resolution (4×4, 8×8, 16×16, etc.)
- **Coarser granularity**: 4×4 grid is often sufficient for localization tasks
- **Efficiency**: Smaller output reduces computation in downstream tasks

**Why AdaptiveAvgPool2d (not fixed pooling)?**
- Handles any input size gracefully (not just 7×7)
- Averages over regions, providing smooth spatial aggregation
- No learnable parameters: deterministic operation

**Why average (not max) pooling?**
- Average pooling provides smoother gradients
- Better for localization: considers all information in a region
- Max pooling can be too aggressive, losing spatial information

---

### 10. Flatten and Output

**Process**: Flatten spatial grid to vector

**Input**: `[B, 4, 4]`
**Output**: `[B, 16]`

**Why flatten?**
- Standard format for loss computation
- Each of the 16 values corresponds to one cell in the 4×4 grid
- Enables direct comparison with ground truth targets (also flattened)

---

## Loss Function: Grid Alignment IoU Loss (GA-IoU Loss)

PAG-Net uses **Grid Alignment IoU Loss** (GA-IoU Loss) to train the model. This loss measures how well the predicted probability distribution aligns with the expected normalized IoU (Intersection over Union) distribution from bounding box overlap.

### Loss Computation

![Grid Alignment IoU Loss Visualization](loss_img.png)

The loss function works as follows:

1. **Convert logits to probabilities**: Apply sigmoid to model outputs
   ```python
   probs = sigmoid(logits)  # [B, grid_size * grid_size]
   ```

2. **Compute expected distribution from bounding box**:
   - For each grid cell, calculate IoU with the ground truth bounding box
   - IoU = `intersection_area / (cell_area + bbox_area - intersection_area)`
   - Normalize IoU values to sum to 1.0 (probability distribution)
   ```python
   expected_probs = normalize_iou_distribution(bbox, grid_size)  # [B, grid_size * grid_size]
   ```

3. **Compute mean squared error**:
   ```python
   loss = mean((probs - expected_probs)²)
   ```

### Why This Loss?

**Alignment with evaluation metric**: The loss directly optimizes for the same metric used during evaluation (Grid Alignment IoU Loss), ensuring training and evaluation objectives are aligned.

**Handles multi-cell bounding boxes**: When a bounding box spans multiple grid cells, the loss encourages the model to predict probabilities proportional to the IoU overlap in each cell, rather than using binary classification.

**Normalized distribution**: By normalizing the IoU values to sum to 1.0, we treat the problem as predicting a probability distribution over grid cells, which is more appropriate for localization tasks.

**Interpretability**: The loss directly measures how well the predicted spatial distribution matches the ground truth spatial distribution, making it easy to understand model performance.

### Mathematical Formulation

Given:
- **Predicted logits**: `logits ∈ ℝ^(B×N)` where N = grid_size²
- **Ground truth bounding box**: `bbox = [x, y, w, h]` (normalized coordinates)

The loss is computed as:

```
probs = sigmoid(logits)
expected_probs = normalize(IoU(bbox, grid_cells))
loss = mean((probs - expected_probs)²)
```

Where:
- `IoU(bbox, grid_cells)` computes IoU between bbox and each grid cell
- `normalize()` ensures the distribution sums to 1.0
- Lower loss indicates better alignment (0.0 = perfect alignment)

---

## Trainable vs Frozen Components

### ❄️ FROZEN (No Gradients)

1. **CLIP Vision Encoder** (`clip_model.vision_model`)
   - All transformer layers
   - Patch embedding layer
   - Position embeddings
   - ~86M parameters

2. **CLIP Text Encoder** (`clip_model.text_model`)
   - All transformer layers
   - Token embedding layer
   - Position embeddings
   - ~63M parameters

3. **AdaptiveAvgPool2d** (downsampler)
   - No parameters (fixed operation)

**Total Frozen**: ~149M parameters

### 🔥 TRAINABLE (Gradients Computed)

1. **Visual Adapter**
   - Conv2d(768→768, 1×1): 768 × 768 = 589,824 parameters
   - Conv2d(768→768, 1×1): 768 × 768 = 589,824 parameters
   - **Total**: ~1.18M parameters

2. **Logit Scale**
   - Single scalar parameter: 1 parameter

3. **Text-to-Vision Projection** (if dimensions differ)
   - Linear(text_hidden_size → vision_hidden_size): optional, typically not needed for CLIP ViT-B/32

**Total Trainable**: ~1.18M parameters (0.8% of total model)

**Why this design?**
- **Efficiency**: Only 1.18M parameters need gradients, reducing memory and compute
- **Stability**: Frozen CLIP backbone prevents catastrophic forgetting
- **Speed**: Faster training and inference (fewer backward passes)
- **Transfer Learning**: Leverages CLIP's rich pretrained features

## Key Design Decisions

### Why CLIP as Backbone?
- **Strong pretrained features**: Trained on 400M image-text pairs
- **Spatial structure**: ViT preserves patch-level spatial information
- **Proven performance**: State-of-the-art on many vision-language tasks
- **Open source**: Easy to use and modify

### Why Not Fine-tune CLIP?
- **Memory**: Full fine-tuning requires storing gradients for 149M parameters
- **Stability**: Risk of catastrophic forgetting of pretrained knowledge
- **Speed**: Much slower training and inference
- **Overfitting**: More parameters = higher risk on small datasets

### Why 1×1 Convolutions for Adapter?
- **Spatial preservation**: Maintains 7×7 spatial grid structure
- **Per-location adaptation**: Each spatial location gets its own transformation
- **Lightweight**: Only ~1.2M parameters vs. full fine-tuning
- **Flexibility**: Can learn different feature combinations at different locations

### Why Cosine Similarity for Fusion?
- **CLIP compatibility**: CLIP uses cosine similarity, so features are optimized for it
- **Interpretability**: Similarity scores directly indicate relevance
- **Efficiency**: Simple dot product, no attention mechanism needed
- **Normalization**: L2 normalization ensures meaningful similarity scores

### Why Learnable Temperature?
- **Task-specific**: Optimal temperature varies by task and dataset
- **Minimal overhead**: Single parameter
- **Flexibility**: Model learns best scaling during training

### Why Configurable Grid Size?
- **Flexibility**: Different tasks may need different resolutions
- **Efficiency**: Coarser grids (4×4) are faster and often sufficient
- **Scalability**: Can use finer grids (8×8, 16×16) for higher precision

## Installation

```bash
# Install dependencies
pip install -e .

# Or using uv (recommended)
uv pip install -e .
```

## Quick Start

```python
from pag_net import PAGNet
from transformers import CLIPProcessor
import torch

# Initialize model
model = PAGNet(grid_size=4)  # 4x4 output grid
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Prepare inputs
from PIL import Image
image = Image.open("path/to/your/image.jpg")  # PIL Image
text = "What is in the top left corner?"

# Process
inputs = processor(images=image, text=text, return_tensors="pt")
logits = model(
    pixel_values=inputs["pixel_values"],
    input_ids=inputs["input_ids"],
    attention_mask=inputs["attention_mask"],
)

# logits shape: [1, 16] (4x4 grid flattened)
# Each value indicates relevance of that grid cell to the text query
```

## Training

See [TRAINING.md](TRAINING.md) for detailed training instructions, including:
- Single GPU training
- Multi-GPU training with DeepSpeed
- Weights & Biases integration
- Configuration options

## Evaluation

Evaluate a trained checkpoint using the evaluation script:

```bash
python eval/eval_pag.py \
    --checkpoint_path=ckpts/g4_bs32_lr1e-04_ep20_wd0.0/pag_net_best.pt \
    --split=validation \
    --batch_size=64 \
    --image_root=/path/to/images
```

**Evaluation Metrics:**
- **Grid Alignment IoU Loss**: Main metric (lower is better, 0.0 is perfect)
  - Computes per-sample loss and reports mean, std, min, max
  - Uses the same loss function as training for consistency
- **Overlap Correlation**: Pearson correlation between predicted and target distributions
- **Overlap MAE**: Mean absolute error between predictions and targets
- **Overlap Cosine Similarity**: Cosine similarity between normalized distributions
- **Top-1 Accuracy**: Percentage of samples where top predicted cell matches top target cell
- **Top-k Accuracy**: Percentage of samples where top-k predicted cells overlap with top-k target cells

The evaluation script automatically:
- Detects `grid_size` from checkpoint metadata
- Uses Grid Alignment IoU Loss (same as training)
- Computes per-sample scores for detailed analysis
- Reports comprehensive statistics

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.