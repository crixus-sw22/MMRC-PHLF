# Model architecture

```mermaid
flowchart LR
    CT["Five ROIs × two CT phases"] --> VE["3D residual encoder and spatial transformer"]
    VE --> PF["Dual-phase fusion"]
    PF --> RF["ROI transformer and gated pooling"]
    CV["Encoded clinical vector"] --> CE["Clinical MLP"]
    CE --> XA["Clinical-to-ROI cross-attention"]
    RF --> XA
    XA --> F["Multimodal feature fusion"]
    RF --> F
    CE --> F
    F --> H["Binary head"]
    H --> Y["One logit per sample"]
```

## Model components

| Module | Responsibility |
| --- | --- |
| [`blocks.py`](../src/mmrc_phlf/models/blocks.py) | 3D residual blocks with group normalization and GELU activation. |
| [`encoders.py`](../src/mmrc_phlf/models/encoders.py) | The CT encoder maps each `32 × 32 × 32` crop to a `4 × 4 × 4` grid of spatial tokens and applies a transformer. The clinical MLP maps the encoded clinical row to a 64-dimensional vector. |
| [`fusion.py`](../src/mmrc_phlf/models/fusion.py) | A shared CT encoder processes both phases of a given ROI. Phase attention, learned gating, and phase interactions form one token per ROI. A separate transformer and gated pooling combine the five ROI tokens. |
| [`network.py`](../src/mmrc_phlf/models/network.py) | The clinical vector queries the ROI tokens through cross-attention. The classifier concatenates the clinical vector, pooled image representation, projected cross-modal representation, and interaction vector before predicting a single logit. |

The model factory activates all five ROI branches, both phases, and clinical cross-attention. The default token width is 64. Parameter paths in `state_dict` retain their reference names.

## Using the model in a training loop

Call `model.train()` before fitting and pass its raw logits to a loss that accepts logits. Each sample has one binary target. Choose the prediction endpoint and training settings outside the architecture. Use `model.eval()` when evaluating the model.
