# MMRC-PHLF

MMRC-PHLF is a PyTorch architecture for binary prediction of post-hepatectomy liver failure (PHLF). It combines arterial and portal venous CT from five anatomical regions with encoded preoperative clinical variables. This release provides the network implementation, input documentation, and a tensor-level usage example.

## Installation

From the repository root:

```bash
python -m pip install .
```

Use `python -m pip install -e .` for local development. The package requires Python 3.10 or later and PyTorch 2.1 or later, as declared in `pyproject.toml`.

## Quick start

```python
import torch

from mmrc_phlf import INPUT_SHAPE, PHASE_ORDER, REFERENCE_CLINICAL_DIM, ROI_ORDER, build_mmrc_phlf

model = build_mmrc_phlf().eval()
image = torch.randn(2, len(ROI_ORDER), len(PHASE_ORDER), *INPUT_SHAPE)
clinical = torch.zeros(2, REFERENCE_CLINICAL_DIM)

with torch.inference_mode():
    logits = model(image, clinical)
    probabilities = logits.sigmoid()

print(logits.shape)  # torch.Size([2])
```

This example uses random weights. Run the same input check from the command line, or supply a compatible local checkpoint:

```bash
python examples/forward.py
python examples/forward.py --checkpoint path/to/checkpoint.pt --device cuda
```

Omit `--device cuda` to use CPU. The example accepts a standalone PyTorch state dictionary or a dictionary containing `state_dict` and `clinical_dim`. For standalone weights with a nondefault feature width, set `--clinical-dim` explicitly.

## Model interface

| Value | Shape | Description |
| --- | --- | --- |
| `image` | `[B, 5, 2, 32, 32, 32]` | A batch of five anatomical ROI crops, with arterial and portal venous phases in that order. |
| `clinical` | `[B, F]` | Encoded clinical rows in the same batch order. The manuscript configuration uses `F = 102`, derived from 66 preoperative clinical variables. |
| `logits` | `[B]` | Binary model logits. Apply `sigmoid()` for probability-scale scores. |

The default model uses five ROI branches, 64-dimensional tokens, and a 102-dimensional encoded clinical input. Set `clinical_dim` when training with a different encoded feature width. When loading a checkpoint, use its saved input width, feature order, and preprocessing parameters.

- [Input format and checkpoint loading](docs/input_format.md)
- [Model architecture and module responsibilities](docs/architecture.md)

## Repository layout

```text
MMRC-PHLF/
├── pyproject.toml
├── README.md
├── docs/
│   ├── architecture.md
│   └── input_format.md
├── examples/
│   └── forward.py
└── src/mmrc_phlf/
    ├── __init__.py
    ├── config.py
    └── models/
        ├── __init__.py
        ├── blocks.py
        ├── encoders.py
        ├── fusion.py
        └── network.py
```
