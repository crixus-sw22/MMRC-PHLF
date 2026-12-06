# Input format

All input tensors are floating point and should be on the same device as the model. The image and clinical rows must have the same sample order.

## CT tensor

`image` contains masked image intensities with shape `[B, 5, 2, 32, 32, 32]`, where `B` is the batch size. The three last axes are the spatial axes of the preprocessed volume.

| ROI index | Region |
| ---: | --- |
| 0 | Whole liver |
| 1 | Future liver remnant (FLR) |
| 2 | Spleen |
| 3 | Extrahepatic portal–splenic venous axis (PSV) |
| 4 | Tumor |

For every ROI, phase index `0` is arterial and phase index `1` is portal venous. These conventions are exported as `ROI_ORDER`, `PHASE_ORDER`, and `INPUT_SHAPE`.

Prepare CT inputs by windowing and normalizing intensities, applying the anatomical masks, cropping around each ROI, and resampling to `(32, 32, 32)`. Stack phases, then ROIs, then samples. When applying a trained checkpoint, use its training-time intensity processing, spatial alignment, crop orientation, and resampling settings.

## Clinical tensor

`clinical` has shape `[B, F]`, where `F` is the width after encoding. The manuscript configuration uses 66 preoperative clinical variables encoded into 102 features, so the default is `F = 102`. The predictors cover demographics, liver disease, tumor staging, laboratory measurements, and volumetry.

For the manuscript preprocessing scheme, impute continuous variables using training-set medians and standardize using training-set means and standard deviations. Encode categorical variables with one-hot encoding, including missing or unknown categories where applicable. Fit all preprocessing on the training partition and apply the same transformations and column order to validation and test data. When loading a checkpoint, reuse its fitted preprocessing objects and encoded feature order.

## Checkpoint loading

This example uses a checkpoint for the full dual-phase, five-ROI model, with weights under `state_dict` and the encoded width under `clinical_dim`.

```python
import torch

from mmrc_phlf import build_mmrc_phlf

checkpoint = torch.load("path/to/checkpoint.pt", map_location="cpu", weights_only=True)
model = build_mmrc_phlf(clinical_dim=int(checkpoint["clinical_dim"]))
model.load_state_dict(checkpoint["state_dict"], strict=True)
model.eval()
```

For a standalone state dictionary, construct the model with the correct `clinical_dim` and pass the dictionary itself to `load_state_dict`. The output is a raw logit. Convert it to a probability-scale score with `sigmoid()` and apply any threshold or calibration specified by the relevant evaluation protocol.
