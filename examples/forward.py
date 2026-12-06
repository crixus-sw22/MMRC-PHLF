"""Run MMRC-PHLF with generated tensors and an optional local checkpoint."""

import argparse
from pathlib import Path

import torch

from mmrc_phlf import INPUT_SHAPE, PHASE_ORDER, REFERENCE_CLINICAL_DIM, ROI_ORDER, build_mmrc_phlf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Local state dictionary or reference checkpoint")
    parser.add_argument("--clinical-dim", type=int, default=REFERENCE_CLINICAL_DIM, help="Encoded feature width")
    parser.add_argument("--device", default="cpu", help="PyTorch device, such as cpu or cuda")
    parser.add_argument("--batch-size", default=1, type=int, help="Number of generated inputs")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    checkpoint = None
    clinical_dim = args.clinical_dim
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        clinical_dim = int(checkpoint.get("clinical_dim", clinical_dim))

    device = torch.device(args.device)
    model = build_mmrc_phlf(clinical_dim=clinical_dim)
    if checkpoint is not None:
        model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    model.to(device).eval()

    image = torch.zeros(args.batch_size, len(ROI_ORDER), len(PHASE_ORDER), *INPUT_SHAPE, device=device)
    clinical = torch.zeros(args.batch_size, clinical_dim, device=device)
    with torch.inference_mode():
        logits = model(image, clinical)
    print(f"Image shape: {tuple(image.shape)}")
    print(f"Clinical shape: {tuple(clinical.shape)}")
    print(f"Logit shape: {tuple(logits.shape)}")
    print(f"Probability-scale output: {logits.sigmoid().cpu().tolist()}")


if __name__ == "__main__":
    main()
