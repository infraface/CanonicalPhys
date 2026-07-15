# Pretrained checkpoints

Compact (< 300 KB) checkpoints for the key models. CanonicalPhys adds **no
trainable parameters** over its FactorizePhys backbone (~52K parameters).

| File | Model | Trained on | Purpose |
|------|-------|-----------|---------|
| `canonicalphys_ubfc.pth` | CanonicalPhys | UBFC-rPPG | Headline cross-dataset model |
| `canonicalphys_mmpd.pth` | CanonicalPhys | MMPD | In-domain / pose-stratified analysis and figures |
| `factorizephys_ubfc.pth` | FactorizePhys (128-frame) | UBFC-rPPG | Matched backbone baseline |

## Usage

Evaluate a checkpoint on any dataset (cross-dataset = train set differs from test set):

```bash
python evaluate.py \
    --model_config configs/models/canonicalphys.yaml \
    --data_config  configs/datasets/pure.yaml \
    --model_path   checkpoints/canonicalphys_ubfc.pth
```

Use the **matching** model config: `configs/models/canonicalphys.yaml` for the
CanonicalPhys checkpoints and `configs/models/factorizephys_fn128.yaml` for the
FactorizePhys baseline.

To reproduce the remaining cells of the cross-dataset matrix (CanonicalPhys /
FactorizePhys trained on PURE, OBF, MMPD, over multiple seeds), retrain with
`train.py` as described in the top-level `README.md`.
