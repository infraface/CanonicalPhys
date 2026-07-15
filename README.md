# CanonicalPhys: Pose-Robust Remote Photoplethysmography via Canonical-Space Priors

Official implementation of **CanonicalPhys** (IJCB 2026).

Deep rPPG models achieve sub-bpm heart-rate error on frontal, stationary faces
but degrade sharply under head pose. CanonicalPhys treats pose as a
**coordinate-structural** nuisance rather than a data-augmentation problem: it
prepends a differentiable, four-point homography that maps every frame into a
**canonical face coordinate system**, in which three classical rPPG priors
become expressible as **zero-added-parameter** components on top of an unmodified
[FactorizePhys](https://github.com/PhysiologicAILab/FactorizePhys) backbone. At
an identical parameter count, it reduces MMPD's frontal-to-large-yaw MAE
degradation from 1.60x to 1.33x and improves cross-dataset generalization on
pose-rich targets.

> **Note on paths.** Every path in this repository is **relative to the
> repository root**. Run all commands from the repo root. Raw-dataset locations
> are marked `PATH/TO/RAW_DATASETS/...` in `configs/datasets/*.yaml`; edit the
> `DATA_PATH` fields to point at your local copies.

---

## Method at a glance

CanonicalPhys is a four-stage pipeline wrapped around a frozen-capacity backbone:

1. **Canonicalization** — a differentiable, parameter-free 4-point homography on
   the outer-eye and mouth-corner landmarks maps each frame to a fixed canonical
   face frame (`models/canonical_warp.py`).
2. **Per-pixel Lambertian weighting** — a physics-informed weight from canonical
   3D normals and the per-frame facial rotation, upweighting camera-facing skin
   (`models/physics_weight.py`).
3. **Cross-ROI temporal consistency loss** — enforces pulse-phase agreement
   between canonical forehead and cheek features (`losses/spatial_consistency.py`).
4. **POS knowledge distillation** — distills a handcrafted POS pseudo-BVP
   computed on canonical forehead pixels (`losses/pos_distillation.py`).

The full model lives in `models/canonical_phys.py`. None of the four components
adds trainable parameters over the backbone.

---

## Repository structure

```
.
|- train.py                     # training entry point
|- evaluate.py                  # (cross-)dataset evaluation
|- evaluate_pose_stratified.py  # pose-stratified (per-|yaw|-bin) evaluation
|- inference.py                 # single-model inference
|- preprocess_lmdb.py           # raw video -> face-cropped LMDB
|- extract_landmarks_mediapipe.py  # MediaPipe landmark sidecars
|- compute_poses_mediapipe.py   # per-frame pose + 4x4 facial-transform sidecars
|- build_pose_splits.py         # pose-stratified split files
|- models/          # CanonicalPhys, FactorizePhys, and baselines
|- data/            # LMDB dataset + per-dataset raw loaders
|- losses/          # negative-Pearson, POS distillation, spatial consistency
|- evaluation/      # HR metrics, FFT post-processing, pose stratification
|- trainers/        # per-model training loops
|- utils/           # config merge, MediaPipe/RetinaFace helpers
|- configs/
|  |- models/       # canonicalphys*.yaml, factorizephys*.yaml, ...
|  \- datasets/     # ubfc / pure / obf / mmpd (edit DATA_PATH)
|- scripts/         # figure generation, canonical-buffer precompute, analysis
|- weights/mediapipe/  # canonical landmark/normal buffers + face_landmarker.task
|- checkpoints/     # pretrained CanonicalPhys / FactorizePhys models
\- tests/           # unit tests
```

---

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # or conda
pip install -r requirements.txt
```

Tested with Python 3.10+ and PyTorch 2.x. `mediapipe` and `opencv-python` are
required for preprocessing; `av` (PyAV) is used to read `.avi` videos in some
datasets.

---

## Data preparation

CanonicalPhys is evaluated on four public rPPG datasets. Obtain them from their
original sources and cite them accordingly:

- **UBFC-rPPG** — Bobbia et al., 2019
- **PURE** — Stricker et al., 2014
- **OBF** — Li et al., 2018
- **MMPD** — Tang et al., 2023

Place the raw datasets anywhere and set `DATA_PATH` in each
`configs/datasets/<name>.yaml` to the corresponding location (the configs ship
with `PATH/TO/RAW_DATASETS/...` placeholders). Preprocessing writes into
`datasets/<NAME>/` under the repo root.

You also need the RetinaFace detector weights at
`weights/retinaface/Resnet50_Final.pth` (used only for face cropping during
preprocessing). The MediaPipe face-landmarker model
(`weights/mediapipe/face_landmarker.task`) and the precomputed canonical buffers
(`canonical_landmarks_2d.npy`, `canonical_normals_dlib68.npy`) are included.

Run the preprocessing pipeline **per dataset** (example: MMPD):

```bash
# 1. Face-crop raw videos into an LMDB of frames + BVP labels
python preprocess_lmdb.py --data_config configs/datasets/mmpd.yaml

# 2. MediaPipe landmark sidecar
python extract_landmarks_mediapipe.py --data_config configs/datasets/mmpd.yaml

# 3. Per-frame pose (yaw/pitch/roll) and 4x4 facial-transform sidecars
python compute_poses_mediapipe.py --data_config configs/datasets/mmpd.yaml

# 4. (Only for pose-stratified evaluation) build per-|yaw|-bin splits
python build_pose_splits.py \
    --model_config configs/models/canonicalphys.yaml \
    --data_config  configs/datasets/mmpd.yaml
```

This produces `datasets/MMPD/{lmdb, landmarks, poses, transforms, valid_mask}`,
matching the relative paths in the config.

The canonical-space buffers can be regenerated (they are already provided) with:

```bash
python scripts/compute_canonical_landmarks_2d.py
python scripts/precompute_canonical_normals.py
```

---

## Training

```bash
python train.py \
    --model_config configs/models/canonicalphys.yaml \
    --data_config  configs/datasets/ubfc.yaml \
    --seed 0
```

Checkpoints and the resolved config are written to
`runs/train/exp_<timestamp>_<jobid>/`. Swap `--data_config` to train on a
different source, and `--model_config configs/models/factorizephys_fn128.yaml`
to train the matched 128-frame FactorizePhys baseline. Reported numbers use
3 seeds (`--seed 0/1/2`). Key hyperparameters (loss weights, frame count) live in
the model config.

---

## Evaluation

**Cross-dataset** (train on one dataset, test on another):

```bash
python evaluate.py \
    --model_config configs/models/canonicalphys.yaml \
    --data_config  configs/datasets/mmpd.yaml \
    --model_path   checkpoints/canonicalphys_ubfc.pth
```

Reports MAE, RMSE, MAPE, Pearson r, and SNR (HR extracted by FFT).

**Pose-stratified** (per-|yaw| bin on MMPD; requires step 4 above):

```bash
python evaluate_pose_stratified.py \
    --model_config configs/models/canonicalphys.yaml \
    --data_config  configs/datasets/mmpd.yaml \
    --model_path   checkpoints/canonicalphys_mmpd.pth \
    --pose_splits  datasets/MMPD/pose_splits.json
```

Aggregate multiple seeds/cells with `scripts/aggregate_seed_results.py`; the
paired significance test is `scripts/paired_test_mmpd.py`.

---

## Reproducing the figures

The qualitative figures (canonical-space pipeline and BVP waveforms) are
generated by:

```bash
python scripts/visualize_canonicalphys_figs.py \
    --cp_ckpt checkpoints/canonicalphys_mmpd.pth \
    --fp_ckpt checkpoints/factorizephys_ubfc.pth \
    --data_config configs/datasets/mmpd.yaml
```

---

## Key results

Matched 3-seed comparison against the FactorizePhys backbone (same preprocessing,
splits, optimizer, frame count, and checkpoint selection):

- **Pose-stratified (MMPD):** frontal-to-large-yaw MAE degradation drops from
  **1.60x to 1.33x**, and the mild-yaw bin flattens from 1.32x to 1.07x.
- **Cross-dataset (UBFC-trained):** CanonicalPhys improves or matches
  FactorizePhys on *every* metric on *every* target; e.g., UBFC->MMPD MAE
  13.69 -> 10.91 bpm (-20%) and UBFC->PURE 2.97 -> 2.01 bpm (-32%).

CanonicalPhys is pose-robust, not pose-invariant: beyond ~60 deg yaw the planar
homography degenerates and per-frame landmark failures fall back to the identity
warp. See the paper's failure-mode analysis for details.

---

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{canonicalphys2026,
  title     = {CanonicalPhys: Pose-Robust Remote Photoplethysmography via Canonical-Space Priors},
  author    = {TODO: author list},
  booktitle = {IEEE International Joint Conference on Biometrics (IJCB)},
  year      = {2026}
}
```

*(TODO: fill in the author list and final publication details.)*

---

## Acknowledgements

This project builds on the FactorizePhys backbone and the
[rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) preprocessing
conventions, uses [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face
Mesh for landmarks and facial transforms (Apache-2.0; the bundled
`face_landmarker.task` is redistributed under that license), and RetinaFace for
face detection. We thank the authors of the UBFC-rPPG, PURE, OBF, and MMPD
datasets.

## License

Released under the MIT License (see `LICENSE`). *(TODO: confirm the license and
copyright holder before publishing.)* Third-party assets and datasets retain
their original licenses.
