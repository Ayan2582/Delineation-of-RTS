# Feature_Scaling Mask R-CNN: Retrogressive Thaw Slump Delineation (GeoAI Arctic Challenge 2026)

Instance segmentation of retrogressive thaw slumps (RTS) in 8-band Arctic image chips at 4 m. The bands
are RGB, NIR, NDVI, NDWI, relative elevation and shaded relief.

**Feature_Scaling Mask R-CNN** feeds all eight bands into a Satlas-pretrained Swin-V2-B Mask R-CNN. A
small learned gate rescales each band per image before the backbone sees it.

**Result: AP50 = 41.27 on the challenge leaderboard**, up from 23.22 AP50 for the first baseline.

## Model

```
8-band chip ─► band scaling gate ─► Swin-V2-B (Satlas aerial) ─► FPN P2–P6 ─► Mask R-CNN heads ─► RTS masks
               x'_b = g_b · x_b      stem expanded 3 → 8 bands
```

1. **Band scaling gate** (`Experiments/models/gate.py`):
   - For every band it computes the chip's mean and standard deviation over the real pixels (padding
     excluded).
   - A two-layer MLP turns these 16 numbers into one weight per band, `g_b = 2 · sigmoid(·)`, in (0, 2).
     Each band is then multiplied by its weight.
   - The last layer is zero-initialised, so at the start `g = 1` and the pretrained backbone sees
     unchanged input.
   - During training the model learns to turn a band down (`g → 0`) when its statistics look unreliable,
     or up (`g > 1`).
   - Why per image: the test sites differ from the training sites mainly in NIR and the DEM bands
     (adversarial-validation AUC 0.76), not in RGB.
2. **Backbone:** Swin-V2-B with Satlas aerial weights (`NAIP_RGB_SI_SATLAS`). Its 3-channel stem is
   expanded to 8:
   - The pretrained RGB filters are kept.
   - Each extra band gets the mean RGB filter.
   - All filters are scaled by 3/8, so the stem's total response to a constant input is unchanged.
3. **Detector:** FPN (P2–P6) and torchvision Mask R-CNN heads.
   - Chips are upsampled ×2 inside the model, and boxes and masks are mapped back to chip size, so small
     slumps cover more feature-map cells.
   - Anchors are 16–256 px, one size per FPN level. They cover the 3rd–99th percentile of RTS sizes
     (8–128 px at native resolution) after upsampling.

Config: `Experiments/configs/e8_final.yaml` (`band_gate: true`, `band_gate_neutral: false`).

## From 23.22 to 41.27 AP50

| Step | What changed | Leaderboard AP50 | Gain |
|---|---|---|---|
| Baseline | Three bands (green, NIR, relative elevation) into Swin-V2-B, then FPN and Mask R-CNN | 23.22 | |
| All 8 bands | All 8 bands into the backbone through the expanded stem | 27.49 | +4.27 |
| **Feature_Scaling Mask R-CNN** | The per-image band scaling gate, added in front of the backbone | **41.27** | **+13.78** |

All three scores come from the challenge leaderboard, so they are directly comparable. Overall
gain: **+18.05 AP50**.

**Each step changed one thing.** The preprocessing and post-processing were the same for all three
submissions:
- NaN filling and input normalisation,
- ×2 input upsampling and the anchor sizes,
- prediction cleanup before submission (see Usage).

So each gain comes from the change in its row.

What each step did:
- **More bands helped (+4.27).** NDVI, NDWI and the terrain bands carry slump evidence that RGB alone
  does not.
- **Feature scaling gave the largest gain (+13.78).** The test sites differ from the training sites in
  their NIR and DEM bands. Scaling each band per image lets the model turn down a band that looks
  unreliable on a given chip, instead of trusting all eight equally.
  - On the local test, compared with a gate that also learns a per-band "neutral" value and a
    boundary-refinement head, the scale-only gate was as accurate, had the best small-slump AP, and had a
    smaller train–test gap.

Models were chosen on the 121-chip local test (mask AP50: baseline 26.8, all 8 bands 32.2,
Feature_Scaling 32.7). That test ranks the three models in the same order as the leaderboard.

## Data and leak-free evaluation

The release chips are overlapping windows cut from larger scenes: 634 of the 756 train chips share
pixels with another chip. A random split therefore puts the same ground in train and val. An early model
scored 52 val AP that way, but about 10 on the leaderboard.

`Experiments/make_grouped_split.py` fixes this:
1. It finds overlapping chips through identical 8×8 patches in RGB or shaded relief.
2. It groups them into connected components.
3. It assigns whole groups to a held-out **local test** set (15 %) and 5 CV folds
   (`Experiments/splits/grouped_folds.json`).

Local test chips are never trained on and never used to pick a checkpoint.

Preprocessing:
- NaNs are filled by iterated 8-neighbour means (cached once).
- RGB is divided by 255, as the Satlas weights expect. The other bands are matched to that scale using
  each fold's train statistics.

## Training recipe

| Setting | Value |
|---|---|
| Epochs | 40 (cosine learning rate, 1 warm-up epoch) |
| Optimiser | AdamW, weight decay 0.05, gradient clip 1.0 |
| Learning rate | Swin 1e-4, everything else 1e-3 |
| Batch size | 2 (fp32; fp16 makes Swin-V2 produce NaNs) |
| Input upsampling | ×2 (`model.input_scale: 2.0`) |
| Anchors | 16, 32, 64, 128, 256 px; aspect ratios 0.5 / 1 / 2 |
| Mask logits init | std 0.001 (detectron2-style) |
| Augmentation | flips, 90° rotations, 512 px random crop, brightness/contrast jitter on RGB+NIR |
| Hardware | one Kaggle T4 |

## Setup

```bash
pip install torch torchvision torchgeo timm pycocotools scipy numpy pandas matplotlib pyyaml tensorboard
```

Put the challenge release at `./competition_release/` (with `train/`, `test/`, `metadata/`, `tools/`).
Config paths are relative to `Experiments/`, so the default `data.root` is `../competition_release`.

Check the install (CPU is enough):

```bash
cd Experiments
python smoke_test.py --override data.root=../competition_release
```

## Usage

All commands run from `Experiments/`. The overrides reproduce the recipe above.

```bash
RECIPE="train.epochs=40 train.batch_size=2 train.amp=false model.input_scale=2.0 data.swin_norm=satlas \
        model.anchor_sizes=[16,32,64,128,256] model.mask_logits_init_std=0.001"

# cross-validation run: best.pth chosen on val AP, then scored on the local test chips
python train.py --config configs/e8_final.yaml --fold 0 --seed 2 --override $RECIPE
python eval.py  --config configs/e8_final.yaml --fold 0 --seed 2 --split test --override $RECIPE

# final model: all 756 labelled chips, no val, last epoch kept
python train.py --config configs/e8_final.yaml --fold all --seed 2 --override $RECIPE

# leaderboard submission (checked with the official validator)
python submission.py --model outputs/runs/e8_final/foldall_seed2/best.pth \
    --max_dets 10 --min_score 0.1 --min_keep 0.5 --out ../submissions/e8_final/submission.json
```

Submission post-processing (`submission.py`), applied per image, highest score first:
1. Drop detections scoring below 0.1.
2. Give each pixel to the highest-scoring mask that claims it. A mask that keeps less than half its area
   is dropped.
3. Keep at most 10 masks, the scorer's limit.

On Kaggle, upload `Experiments/` as a dataset and run `Experiments/kaggle_rts_fusion.ipynb` with
`EXPERIMENTS = ["e8_final"]`. Only its first cell needs editing.

## Repository layout

```
Experiments/
  configs/e8_final.yaml   Feature_Scaling Mask R-CNN (inherits e2.yaml -> base.yaml)
  models/gate.py          band scaling gate
  models/backbones.py     Swin-V2-B and stem expansion
  models/build.py         model factory (backbone + gate + FPN + Mask R-CNN)
  splits/                 leak-free grouped CV folds + local test
  data.py, rts_preprocess.py   loading, NaN fill, normalisation, augmentation
  train.py, eval.py, submission.py, plots.py, smoke_test.py
  kaggle_rts_fusion.ipynb      Kaggle driver
EDA/                      data walkthrough and figures
```

`competition_release/`, `results/` and `submissions/` are not in git (see `.gitignore`).
