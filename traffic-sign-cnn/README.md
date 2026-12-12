# Traffic Sign Recognition (GTSRB) — CNN in PyTorch

Classifies 43 German traffic-sign classes (26,640 training / 12,630 official test images, resized to 32×32).
Relevant to driver-assistance / automotive perception work.

## Results (official GTSRB test set, 12,630 images)

| Model | Val acc (track-grouped) | **Test acc** |
|---|---|---|
| SignNet, no augmentation | 98.8% | 98.95% |
| SignNet + affine/contrast augmentation | 99.0% | **99.02%** |

~0.82M parameters, 10 epochs, CPU only (~10 min per run), AdamW + OneCycle LR, label smoothing 0.05.

**Honest reading of the ablation:** augmentation gained +0.07 points (≈9 of 12,630 images) from a single seed each.
That is within noise — I cannot claim augmentation helped here. Multiple seeds would be needed.

## Things worth knowing
- **Validation leakage caught and fixed.** GTSRB training images are ~30 consecutive frames per physical sign. A random
  image-level validation split gave ~100% accuracy (near-duplicates in train and val). Validation now splits by *track*
  (`group_split`, unit-tested), giving a realistic 98.8–99.0%.
- **No horizontal-flip augmentation:** it would turn "turn left" into "turn right".
- **Error analysis** (`reports/metrics.json`): weakest classes are 30 *Beware of ice/snow* (79% recall, mostly confused
  with 23 *Slippery road*, 27 times) and 27 *Pedestrians* (83%). Also 12 *Priority road* → 15 *No vehicles*, 19 times.
  These are visually similar triangular/low-resolution signs; 32×32 input likely limits fine detail.

## Run
```powershell
pip install -r requirements.txt
python -m src.train --epochs 10     # downloads GTSRB on first run
python -m pytest -q
```

## Limitations
Single seed, 32×32 resolution, no real-time/deployment work, test set used once per run but not repeated across seeds.
