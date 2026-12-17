# DehazeNet (Wayne) — physics-based RGB dehazing

Part of [EXTENDVIEW ~ Vidhance](../../README.md). A lightweight CNN (~40k parameters) that dehazes RGB drone video in real time. It is based on DehazeNet [1]: the network estimates the transmission map `t` and the atmospheric light `A`, and the clear image is recovered by inverting the atmospheric scattering model [2]:

```
I = J * t + A * (1 - t)   ->   J = (I - A) / t + A
```

RGB only (no thermal). **Final model: v19a**, trained without any Blender data.

![batch 6 comparison](figures/b6_comparison.png)
*Blender batch 6, start / middle / end of the flight. Columns: hazy input, v19a, v20 (fine-tuned on batch 9), ground truth.*

## Model

| Part | What it does | Layers |
|---|---|---|
| t branch | per-pixel transmission | 5 conv layers, 32 channels, dilation 1/2/4/8/16, sigmoid |
| A branch | one airlight colour per image | 2 stride-2 convs, global average pool, linear, sigmoid |
| Recovery | J = (I - A) / t + A | no learnable parameters |

Inference (`dehazenet.py`, `dehaze_full`):
1. `t` and `A` are estimated at long side 512.
2. `t` is upsampled and refined with a guided filter [3] (r = 60, eps = 1e-3).
3. A physical lower bound `t >= 1 - min_c(I_c / A_c)` (`--tlb`, from the dark channel prior [4]) keeps `J` from going below 0.

Speed: ~11.5 fps at 1280 px width with PyTorch on an NVIDIA T4 (0.087 s/frame, guided filter on CPU); 5.1 fps with ONNX Runtime on 8 CPU cores only (UPPMAX Pelle, Blender batch 10, full resolution).

## Training data

- RESIDE OTS-beta [5], part4: 501 outdoor scenes, 3 haze levels each = 1503 pairs.
- O-HAZE [6]: 45 real hazy / clear pairs, repeated 5x.
- Resized / centre-cropped to 384x512 and cached as one npz (`prep_nonblender.py`).

## Training recipe (`train.py`)

- 30 epochs, batch 16, random 256 crops + horizontal flip.
- Adam lr 3e-4, cosine schedule, gradient clipping 1.0.
- Loss: `L1(J, GT) + 0.1 * (L1(t, t_ref) + L1(A, A_ref)) + 0.2 * (1 - SSIM(J, GT))` [7].
  - `t_ref`, `A_ref` are estimated from each hazy / clear pair (`resynth.py`).
- Haze re-synthesis on 50% of samples: new visibility 100-1000 m via `t' = t^(196 / V')`, airlight x U(0.8, 1.2).
- Light augmentation on synthetic samples: warm / cool tint up to +-25%, dimming down to 0.3x.
- A-branch bias initialised to the mean estimated airlight (avoids collapse to t = 1).

## Results

PSNR (RGB) and SSIM (scikit-image, per channel, averaged), from `quick_eval.py`. Higher is better for both. Seed-to-seed noise is about 0.3 dB PSNR.

### Blender batch 6 (one flight, every 4th frame, 70 of 280; never used for training)

| Model | Training data | PSNR | SSIM |
|---|---|---|---|
| Hazy input | - | 13.43 | 0.415 |
| v14a (earlier version) | Blender batch 1 | 13.98 | 0.381 |
| v18a | OTS | 17.15 | 0.447 |
| **v19a** | OTS + O-HAZE | **17.04** | **0.444** |
| v20 | v19a fine-tuned on Blender batch 9 | 15.39 | 0.412 |

PSNR by part of the flight (start, forest hidden / middle / end, close): hazy 14.54 / 13.29 / 12.43, v19a 18.17 / 17.24 / 15.66.

### Blender batch 9 (9 scenes, 1464 stills, GT = `visible_no_fog_foglit`)

v19a has never seen Blender data, so all 9 scenes are unseen.

| Scene | Hazy PSNR / SSIM | v19a PSNR / SSIM | ΔPSNR |
|---|---|---|---|
| field_summer | 19.54 / 0.622 | 21.38 / 0.586 | +1.83 |
| forest_summer | 19.26 / 0.561 | 21.70 / 0.582 | +2.44 |
| town_summer | 20.58 / 0.628 | 22.19 / 0.588 | +1.61 |
| treeline_summer | 18.03 / 0.504 | 20.65 / 0.510 | +2.63 |
| forest_snow | 21.04 / 0.662 | 23.67 / 0.705 | +2.62 |
| treeline_snow | 21.81 / 0.696 | 22.36 / 0.702 | +0.55 |
| night_lights | 24.03 / 0.419 | 24.16 / 0.410 | +0.13 |
| field_snow | 25.59 / 0.779 | 21.44 / 0.733 | −4.14 |
| town_snow | 26.22 / 0.810 | 22.35 / 0.743 | −3.87 |
| **Mean over scenes** | 21.79 / 0.631 | 22.21 / 0.618 | +0.42 |

- Clear gains (+1.6 to +2.6 dB) in the scenes with denser haze (all summer scenes, forest_snow).
- field_snow and town_snow lose about 4 dB: the haze is already light (hazy input above 25 dB), and the model over-dehazes. Large bright snow areas also bias the `t` and `A` estimates.
- night_lights (yellow lights at night) is not improved; it is a known hard case for single-airlight models.

### Fine-tuning on Blender batch 9 (v20)

v20 = v19a fine-tuned for 10 epochs (lr 1e-4, same loss) on 6 scenes (field, forest, town × summer, snow; 990 stills), tested on the other 3 scenes (474 stills). Scene-level split, so no image overlap; but all scenes come from the same renderer, so this test is in-domain and optimistic for v20.

| Held-out scene | Hazy | v19a | v20 |
|---|---|---|---|
| treeline_snow | 21.81 / 0.696 | 22.36 / **0.702** | **23.60** / 0.693 |
| treeline_summer | 18.03 / 0.504 | **20.65 / 0.510** | 19.73 / 0.482 |
| night_lights | 24.03 / 0.419 | **24.16 / 0.410** | 23.65 / 0.384 |
| **Mean** | 21.29 / 0.540 | **22.39 / 0.541** | 22.33 / 0.520 |

Fine-tuning on Blender does not help on unseen scenes (equal PSNR, −0.02 SSIM), and it clearly hurts on another Blender batch: on batch 6, v20 drops to 15.39 dB / 0.412 vs 17.04 dB / 0.444 for v19a (−1.65 dB). The model overfits the look of the batch 9 renders, so v19a stays the final model.

### Blender batch 10 (9 video clips × 120 frames, GT = `visible_no_fog_foglit`)

Run with the ONNX model (`dehaze_onnx.py`) on CPU only. v19a has never seen Blender data.

| Clip | Hazy PSNR / SSIM | v19a PSNR / SSIM | ΔPSNR |
|---|---|---|---|
| 01 treeline summer golden | 16.60 / 0.632 | 19.43 / 0.665 | +2.83 |
| 02 field snow dusk | 27.98 / 0.831 | 26.80 / 0.792 | −1.17 |
| 03 town summer night | 22.10 / 0.496 | 22.02 / 0.466 | −0.08 |
| 04 forest snow thaw | 16.73 / 0.681 | 21.46 / 0.788 | +4.72 |
| 05 town snow day | 22.37 / 0.863 | 17.66 / 0.775 | −4.71 |
| 06 forest summer dusk | 16.91 / 0.517 | 17.88 / 0.501 | +0.97 |
| 07 treeline snow night | 22.02 / 0.384 | 22.89 / 0.363 | +0.86 |
| 08 field summer overcast | 16.59 / 0.822 | 17.77 / 0.770 | +1.18 |
| 09 town snow night lamps | 22.44 / 0.714 | 23.07 / 0.711 | +0.63 |
| **All 1080 frames** | 20.42 / 0.660 | 21.00 / 0.648 | +0.58 |

- Clear gains where the haze is dense (04 +4.7 dB, 01 +2.8 dB).
- Same failure as on batch 9: light haze over bright snow in daylight (05, 02). The hazy input is already close to the ground truth, and the model over-dehazes (bright snow is mistaken for haze, so `t` and `A` are off).
- Night clips (03, 07, 09) change little.
- Absolute PSNR is not comparable across batches: batch 9/10 use the fog-lit GT and lighter haze, so look at ΔPSNR.

### Real footage (SLU steam, no GT)

`demo_video.py` makes a side-by-side video (input | dehazed). Dense local steam is barely removed: it breaks the uniform-haze / single-airlight assumption, and the scene behind it is not in the RGB image at all. This is where thermal fusion helps.

![real footage](figures/real_fog.png)
*Real steam footage (frame 13114; the camera was mounted upside down). Thin haze over the trees is slightly reduced; the dense steam plume is not.*

## Other methods explored

Before DehazeNet, I worked on the shared dehazing evaluation pipeline and implemented 8 methods for comparison (notebooks on the `sk-chen-explore` branch, `dehazing/methods/`):

| Method | Type |
|---|---|
| DCP (dark channel prior) [4] | prior-based, physical model |
| CAP (color attenuation prior) | prior-based, physical model |
| Fusion-based dehazing | multi-input image fusion |
| CLAHE | contrast enhancement |
| Retinex | illumination / reflectance enhancement |
| DIP (deep image prior) | per-image optimisation |
| FFA-Net | end-to-end CNN, attention |
| AOD-Net | end-to-end CNN, lightweight |

DehazeNet was chosen to continue with because it is lightweight (real-time on a laptop GPU), and keeps the physical model, so `t` and `A` can be inspected and constrained.

I also tested DINOv2 [8] as a content-preservation metric and as a feature extractor / loss for the model (v16, v17); it did not improve dehazing (see below).

## Running with ONNX (no PyTorch)

The network (t and A branches) is exported to `checkpoints/dehazenet_v19a.onnx` (~170 KB). Resizing, the guided filter, the t lower bound and the recovery stay in OpenCV (`dehaze_onnx.py`), the same steps as the PyTorch version. ONNX and PyTorch outputs match (~60 dB PSNR between them, max pixel difference 1; batch 6: 17.03 vs 17.04 dB).

```bash
pip install onnxruntime opencv-python numpy      #onnxruntime-gpu to use an NVIDIA GPU

#a folder of images (searched recursively)
python dehaze_onnx.py --onnx checkpoints/dehazenet_v19a.onnx --input hazy_images --out dehazed_images

#a video; --side writes input | output side by side
python dehaze_onnx.py --onnx checkpoints/dehazenet_v19a.onnx --input drone.mp4 --out drone_dehazed.mp4 --side
```

The script prints the speed (s/frame, fps). To re-export the model: `python export_onnx.py --check data/b6/hazy` (needs PyTorch).

## Version history (short)

| Version | Change | Outcome |
|---|---|---|
| v1–v8 | DehazeNet on Colab, training on synthetic haze | v8: stable baseline |
| v9 | t upper bound (T_MAX 0.8) at inference | better on validation, worse on night / golden-hour test |
| v10 | high-pass residual branch | artifacts, rejected |
| v11–v14 | training on Blender batch 1, t / A supervision, LR / init fixes | v14a: overfit batch 1 |
| v16–v17 | DINOv2 [8] features in the t branch / DINO loss | no gain, slower / colour shift |
| v18–v19 | training on OTS (+ O-HAZE), no Blender | **v19a: final** |
| v20 | v19a fine-tuned on batch 9 | no gain on unseen scenes |

## Known limitations

- Assumes uniform haze and one airlight colour: dense local steam, coloured night lights and very light haze over snow are handled poorly.
- Colour shift in some daylight scenes (OTS street scenes differ from aerial forest views).

## How to run

```bash
pip install -r requirements.txt

#1 build the training cache (zips are read in place)
python prep_nonblender.py --ots_hazy raw/part4.zip --ots_clear raw/clear/clear.zip \
    --ohaze raw/ohaze --out data/train_cache_ots_ohaze.npz

#2 train v19a (run_v19a.sh is the SLURM job used on UPPMAX)
python train.py --cache data/train_cache_ots_ohaze.npz --ckpt checkpoints/dehazenet_v19a.pth \
    --w_phys 0.1 --tint 0.25 --dim_min 0.3 --w_ssim 0.2

#3 dehaze a folder with hazy/ (and GT/), prints fps
python infer.py --ckpt checkpoints/dehazenet_v19a.pth --tlb --data data/b6 --out outputs/b6/v19a

#4 PSNR / SSIM (full team metric set: eval.py, needs the team evaluation module)
python quick_eval.py --data data/b6 --outputs v19a=outputs/b6/v19a --every 4 --csv outputs/b6/quick_eval.csv

#5 side-by-side video on real footage
python demo_video.py --video haze_test.mp4 --start 140 --max_frames 2600

#6 batch 9 evaluation + fine-tuning (v20)
sbatch run_b9_finetune.sh

#7 batch 10 with ONNX (SLURM job): dehazed frames, PSNR/SSIM per clip, input | output | GT videos
python prep_b10.py
sbatch run_b10.sh

#8 comparison figure
python make_figures.py --data data/b6 --outputs v19a=outputs/b6/v19a --frames <f1>.png <f2>.png --out figures/b6_comparison.png
```

## Files

| File | Purpose |
|---|---|
| `dehazenet.py` | model, recovery, guided filter, inference |
| `resynth.py` | estimate t and A from a hazy / clear pair, re-synthesise haze |
| `prep_nonblender.py` | build the OTS + O-HAZE training cache |
| `prep_pairs.py` | build a training cache from a hazy/ + GT/ folder (Blender) |
| `train.py` | training (`--init` for fine-tuning) |
| `infer.py` | dehaze a folder, prints fps |
| `quick_eval.py` | PSNR / SSIM per frame, CSV output |
| `eval.py` | team evaluation pipeline wrapper |
| `demo_video.py` | side-by-side video for real footage |
| `make_figures.py` | comparison grid (hazy / outputs / GT) |
| `export_onnx.py` | export the network to ONNX and check it against PyTorch |
| `dehaze_onnx.py` | inference with ONNX Runtime + OpenCV (folder or video), no PyTorch |
| `prep_b10.py`, `run_b10.sh`, `make_videos.py` | batch 10 evaluation and comparison videos |
| `checkpoints/dehazenet_v19a.onnx` | final model in ONNX format |
| `run_v19a.sh`, `run_b9_finetune.sh` | SLURM jobs used on UPPMAX |
| `checkpoints/dehazenet_v19a.pth` | final weights (~40k parameters) |
| `results/b10_summary_per_clip.csv` | batch 10 PSNR / SSIM per clip |
| `results/results_v19a_v20_summary.csv` | mean PSNR / SSIM per dataset, scene and model |

`dehazenet.py`, `infer.py` and `train.py` also contain options from earlier experiments (residual branch, A swap, LPIPS loss). `--fast` (all-GPU inference) is not tested yet.

## References

1. B. Cai, X. Xu, K. Jia, C. Qing, D. Tao. *DehazeNet: An End-to-End System for Single Image Haze Removal.* IEEE TIP, 2016.
2. E. J. McCartney. *Optics of the Atmosphere: Scattering by Molecules and Particles.* Wiley, 1976.
3. K. He, J. Sun, X. Tang. *Guided Image Filtering.* IEEE TPAMI, 2013.
4. K. He, J. Sun, X. Tang. *Single Image Haze Removal Using Dark Channel Prior.* CVPR, 2009.
5. B. Li et al. *Benchmarking Single-Image Dehazing and Beyond (RESIDE).* IEEE TIP, 2019.
6. C. O. Ancuti, C. Ancuti, R. Timofte, C. De Vleeschouwer. *O-HAZE: A Dehazing Benchmark with Real Hazy and Haze-Free Outdoor Images.* CVPR Workshops, 2018.
7. Z. Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli. *Image Quality Assessment: From Error Visibility to Structural Similarity.* IEEE TIP, 2004.
8. M. Oquab et al. *DINOv2: Learning Robust Visual Features without Supervision.* TMLR, 2024.
