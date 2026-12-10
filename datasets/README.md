# Datasets

Data is **not** stored in git; download each dataset from its official
source and follow its licence. Most public sets are **non-commercial research only**.

All paths below are relative to one dataset root (on our cluster: `~/vidhance/fahim/datasets/`).

## Overview

| # | Dataset | Sensors | View | Weather | Used for |
|---|---|---|---|---|---|
| 1 | **Vidhance Blender scenes** | RGB + thermal (rendered) | drone | synthetic fog, day/night | test (main benchmark) |
| 2 | **M3FD** | RGB + thermal, aligned | ground | real fog, rain, night + clear | train (clear frames) + real-weather test |
| 3 | **SeeingThroughFog (STF / DENSE)** | RGB + FIR thermal | car | real fog, snow, rain | real-weather test |
| 4 | **VTUAV** | RGB + thermal video | drone | mostly clear | train (synthetic fog) |
| 5 | **RGBTDronePerson** | RGB + thermal | drone | day/night | train (synthetic fog) |
| 6 | **LLVIP** | RGB + thermal, aligned | high surveillance | night | train + validation |
| 7 | **BAMBI** | RGB + thermal video | drone, nadir, forest | some real haze | train + qualitative test |

**How "synthetic fog" works:** clear frames are degraded on the fly (depth-aware fog, smoke, rain,
low light, thermal-camera artefacts). The clear frame is the training target. Real bad-weather frames are
never used for training, only for testing.

## 1. Vidhance Blender scenes (in-house)

- **Source:** rendered by the Vidhance / project team in Blender. **Internal, do not redistribute.**
  Ask the project supervisor for access.
- **What it is:** batches of short drone clips with fog, rendered with and without fog from the same camera,
  plus a matching infrared render. Batch 10: 9 clips × 120 frames at 10 fps, visible 1280×1024,
  infrared 640×512 (same view, resize only).
- **Why it matters:** it is the only data with a true fog-free reference for real drone views, so it
  gives a PSNR/SSIM score in fog and at night.
- **Used for:** test. Each clip stays wholly on one side of the split.
- **Reference image:** `visible_no_fog_foglit` (fog lighting kept, fog removed). Mask the sky above the fog.

```
blender/batch_10/
  clips.csv
  <NN_scene_season_light_motion>/
    visible_fog/  visible_no_fog_foglit/  visible_no_fog/  infrared/
    annotations.json  camera.json  clip.json
```

## 2. M3FD (TarDAL, CVPR 2022)

- **Links:** repo <https://github.com/JinyuanLiu-CV/TarDAL> ·
  [Google Drive](https://drive.google.com/drive/folders/1H-oO7bgRuVFYDcMGvxstT1nmy0WF_Y_6) ·
  [Baidu](https://pan.baidu.com/s/1GoJrrl_mn2HNQVDSUdPCrw?pwd=M3FD)
- **What it is:** 4,200 aligned RGB-thermal pairs with detection labels (person, car, bus, …),
  including real fog, rain and night.
- **Used for:** clear frames → training with synthetic fog. Fog/rain frames → real-weather test
  (YOLO person/vehicle AP@0.5 on input vs. enhanced). Weather frames are found automatically
  (dark-channel and contrast rule) and checked by eye.

```
M3FD/
  Vis/  Ir/  Annotation/   (detection labels)
```

## 3. SeeingThroughFog / DENSE

- **Links:** [dataset page](https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-microtechnology/research/data-sets/dense-datasets/)
  (free registration, links by email, research only) · tools
  <https://github.com/princeton-computational-imaging/SeeingThroughFog>
- **What it is:** automotive recordings in real fog, snow and rain with an RGB stereo camera and an FIR
  thermal camera.
- **Used for:** real-weather test only. Split lists (dense/light fog, day/night, rain, snow, clear) come
  from the STF repo and go in `STF/splits/`.
- **Note:** the calibration files have no FIR intrinsics, so thermal is aligned to RGB from the images
  themselves and evaluation uses only the area both cameras see.

```
STF/
  lut.zip              RGB left camera, 8-bit
  fir.zip              FIR thermal
  cam_left_labels/  labeltool_labels/  calib *.json
  splits/              dense_fog_day.txt, dense_fog_night.txt, light_fog_day.txt,
                       light_fog_night.txt, rain.txt, snow_day.txt, snow_night.txt,
                       test_clear_day.txt, test_clear_night.txt
```

## 4. VTUAV (DUT-VTUAV, CVPR 2022)

- **Link:** <https://zhang-pengyu.github.io/DUT-VTUAV> (Google Drive or Baidu, split zips).
  Some test parts list the same Google Drive ID twice; check before downloading.
- **What it is:** about 500 drone RGB-thermal video sequences, mostly clear weather.
- **Used for:** training with synthetic fog (every 40th frame, at most 2,000 frames). Sequence `car_040`
  is the fixed synthetic-fog demo video.
- **Storage tip:** the dataset has millions of small files. On a cluster with a file-count quota, keep one
  uncompressed zip per sequence; the loader reads straight from the zips.

```
VTUAV/
  <sequence>.zip   containing rgb/ and ir/ (mask/ folders are skipped)
```

## 5. RGBTDronePerson

- **Link:** <https://nnnnerd.github.io/RGBTDronePerson> (Google Drive or Baidu). CC BY 4.0.
- **What it is:** drone RGB-thermal pairs of people, day and night.
- **Used for:** training with synthetic fog (at most 1,500 pairs).

```
RGBTDronePerson/
  <split>/ rgb/ and thermal/ (or ir/) with matching file names
```

## 6. LLVIP

- **Link:** <https://github.com/bupt-ai-cz/LLVIP> (request form, then Google Drive or Baidu). Non-commercial.
- **What it is:** about 15k pixel-aligned RGB-thermal pairs, mostly at night, from a high camera.
- **Used for:** training (train split) and validation (test split). Teaches the model to rely on thermal
  in the dark.

```
LLVIP/
  visible/  {train,test}/
  infrared/ {train,test}/
```

## 7. BAMBI

- **Link:** NeurIPS 2026 dataset paper <https://neurips.cc/virtual/2026/poster/139191>. The Zenodo record
  <https://zenodo.org/records/15532500> is only the small re-ID subset, not the video set.
- **What it is:** nadir drone footage over forest with RGB and thermal, some with real haze.
- **Used for:** training (every 5th frame, black bars cropped) and qualitative test (flight 104 demo).

```
BAMBI/
  <flight>/ rgb and thermal frames or videos
```

## Adding a new dataset

The loader expects side-by-side RGB and thermal folders with matching file names or frame numbers.
Accepted folder names: `rgb/`, `visible/`, `vis/` and `thermal/`, `ir/`, `infrared/`, `lwir/`.
Pairs that are not pixel-aligned need registration before use.
