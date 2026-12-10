# Thermal-guided RGB enhancement for drone video in different weather conditions

<!-- **Author:** Fahim Rayhan ([@fahimrayhan](https://github.com/fahimrayhan)) · part of the -->
<!-- [vidhance-extendview](https://github.com/fahimrayhan/vidhance-extendview) group project with Vidhance -->

![Input, thermal and enhanced output](figures/teaser.png)

Drone cameras lose most of the picture in fog, haze, smoke, rain and at night. A thermal (LWIR) camera
still sees people, vehicles and terrain in those conditions, but it has no colour and looks unfamiliar.
This branch contains a small neural network that takes a **synchronised RGB + thermal frame pair** and
returns one **enhanced colour frame**: the RGB image is cleaned up where it can be trusted, and thermal
detail is blended in where the RGB camera can no longer see. The goal is real-time use on an ordinary
laptop (target: Apple M2 Pro).

> **Status (December 2026):** working prototype (v5). Results and figures are public. The training code,
> loss design and weights are kept private until the method is finalised with Vidhance; see
> [Code availability](#code-availability).

## Contents

- [Method overview](#method-overview)
- [Results](#results)
- [Figures](#figures)
- [Datasets](#datasets)
- [Repository structure](#repository-structure)
- [Running the demo](#running-the-demo)
- [History](#history)
<!-- - [Code availability](#code-availability)
- [Authorship and citation](#authorship-and-citation) -->

## Method overview

1. **Two inputs, two encoders.** RGB and thermal frames go through separate lightweight encoders
   (a two-stream U-Net, about 1 M parameters) so each sensor keeps its own features.
2. **Learned gated fusion.** A learned gate decides, per region, how much each sensor should contribute.
3. **RGB restoration.** The network estimates a physically motivated correction of the RGB image
   (dehazing, brightness and colour), which gives a clean colour picture where the RGB still carries signal.
4. **Density-gated thermal fusion.** The network also estimates how dense the fog or darkness is at every
   pixel. Where it is dense, thermal structure is brought in through a multi-scale (pyramid) blend in
   brightness only, so the colours still come from the RGB camera.
5. **Trust checks at inference.** If the thermal frame is flat, noisy or out of view, the output falls back
   to the RGB result, so a bad thermal frame never makes the picture worse.
6. **Training on synthetic weather.** Clear frames are degraded with depth-aware fog, smoke, rain, low light
   and realistic thermal-camera artefacts, so the network learns with a known clean reference.
   Real bad-weather data is used only for testing.
7. **Deployment.** The network is exported to ONNX and run with a Python inference script on a laptop.

## Results

| Test | Metric | Input | Enhanced |
|---|---|---|---|
| Synthetic validation (VTUAV, RGBTDronePerson, BAMBI, LLVIP, M3FD clear) | PSNR / SSIM of RGB output | – | **22.3 dB / 0.850** |
| Vidhance Blender scenes, night clips | PSNR vs. fog-free render | 9.6 dB | **19.4 dB** |
| M3FD real fog and rain | YOLO11n person AP@0.5 | 0.165 | **0.241** (+46 %) |
| SeeingThroughFog dense fog | visual check | – | no longer worse than input |

**Speed on a MacBook Pro M2 Pro**

| Part | Speed |
|---|---|
| Network only (ONNX Runtime) | about 34 FPS |
<!-- | Full pipeline (read, register, network, fusion, display) | about 5 FPS | -->

The network is fast enough for real time. The remaining work is moving the fusion and pre-processing
steps out of Python/NumPy.

**Known limits:** thermal-to-RGB registration is weak on SeeingThroughFog (different field of view, no
intrinsics); on some clips the fused output is slightly below the RGB-only output in PSNR and flicker.

## Figures

| Figure | What it shows |
|---|---|
| ![](figures/teaser.png) | Teaser: input, thermal, enhanced |
| ![](figures/demo_flight_104.png) | BAMBI flight 104 (real haze over forest): input, thermal, enhanced |
| ![](figures/thermal_degr.png) | Synthetic thermal-camera degradations used in training |
| ![](figures/depth_calc.png) | Depth estimate used to place synthetic fog realistically |
| ![](figures/quickcheck_grid.png) | Quick check on haze, low light, night and dense fog |
| ![](figures/realweather_m3fd_grid.png) | M3FD real fog and rain: input vs. enhanced, with detections |
| ![](figures/realweather_stf_grid.png) | SeeingThroughFog real dense fog with FIR thermal |

## Datasets

Seven datasets: Our in-house Blender RGB-thermal scenes, M3FD, SeeingThroughFog, VTUAV,
RGBTDronePerson, LLVIP and BAMBI. See [datasets/README.md](datasets/README.md) for links, how each one is
used and the folder layout. No data is stored in git.

## 📁 Repository structure

```text
.
├── 📄 README.md
├── 📓 Thermal_Guided_RGBT_UAV.ipynb
├── 📂 datasets/
│   └── README.md
├── 📂 deploy/
│   ├── mac_infer.py
│   ├── rgbt_enhance_v5.onnx
│   ├── rgbt_enhance_v5.json
│   └── thermal_registration_affine.json
├── 📂 figures/
├── 📂 modules/
└── 📂 notebooks/
    └── initial_methods/
```

## 🛠️ Running the demo

**Requirements:** Python 3.10+

**1. Install**
```bash
pip install onnxruntime opencv-python numpy
```

**2. Run**
```bash
python deploy/mac_infer.py \
  --onnx deploy/rgbt_enhance_v5.onnx \
  --rgb  rgb.mp4 \
  --ir   thermal.mp4 \
  --warp deploy/thermal_registration_affine.json \
  --show --side --overlay \
  --out  enhanced.mp4
```

| Flag | Meaning |
|---|---|
| `--rgb`, `--ir` | Input RGB and thermal videos |
| `--warp` | Thermal → RGB alignment file |
| `--show` | Live preview window |
| `--side` | Input and output side by side |
| `--overlay` | FPS and timing on screen |
| `--out` | Save the result as a video |
| `--realtime` | Simulate a live camera (drops frames if too slow) |

> 💡 On Windows or Linux with an NVIDIA GPU, install `onnxruntime-gpu` for faster inference.

## History

| Version | Date | Change |
|---|---|---|
| v1 | Oct 2026 | Two-stream encoder with learned RGB/thermal gate (`Thermal_Guided_RGBT_UAV.ipynb`) |
| v3 | Nov 2026 | Sequence-level splits, thermal registration, YOLO check, ONNX + laptop script |
| v4 | Nov 2026 | Network also predicts brightness and a thermal-detail weight |
| v5 | Dec 2026 | More datasets, depth-aware fog, pyramid fusion, density gate, real-weather tests |

<!-- ## Code availability

This branch currently contains the results, figures, dataset notes and the first prototype. The training
pipeline (synthetic degradation, losses, model definition) and trained weights will be published when the
method is finalised with Vidhance. Contact the author if you need access earlier. -->

<!-- ## Authorship and citation

The method, code, experiments and figures in this branch are the work of Fahim Rayhan, unless a file says
otherwise. The git history records when each part was added. If you use or build on this work, inside or
outside the group, please credit it: -->

<!-- ```bibtex
@misc{fahim2026thermalguided,
  author       = {Md Fahim},
  title        = {Thermal-guided RGB enhancement for drone video in bad weather},
  year         = {2026},
  howpublished = {\url{https://github.com/fahimrayhan/vidhance-extendview/tree/fahim_branch}}
}
``` -->
