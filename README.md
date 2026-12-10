# EXTENDVIEW ~ Vidhance

**Multimodal RGB–Thermal Image Dehazing and Low-Visibility Enhancement for Autonomous Drone Platforms**


Seeing through bad weather from a drone. This repository collects our experiments in image dehazing and infrared (thermal) + visible (RGB) image fusion for UAV video in haze, fog, rain, low light, and darkness. The goal is a model that makes RGB+thermal drone video easier to see and track in, and that runs in real time on an ordinary laptop.

![EXTENDVIEW teaser](docs/teaser.png)

## Key Capabilities

* **Cross-Modal Spatial Registration:** Automated per-sequence affine alignment using Enhanced Correlation Coefficient (ECC) optimization on gradient edge maps with geometric corner-spread gating to compensate for RGB–Thermal parallax and field-of-view mismatch.
* **Multimodal Dehazing & Detail Fusion:** Joint atmospheric visibility restoration and multi-scale frequency band fusion that injects salient thermal signatures into dehazed RGB imagery without introducing halo artifacts or washing out natural textures.
* **Edge-Ready Inference:** Designed for low-latency deployment via ONNX Runtime export, supporting real-time inference on standard laptops and embedded edge hardware.
* **Downstream Detection Benchmarking:** Integrated evaluation pipeline measuring both image restoration quality (PSNR, SSIM, no-reference perceptual metrics) and downstream object detection performance ($\text{mAP}@0.5$) on real-world adverse-weather benchmarks.

## Benchmarks & Datasets

The pipeline is trained and evaluated across multi-domain aerial and ground RGB–Thermal datasets spanning synthetic haze, real fog, and low-light scenarios:

* **Blender RGB–Thermal Scenes (in-house)** (Our own synthetic drone dataset rendered in Blender: pixel-aligned RGB and thermal video of forest, urban and road scenes with controllable fog, smoke, rain and night lighting, plus clean ground truth for every frame. Used for finetuing and full-reference evaluation.)
* **M3FD** (Multi-spectral detection & real-fog evaluation)
* **SeeingThroughFog (STF)** (Adverse-weather perception benchmarking)
* **VTUAV & RGBTDronePerson** (UAV-viewpoint RGB–Thermal tracking and person detection sequences)
* **LLVIP & BAMBI** (Low-light and aerial thermal–visible pairs)

## Pipeline Modules

| Module | Description | Status |
| :--- | :--- | :--- |
| **Cross-Modal Registration** | Automated RGB–Thermal spatial alignment and field-of-view calibration | Active |
| **Joint Dehazing & Fusion** | Low-visibility atmospheric restoration and thermal detail injection | In Progress |
| **Edge Inference Runtime** | ONNX export and real-time inference pipeline for standard CPUs/laptops | In Progress |
| **Benchmark Evaluation** | Image quality metrics (PSNR, SSIM) and downstream detection ($\text{mAP}@0.5$) | Active |
