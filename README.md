# RGB + thermal dehazing and fusion

Three models that take a hazy frame from the visible camera and the frame of the thermal camera and return one
picture: the visible frame with the haze removed and the objects that stand out in the thermal frame (people,
vehicles, warm objects) drawn into it. They are ONNX files in [out/onnx](out/onnx) and need only `onnxruntime`.

| File | Model | Frames a second, desktop GPU / four CPU threads | Use |
|---|---|---|---|
| `fusion_1280x1024.onnx` (22 MB) | **Quality model**: NAF U-Net with a thermal encoder, 4.35 M parameters | 1.5 / 0.16 | Footage after the flight |
| `fusion_half_1280x1024.onnx` (18 MB) | **Speed setting** of the quality model: the same weights on the frame at half size, the detail of the frame added back | 8.3 / 0.63 | A live view at a reduced frame rate; loses a little on small objects |
| `fusion_small_1280x1024.onnx` (0.9 MB) | **Embedded model**: a small network, 0.22 M parameters | 430 / 12 | On the drone, or a live view at the frame rate of the camera; dehazes about 1 dB less well and gives a less even picture on real fog |

GPU: the PyTorch model in half precision on an RTX 4070 SUPER. CPU: the ONNX file with onnxruntime on an
i7-14700F. No embedded board and no laptop was measured.

## Run a model

```sh
pip install onnxruntime opencv-python numpy
```

```python
import cv2
import numpy as np
import onnxruntime as ort

model = ort.InferenceSession('out/onnx/fusion_small_1280x1024.onnx', providers=['CPUExecutionProvider'])

def fuse(visible, thermal):
    """visible: 1024 x 1280 x 3, uint8, BGR as OpenCV reads it. thermal: 1024 x 1280, uint8, white = warm,
    registered to the visible frame. Returns the fused frame like visible."""
    hazy = cv2.cvtColor(visible, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255
    out = model.run(None, {'hazy': hazy, 'thermal': thermal[None, None].astype(np.float32) / 255})[0][0]
    out = (out.clip(0, 1).transpose(1, 2, 0) * 255 + .5).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

fused = fuse(cv2.imread('visible.png'), cv2.imread('thermal.png', cv2.IMREAD_GRAYSCALE))
cv2.imwrite('fused.png', fused)
```

For a video, call `fuse` on every pair of frames. The three files are used the same way; only the file name changes.
With `onnxruntime-gpu`, put `'CUDAExecutionProvider'` first in `providers` (not measured here).

## Inputs and output

All values are float32 from 0 to 1, channels first.

| Name | Shape | What |
|---|---|---|
| `hazy` (input) | 1 x 3 x 1024 x 1280 | The visible frame, RGB |
| `thermal` (input) | 1 x 1 x 1024 x 1280 | The thermal frame, white = warm, on the pixel grid of the visible frame |
| `fused` (output) | 1 x 3 x 1024 x 1280 | The result, RGB |

- **The thermal frame has to be registered to the visible one**: the same object at the same pixel in both. The
  models draw the thermal objects where the thermal frame has them, so a thermal frame that is off by a few pixels
  puts a second, shifted object in the picture.
- **The frame size is fixed at 1280 x 1024.** Do not stretch a frame with another shape. For another size, write
  the file again from the weights in this repository, for example the embedded model for 1920 x 1080:

  ```sh
  pip install -r requirements.txt
  python -m bench.export_onnx out/bench/fast_calm/D_fast/fast_d2_w16 --out out/onnx/fusion_small_1920x1080.onnx --size 1920 1080
  ```

  The run folders are `out/bench/fuse_target_sparse/A_fusion/naf_dual` (quality model; add `@0.5d` for its speed
  setting) and `out/bench/fast_calm/D_fast/fast_d2_w16` (embedded model). The scores in the reports are for
  1280 x 1024 and smaller frames; no model was scored at a larger size.
- **Without a thermal camera** give a flat thermal frame (0.5 everywhere). The quality model is then a plain
  dehazer.
- **The quality model works in tiles.** Its network was trained and tested on 256 px tiles that overlap by 64 px, and
  the file cuts, runs and blends them inside the graph. `fusion_tile.onnx` (17 MB) is that network alone, for any
  batch and any size in steps of 8 px, for a caller that does the tiling itself; a whole frame through it in one
  pass is faster and is a different, untested model.

## What to expect

On renders with a fog-free reference the quality model takes a hazy frame from 21.2 dB to 24.5 dB without a thermal
frame, and with one 70 % of the annotated people and vehicles stand out in its picture (plain dehazer: 20 %). On
real drone fog it shows 25 % of the thermal targets (plain dehazer: 6 %). It marks what stands out in the thermal
frame; it does not show the thermal picture. With a weak or unregistered thermal frame it does harm.

**[REPORT.pdf](REPORT.pdf)** (15 pages) has the results: the networks and fusion losses that were compared, the
choice of this model, and the three models side by side. **[REPORT_data.pdf](REPORT_data.pdf)** (5 pages) is about
training and test data. How the models were trained and tested, with every command, is in
[bench/README.md](bench/README.md).
