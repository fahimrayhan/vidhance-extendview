# How the models were trained and tested

The code behind the two reports, [REPORT.pdf](../REPORT.pdf) (the models) and [REPORT_data.pdf](../REPORT_data.pdf)
(training and test data). To run the finished models, see the [README](../README.md) at the root. Every command
below is run from the root of the repository.

## What was done

| | Step | Outcome |
|---|---|---|
| 1 | **Test setup.** The renders of `batch_9` against the fog-free frame with the same lighting (244 stills for choosing, 1,220 held back), nine sets of real haze, 23 real drone fog frames with a thermal frame. No model trains on a render | Every model is scored the same way |
| 2 | **Training data** (REPORT_data.pdf). One network on six sets of data: the team's `v1` fog on public visible + thermal pairs, with real pairs, with sensor noise | Real pairs of natural haze (RW2AH) are what improves real haze: 18.28 dB (input) to 19.36 dB, where `v1` fog alone gives 17.94 dB |
| 3 | **Networks.** Five networks on the same data | The NAF U-Net (4.0 M parameters; a smaller NAFNet, 20 blocks at three scales in place of 36 at four: Chen, Chu, Zhang and Sun, "Simple Baselines for Image Restoration", ECCV 2022) is the best, on the renders and on real haze |
| 4 | **Thermal frame in a plain dehazer.** Scored with the correct, an unrelated and a flat thermal frame | Ignored: an unrelated thermal frame costs 0 to 0.4 dB |
| 5 | **Fusion losses.** Five losses that point at the thermal frame, each as a second stage of the dehazer | Two show people the fog hides: the edge loss (thermal edges) and the target loss (a rewritten target). Thermal detail draws outlines; a haze gate is not worth its price |
| 6 | **Fusion scorecard.** Every fusion model under several input conditions, with intervals, a person detector, real drone fog and worst cases; six traditional fusion methods next to them | One trade-off: showing more of the thermal frame costs PSNR. The target loss for finding people. Traditional fusion (Laplacian pyramid) shows more and keeps less of the picture |
| 7 | **Transformer.** The network of IASSF in place of the U-Net, as dehazer, with the edge loss and with the target loss | No gain, 3.6 times slower |
| 8 | **The Blender renders as test and as training data** (REPORT_data.pdf). Do scores on the renders agree with real haze; four kinds of model fine-tuned with `batch_9` in the training data and on `batch_9` alone | As a test they rank networks and fusion losses as real data does, but not training data. As training data: no gain on real haze in the mix, -0.7 to -1.0 dB alone |
| 9 | **Choice of the fusion model** (REPORT.pdf, sections 7 to 9). Seven versions of the fusion losses on the stills, the nine clips of `batch_10`, a detector on labelled public pairs and on real fog from a car | The target loss that takes only objects with calm surroundings: it shows nearly as much of the thermal frame as the target loss without its speckle over snow and trees. Exported to ONNX |
| 10 | **Faster models** (REPORT.pdf, section 10). The chosen model on the frame at half size; twelve small networks for a whole frame in one pass, trained like the chosen model | Three models. Quality: the chosen model, 1.5 frames a second on a desktop GPU, for footage after the flight. Its speed setting: the same weights on the frame at half size with the detail added back, 8.3 frames a second, a live view at a reduced frame rate on the ground station, at a small loss on small objects. Embedded, for processing on the drone or a live view on the pilot's ground station (a laptop) at the frame rate of the camera: a small network that folds the frame by 2 (0.22 M parameters, 430 frames a second on the GPU and 12 on four CPU threads), which shows nearly as much of the thermal frame, dehazes about 1 dB less well and gives a less even picture on real fog. All three as ONNX files |

**For dehazing** the outcome is the NAF U-Net, RGB only, `v1` fog + natural-haze pairs: 24.59 dB / 0.775 on the held-back
renders (hazy input 21.32 / 0.617), 19.36 dB on natural haze. **For fusion** it is the same network with a thermal
encoder and the target loss with calm surroundings as a second stage (`fuse_target_sparse`), also as an ONNX file.

![People in dense fog](../report/fig/fusion_people.jpg)

People in dense fog on the renders. Columns: hazy input, thermal frame, plain dehazer, edge loss, edge loss + haze gate,
thermal detail, thermal detail + haze gate, target loss, fog-free render.

## Layout

```
bench/                the code, run as python -m bench.<name>
  data.py             folder layouts, thermal registration, the v1 fog generator
  models.py           the networks: NAF U-Net (RGB only or with a thermal encoder), four smaller ones, the transformer,
                      the small networks for embedded hardware
  engine.py           training loop, the dehazing and fusion losses, PSNR / SSIM
  experiments.py      the list of runs (phase, name, model, learning rate)
  run.py              train
  score.py            score a trained run on other test sets
  edges.py            edge and object scores: what an output shows of the scene and of the thermal frame
  scorecard.py        the comparison of fusion models under five input conditions
  detect.py           a COCO detector on the outputs: people and vehicles found under v1 fog (LLVIP, M3FD) and in real haze and fog
  video.py            the clips of batch_10 through every model: videos side by side, scores per clip, flicker
  crops.py, look.py   picture sheets: people in dense fog on the renders; real frames without a reference
  noinfo.py           what a fusion model gives where the visible frame holds no information
  irval.py            the thermal swap test on public pairs
  classic.py          Laplacian pyramid fusion, the traditional baseline
  iassf.py            fetches the IASSF code for the transformer (academic use only, not in this branch)
  prepare_public.py, prepare_real.py    turn the downloads into the folders the code reads
  prepare_stf.py      SeeingThroughFog: fetches the frames in use, fits where its thermal camera sees in the visible frame
  export_onnx.py      writes a trained model as an ONNX file and checks it against the PyTorch model
  speed.py            what a model costs for a frame: multiplications, frames a second on the GPU and on the CPU
  splits/             the stills of batch_9 used for choosing, held back, and for the fine-tuning test
report/
  build_report.py     builds the two PDFs and report/fig from the results
  fig/                the figures of the reports
REPORT.pdf            the models and their results, the choice of one fusion model, its speed setting and the embedded model
REPORT_data.pdf       training and test data
```

Not in git: `data/` (datasets) and `out/` (trained models, scores, picture sheets, videos), with two exceptions. The ONNX files of `out/onnx` are in git, and so are the weights (`best.pt`, with the `metrics.json` that describes the network) of the four models the reports name as outcome: `out/bench/real_v1w/A_fusion/naf_none` (the dehazer, RGB only), `out/bench/real_v1w/A_fusion/naf_dual` (the same with a thermal encoder, the start of every fusion stage), `out/bench/fuse_target_sparse/A_fusion/naf_dual` (the quality model) and `out/bench/fast_calm/D_fast/fast_d2_w16` (the embedded model).

## Running the tests

```sh
pip install -r requirements.txt
```

**Data.** `data/batch_9` (stills) and `data/batch_10` (nine clips) are the Blender batches as delivered. The public
sets go to `data/public/`; where each one comes from is listed at the top of [prepare_public.py](prepare_public.py) and [prepare_real.py](prepare_real.py).

```sh
python -m bench.prepare_public --only llvip,dronevehicle,m3fd --out data/train_pairs
python -m bench.prepare_public --only wisard --out data/train_pairs_nature
python -m bench.prepare_public --only segfly --out data/train_pairs_rural
python -m bench.prepare_real                      # real haze with a reference -> data/real_haze/<set>_{train,test}
python -m bench.prepare_public --only llvip_test --out data/test_pairs      # a test set: LLVIP cameras not trained on
```

**Train and score the dehazer** (about 50 minutes on an RTX 4070 SUPER). `naf_none` is RGB only;
`naf_dual --ir-dropout 0.25` is the same with a thermal encoder, the base of every fusion model.

```sh
T="--train data/train_pairs data/train_pairs_nature data/train_pairs_rural data/real_haze/rw2ah_train
   --mix m3fd=3,segfly=3,dronevehicle=2,llvip=1.5,wisard=0.75,rw2ah=3 --stride 1 --fog v1
   --test data/batch_9 --test-list bench/splits/batch_9_subset.txt"
python -m bench.run $T --phase A_fusion --only naf_none --out out/bench/real_v1w
python -m bench.run $T --phase A_fusion --only naf_dual --ir-dropout 0.25 --out out/bench/real_v1w

R=out/bench/real_v1w/A_fusion/naf_none
python -m bench.score $R --test data/batch_9 --test-list bench/splits/batch_9_final.txt --tag final    # held-back renders
python -m bench.score $R --test data/real_haze/*_test --each --tag real                                # the nine real tests
python -m bench.score $R --test data/test_pairs --tag llvip_v1 > out/bench/synth_llvip.log             # v1 fog on LLVIP test frames
python -m bench.irval --split SYN+rw2ah_train $R > out/bench/synth_heldout.log                         # v1 fog on held-out public pairs
```

`--fog v1n` adds sensor noise to the fog. `--phase B_arch` trains the other networks, `--list` shows every run.

**A fusion loss** is a second stage from the dehazer with the thermal encoder: `fuse_gmaxc:30` (the edge loss; `:100`
for three times the weight), `fuse_target` (the target loss), `fuse_detail` (thermal detail), `fuse_gmaxch:30` and
`fuse_detailh` (edge loss and thermal detail with the haze gate), `fuse_tgmax` (target loss with the edge term on the
objects), `fuse_target_sparse` (target loss for objects in calm surroundings only) and `fuse_target:1` (target loss at
a gain of 1.0 instead of 1.5).

```sh
python -m bench.run $T --phase A_fusion --only naf_dual --init out/bench/real_v1w/A_fusion/naf_dual/best.pt \
    --lr 1e-4 --iters 10000 --loss fuse_target --out out/bench/fuse_target
```

**The transformer** needs the IASSF code once, then trains like the U-Net (3 hours for the first stage):

```sh
python -m bench.iassf
python -m bench.run $T --phase C_transformer --only iassf --ir-dropout 0.25 --out out/bench/tf_v1w
python -m bench.run $T --phase C_transformer --only iassf --init out/bench/tf_v1w/C_transformer/iassf/best.pt \
    --lr 5e-5 --iters 20000 --loss fuse_target --out out/bench/tf_target
```

**Compare fusion models.** Each run is given as `label=folder`; the first one is the reference.

```sh
D=A_fusion/naf_dual
python -m bench.scorecard "U-Net, plain=out/bench/real_v1w/$D" "U-Net, edge loss=out/bench/fuse_gmaxc30/$D" \
    "U-Net, target loss=out/bench/fuse_target/$D" --classic laplacian_pyramid --detector \
    --test data/batch_9 --test-list bench/splits/batch_9_subset.txt \
    --out out/bench/scorecard.json --worst out/look/worst.jpg
python -m bench.scorecard --summary out/bench/scorecard.json          # the tables again, without the GPU

python -m bench.edges out/bench/real_v1w/$D out/bench/fuse_target/$D --flat --detector \
    --test data/batch_9 --test-list bench/splits/batch_9_final.txt --out out/bench/edges_final.json

python -m bench.crops "plain=out/bench/real_v1w/$D" "target loss=out/bench/fuse_target/$D" --change \
    --test data/batch_9 --test-list bench/splits/batch_9_subset.txt --out out/look/people.jpg
python -m bench.look out/bench/real_v1w/$D out/bench/fuse_target/$D \
    --rgb data/public/awmm/Real/Alignment/vi --ir data/public/awmm/Real/Alignment/ir --out out/look/awmm
```

**Detection.** A COCO detector on the hazy input, the fog-free frame, the thermal frame and every output; average
precision against the labelled people and vehicles. `--set llvip` and `--set m3fd` put `v1` fog on labelled public
pairs the models did not train on, `--set rddts` is real drone haze. The M3FD boxes are the `labels/` folders of the
same mirror as the images, next to `images/`. `--set stf` is SeeingThroughFog, real fog from a car with a thermal
camera: it needs a registration with its authors. `prepare_stf --fetch` takes the download page they send, saved
from the browser, and fetches only the frames and labels in use (7 GB of the 40 GB of the two camera archives);
`prepare_stf` then fits the mapping between its two cameras. The saved page holds signed links and the data may not
be passed on: keep both out of git.

```sh
python -m bench.detect "U-Net, plain=out/bench/real_v1w/$D" "U-Net, target loss=out/bench/fuse_target/$D" \
    --classic laplacian_pyramid --set llvip --out out/bench/detect_llvip.json --sheet out/look/detect_llvip.jpg
python -m bench.detect --summary out/bench/detect_llvip.json          # the table again, without the GPU

python -m bench.prepare_stf --fetch "File Download Links with Disclaimers.htm"    # once: frames and labels to data/public/stf
python -m bench.prepare_stf --check out/look/stf_register.jpg         # once: the fit; then --set stf as above
```

**Clips.** Every clip of `batch_10` through the models: one video per clip with all pictures side by side, with
`--full` also one full-size video per picture, and the scores of the stills plus flicker and how often an object
appears or disappears.

```sh
python -m bench.video "U-Net, plain=out/bench/real_v1w/$D" "U-Net, target loss=out/bench/fuse_target/$D" \
    --classic laplacian_pyramid --clips data/batch_10 --out out/video/batch_10 --full --json out/bench/video_batch10.json
python -m bench.video --summary out/bench/video_batch10.json          # the table again, without the GPU
```

**ONNX.** The chosen model as two files: the whole 1280 x 1024 frame with the 256 px tiling inside the graph (the
model as tested), and the network alone for a caller that tiles itself. `--check` or `--rgb` and `--ir` run frames
through the file with onnxruntime and compare with the PyTorch model.

```sh
R=out/bench/fuse_target_sparse/$D
python -m bench.export_onnx $R --out out/onnx/fusion_1280x1024.onnx
python -m bench.export_onnx $R --out out/onnx/fusion_tile.onnx --tiles
python -m bench.export_onnx $R --out out/onnx/fusion_1280x1024.onnx --check data/batch_9 \
    --test-list bench/splits/batch_9_subset.txt --limit 24 --sheet out/look/onnx_stills.jpg --json out/onnx/check_stills.json
python -m bench.export_onnx $R --out out/onnx/fusion_1280x1024.onnx --check data/batch_10 --limit 27 \
    --sheet out/look/onnx_clips.jpg --json out/onnx/check_clips.json
python -m bench.export_onnx $R --out out/onnx/fusion_tile.onnx --limit 0 --json out/onnx/check_fog.json \
    --rgb data/public/awmm/Real/Alignment/vi --ir data/public/awmm/Real/Alignment/ir
```

**Faster models** (REPORT.pdf, section 10). Two ways to a faster model. Any run can be given as `folder@0.5`: the
frame is reduced to half its size, the model runs on that and its output is enlarged again; `folder@0.5d` also adds
back the fine detail the reduction took out of the frame. `scorecard`, `video`, `detect`, `crops`, `look`, `score`,
`speed` and `export_onnx` take it. The small networks are the phase `D_fast` (`models.Fast`): one pass over the whole
frame, no tiles. `fast_d2_w16` folds the frame by 2 and is the embedded model; `$R@0.5d` is the speed setting of the
chosen model. They train like the chosen model,
with a longer fusion stage (20,000 steps at a learning rate of 4e-4). `--teacher <run folder>` trains a network on
the output of a trained one in place of the fog-free frame.

```sh
python -m bench.run $T --phase D_fast --ir-dropout 0.25 --out out/bench/fast_v1w       # the dehazing stage of all twelve
for n in w8 w16 w32 w64 w16_deep w24_deep gate_w32 w16_lift w32_lift d2_w8 d2_w16 d2_w32; do
    python -m bench.run $T --phase D_fast --only fast_$n --init out/bench/fast_v1w/D_fast/fast_$n/best.pt \
        --lr 4e-4 --iters 20000 --loss fuse_target_sparse --out out/bench/fast_calm
done
W=out/bench/fast_v1w/D_fast/fast_w32/best.pt       # two side runs at fold 4, width 32: the fusion stage of the NAF U-Net,
python -m bench.run $T --phase D_fast --only fast_w32 --init $W --iters 10000 --loss fuse_target_sparse --out out/bench/fast_calm_short
python -m bench.run $T --phase D_fast --only fast_w32 --init $W --lr 4e-4 --ir-dropout 0.25 --teacher $R --out out/bench/fast_distil   # and the chosen model as teacher

F=out/bench/fast_calm/D_fast
ROWS=("U-Net, plain=out/bench/real_v1w/$D" "U-Net, target loss, calm surroundings=$R"
      "U-Net, target loss, calm surroundings, half size=$R@0.5" "U-Net, target loss, calm surroundings, half size + detail=$R@0.5d"
      "fast w16=$F/fast_w16" "fast w32=$F/fast_w32" "fast w32, half size=$F/fast_w32@0.5"
      "fast d2 w8=$F/fast_d2_w8" "fast d2 w16=$F/fast_d2_w16" "fast d2 w32=$F/fast_d2_w32")
MORE=("fast w8=$F/fast_w8" "fast w64=$F/fast_w64" "fast w16 deep=$F/fast_w16_deep" "fast w24 deep=$F/fast_w24_deep"
      "fast gate w32=$F/fast_gate_w32" "fast w16 lift=$F/fast_w16_lift" "fast w32 lift=$F/fast_w32_lift")
A="--rgb data/public/awmm/Real/Alignment/vi --ir data/public/awmm/Real/Alignment/ir"
python -m bench.scorecard "${ROWS[@]}" "${MORE[@]}" "U-Net, target loss, half size=out/bench/fuse_target/$D@0.5" \
    "fast w32, short fusion stage=out/bench/fast_calm_short/D_fast/fast_w32" \
    "fast w32, taught by the chosen model=out/bench/fast_distil/D_fast/fast_w32" \
    --test data/batch_9 --test-list bench/splits/batch_9_subset.txt --out out/bench/fast_scorecard.json
python -m bench.video "${ROWS[@]}" "fast w32 lift=$F/fast_w32_lift" --clips data/batch_10 --out out/video/batch_10_fast \
    --json out/bench/fast_video.json
python -m bench.detect "${ROWS[@]}" --set llvip --out out/bench/fast_detect_llvip.json
python -m bench.detect "${ROWS[@]}" --set rddts --limit 200 --out out/bench/fast_detect_rddts.json
python -m bench.look "${ROWS[@]#*=}" $A --out out/look/awmm_fast > out/look/awmm_fast.log
python -m bench.look "${MORE[@]#*=}" $A --out out/look/awmm_fast_more > out/look/awmm_fast_more.log
python -m bench.score "${ROWS[@]#*=}" $F/fast_w8 --test data/real_haze/rw2ah_test --tag real_rw2ah_test
python -m bench.crops "${ROWS[@]:1}" --test data/batch_9 --test-list bench/splits/batch_9_subset.txt --out out/look/fast_people.jpg
python -m bench.speed "${ROWS[@]:1}" "${MORE[@]}" --threads 1 4 --out out/bench/speed.json      # on an idle machine
python -m bench.export_onnx $F/fast_d2_w16 --out out/onnx/fusion_small_1280x1024.onnx --check data/batch_9 \
    --test-list bench/splits/batch_9_subset.txt --limit 24 --json out/onnx/check_small.json
python -m bench.export_onnx $R@0.5d --out out/onnx/fusion_half_1280x1024.onnx --check data/batch_9 \
    --test-list bench/splits/batch_9_subset.txt --limit 24 --json out/onnx/check_half.json
```

**Where the visible frame holds nothing** (REPORT.pdf, section 8): the objects that the rendered fog hides, and
whole frames with a flat fog-grey or a black frame as the visible input, to `out/look/noinfo`.

```sh
python -m bench.noinfo "plain dehazer=out/bench/real_v1w/A_fusion/naf_dual" \
    "quality model=out/bench/fuse_target_sparse/A_fusion/naf_dual" "embedded model=out/bench/fast_calm/D_fast/fast_d2_w16"
```

**Fine-tuning on the renders** is refused unless asked for: add `data/batch_9` to `--train`, `batch_9=3` to `--mix`,
and `--train-on-renders --train-list bench/splits/batch_9_ft_train.txt --test-list bench/splits/batch_9_ft_test.txt`.
Scores of such a model on `batch_9` are not blind.

**The report.** `python report/build_report.py` reads the results below `out/` (the runs and result files it expects
are named at its top) and writes `REPORT.pdf`, `REPORT_data.pdf` and `report/fig/`.

Every tool explains its options and its measures with `--help`.
