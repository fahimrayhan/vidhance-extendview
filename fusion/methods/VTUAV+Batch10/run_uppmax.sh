#!/bin/bash
# Batch 10 jobs on one GPU. From the repo root on the cluster (mkdir -p logs once), all resumable:
#   sbatch -t 3:00:00 "fusion/methods/VTUAV+Batch10/run_uppmax.sh" cache_val      # calibrated VTUAV val -> thermal/val_batch_10
#   sbatch -t 4:00:00 "fusion/methods/VTUAV+Batch10/run_uppmax.sh" cache_fused    # batch_10 outputs -> thermal/fused_dense_tgrad_batch_10
# CPU only (make_videos, strong_thermal): no GPU queue. make_videos as 9 one-core jobs, one per clip (they start sooner):
#   sbatch -A uppmax2026-1-266 -a 1-9 -c 1 --mem 8G -t 1:00:00 -J videos -o "logs/%x_%A_%a.out" --wrap "source /proj/uppmax2026-1-266/marco/env/bin/activate && python -u fusion/methods/VTUAV+Batch10/make_videos.py /proj/uppmax2026-1-266/marco/final_model/thermal/fused_dense_tgrad_batch_10 --params /proj/uppmax2026-1-266/marco/final_model/thermal/val_batch_10/tune/tuned.json --solo plain,hp1,tuned_very_strong --clips \$(printf %02d \$SLURM_ARRAY_TASK_ID)"
#   the temporal aggregation of temporal.ipynb (memory 0.3, chosen on VTUAV) on the same cache, also per clip:
#   sbatch -A uppmax2026-1-266 -a 1-9 -c 1 --mem 8G -t 1:30:00 -J agg -o "logs/%x_%A_%a.out" --wrap "source /proj/uppmax2026-1-266/marco/env/bin/activate && python -u fusion/methods/VTUAV+Batch10/make_videos.py /proj/uppmax2026-1-266/marco/final_model/thermal/fused_dense_tgrad_batch_10 --params /proj/uppmax2026-1-266/marco/final_model/thermal/val_batch_10/tune/tuned.json --agg --agg_post hp1,tuned_very_strong --solo agg+hp1 --clips \$(printf %02d \$SLURM_ARRAY_TASK_ID)"
# Variant re-selection with the Q_T rules (W=/proj/uppmax2026-1-266/marco/final_model/thermal):
#   sbatch -p gpu --gpus=l40s:1 -t 1:00:00 "fusion/methods/VTUAV+Batch10/run_uppmax.sh" cache_val_variants   # -> $W/val_batch_10_variants/<variant>
#   then per variant (CPU): tune_thermal.py $W/val_batch_10_variants/<variant> --warm $W/val_batch_10/tune/tuned.json   # -> <variant>/tune_v2
#   then (CPU): select_variant.py $W/val_batch_10_variants   # -> selected_variant.json
# The notebooks of VTUAV+Batch6 run here on batch 10 too, e.g. temporal on the RFN chosen by thermal:
#   RFN_FILE=/proj/uppmax2026-1-266/marco/final_model/thermal/rfn_dense_tgrad.pt sbatch -t 9:00:00 "fusion/methods/VTUAV+Batch10/run_uppmax.sh" temporal
# Other GPU, as in your other projects:  sbatch -p gpu --gpus=l40s:1 ...
#SBATCH -A uppmax2026-1-266
#SBATCH -p haswell
#SBATCH --gpus=t4:1
#SBATCH -c 4
#SBATCH -t 1-00:00:00
#SBATCH -J vidhance
#SBATCH -o logs/%x_%j.out
set -euo pipefail
NB=${1:?usage: run_uppmax.sh cache_val|cache_fused|thermal|temporal}
P=/proj/uppmax2026-1-266/marco

cd $P/vidhance-extendview                    # the notebooks find the vendored RFN-Nest code from here
source $P/env/bin/activate
export WORK=${WORK:-/proj/uppmax2026-1-266/marco/final_model}          # folder of the combinations / final_model run: VTUAV cache, weights
export EVAL_DIR=${EVAL_DIR:-$P/batch_10}      # unzipped evaluation batch (a folder with visible_fog/, or one that contains it)
export VTUAV_DIR=${VTUAV_DIR:-$P/VTUAV}      # only if the zips are there; otherwise WORK/vtuav_clips is used
python -c "import torch; assert torch.cuda.is_available(), 'torch does not see the GPU'; print(torch.__version__, torch.cuda.get_device_name(0))"

D=$(dirname "$(ls fusion/methods/VTUAV+Batch10/$NB.* fusion/methods/VTUA?+Batch6/$NB.* 2>/dev/null | head -1 || true)")   # scripts here, notebooks in VTUAV+Batch6
if [ -f "$D/$NB.py" ]; then                  # a script (cache_fused, strong_thermal): extra arguments are passed on
    echo "script: $D/$NB.py"
    python -u "$D/$NB.py" "${@:2}"
    exit
fi
echo "notebook: $D/$NB.ipynb"
jupyter nbconvert --to python "$D/$NB.ipynb" --output "${NB}_run"
python -u "$D/${NB}_run.py"
