#!/bin/bash
## APD (apd_compare_all) on the COMEDI test split
##
## Models:      XL-Lexeme, XL-DURel
## Similarity:  cosine, and cosine_cut with the per-language thresholds from the
##              appendix of the XL-DURel paper (Table 5)
## Evaluation:  change_graded (Spearman)
##
## Usage (from the repository root):
##   bash experiments/comedi_apd_compare_all.sh
## Options (environment variables):
##   GPU=4        GPU to use (default 0)
##   OUT_DIR=...  output folder (default outputs/comedi_apd_compare_all)
##   DRY_RUN=1    only print the commands
##   STOP_ON_ERROR=1  stop at the first failed run (default: go on, list it in failed.txt)
##
## Results: one folder per run under $OUT_DIR/runs/, the summary in
## $OUT_DIR/summary.md and $OUT_DIR/summary.tsv. Finished runs are skipped
## when the script is started again.

cd "$(dirname "$0")/.." || exit 1
source experiments/comedi_common.sh

OUT_DIR=${OUT_DIR:-outputs/comedi_apd_compare_all}
SPLIT=comedi_test
mkdir -p "$OUT_DIR"
[ -z "$DRY_RUN" ] && rm -f "$OUT_DIR/failed.txt"  # failures of this run only

for model in "${MODELS[@]}"; do
  for metric in "${METRICS[@]}"; do
    for lang in "${LANGUAGES[@]}"; do
      metric_overrides=()
      if [ "$metric" = "cosine_cut" ]; then
        thresholds=$(get_thresholds "$lang" "$model") || exit 1
        metric_overrides=("task.model.wic.similarity_metric.thresholds=$thresholds")
      fi

      for dataset in ${DATASETS[$lang]}; do
        # runs/<split>/<model>/<metric>/<clustering threshold, none here>/<language>/<dataset>/<evaluation>
        run_dir="$OUT_DIR/runs/$SPLIT/$model/$metric/-/$lang/$dataset/$EVALUATION"
        run_job "$run_dir" \
          dataset=$dataset \
          dataset/spelling_normalization=none \
          dataset/preprocessing=raw \
          dataset/split=$SPLIT \
          task=lscd_graded \
          task/lscd_graded@task.model=apd_compare_all \
          task/wic@task.model.wic=contextual_embedder \
          task/wic/metric@task.model.wic.similarity_metric=$metric \
          "${metric_overrides[@]}" \
          task.model.wic.ckpt=${CKPT[$model]} \
          evaluation=$EVALUATION
      done
    done
  done
done

[ -n "$DRY_RUN" ] && exit 0

python experiments/summarize_comedi.py summarize \
  --out-dir "$OUT_DIR" \
  --title "APD (apd_compare_all) on the COMEDI test split"
