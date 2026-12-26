#!/bin/bash
## ClusterJSD (correlation clustering + JSD) on the COMEDI test split
##
## Models:      XL-Lexeme, XL-DURel
## Similarity:  cosine, and cosine_cut with the per-language thresholds from the
##              appendix of the XL-DURel paper (Table 5)
## Evaluation:  change_graded (Spearman)
##
## Clustering threshold (edge weight = similarity - threshold):
##   cosine:      chosen per language and model on the COMEDI dev split by WSI
##                performance (ARI) of cluster_correlation (steps 1 and 2)
##   cosine_cut:  the similarities are DURel labels 1-4, so the usual DWUG cut-off
##                2.5 is used (CUT_THRESHOLD)
##
## Steps:
##   1. dev sweep:  WSI task, cluster_correlation with cosine, 10 thresholds per
##                  language and model, evenly spaced from the first to the third
##                  paper threshold, comedi_dev, evaluation wsi (ARI)
##   2. selection:  per language and model, the threshold with the highest mean
##                  per-lemma ARI over the language's dev lemmas
##                  (summarize_comedi.py select-thresholds)
##   3. test:       ClusterJSD, cosine with the selected threshold, cosine_cut
##                  with CUT_THRESHOLD, comedi_test, change_graded
##   4. summary:    $OUT_DIR/summary.md and $OUT_DIR/summary.tsv
##
## Usage (from the repository root):
##   bash experiments/comedi_cluster_jsd.sh
## Options (environment variables):
##   GPU=4              GPU to use (default 0)
##   OUT_DIR=...        output folder (default outputs/comedi_cluster_jsd)
##   N_THRESHOLDS=10    number of dev thresholds per language and model
##   MAX_SENSES=10      correlation clustering: maximum number of clusters (s)
##   MAX_ITER=40        correlation clustering: iterations per annealing run
##   REPS=3             correlation clustering: restarts from the best solution
##   CUT_THRESHOLD=2.5  clustering threshold for cosine_cut
##   DATA_DIR=wug       dataset folder, as for main.py (used for per-lemma ARI)
##   DRY_RUN=1          only print the commands
##   STOP_ON_ERROR=1    stop at the first failed run (default here; STOP_ON_ERROR= to go on
##                      and only list failed runs in failed.txt)
## Finished runs are skipped when the script is started again.

cd "$(dirname "$0")/.." || exit 1
source experiments/comedi_common.sh

# Stop at the first error by default: a failed dev run would leave its threshold out of
# the selection, and a failed test run would leave a gap in the results.
# Set STOP_ON_ERROR to an empty value to go on after failed runs instead.
export STOP_ON_ERROR=${STOP_ON_ERROR-1}

OUT_DIR=${OUT_DIR:-outputs/comedi_cluster_jsd}
N_THRESHOLDS=${N_THRESHOLDS:-10}
MAX_SENSES=${MAX_SENSES:-10}
MAX_ITER=${MAX_ITER:-40}
REPS=${REPS:-3}
CUT_THRESHOLD=${CUT_THRESHOLD:-2.5}
SELECTED="$OUT_DIR/selected_thresholds.tsv"
mkdir -p "$OUT_DIR"
[ -z "$DRY_RUN" ] && rm -f "$OUT_DIR/failed.txt"  # failures of this run only

# The WSI prediction cache stores each clustering, so a restarted script does
# not cluster again. It is keyed on the clustering settings, the WiC model, the
# dataset and the exact set of uses.
CACHE_OVERRIDES="prediction_cache.is_active=true prediction_cache.path_prefix=comedi_cluster_jsd"

# Correlation clustering settings, for the dev (task.model.*) and test (task.model.wsi.*) runs
CLUSTER_OVERRIDES="max_senses=$MAX_SENSES max_iter=$MAX_ITER reps=$REPS"

# ------------------ 1. DEV SWEEP: WSI (ARI), cosine ------------------
for model in "${MODELS[@]}"; do
  for lang in "${LANGUAGES[@]}"; do
    thresholds=$(dev_thresholds "$lang" "$model" "$N_THRESHOLDS") || exit 1
    for dataset in ${DATASETS[$lang]}; do
      for threshold in $thresholds; do
        cache=(); for o in $CACHE_OVERRIDES $CLUSTER_OVERRIDES; do cache+=("task.model.$o"); done
        run_job "$OUT_DIR/runs/comedi_dev/$model/cosine/$threshold/$lang/$dataset/wsi" \
          dataset=$dataset \
          dataset/spelling_normalization=none \
          dataset/preprocessing=raw \
          dataset/split=comedi_dev \
          task=wsi \
          task/wsi@task.model=cluster_correlation \
          task.model.threshold=$threshold \
          "${cache[@]}" \
          task/wic@task.model.wic=contextual_embedder \
          task/wic/metric@task.model.wic.similarity_metric=cosine \
          task.model.wic.ckpt=${CKPT[$model]} \
          evaluation=wsi
      done
    done
  done
done

# ------------------ 2. THRESHOLD SELECTION ------------------
if [ -n "$DRY_RUN" ]; then
  echo "(dry run: test runs below show the middle dev threshold instead of the selected one)"
else
  python experiments/summarize_comedi.py select-thresholds \
    --out-dir "$OUT_DIR" --output "$SELECTED" || exit 1
fi

selected_threshold () {
  local lang=$1 model=$2
  if [ -n "$DRY_RUN" ]; then
    dev_thresholds "$lang" "$model" "$N_THRESHOLDS" | awk '{ print $(int(NF / 2)) }'
    return 0
  fi
  awk -F'\t' -v l="$lang" -v m="$model" 'NR > 1 && $1 == l && $2 == m { print $3 }' "$SELECTED"
}

# ------------------ 3. TEST: ClusterJSD, change_graded ------------------
for model in "${MODELS[@]}"; do
  for lang in "${LANGUAGES[@]}"; do
    cos_threshold=$(selected_threshold "$lang" "$model")
    [ -z "$cos_threshold" ] && \
      echo "No selected threshold for $lang / $model (all dev runs failed?), skipping its cosine runs" >&2
    if [ -z "$cos_threshold" ] && [ -z "$DRY_RUN" ] && [ -n "$STOP_ON_ERROR" ]; then
      echo "Stopping (STOP_ON_ERROR is set)." >&2
      exit 1
    fi
    cut_thresholds=$(get_thresholds "$lang" "$model") || exit 1

    for dataset in ${DATASETS[$lang]}; do
      for metric in "${METRICS[@]}"; do
        if [ "$metric" = "cosine" ]; then
          [ -z "$cos_threshold" ] && continue
          threshold=$cos_threshold
          metric_overrides=()
        else
          threshold=$CUT_THRESHOLD
          metric_overrides=("task.model.wsi.wic.similarity_metric.thresholds=$cut_thresholds")
        fi
        cache=(); for o in $CACHE_OVERRIDES $CLUSTER_OVERRIDES; do cache+=("task.model.wsi.$o"); done

        # runs/<split>/<model>/<metric>/<clustering threshold>/<language>/<dataset>/<evaluation>
        run_job "$OUT_DIR/runs/comedi_test/$model/$metric/$threshold/$lang/$dataset/$EVALUATION" \
          dataset=$dataset \
          dataset/spelling_normalization=none \
          dataset/preprocessing=raw \
          dataset/split=comedi_test \
          task=lscd_graded \
          task/lscd_graded@task.model=cluster_jsd_all_all \
          task/wsi@task.model.wsi=cluster_correlation \
          task.model.wsi.threshold=$threshold \
          "${cache[@]}" \
          task/wic@task.model.wsi.wic=contextual_embedder \
          task/wic/metric@task.model.wsi.wic.similarity_metric=$metric \
          "${metric_overrides[@]}" \
          task.model.wsi.wic.ckpt=${CKPT[$model]} \
          evaluation=$EVALUATION
      done
    done
  done
done

[ -n "$DRY_RUN" ] && exit 0

# ------------------ 4. SUMMARY ------------------
python experiments/summarize_comedi.py summarize \
  --out-dir "$OUT_DIR" \
  --title "ClusterJSD (correlation clustering) on the COMEDI test split" \
  --selected-thresholds "$SELECTED"
