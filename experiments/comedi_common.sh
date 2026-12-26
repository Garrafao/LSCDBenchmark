#!/bin/bash
# Shared settings for the COMEDI experiments:
#   experiments/comedi_apd_compare_all.sh
#   experiments/comedi_cluster_jsd.sh
# Source this file, don't run it.

# ------------------ MODELS ------------------
# short name -> Hugging Face checkpoint
declare -A CKPT=(
  [xl-lexeme]="pierluigic/xl-lexeme"
  [xl-durel]="sachinn1/xl-durel"
)
MODELS=(xl-lexeme xl-durel)
METRICS=(cosine cosine_cut)

# ------------------ DATASETS ------------------
# Datasets with comedi_dev / comedi_test splits and graded change labels, by language.
# Evaluation is change_graded only, so the COMEDI datasets without graded change
# labels (Russian RuSemShift / RuShiftEval, DURel, SURel) are not included.
LANGUAGES=(chinese english german norwegian spanish swedish)
declare -A DATASETS=(
  [chinese]="chiwug_100"
  [english]="dwug_en_300 dwug_en_resampled_100"
  [german]="dwug_de_300 dwug_de_resampled_100 discowug_200"
  [norwegian]="nor_dia_change_1_101 nor_dia_change_2_101"
  [spanish]="dwug_es_402"
  [swedish]="dwug_sv_300 dwug_sv_resampled_100"
)
EVALUATION=change_graded

# ------------------ COSINE THRESHOLDS ------------------
# Thresholds for mapping cosine similarity to the DURel scale 1-4, induced per
# language on the COMEDI dev split (Yadav & Schlechtweg 2025, XL-DURel,
# Appendix Table 5; "AnglE-WiC+CoMeDi" there is the model released as XL-DURel).
# Full precision as in apd_compare_all_threshold-paper.sh; they round to the
# three decimals printed in the paper.
get_thresholds () {
  local lang=$1
  local model=$2
  case "$lang-$model" in
    chinese-xl-lexeme)   echo "[0.4954352434934859,0.6498959346459109,0.6545358317876466]" ;;
    english-xl-lexeme)   echo "[0.41831215121205767,0.6067079642213467,0.6816738725189209]" ;;
    german-xl-lexeme)    echo "[0.33897473723297705,0.5652169831211743,0.6513646697218981]" ;;
    norwegian-xl-lexeme) echo "[0.3903189226117262,0.41404622984611356,0.5222997722408943]" ;;
    spanish-xl-lexeme)   echo "[0.2124187364579282,0.45478048152290285,0.7884765488690593]" ;;
    swedish-xl-lexeme)   echo "[0.41889023140624687,0.6459711060295867,0.6719858070582518]" ;;

    chinese-xl-durel)   echo "[0.5768068139405162,0.6765002102091423,0.7927116093351737]" ;;
    english-xl-durel)   echo "[0.32535901204859474,0.48300452735758276,0.6115888591099456]" ;;
    german-xl-durel)    echo "[0.32997490400345,0.46455512615346295,0.5999736878501423]" ;;
    norwegian-xl-durel) echo "[0.2095633908339128,0.33858932660964186,0.4884544557715542]" ;;
    spanish-xl-durel)   echo "[0.297084435862365,0.5208179680553657,0.62766399425355]" ;;
    swedish-xl-durel)   echo "[0.2898122908695373,0.45185373610991797,0.5643789604094149]" ;;

    *) echo "No thresholds for $lang-$model" >&2; return 1 ;;
  esac
}

# dev_thresholds LANG MODEL [N]
# N (default 10) evenly spaced clustering thresholds from the first to the third
# paper threshold of this language and model, both included, rounded to 4 decimals.
dev_thresholds () {
  local thresholds
  thresholds=$(get_thresholds "$1" "$2") || return 1
  echo "$thresholds" | tr -d '[]' | awk -F, -v n="${3:-10}" \
    '{ for (i = 0; i < n; i++) printf "%.4f%s", $1 + i * ($3 - $1) / (n - 1), (i < n - 1 ? " " : "\n") }'
}

# ------------------ RUNNING ------------------
# GPU to use (the gpu option of the contextual embedder is not used for device selection)
export CUDA_VISIBLE_DEVICES=${GPU:-0}

# run_job RUN_DIR OVERRIDE...
# Runs main.py with the overrides, writing Hydra's output to RUN_DIR.
# Skips the run if RUN_DIR already has a result.json, so a stopped script can be
# restarted. Failed runs are listed in $OUT_DIR/failed.txt and do not stop the
# script, unless STOP_ON_ERROR is set: then the script stops at the first failed run.
run_job () {
  local run_dir=$1
  shift
  if [ -f "$run_dir/result.json" ]; then
    echo "[skip] $run_dir"
    return 0
  fi
  echo "[run]  $run_dir"
  if [ -n "$DRY_RUN" ]; then
    echo "       python main.py $* hydra.run.dir=$run_dir"
    return 0
  fi
  if ! python main.py "$@" "hydra.run.dir=$run_dir"; then
    echo "$run_dir" >> "$OUT_DIR/failed.txt"
    echo "[fail] $run_dir"
    if [ -n "$STOP_ON_ERROR" ]; then
      echo "Stopping at the first failed run (STOP_ON_ERROR is set)." >&2
      exit 1
    fi
  fi
}
