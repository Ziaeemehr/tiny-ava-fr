#!/usr/bin/env bash
# French pipeline: prepare, annotate, train, evaluate, export, samples.
# Safe to rerun: every stage resumes or is skipped when done.
# Two-voice default (SIWIS female F2 + LibriVox/CSS10 male M2):
#   nohup bash scripts/train_fr.sh > data/pipeline-fr2.log 2>&1 &
# Inputs are prepare JSONL directories from scripts/siwis_to_jsonl.py and
# scripts/css10_librivox_to_jsonl.py. PREPARE_ONLY=1 stops after preparation
# (CPU only), so it can run while another training uses the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export TINY_VOCA_LANG=fr TINY_VOCA_FRONTEND=espeak
PY=${PY:-.venv/bin/python}
DATA=${DATA:-"data/siwis data/css10fr"}
CONFIG=${CONFIG:-configs/fr-2voice.json}
VOICES=${VOICES:-"F2 M2"}
TAG=${TAG:-fr-2voice}
WORK=${WORK:-data/$TAG}
RUN=${RUN:-runs/$TAG}
STEPS=${STEPS:-104000}
MAX_SECONDS=${MAX_SECONDS:-36000}
mkdir -p "$WORK"
stamp() { echo "[$(date '+%F %T')] $*"; }

for split in train validation test; do
  if [[ -f $WORK/.prepared-$split ]]; then continue; fi
  stamp "prepare $split"
  inputs=(); for d in $DATA; do inputs+=("$d/$split.jsonl"); done
  resume=(); [[ -f $WORK/features/$split.preparation.json ]] && resume=(--resume)
  $PY -m tiny_voca.prepare --inputs "${inputs[@]}" --split $split --output $WORK/features --config $CONFIG "${resume[@]}"
  touch $WORK/.prepared-$split
done
[[ ${PREPARE_ONLY:-0} == 1 ]] && { stamp "PREPARE_DONE"; exit 0; }

if [[ ! -f $WORK/.annotated ]]; then
  stamp "annotate"
  resume=(); [[ -d $WORK/annotations ]] && resume=(--resume)
  $PY -m tiny_voca.annotate --features $WORK/features --output $WORK/annotations --dataset-revision $TAG-v1 --config $CONFIG "${resume[@]}"
  touch $WORK/.annotated
fi

step() { [[ -f $RUN/metrics.jsonl ]] && tail -1 $RUN/metrics.jsonl | $PY -c "import json,sys;print(json.load(sys.stdin)['step'])" || echo 0; }
while (( $(step) < STEPS )); do
  stamp "train from step $(step)"
  resume=(); [[ -f $RUN/last.pt ]] && resume=(--resume $RUN/last.pt)
  $PY -m tiny_voca.train --train $WORK/annotations/train.jsonl --validation $WORK/annotations/validation.jsonl \
    --output $RUN --config $CONFIG --steps $STEPS --gan-start 8000 --gan-ratio 0.7 --teacher-final 0 \
    --max-seconds $MAX_SECONDS --stop-file $RUN/STOP "${resume[@]}"
  [[ -f $RUN/STOP ]] && { stamp "STOP file found; exiting"; exit 0; }
done

if [[ ! -f $RUN/.evaluated ]]; then
  stamp "evaluate"
  rm -rf $RUN/eval
  $PY -m tiny_voca.evaluate --checkpoint $RUN/inference.pt --annotations $WORK/annotations --output $RUN/eval --tag $TAG
  touch $RUN/.evaluated
fi

stamp "export"
$PY -m tiny_voca.export --checkpoint $RUN/inference.pt --output $RUN/tiny-ava-$TAG.onnx --optimized

stamp "samples"
mkdir -p $RUN/samples
for voice in $VOICES; do
  i=0
  while IFS= read -r text; do
    i=$((i+1))
    $PY -m tiny_voca.infer --checkpoint $RUN/inference.pt --voice $voice --text "$text" --output $RUN/samples/$voice-$i.wav
  done <<'EOF'
Bonjour ! Je suis une petite voix française, entraînée à partir de zéro.
Le petit chat dort tranquillement au soleil près de la fenêtre.
Combien de personnes viendront à la conférence en septembre ?
Après l'orage, l'air de la montagne était frais, clair et étonnamment doux.
Les chaussettes de l'archiduchesse sont-elles sèches ou archi-sèches ?
EOF
done
stamp "PIPELINE_DONE"
