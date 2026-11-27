#!/usr/bin/env bash
# Full French pipeline on SIWIS: prepare, annotate, train, evaluate, export, samples.
# Safe to rerun: every stage resumes or is skipped when done.
#   nohup bash scripts/train_siwis_fr.sh > data/pipeline.log 2>&1 &
# Needs data/siwis/*.jsonl from scripts/siwis_to_jsonl.py.
set -euo pipefail
cd "$(dirname "$0")/.."
export TINY_VOCA_LANG=fr TINY_VOCA_FRONTEND=espeak
PY=${PY:-.venv/bin/python}
CONFIG=configs/siwis-fr.json
WORK=${WORK:-data/siwis-fr}
RUN=${RUN:-runs/siwis-fr}
STEPS=${STEPS:-104000}
DATA=${DATA:-data/siwis}
MAX_SECONDS=${MAX_SECONDS:-36000}
mkdir -p "$WORK"
stamp() { echo "[$(date '+%F %T')] $*"; }

for split in train validation test; do
  if [[ -f $WORK/.prepared-$split ]]; then continue; fi
  stamp "prepare $split"
  resume=(); [[ -f $WORK/features/$split.preparation.json ]] && resume=(--resume)
  $PY -m tiny_voca.prepare --inputs $DATA/$split.jsonl --split $split --output $WORK/features --config $CONFIG "${resume[@]}"
  touch $WORK/.prepared-$split
done

if [[ ! -f $WORK/.annotated ]]; then
  stamp "annotate"
  resume=(); [[ -d $WORK/annotations ]] && resume=(--resume)
  $PY -m tiny_voca.annotate --features $WORK/features --output $WORK/annotations --dataset-revision siwis-v1 --config $CONFIG "${resume[@]}"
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
  $PY -m tiny_voca.evaluate --checkpoint $RUN/inference.pt --annotations $WORK/annotations --output $RUN/eval --tag siwis-fr
  touch $RUN/.evaluated
fi

stamp "export"
$PY -m tiny_voca.export --checkpoint $RUN/inference.pt --output $RUN/tiny-ava-fr.onnx --optimized

stamp "samples"
mkdir -p $RUN/samples
i=0
while IFS= read -r text; do
  i=$((i+1))
  $PY -m tiny_voca.infer --checkpoint $RUN/inference.pt --voice F2 --text "$text" --output $RUN/samples/sample-$i.wav
done <<'EOF'
Bonjour ! Je suis une petite voix française, entraînée à partir de zéro.
Le petit chat dort tranquillement au soleil près de la fenêtre.
Combien de personnes viendront à la conférence en septembre ?
Après l'orage, l'air de la montagne était frais, clair et étonnamment doux.
Les chaussettes de l'archiduchesse sont-elles sèches ou archi-sèches ?
EOF
stamp "PIPELINE_DONE"
