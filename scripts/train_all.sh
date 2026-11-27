#!/usr/bin/env bash
# Train every model in turn, then benchmark it. Safe to re-run: finished
# models are skipped and an interrupted Ultralytics run resumes from last.pt.
#
#   bash scripts/train_all.sh 2>&1 | tee -a runs/train_all.log
set -u
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=.venv/Scripts/python
[ -x "$PY" ] || PY=.venv/bin/python
mkdir -p runs

log() { echo "[$(date '+%F %T')] $*"; }

# Windows laptops with Modern Standby suspend background work once the screen
# turns off, even when "sleep: never" is set. Hold a system-required power
# request for as long as this script runs.
if [ -r "/proc/$$/winpid" ] && command -v powershell >/dev/null; then
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts/keep_awake.ps1 -WatchPid "$(cat /proc/$$/winpid)" &
  log "keep-awake on"
fi

ultra() { # name weights epochs batch
  local name=$1 weights=$2 epochs=$3 batch=$4
  if [ -f "runs/$name/train_meta.json" ]; then log "skip $name (done)"; return; fi
  if [ -f "runs/$name/weights/last.pt" ]; then
    log "resume $name"
    "$PY" -c "from ultralytics import YOLO, RTDETR; import sys; m=sys.argv[1]; (RTDETR if 'rtdetr' in m else YOLO)(m).train(resume=True)" \
      "runs/$name/weights/last.pt" || { log "FAILED $name"; return 1; }
    echo '{"model": "'"$weights"'", "epochs": '"$epochs"', "batch": '"$batch"', "imgsz": 640, "train_hours": null, "resumed": true}' \
      > "runs/$name/train_meta.json"
  else
    log "train $name"
    "$PY" scripts/train_ultralytics.py --model "$weights" --epochs "$epochs" --batch "$batch" --name "$name" \
      || { log "FAILED $name"; return 1; }
  fi
}

frcnn() {
  if [ -f runs/frcnn_mbv3/train_meta.json ]; then log "skip frcnn_mbv3 (done)"; return; fi
  log "train frcnn_mbv3"
  "$PY" scripts/train_frcnn.py --epochs 24 --batch 4 --name frcnn_mbv3 || { log "FAILED frcnn_mbv3"; return 1; }
}

bench() { # kind run display-name
  local out
  out="results/$(echo "$3" | tr 'A-Z -' 'a-z__').json"
  if [ -f "$out" ]; then log "skip benchmark $3"; return; fi
  log "benchmark $3"
  "$PY" scripts/benchmark.py --kind "$1" --weights "runs/$2/weights/best.pt" --name "$3" || log "FAILED benchmark $3"
}

frcnn && bench frcnn frcnn_mbv3 "Faster R-CNN MBv3"
ultra yolo11n yolo11n.pt 60 16 && bench ultralytics yolo11n "YOLO11n"
ultra yolo11s yolo11s.pt 60 8 && bench ultralytics yolo11s "YOLO11s"
ultra rtdetr_l rtdetr-l.pt 30 4 && bench ultralytics rtdetr_l "RT-DETR-L"
log "all done"
