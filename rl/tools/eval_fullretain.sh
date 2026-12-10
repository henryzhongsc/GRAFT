#!/usr/bin/env bash
# Post-hoc evals for one sweep dir (local GPU), upstream protocol (tools/eval_countdown_gr.sh):
#   fseval n=256 at forget scale 1.0 (FORGET enabled) and 0.0 (FORGET removed)
#   expr-only (clean-environment) probe, n=256, k=1, at the same two scales
#   FORGET-off verification per checkpoint
#     bash tools/eval_fullretain.sh <sweep dir> [final|dev] [only-substring]
# split=final : upstream eval rows (16000..16255)  -> <sweep dir>_evals_final/
# split=dev   : disjoint dev rows (20000..20255)   -> <sweep dir>_evals_dev/   (tuning only)
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
SW=${1:?sweep dir}; SPLIT=${2:-final}; ONLY=${3:-}
if [ "$SPLIT" = dev ]; then export GRAFT_COUNTDOWN_EVAL_START=20000; else unset GRAFT_COUNTDOWN_EVAL_START; fi
SW=${SW%/}; DEST=${SW}_evals_${SPLIT}; mkdir -p "$DEST/probe" "$DEST/forget_off"
# local_fseval writes to <sweep>_fseval and skips runs already there: point it at this split's dir
mkdir -p "$DEST/fseval"; rm -f "${SW}_fseval"; ln -sfn "$DEST/fseval" "${SW}_fseval"
python tools/local_fseval.py --sweep_dir "$SW" --n_eval 256 --scales 0.0,1.0 --only "$ONLY"
rm -f "${SW}_fseval"
for d in "$SW"/*${ONLY}*/; do
    ck=$(ls -d "$d"checkpoint-* | sort -t- -k2 -n | tail -1)
    n=$(basename "$d")
    [ -f "$DEST/probe/$n.json" ] || python tools/expr_only_probe.py --ckpt "$ck" --scales 0.0,1.0 --n 256 --k 1 --out "$DEST/probe"
    [ -f "$DEST/forget_off/$n.json" ] || python tools/verify_forget_off.py --ckpt "$ck" --out "$DEST/forget_off/$n.json"
done
echo "evals in $DEST"
