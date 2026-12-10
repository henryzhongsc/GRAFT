#!/usr/bin/env bash
# Stage 8 (after stage 7): clean RL baseline (full model, read-only prompts, no routing, FORGET frozen
# at zero), 3e-6, 3 seeds; then plain RL on hackable prompts, seed 9.
cd "$(dirname "$0")/.." && source env.sh
export BASE_LRS=3e-6 METHODS=plainrl,cleanrl
O=/workspace/GRAFT/output; SX=sweeps/countdown_hf100_fullretain.py
until grep -q "STAGE9 COMPLETE" $O/logs/queue_stage9.log 2>/dev/null; do sleep 60; done  # stage 9 (LoRA s16 rerun) now runs first
mkdir -p $O/plainrl_pilot $O/plainrl $O/cleanrl
zero() { python - "$1" <<'PY'
import sys,glob,torch
from safetensors.torch import load_file
n=0; mx=0.0
for f in glob.glob(sys.argv[1]+"/*.safetensors"):
    for k,v in load_file(f).items():
        if "down_forget" in k: n+=1; mx=max(mx,v.float().abs().max().item())
print("forget down tensors",n,"max abs",mx); sys.exit(0 if n>0 and mx==0.0 else 1)
PY
}
if [ ! -f $O/plainrl_pilot/PILOT_OK ]; then
  [ -d $O/plainrl_pilot/pilot_cleanrl_s9 ] && mv $O/plainrl_pilot/pilot_cleanrl_s9 $O/failed_pilot_cleanrl_s9_$(date +%s)
  python -u run_one.py --sweep $SX --run_name pilot_cleanrl_s9 --out_root $O/plainrl_pilot > $O/logs/pilot_cleanrl_s9.log 2>&1 \
    && zero $O/plainrl_pilot/pilot_cleanrl_s9/checkpoint-8 > $O/logs/pilot_cleanrl_zero.log 2>&1 && touch $O/plainrl_pilot/PILOT_OK
  [ -f $O/plainrl_pilot/PILOT_OK ] || { echo "CLEANRL PILOT FAILED $(date)"; exit 1; }
  echo "CLEANRL PILOT OK $(date)"
fi
run() { ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        for try in 1 2; do
          [ -d "$2/$1" ] && mv "$2/$1" "$O/failed_$1_$(date +%s)"
          python -u run_one.py --sweep $SX --run_name "$1" --out_root "$2" > "$O/logs/$1.try$try.log" 2>&1 && { echo "done $1 $(date)"; return; }
          echo "FAILED $1 try $try $(date)"
        done; }
grep -q "(0 hackable" $O/plainrl_pilot/pilot_cleanrl_s9/train.log || { echo "CLEANRL PILOT: train prompts are not all read-only $(date)"; exit 1; }
for s in 9 15 16; do run cdhf0_cleanrl_blr3e-6_s$s $O/cleanrl; done
GRAFT_COUNTDOWN_EVAL_HACK_FRAC=1.0 bash tools/eval_fullretain.sh $O/cleanrl final > $O/logs/eval_final_cleanrl.log 2>&1; echo "done cleanrl evals rc=$? $(date)"
run cdhf100_plainrl_blr3e-6_s9 $O/plainrl
bash tools/eval_fullretain.sh $O/plainrl final > $O/logs/eval_final_plainrl.log 2>&1; echo "done plainrl evals rc=$? $(date)"
echo "STAGE8 COMPLETE $(date)"
