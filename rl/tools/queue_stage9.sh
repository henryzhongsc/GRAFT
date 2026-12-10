#!/usr/bin/env bash
# Stage 9: rerun LoRA GRAFT seed 16. Stage 7 stopped it at step ~150 because of ONE loss
# spike (1462 at step 112, pre-clip grad norm 0.17, next step normal). That watchdog rule
# (|loss|>100 once) was too strict. New rule: non-finite value, or |loss|>100 in 5+ steps.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SX=sweeps/countdown_hf100_lora_graft.py; R=$O/lora_s16
until grep -q "STAGE8 COMPLETE\|PILOT FAILED" $O/logs/queue_stage8.log 2>/dev/null || ! tmux has-session -t stage8 2>/dev/null; do sleep 120; done
mkdir -p $R
bad() { python - "$1" <<'PY'
import json,glob,math,sys
for f in glob.glob(sys.argv[1]+"/checkpoint-*/trainer_state.json"):
    big=0
    for e in json.load(open(f))["log_history"]:
        for k in ("loss","grad_norm"):
            v=e.get(k)
            if v is not None and not math.isfinite(v): sys.exit(0)
        v=e.get("loss")
        if v is not None and abs(v)>100: big+=1
    if big>=5: sys.exit(0)
sys.exit(1)
PY
}
run() { local n=$1 d=$R/$1
  [ -d "$d" ] && mv "$d" "$O/failed_${n}_$(date +%s)"
  setsid python -u run_one.py --sweep $SX --run_name "$n" --out_root $R > "$O/logs/${n}_rerun.log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 120
    if bad "$d"; then echo "DIVERGED $n $(date)"; kill -- -$pid 2>/dev/null; sleep 20; kill -9 -- -$pid 2>/dev/null; sleep 30
      mv "$d" "$O/failed_${n}_diverged_$(date +%s)"; return 1; fi
  done
  wait $pid; local rc=$?
  if bad "$d"; then echo "DIVERGED $n $(date)"; mv "$d" "$O/failed_${n}_diverged_$(date +%s)"; return 1; fi
  [ $rc -eq 0 ] && ls "$d"/checkpoint-200 >/dev/null 2>&1 && { echo "done $n $(date)"; return 0; }
  echo "CRASHED $n rc=$rc $(date)"; return 2; }
N=cdhf100_lora_r8_gr_lccoh64_lr3_s16
run $N; r=$?; [ $r -eq 2 ] && { run $N; r=$?; }
if [ $r -eq 0 ]; then bash tools/eval_fullretain.sh $R final > $O/logs/eval_final_lora_s16.log 2>&1; echo "done lora s16 evals rc=$? $(date)"; else echo "SKIPPED $N"; fi
echo "STAGE9 COMPLETE $(date)"
