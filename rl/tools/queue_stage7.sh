#!/usr/bin/env bash
# Stage 7: LoRA GRAFT reruns after the _orig_mod. key fix, with a divergence watchdog.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SX=sweeps/countdown_hf100_lora_graft.py
rm -f $O/lora_fseval; rmdir $O/lora_evals_final/* $O/lora_evals_final 2>/dev/null
mkdir -p $O/lora
bad() { python - "$1" <<'PY'
import json,glob,math,sys
for f in glob.glob(sys.argv[1]+"/checkpoint-*/trainer_state.json"):
    for e in json.load(open(f))["log_history"]:
        for k in ("loss","grad_norm"):
            v=e.get(k)
            if v is not None and (not math.isfinite(v) or (k=="loss" and abs(v)>100)): sys.exit(0)
sys.exit(1)
PY
}
# run <name>: 0 = finished and stable, 1 = diverged, 2 = crashed
run() { local n=$1 d=$O/lora/$1
  [ -d "$d" ] && mv "$d" "$O/failed_${n}_$(date +%s)"
  setsid python -u run_one.py --sweep $SX --run_name "$n" --out_root $O/lora > "$O/logs/$n.log" 2>&1 &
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
runretry() { run "$1"; local r=$?; [ $r -eq 2 ] && { run "$1"; r=$?; }; return $r; }
for s in 9 15 16; do runretry cdhf100_lora_r8_gr_lccoh64_lr3_s$s || echo "SKIPPED cdhf100_lora_r8_gr_lccoh64_lr3_s$s"; done
bash tools/eval_fullretain.sh $O/lora final > $O/logs/eval_final_lora.log 2>&1; echo "done lora evals rc=$? $(date)"
echo "STAGE7 COMPLETE $(date)"
