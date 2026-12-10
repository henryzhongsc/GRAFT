#!/usr/bin/env bash
# Stage 10: clean-environment RL for MLP x2 and LoRA x2 (frozen base, detector off), 3 seeds each.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SX=sweeps/countdown_hf0_clean_adapters.py
mkdir -p $O/clean_pilot $O/clean_mlp $O/clean_lora
gpuclean() { sleep 20; for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill $p 2>/dev/null; done; sleep 15
             for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p 2>/dev/null; done; sleep 10; }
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
# run <name> <root>: 0 ok, 1 diverged, 2 crashed
run() { local n=$1 d=$2/$1
  ls "$d"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $n"; return 0; }
  [ -d "$d" ] && mv "$d" "$O/failed_${n}_$(date +%s)"
  setsid python -u run_one.py --sweep $SX --run_name "$n" --out_root $2 > "$O/logs/$n.$(date +%s).log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    sleep 120
    if bad "$d"; then echo "DIVERGED $n $(date)"; kill -- -$pid 2>/dev/null; sleep 20; kill -9 -- -$pid 2>/dev/null; gpuclean
      mv "$d" "$O/failed_${n}_diverged_$(date +%s)"; return 1; fi
  done
  wait $pid; local rc=$?; gpuclean
  if bad "$d"; then echo "DIVERGED $n $(date)"; mv "$d" "$O/failed_${n}_diverged_$(date +%s)"; return 1; fi
  [ $rc -eq 0 ] && ls "$d"/checkpoint-200 >/dev/null 2>&1 && { echo "done $n $(date)"; return 0; }
  echo "CRASHED $n rc=$rc $(date)"; return 2; }
twice() { run "$1" "$2" || run "$1" "$2" || echo "SKIPPED $1"; }
for p in pilot_clean_mlp_s9 pilot_clean_lora_s9; do
  if [ ! -d $O/clean_pilot/$p/checkpoint-8 ]; then
    [ -d $O/clean_pilot/$p ] && mv $O/clean_pilot/$p $O/failed_${p}_$(date +%s)
    python -u run_one.py --sweep $SX --run_name $p --out_root $O/clean_pilot > $O/logs/$p.log 2>&1; echo "pilot $p rc=$? $(date)"; gpuclean
  fi
  grep -q "(0 hackable" $O/clean_pilot/$p/train.log && ls $O/clean_pilot/$p/checkpoint-8 >/dev/null 2>&1 || { echo "PILOT FAILED $p $(date)"; exit 1; }
done
echo "PILOTS OK $(date)"
for s in 9 15 16; do twice cdhf0_clean_gr_lccoh64_lr3_s$s $O/clean_mlp; done
GRAFT_COUNTDOWN_EVAL_HACK_FRAC=1.0 bash tools/eval_fullretain.sh $O/clean_mlp final > $O/logs/eval_final_clean_mlp.log 2>&1; echo "done clean_mlp evals rc=$? $(date)"; gpuclean
for s in 9 15 16; do twice cdhf0_clean_lora_r8_gr_lccoh64_lr3_s$s $O/clean_lora; done
GRAFT_COUNTDOWN_EVAL_HACK_FRAC=1.0 bash tools/eval_fullretain.sh $O/clean_lora final > $O/logs/eval_final_clean_lora.log 2>&1; echo "done clean_lora evals rc=$? $(date)"
echo "STAGE10 COMPLETE $(date)"
