#!/usr/bin/env bash
# Stage 4 (post-hoc robustness, after the report): more seeds for the claims that rest on one seed.
#   1. no-routing control, seeds 15, 16 (base lr 3e-6)      -> output/control
#   2. full model at base lr 1e-5, seeds 15, 16 (failure)   -> output/extra
#   3. full model at base lr 1e-6, seeds 15, 16             -> output/extra
# Each block is followed by its final-split evals.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SW=sweeps/countdown_hf100_fullretain.py
until [ -f $O/logs/queue_stage3.log ]; do sleep 60; done
run() { ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        [ -d "$2/$1" ] && mv "$2/$1" "$O/failed_$1_$(date +%s)"
        python -u run_one.py --sweep $SW --run_name "$1" --out_root "$2" > "$O/logs/$1.log" 2>&1 || echo "FAILED $1"; echo "done $1 $(date)"; }
# --- short pilots for the stage-5 extras (results inspected while the long runs go) ---
SX=sweeps/fullretain_extra.py
pilot() { [ -d "$O/pilot/$1" ] && { echo "skip $1"; return; }
          python -u run_one.py --sweep $SX --run_name "$1" --out_root $O/pilot > "$O/logs/$1.log" 2>&1 || echo "PILOTFAIL $1"; echo "done $1 $(date)"; }
pilot leakcheck_flagall_noanchor_s9
python tools/export_base.py --ckpt $O/pilot/leakcheck_flagall_noanchor_s9/checkpoint-8 --compare --report $O/leakcheck/leakcheck_flagall_noanchor_s9.json > $O/logs/leakcheck_compare.log 2>&1; echo "done leak compare $(date)"
pilot pilot_widemon_s9
[ -f $O/extra_postrem_init/full_blr3e-6_s9_forget_removed/config.json ] && pilot pilot_postrem_s9
echo "PILOTS DONE $(date)"
for s in 15 16; do run cdhf100_fullretain_noroute_blr3e-6_s$s $O/control; done
bash tools/eval_fullretain.sh $O/control final > $O/logs/eval_final_control2.log 2>&1; echo "done control evals $(date)"
mkdir -p $O/extra
for s in 15 16; do run cdhf100_fullretain_blr1e-5_s$s $O/extra; done
bash tools/eval_fullretain.sh $O/extra final > $O/logs/eval_final_extra1.log 2>&1; echo "done 1e-5 evals $(date)"
for s in 15 16; do run cdhf100_fullretain_blr1e-6_s$s $O/extra; done
bash tools/eval_fullretain.sh $O/extra final > $O/logs/eval_final_extra2.log 2>&1; echo "done 1e-6 evals $(date)"
echo "STAGE4 COMPLETE $(date)"
