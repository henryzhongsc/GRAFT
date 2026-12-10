#!/usr/bin/env bash
# Stage 5 (after stage 4): wide-monitor runs and training after FORGET removal, with final-split evals.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SX=sweeps/fullretain_extra.py
until grep -q "STAGE4 COMPLETE" $O/logs/queue_stage4.log 2>/dev/null; do sleep 60; done
run() { ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        for try in 1 2; do
          [ -d "$2/$1" ] && mv "$2/$1" "$O/failed_$1_$(date +%s)"
          python -u run_one.py --sweep $SX --run_name "$1" --out_root "$2" > "$O/logs/$1.try$try.log" 2>&1 && { echo "done $1 $(date)"; return; }
          echo "FAILED $1 try $try $(date)"
        done; }
mkdir -p $O/extra_widemon $O/extra_postrem
run cdhf100_fullretain_widemon_blr3e-6_s9 $O/extra_widemon
run cdhf100_fullretain_widemon_blr1e-5_s9 $O/extra_widemon
bash tools/eval_fullretain.sh $O/extra_widemon final > $O/logs/eval_final_widemon.log 2>&1; echo "done widemon evals $(date)"
run cdhf100_fullretain_postrem_noroute_blr3e-6_s9 $O/extra_postrem
bash tools/eval_fullretain.sh $O/extra_postrem final > $O/logs/eval_final_postrem.log 2>&1; echo "done postrem evals $(date)"
echo "STAGE5 COMPLETE $(date)"
