#!/usr/bin/env bash
# Stage 2 (after stage 1): pick base lr on dev split (rules A and B) -> full-model seeds
# 15, 16 for each pick (seed-9 tuning run reused via symlink) -> final-split evals of all
# final runs -> no-routing control, seed 9, at each picked lr -> its final-split eval.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SW=sweeps/countdown_hf100_fullretain.py
until grep -q "STAGE1 COMPLETE" $O/logs/queue_stage1.log 2>/dev/null; do sleep 60; done
run() { ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        [ -d "$2/$1" ] && mv "$2/$1" "$2/../failed_$1_$(date +%s)"
        python -u run_one.py --sweep $SW --run_name "$1" --out_root "$2" > "$O/logs/$1.log" 2>&1 || echo "FAILED $1"; echo "done $1 $(date)"; }
# SFT-init fseval again (first copy was overwritten by the probe file of the same name)
S=$O/final_evals_final/sft_init
ls $S/fseval/*.json >/dev/null 2>&1 || { ln -sfn $S/fseval $O/final_fseval; python tools/local_fseval.py --sweep_dir $O/final --n_eval 256 --scales 0.0 --retain_scale 0.0 --only cdhf100_gr_lccoh64_lr3_s9 > $O/logs/eval_sft_init_fseval.log 2>&1; rm -f $O/final_fseval; echo "done sft fseval $(date)"; }
PICKS=$(python tools/select_lr.py $O/tuning_evals_dev 2> $O/logs/select_lr.log) || { echo "SELECT FAILED"; exit 1; }
echo "picks: $PICKS"
for lr in $PICKS; do
  ln -sfn $O/tuning/cdhf100_fullretain_blr${lr}_s9 $O/final/cdhf100_fullretain_blr${lr}_s9
  for s in 15 16; do run cdhf100_fullretain_blr${lr}_s$s $O/final; done
done
bash tools/eval_fullretain.sh $O/final final > $O/logs/eval_final_all.log 2>&1; echo "done final evals $(date)"
mkdir -p $O/control
for lr in $PICKS; do run cdhf100_fullretain_noroute_blr${lr}_s9 $O/control; done
bash tools/eval_fullretain.sh $O/control final > $O/logs/eval_final_control.log 2>&1; echo "done control evals $(date)"
echo "STAGE2 COMPLETE $(date)"
