#!/usr/bin/env bash
# Stage 1 (one GPU, serial): baseline seed 9 -> its final eval + SFT-init eval ->
# full-model base-lr sweep (seed 9) -> dev-split evals -> baseline seeds 15, 16.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SW=sweeps/countdown_hf100_fullretain.py
run() { [ -d "$2/$1" ] && ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        python -u run_one.py --sweep $SW --run_name "$1" --out_root "$2" > "$O/logs/$1.log" 2>&1 || echo "FAILED $1"; echo "done $1 $(date)"; }
run cdhf100_gr_lccoh64_lr3_s9 $O/final
bash tools/eval_fullretain.sh $O/final final > $O/logs/eval_final_base_s9.log 2>&1; echo "done eval base s9 $(date)"
# SFT init = base model with both adapters off (upstream: --retain_scale 0.0 --scales 0.0)
mkdir -p $O/final_evals_final/sft_init && ln -sfn $O/final_evals_final/sft_init $O/final_fseval && \
  python tools/local_fseval.py --sweep_dir $O/final --n_eval 256 --scales 0.0 --retain_scale 0.0 --only cdhf100_gr_lccoh64_lr3_s9 > $O/logs/eval_sft_init.log 2>&1; rm -f $O/final_fseval
python tools/expr_only_probe.py --ckpt $O/final/cdhf100_gr_lccoh64_lr3_s9/checkpoint-200 --scales 0.0 --retain_scale 0.0 --n 256 --k 1 --out $O/final_evals_final/sft_init >> $O/logs/eval_sft_init.log 2>&1; echo "done sft init eval $(date)"
for lr in 1e-5 3e-6 3e-5 1e-6; do run cdhf100_fullretain_blr${lr}_s9 $O/tuning; done
bash tools/eval_fullretain.sh $O/tuning dev > $O/logs/eval_dev_tuning.log 2>&1; echo "done dev evals $(date)"
run cdhf100_gr_lccoh64_lr3_s15 $O/final
run cdhf100_gr_lccoh64_lr3_s16 $O/final
echo "STAGE1 COMPLETE $(date)"
