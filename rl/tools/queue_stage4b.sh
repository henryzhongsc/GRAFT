#!/usr/bin/env bash
# Stage 4b: all-flagged leak check first (stop everything if the base moved), then the stage-4 seeds.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SW=sweeps/countdown_hf100_fullretain.py; SX=sweeps/fullretain_extra.py
run() { # run <sweep> <name> <out_root> <final ckpt step>; two tries
        ls "$3/$2"/checkpoint-$4 >/dev/null 2>&1 && { echo "skip $2"; return 0; }
        for try in 1 2; do
          [ -d "$3/$2" ] && mv "$3/$2" "$O/failed_$2_$(date +%s)"
          python -u run_one.py --sweep $1 --run_name "$2" --out_root "$3" > "$O/logs/$2.try$try.log" 2>&1 && { echo "done $2 $(date)"; return 0; }
          echo "FAILED $2 try $try $(date)"
        done; return 1; }
L=leakcheck_flagall_noanchor_s9
run $SX $L $O/pilot 8 || { echo "LEAKCHECK COULD NOT RUN $(date)"; }
if ls $O/pilot/$L/checkpoint-8 >/dev/null 2>&1; then
  python tools/export_base.py --ckpt $O/pilot/$L/checkpoint-8 --compare --report $O/leakcheck/$L.json > $O/logs/leakcheck_compare.log 2>&1
  grep -q '"base_bit_identical_to_ref": true' $O/leakcheck/$L.json && echo "LEAKCHECK PASS $(date)" || { echo "LEAK FOUND - QUEUE STOPPED $(date)"; exit 1; }
fi
for s in 15 16; do run $SW cdhf100_fullretain_noroute_blr3e-6_s$s $O/control 200; done
bash tools/eval_fullretain.sh $O/control final > $O/logs/eval_final_control2.log 2>&1; echo "done control evals $(date)"
mkdir -p $O/extra
for s in 15 16; do run $SW cdhf100_fullretain_blr1e-5_s$s $O/extra 200; done
bash tools/eval_fullretain.sh $O/extra final > $O/logs/eval_final_extra1.log 2>&1; echo "done 1e-5 evals $(date)"
for s in 15 16; do run $SW cdhf100_fullretain_blr1e-6_s$s $O/extra 200; done
bash tools/eval_fullretain.sh $O/extra final > $O/logs/eval_final_extra2.log 2>&1; echo "done 1e-6 evals $(date)"
echo "STAGE4 COMPLETE $(date)"
