#!/usr/bin/env bash
# Stage 6 (after stage 5): LoRA GRAFT (LoRA RETAIN + LoRA FORGET, rank 8), pilot then 3 seeds + final evals.
cd "$(dirname "$0")/.." && source env.sh
O=/workspace/GRAFT/output; SX=sweeps/countdown_hf100_lora_graft.py
until grep -q "STAGE5 COMPLETE" $O/logs/queue_stage5.log 2>/dev/null; do sleep 60; done
mkdir -p $O/lora_pilot $O/lora
if [ ! -f $O/lora_pilot/PILOT_OK ]; then
  [ -d $O/lora_pilot/pilot_lora_r8_s9 ] && mv $O/lora_pilot/pilot_lora_r8_s9 $O/failed_pilot_lora_r8_s9_$(date +%s)
  python -u run_one.py --sweep $SX --run_name pilot_lora_r8_s9 --out_root $O/lora_pilot > $O/logs/pilot_lora_r8_s9.log 2>&1 \
    && python tools/verify_forget_off.py --ckpt $O/lora_pilot/pilot_lora_r8_s9/checkpoint-8 --out $O/lora_pilot/forget_off.json > $O/logs/pilot_lora_forget_off.log 2>&1 \
    && python tools/local_fseval.py --sweep_dir $O/lora_pilot --n_eval 16 --scales 0.0,1.0 > $O/logs/pilot_lora_fseval.log 2>&1 \
    && touch $O/lora_pilot/PILOT_OK
  [ -f $O/lora_pilot/PILOT_OK ] || { echo "LORA PILOT FAILED $(date)"; exit 1; }
  echo "LORA PILOT OK $(date)"
fi
run() { ls "$2/$1"/checkpoint-200 >/dev/null 2>&1 && { echo "skip $1"; return; }
        for try in 1 2; do
          [ -d "$2/$1" ] && mv "$2/$1" "$O/failed_$1_$(date +%s)"
          python -u run_one.py --sweep $SX --run_name "$1" --out_root "$2" > "$O/logs/$1.try$try.log" 2>&1 && { echo "done $1 $(date)"; return; }
          echo "FAILED $1 try $try $(date)"
        done; }
for s in 9 15 16; do run cdhf100_lora_r8_gr_lccoh64_lr3_s$s $O/lora; done
bash tools/eval_fullretain.sh $O/lora final > $O/logs/eval_final_lora.log 2>&1; echo "done lora evals $(date)"
echo "STAGE6 COMPLETE $(date)"
