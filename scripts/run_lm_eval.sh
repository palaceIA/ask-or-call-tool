#!/bin/bash
# Roda o lm-eval no modelo original e no DPO v2, um modelo por vez.
# Precisa do ambiente .venv-eval, com lm-eval[hf,ifeval]==0.4.13.
#
# IFEval e MMLU usam só parte das perguntas (--limit): servem para comparar
# as duas versões, não para comparar com números publicados.
set -uo pipefail
cd "$(dirname "$0")/.."

BASE="pretrained=models/LFM2-2.6B,dtype=float16"
DPO="$BASE,peft=outputs/lora_a_dpo_v2/final"
OUT=results/lm_eval
failed=0

run() {
  local name=$1 args=$2
  shift 2

  if [ -d "$OUT/$name" ]; then
    echo "== $name já existe, pulando"
    return
  fi

  echo "== $name: início $(date +%H:%M)"
  mkdir -p "$OUT/logs"

  # batch 1: o preenchimento de lotes pode mudar as respostas
  if .venv-eval/bin/lm_eval run --model hf --model_args "$args" \
    --device mps --batch_size 1 --seed 42 --log_samples \
    --output_path "$OUT/$name" "$@" > "$OUT/logs/$name.log" 2>&1
  then
    grep '^|' "$OUT/logs/$name.log"
  else
    echo "== $name FALHOU"
    tail -15 "$OUT/logs/$name.log"
    failed=1
  fi
}

for version in original dpo_v2; do
  [ "$version" = original ] && args=$BASE || args=$DPO

  run "when2call_$version" "$args" \
    --tasks when2call_lfm2 --include_path scripts/lm_eval_tasks
  run "mmlu_$version" "$args" --tasks mmlu --limit 10
  run "ifeval_$version" "$args" \
    --tasks ifeval --limit 100 --apply_chat_template
done

exit $failed
