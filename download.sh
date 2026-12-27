#!/usr/bin/env bash
set -euo pipefail

# Configurações
MODEL_ID="${MODEL_ID:-LiquidAI/LFM2-2.6B}"
LLAMA_ID="${LLAMA_ID:-meta-llama/Llama-3.2-3B-Instruct}"  # exige aceitar a licença no Hugging Face
DATASET_ID="${DATASET_ID:-nvidia/When2Call}"
TOOLACE_ID="${TOOLACE_ID:-Team-ACE/ToolACE}"

MODEL_DIR="./models/LFM2-2.6B"
LLAMA_DIR="./models/Llama-3.2-3B-Instruct"
DATASET_DIR="./data/raw/when2call"
TOOLACE_DIR="./data/raw/toolace"

# Verifica se a CLI `hf` está disponível
if ! command -v hf >/dev/null 2>&1; then
  echo "Erro: CLI 'hf' não encontrada. Instale com: pip install -U huggingface_hub"
  exit 1
fi

mkdir -p "$MODEL_DIR" "$DATASET_DIR"

echo "==> Baixando modelo: $MODEL_ID -> $MODEL_DIR"
hf download "$MODEL_ID" \
  --repo-type model \
  --local-dir "$MODEL_DIR"

echo "==> Baixando modelo: $LLAMA_ID -> $LLAMA_DIR"
hf download "$LLAMA_ID" \
  --repo-type model \
  --exclude "original/*" \
  --local-dir "$LLAMA_DIR"

echo "==> Baixando dataset completo: $DATASET_ID -> $DATASET_DIR"
hf download "$DATASET_ID" \
  --repo-type dataset \
  --local-dir "$DATASET_DIR"

echo "==> Baixando dataset: $TOOLACE_ID -> $TOOLACE_DIR"
hf download "$TOOLACE_ID" \
  --repo-type dataset \
  --local-dir "$TOOLACE_DIR"

echo "==> Download concluído!"
echo "    Modelos: $MODEL_DIR | $LLAMA_DIR"
echo "    Datasets: $DATASET_DIR | $TOOLACE_DIR"