# ask-or-call

Fine-tuning do LFM2-2.6B para decidir quando **chamar uma tool**, **perguntar** ou **recusar**.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `settings.py` | Modelos, dados, LoRA e treino |
| `src/` | Dados, formatos dos modelos, geração e métricas |
| `scripts/evaluate.py` | Avaliação única, para qualquer modelo ou LoRA |
| `notebooks/` | Preparação dos dados, treino e análises |
| `results/runs/` | Uma pasta por avaliação, com configuração, métricas e respostas |
| `results/lm_eval/` | When2Call oficial, MMLU e IFEval no lm-evaluation-harness |
| `results/dpo_val_tool_call/` | Respostas nas 60 perguntas `tool_call` da validação do DPO |
| `docs/` | Escopo, resultados e decisões |

`data/`, `models/` e `outputs/` não vão para o Git.

## Instalação

```bash
pip install -r requirements.txt
bash download.sh
```

Depois, rode `notebooks/processed.ipynb` para gerar os dados do SFT.
O `toolace_test.jsonl` é gerado por `notebooks/test_lfm2_toolace.ipynb`.

## Avaliação

```bash
python scripts/evaluate.py --model lfm2
python scripts/evaluate.py --model llama --suite when2call

python scripts/evaluate.py \
  --model lfm2 \
  --adapter outputs/lora_a/final
```

Para a confirmação final, `--fresh` usa só perguntas que ainda não
influenciaram o treino. Rode **uma vez** por modelo, com o mesmo `--n`:

```bash
python scripts/evaluate.py \
  --model lfm2 \
  --adapter outputs/lora_a/final \
  --suite when2call --n 100 --fresh
```

| Suite | Mede |
|---|---|
| `when2call` | **Quando** chamar, perguntar ou recusar |
| `toolace` | Se a tool e os **parâmetros** estão certos |

Para o When2Call oficial, o MMLU e o IFEval, use um ambiente separado:

```bash
python -m venv --system-site-packages .venv-eval
.venv-eval/bin/pip install "lm-eval[hf,ifeval]==0.4.13"
./scripts/run_lm_eval.sh
```

## Documentação

- [Escopo e avaliação](docs/escopo_e_avaliacao.md)
- [LFM2 e Llama](docs/comparacao_modelos.md)
- [Resultados do SFT e do DPO](docs/resultados_dpo.md)
- [Comparação com modelos maiores](docs/comparacao_modelos_maiores.md)

## Créditos

Os arquivos em `results/` incluem perguntas e gabaritos destes datasets:

- [When2Call](https://huggingface.co/datasets/nvidia/When2Call), da NVIDIA (CC BY 4.0)
- [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE), da Team-ACE (Apache 2.0)

Os modelos seguem as próprias licenças e não são distribuídos aqui.
