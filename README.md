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

| Suite | Mede |
|---|---|
| `when2call` | **Quando** chamar, perguntar ou recusar |
| `toolace` | Se a tool e os **parâmetros** estão certos |

## Documentação

- [Escopo e avaliação](docs/escopo_e_avaliacao.md)
- [LFM2 e Llama](docs/comparacao_modelos.md)

## Créditos

Os arquivos em `results/` incluem perguntas e gabaritos destes datasets:

- [When2Call](https://huggingface.co/datasets/nvidia/When2Call), da NVIDIA (CC BY 4.0)
- [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE), da Team-ACE (Apache 2.0)

Os modelos seguem as próprias licenças e não são distribuídos aqui.
