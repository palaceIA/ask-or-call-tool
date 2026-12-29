# Comparação com modelos maiores no When2Call

Registro de 29/12/2026. Compara a DPO v2 (LFM2-2.6B) com os modelos avaliados no artigo do When2Call.

## Resumo

- 13 modelos abertos maiores que o nosso, sem treino no When2Call, acertam em média **48,0%**. A DPO v2 acerta **80,0%** na mesma métrica.
- O tamanho quase não ajuda nesta tarefa: o Qwen 2.5 de 72B (49,2%) não supera o de 7B (50,9%).
- A referência mais justa é o Minitron 8B treinado no When2Call, com **70,0%**.

## 1. Acurácia normalizada

Múltipla escolha por log-probabilidade, normalizada pelo tamanho da resposta.

| Modelo | Acurácia |
|---|---|
| Qwen 2.5 14B | 53,3% |
| Qwen 2.5 7B | 50,9% |
| Qwen 2.5 32B | 49,6% |
| Qwen 2.5 72B | 49,2% |
| Minitron 8B (SFT de base) | 49,1% |
| Qwen 2.5 3B | 48,9% |
| xLAM 8x22B | 48,3% |
| Minitron 4B (SFT de base) | 47,8% |
| xLAM 8x7B | 47,3% |
| Llama 3.2 3B | 46,5% |
| Llama 3.1 70B | 46,1% |
| Llama 3.1 8B | 44,2% |
| xLAM 7B | 42,7% |
| **Média dos 13** | **48,0%** |
| Minitron 4B treinado no When2Call (RPO) | 69,1% |
| Minitron 8B treinado no When2Call (RPO) | 70,0% |
| LFM2-2.6B original (nosso teste) | 48,0% |
| **DPO v2 (nosso teste)** | **80,0%** |

## 2. Chamada e negação

O artigo só traz a matriz de confusão de alguns modelos. As porcentagens abaixo foram calculadas a partir delas.

| Modelo | Chama quando deve | Pergunta quando falta dado | Recusa quando não dá | Chamada indevida (menor é melhor) |
|---|---|---|---|---|
| Llama 3.1 70B | 99% | 4% | 4% | 87% |
| Qwen 2.5 72B | 86% | 64% | 4% | 36% |
| Qwen 2.5 7B | 83% | 60% | 6% | 37% |
| xLAM 7B | 58% | 60% | 13% | 27% |
| Minitron 8B (SFT de base) | 97% | 27% | 17% | 54% |
| **Média dos 5** | **85%** | **43%** | **9%** | **48%** |
| Minitron 8B treinado no When2Call (RPO) | 77% | 64% | 66% | 15% |
| LFM2-2.6B original (nosso teste) | 96% | 29% | 8% | 63% |
| **DPO v2 (nosso teste)** | **89%** | **70%** | **84%** | **16,5%** |

Os nossos valores usam a acurácia sem normalização, em que a DPO v2 faz 81,0%.

Recusar é o ponto fraco dos modelos sem treino e foi onde o nosso mais ganhou.

## 3. Modelos fechados

| Modelo | Acurácia |
|---|---|
| GPT-4-Turbo | 64,3% |
| GPT-4o | 61,3% |
| GPT-4o-mini | 54,2% |
| **Média** | **59,9%** |

Aqui o modelo escreve a resposta e outro modelo a classifica. A DPO v2 faz 75,0% na geração livre, mas com o classificador por regras do `evaluate.py`. A comparação é só aproximada.

## 4. Limitações

- **Amostras diferentes:** usamos 300 perguntas, 100 por classe. O artigo usa 3.652 na múltipla escolha, com outra proporção entre as classes.
- **Resultado possivelmente otimista:** as nossas 300 perguntas orientaram o desenho da v2. Na geração livre, 300 perguntas inéditas deram 73,0%, contra 75,0% nas antigas. A múltipla escolha não foi repetida com elas.
- **Vantagem de treino:** os modelos das médias nunca viram os dados do When2Call.
- **Escopo:** o resultado vale para a decisão de chamar, perguntar ou recusar, não para a capacidade geral.
- **Época:** os modelos comparados são de 2024.

## Fontes

- [When2Call: When (not) to Call Tools](https://arxiv.org/abs/2504.18851): tabelas 4, 12, 13 a 17 e 19. As médias são cálculo nosso.
- Nossos resultados: `results/lm_eval/when2call_original` e `results/lm_eval/when2call_dpo_v2`.
