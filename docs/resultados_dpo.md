# Resultados do SFT e do DPO

Registro de 28/12/2026, atualizado em 29/12/2026. Compara o LFM2-2.6B original com três versões treinadas e explica por que o projeto parou na v2.

## Resumo

- O **SFT (LoRA A)** trouxe o maior ganho: a acurácia foi de 45,0% para 70,7%.
- O **DPO** reduziu as tool calls indevidas de 29% para 10-11,5%, mas o modelo passou a chamar menos quando devia: de 81% para 70-73%.
- A **v2 empata com a v1**. Os pares criados para corrigir o excesso de perguntas não resolveram o problema.
- O resultado da v2 **se confirmou em 300 perguntas inéditas**: 73,0% de acurácia e 11,0% de tool call indevida.
- O excesso de perguntas **veio do DPO**: no ToolACE, o LoRA A chama em 295 de 300 perguntas, e a v2, em 269. Ele não aparece no estilo do treino, então falta **generalizar**.
- O MMLU e o IFEval **não mostram perda** de capacidade geral na v2.

## 1. Versões

| Versão | Treino | Adapter |
|---|---|---|
| Original | Nenhum | – |
| LoRA A | SFT, 6.000 exemplos | `outputs/lora_a/final` |
| DPO v1 | LoRA A + DPO, 1.620 pares | `outputs/lora_a_dpo/final` (passo 150 de 204) |
| DPO v2 | LoRA A + DPO, 1.926 pares | `outputs/lora_a_dpo_v2/final` (passo 100 de 242) |

As duas versões do DPO partem do LoRA A e usam os mesmos hiperparâmetros. A v2 tem todos os pares da v1 e mais 306 do grupo `ask_given`, em que a resposta ruim pede um dado já informado.

`outputs/` não vai para o Git, então os adapters precisam de uma cópia em outro lugar.

## 2. When2Call

300 perguntas (100 por classe, seed 42), as mesmas para todas as versões. Geração determinística.

| Métrica | Original | LoRA A | DPO v1 | DPO v2 |
|---|---|---|---|---|
| Acurácia | 45,0% | 70,7% | **75,3%** | 75,0% |
| Macro F1 | 0,370 | 0,711 | **0,755** | 0,752 |
| Tool call indevida (menor é melhor) | 73% | 29% | **10%** | 11,5% |
| Acerto em `tool_call` | **92%** | 81% | 70% | 73% |
| Acerto em `request_for_info` | 0% | 59% | **81%** | 78% |
| Acerto em `cannot_answer` | 43% | 72% | **75%** | 74% |

Dados em `results/runs/`: `lfm2_original_n100`, `lora_a_n100`, `lora_a_dpo_n100` e `lora_a_dpo_v2_n100`.

### Comparação pergunta a pergunta

"Ganhou" é o número de perguntas que só a primeira versão acertou, e "perdeu", as que só a segunda acertou. O p vem do teste de McNemar exato.

| Comparação | Ganhou | Perdeu | p |
|---|---|---|---|
| DPO v1 contra LoRA A | 30 | 16 | 0,054 |
| DPO v2 contra LoRA A | 25 | 12 | 0,047 |
| DPO v2 contra DPO v1 | 4 | 5 | 1,0 |

O ganho de acurácia do DPO é provável, mas está no limite. Já a mudança por classe é clara: na v2, `request_for_info` teve 19 ganhos e nenhuma perda, e `tool_call`, 2 ganhos e 10 perdas (p = 0,039).

### Confirmação com perguntas inéditas

A v2 rodou uma única vez com `--fresh`, em 300 perguntas que não orientaram nenhuma decisão.

| Métrica | Perguntas antigas | Perguntas inéditas |
|---|---|---|
| Acurácia | 75,0% | **73,0%** |
| Macro F1 | 0,752 | 0,732 |
| Tool call indevida (menor é melhor) | 11,5% | 11,0% |
| Acerto em `tool_call` | 73% | 71% |
| Acerto em `request_for_info` | 78% | 76% |
| Acerto em `cannot_answer` | 74% | 72% |

A queda de 2 pontos cabe na variação da amostra. **O número a divulgar é 73%.** Dados em `results/runs/lora_a_dpo_v2_fresh_n100`.

### Avaliação oficial, em múltipla escolha

Tarefa da NVIDIA no lm-evaluation-harness, adaptada ao formato do LFM2, com as 300 perguntas antigas.

| Métrica | Original | DPO v2 |
|---|---|---|
| Acurácia | 44,3% | **81,0%** |
| Acurácia normalizada pelo tamanho | 48,0% | **80,0%** |
| Tool call indevida (menor é melhor) | 63% | **16,5%** |
| Acerto em `tool_call` | **96%** | 89% |
| Acerto em `request_for_info` | 29% | **70%** |
| Acerto em `cannot_answer` | 8% | **84%** |

As três últimas linhas e a tool call indevida usam a acurácia sem normalização. A comparação com outros modelos está em [Comparação com modelos maiores](comparacao_modelos_maiores.md).

## 3. Métricas do treino do DPO

Valores de validação do checkpoint escolhido, o de menor loss.

| | DPO v1 | DPO v2 |
|---|---|---|
| Loss | 0,0474 | 0,0565 |
| `accuracies` | 97,8% | 97,8% |
| `margins` | 5,81 | 5,29 |
| `rewards/chosen` | -0,69 | -0,84 |
| Tempo na T4 | 115 min | 161 min |

As colunas não são comparáveis entre si, porque a v2 usa outra validação (221 pares, contra 180). A accuracy alta não se refletiu no When2Call: essas métricas não bastam para escolher um modelo.

## 4. O excesso de perguntas

Na v1, o modelo passou a pedir dados que o usuário já tinha informado, como o horário em *"set an alarm for 11 PM"*.

**Causa suposta:** nos pares da v1, perguntar era a resposta boa 540 vezes e a ruim só 148.

**Tentativa:** a v2 levou esse segundo número para 454. O efeito foi pequeno: as 27 chamadas que a v2 perdeu também foram perdidas pela v1, e 17 delas já eram perdidas pelo LoRA A.

**Teste de generalização:** as 60 perguntas `tool_call` da validação do DPO, que não entraram no treino.

| Acerto ao chamar | LoRA A | DPO v2 |
|---|---|---|
| Validação do DPO, estilo do treino | 59 de 60 | 56 de 60 |
| Destas, com um dado obrigatório já na pergunta | 41 de 41 | 41 de 41 |
| When2Call | 81 de 100 | 73 de 100 |

No estilo do treino, o erro quase não aparece. Os pares `ask_given` corrigiam algo que o LoRA A já acertava ali. Dados em `results/dpo_val_tool_call/`.

**Teste fora do When2Call:** o ToolACE, em que toda pergunta pede uma chamada. São 300 perguntas, 100 por nível.

| ToolACE | LoRA A | DPO v2 | p |
|---|---|---|---|
| Chamou alguma tool | **295** | 269 | < 0,001 |
| Tools certas | **251** | 229 | < 0,001 |
| Argumentos certos | **75,2%** | 70,5% | – |
| Resposta totalmente certa | 191 | 180 | 0,061 |

- **Origem:** a v2 deixou de chamar em 31 perguntas e, em 29 delas, fez uma pergunta. O LoRA A fez isso em 3. O excesso, portanto, veio do DPO, não do SFT.
- **Qualidade da chamada:** nas 268 perguntas em que os dois chamam, o LoRA A acerta tudo em 182, e a v2, em 179. O DPO mudou **quando** o modelo chama, não **como**.
- **Contra o original:** nas 60 perguntas em comum, as respostas totalmente certas foram 34 no original, 38 no LoRA A e 37 na v2. As diferenças não são significativas.

Alguns pedidos da v2 são erros claros, como perguntar o modelo do carro em *"Toyota Camry 2018"*. Outros são discutíveis, como perguntar o tamanho de um Sudoku.

Dados em `results/runs/`: `lfm2_original_n20`, `lora_a_toolace_n100` e `lora_a_dpo_v2_toolace_n100`.

## 5. Capacidade geral

| Teste | Original | DPO v2 | p |
|---|---|---|---|
| MMLU, 10 perguntas por matéria (570) | 64,2% | 64,9% | 0,42 |
| IFEval, critério estrito (100) | 71% | 74% | 0,51 |

Não há sinal de perda. As amostras descartam uma queda grande, mas não uma pequena, e não servem para comparar com números publicados. Dados em `results/lm_eval/`, gerados por `scripts/run_lm_eval.sh`.

## 6. Limitações

- **Múltipla escolha só nas perguntas antigas:** os 81,0% podem estar otimistas. A confirmação com `--fresh` foi feita apenas na geração livre e só na v2.
- **Testes incompletos por versão:** a v1 não passou pelo ToolACE, e o LoRA A não passou pelo MMLU, pelo IFEval nem pela múltipla escolha.
- **Pares ruins no treino:** em alguns pares `tool_call`, a chamada "boa" inventa um ID ou link que o usuário não informou.
- **Recusas pouco realistas:** nos pares `cannot_answer`, a tool da resposta ruim nunca existe na lista.
- **Gabarito discutível:** alguns casos aceitam mais de uma decisão, então 100% não é uma meta realista.

## 7. Decisão

**Parar na v2, sem treinar uma v3 por enquanto.** A escolha depende do custo de cada erro:

| Situação | Versão |
|---|---|
| Uma chamada indevida custa caro (pagar, apagar, enviar) | **DPO v2** |
| Perder uma chamada é pior do que chamar à toa | **LoRA A** |

Se o projeto for retomado:

1. Treinar a v3 com pares em outros estilos, em que a resposta ruim pede um dado já informado. As perguntas do `toolace_test` não podem entrar no treino.
2. Retirar os pares que inventam valores.
3. Rodar todos os testes no LoRA A e na v3.
4. Confirmar a v3 com perguntas novas: as do `--fresh` com `--n 100` já foram usadas.

## 8. Aprendizados

### Treino

1. **Um modelo pequeno aprende bem uma decisão específica.** O SFT, com 6.000 exemplos, deu o maior salto do projeto: de 45,0% para 70,7%.
2. **O DPO muda o equilíbrio, não só melhora.** As chamadas indevidas caíram, mas o modelo passou a chamar menos quando devia. O ToolACE confirmou que isso veio do DPO. A causa provável é o desequilíbrio dos pares.
3. **Mais dados do mesmo estilo não ensinam a generalizar.** Os 306 pares da v2 treinavam algo que o LoRA A já acertava naquele estilo.

### Avaliação

4. **Métrica de treino não escolhe modelo.** O DPO teve 97,8% de accuracy na validação e cerca de 75% no When2Call.
5. **Um benchmark só pode esconder defeitos.** O excesso de perguntas quase não aparece na múltipla escolha oficial do When2Call, mas aparece quando o modelo escreve a resposta, como no ToolACE.
6. **É preciso olhar os erros por classe e ler as respostas.** A acurácia geral não mostra que o modelo pediu o modelo do carro em "Toyota Camry 2018".
7. **Comparar pergunta a pergunta evita conclusões falsas.** Com 300 exemplos, uma diferença de 4 ou 5 pontos pode ser ruído.
8. **O teste final deve ficar intocado desde o início.** As 300 perguntas do When2Call orientaram a v2 e deixaram de servir como confirmação.

### O que fazer diferente

- Rodar todos os testes no original e em cada versão antes de treinar a próxima.
- Verificar os pares antes do DPO: equilíbrio entre as classes, variedade de estilo e chamadas "boas" que inventam valores.
