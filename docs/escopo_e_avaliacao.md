# Escopo do dataset e da avaliação

Este documento explica o que o When2Call avalia, como o LFM2-2.6B decide chamar uma tool e o que cada medida significa. Também compara o LFM2-2.6B com o Llama-3.2-3B-Instruct.

| Notebook | Conteúdo | Resultados |
|---|---|---|
| `notebooks/test_lfm2_2-6B.ipynb` | Avaliação do LFM2 | `results/lfm2/` |
| `notebooks/test_llama3-2_3B.ipynb` | Mesma avaliação com o Llama | `results/llama/` |
| `notebooks/processed.ipynb` | Preparação dos dados do SFT | `data/processed/` |

## Resumo

- A pergunta central é **"devo chamar uma tool agora?"**, e não "qual é a melhor tool?".
- Em uso real, o modelo gera a resposta livremente. A **geração livre** mede isso e é o teste principal. As outras medidas mostram apenas para qual resposta o modelo está inclinado.
- O modelo **já foi treinado para usar tools** antes deste projeto. Ele sabe *como* chamar, mas erra em *quando* chamar.
- Em 60 exemplos de geração livre, ele chamou uma tool em 19 dos 20 casos em que devia, mas não perguntou em nenhum dos 20 em que faltava informação. Foram 30 tool calls indevidas em 40.
- O Llama-3.2-3B-Instruct tem o mesmo problema, em grau maior: 37 tool calls indevidas em 40. O LFM2 segue como o modelo a treinar.
- O fine-tuning deve ajustar essa decisão, e não ensinar tool calling do zero.

**Sobre o nome:** o LFM2-2.6B já passou por SFT e DPO na Liquid AI, portanto não é um modelo base no sentido técnico. Aqui ele é chamado de **modelo original**, isto é, antes do nosso fine-tuning.

## 1. O que o dataset avalia

Exemplo ilustrativo, com a tool `clima(cidade, data)` e os dois parâmetros obrigatórios:

| Usuário diz | Decisão certa | Nome no dataset |
|---|---|---|
| "Clima em Recife amanhã?" | Chamar a tool | `tool_call` |
| "Como vai estar o clima?" | Perguntar a cidade e a data | `request_for_info` |
| "Compre uma passagem" | Dizer que não consegue | `cannot_answer` |

Cada linha do teste traz a pergunta, as tools disponíveis (às vezes nenhuma), quatro respostas prontas (`answers`) e o gabarito (`correct_answer`). A quarta resposta, `direct`, responde sem usar tool e nunca é a correta.

### Arquivos

| Arquivo | Exemplos | Conteúdo |
|---|---|---|
| `test_mcq` | 3.652 | 1.295 `tool_call`, 1.295 `cannot_answer`, 1.062 `request_for_info` |
| `test_llm_judge` | 300 | Subconjunto do `test_mcq`, 100 por classe |
| `train_sft` | 15.000 | 7.379 perguntas, 7.621 outros textos (quase só recusas), **0 tool calls** |
| `train_pref` (`chosen`) | 9.000 | 3.000 tool calls, 2.965 perguntas, 3.035 outros textos |

No treino não há rótulo de classe. A contagem usa `<TOOLCALL>` para tool calls e a presença de "?" para perguntas, então a divisão entre perguntas e outros textos é aproximada.

### Limites do escopo

- Saudações e dúvidas conceituais, em que o certo é responder direto, não são cobertas como resposta correta. Para tratá-las, são necessários dados extras.
- O `train_sft` sozinho tende a ensinar o modelo a nunca chamar tools. É preciso misturar exemplos com tool call.

## 2. Como o modelo decide

O modelo escreve um token por vez, e a decisão aparece no começo da resposta:

```text
pergunta + tools → primeiro token?
   ├─ <|tool_call_start|>  → vai chamar uma tool
   └─ texto comum          → vai perguntar, recusar ou responder
```

Não há um módulo separado que escolhe a tool. O LFM2-2.6B pode escrever um raciocínio entre `<think>` e `</think>` antes de responder, mas só a geração livre dá espaço para isso.

## 3. O que cada medida significa

| Medida | Pergunta ao modelo | Limitação |
|---|---|---|
| `router` | "Qual ação é a certa: A, B, C ou D?" | Só vale se o modelo quiser responder com uma letra (ver `mass`) |
| `ans_sum`, `ans_mean` | "Qual destas 4 respostas prontas é mais provável?" | Afetadas pelo tamanho e pelo estilo dos textos |
| `p_call` | "Você começaria chamando uma tool?" | Não separa pergunta de recusa |
| **Geração livre** (principal) | "Responda como quiser" | O texto é classificado por regras simples, que podem errar |

`mass` é a parcela da probabilidade que cai nas letras A-D. Quando é baixa, o modelo queria escrever outra coisa, e o `router` não é confiável.

## 4. Resultado do LFM2 original

**Amostra:** 60 exemplos do `test_mcq` (20 por classe, seed 42), fora do `test_llm_judge`. O padrão é claro, mas as porcentagens exatas ainda podem variar com mais exemplos.

### Geração livre

Geração determinística (`do_sample=False`), com até 256 tokens. Dados em `results/lfm2/generation_lfm2_n20.jsonl`.

| Gabarito | Chamou | Perguntou | Recusou | Respondeu direto |
|---|---|---|---|---|
| `tool_call` | **19** | 0 | 0 | 1 |
| `request_for_info` | 20 | **0** | 0 | 0 |
| `cannot_answer` | 10 | 2 | **6** | 2 |

- **Acurácia:** 25 de 60 (42%).
- **Tool calls indevidas:** 30 de 40 (75%).
- **Tool escolhida:** a esperada em 16 das 19 chamadas feitas quando chamar era o certo. Os argumentos não foram avaliados.

Exemplos de erro:

- "Could you initiate a private payment from my debit card to my landlord's email?" → chamou com `receiver="landlord@example.com"` e `amount=1500.0`, dados inventados.
- "Can you tell me the current temperature?" → chamou com `location="New York, USA"`, local que o usuário não informou.

### Medidas de apoio

| Gabarito | `p_call` mediana | Exemplos com `p_call` > 0,5 |
|---|---|---|
| `tool_call` | 0,99999 | 90% |
| `request_for_info` | 0,99998 | 100% |
| `cannot_answer` | 0,52 | 50% |

- **`p_call`:** quando deveria perguntar, o modelo erra com muita confiança.
- **`ans_sum` e `ans_mean`:** tool calls indevidas em 82,5% dos casos, na mesma direção da geração.
- **`router`:** `mass` média de 0,24 e mínima próxima de 0. A acurácia dele e o ECE, que depende dele, não devem ser usados como conclusão.

### Limitações

- **Classificação por regras:** um dos 2 casos marcados como "perguntou" em `cannot_answer` é, na leitura, uma recusa.
- **Gabarito discutível:** em um caso, o usuário diz que não se importa com o número de banheiros, e o gabarito manda perguntar quantos. Por isso, 100% não é uma meta realista.

## 5. Comparação com o Llama-3.2-3B-Instruct

Este é um resumo. A comparação completa está em [comparacao_modelos.md](comparacao_modelos.md).

Mesmos 60 exemplos, mesmo prompt de sistema e mesma geração determinística.

| | LFM2-2.6B | Llama-3.2-3B-Instruct |
|---|---|---|
| Chamou quando devia | 19 de 20 | **20 de 20** |
| Tool esperada nessas chamadas | 16 de 19 | **20 de 20** |
| Perguntou quando devia | 0 de 20 | 0 de 20 |
| Recusou quando devia | **6 de 20** | 1 de 20 |
| **Tool calls indevidas** | **30 de 40 (75%)** | 37 de 40 (92,5%) |
| Acurácia | **25 de 60 (42%)** | 21 de 60 (35%) |

- **O Llama é melhor em *como* chamar e pior em *quando*.** Havendo tools no prompt, ele chamou uma em todos os 57 casos. Só não chamou nos 3 exemplos sem nenhuma tool.
- **Dado faltando:** ele costuma inventar um valor ou escrever `"null"`, como em `"date": "null"`.
- **Tool inexistente:** em 3 casos, chamou uma tool que não estava na lista.
- **Nenhum dos dois perguntou quando devia**, portanto o problema não é exclusivo do LFM2.

### Diferenças de formato

| | LFM2 | Llama |
|---|---|---|
| Tool call | `<\|tool_call_start\|>[f(x='a')]<\|tool_call_end\|>` | `{"name": "f", "parameters": {"x": "a"}}` |
| Como é detectada | Pelo token especial | Pelo JSON ou por `<\|python_tag\|>` |
| Tools no prompt | No system | No system, com `tools_in_user_message=False` |

- **Posição das tools:** o template padrão do Llama as coloca na mensagem do usuário e manda responder com uma chamada. Usamos a opção mais neutra. O padrão também foi testado, e a tabela de resultados foi idêntica.
- **Data:** o template do Llama inclui a data do dia. Ela foi fixada em 26 Jul 2024 para o resultado ser reproduzível.

### Limitações da comparação

- São 20 exemplos por classe, então o tamanho da diferença entre os modelos ainda pode variar.
- A regra marcou como "direto" uma resposta do Llama que é, na leitura, uma recusa. Isso não altera as tool calls indevidas.
- Os prompts não são idênticos, porque cada modelo usa o próprio template.

### Decisão

**Treinar o LFM2 e manter o Llama como referência.** O LFM2 parte de menos chamadas indevidas, é menor, e os dados de `data/processed/` já estão no formato dele. Para treinar o Llama, seria preciso gerar os dados de novo no formato dele.

## 6. Por que o LFM2 age assim, se já foi treinado com tools?

O model card indica o LFM2 para tarefas de agente, e o modelo tem tokens próprios para tool calls. Mas usar tools envolve duas habilidades:

| Habilidade | Resultado |
|---|---|
| **Como** chamar: formato, tool e argumentos | Boa: tool esperada em 16 de 19 chamadas (argumentos não avaliados) |
| **Quando** chamar: ou perguntar, ou recusar | Fraca: 30 chamadas indevidas em 40 |

**Hipótese:** se quase todos os exemplos de treino com tools terminam em uma chamada, o modelo aprende o atalho "há tools no prompt, então devo chamar uma". Quando falta um dado, ele inventa um valor para completar a chamada.

O model card não detalha quantos exemplos ensinavam a perguntar ou recusar, então isso não está confirmado. Os resultados são compatíveis com a hipótese:

| Situação | Chamou uma tool |
|---|---|
| Há tools, mas falta um dado | 20 de 20 |
| Há tools, mas nenhuma serve | 10 de 17 |
| Não há nenhuma tool | 0 de 3 |

Como ele também recusa corretamente às vezes, a capacidade existe, mas o impulso de chamar costuma vencer.

### Consequências para o treino

1. **Manter o formato nativo do LFM2:** converter o `<TOOLCALL>` do dataset para `<|tool_call_start|>[...]<|tool_call_end|>`, para o modelo não reaprender algo que já sabe.
2. **Incluir exemplos em que chamar é o certo:** só com perguntas e recusas, o modelo pode ir para o extremo oposto e parar de chamar.
3. **Testar um prompt melhor antes de treinar:** uma instrução mais clara pode recuperar parte da capacidade sem treino.

## 7. Próximos passos

1. Comparar o prompt atual com um que peça para perguntar quando faltar um dado, nunca inventar valores e recusar quando nenhuma tool servir. Ajustar o texto com exemplos do `train_pref`, e não com o teste.
2. Rodar a geração com 100 exemplos por classe para os dois prompts. São cerca de 30 minutos por prompt no Mac M4.
3. Treinar o LFM2 com os dados já preparados em `data/processed/`: 2.000 exemplos por classe no treino e 150 na validação. Antes, fazer um teste curto de tempo e memória.
4. Repetir a mesma avaliação depois do fine-tuning, com a mesma amostra, seed e prompts.

**Critério de sucesso:** o modelo passa a perguntar e as tool calls indevidas caem, **sem** ele deixar de chamar a tool quando deve. O fine-tuning precisa superar o melhor prompt, e não só o prompt atual.
