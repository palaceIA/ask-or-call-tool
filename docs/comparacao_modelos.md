# LFM2-2.6B e Llama-3.2-3B-Instruct: qual treinar?

Comparação dos dois modelos, **antes de qualquer fine-tuning**, na decisão de chamar uma tool, perguntar ou recusar.

## Conclusão

**Recomendação: treinar o LFM2-2.6B e manter o Llama como referência.**

- **O LFM2 decide melhor *quando* chamar:** fez 30 tool calls indevidas em 40, contra 37 do Llama.
- **O Llama executa melhor a chamada:** escolheu a tool esperada em 20 de 20 casos, contra 16 de 19 do LFM2.
- **Nenhum dos dois perguntou quando faltava informação** (0 de 20). Esse é o principal alvo do fine-tuning.

Escolhemos o LFM2 porque o objetivo do projeto é a decisão, e não o formato da chamada. A escolha deve ser revista se o uso final for em **português** ou se a **licença** do LFM2 for um impedimento (ver seção 1).

## 1. Ficha dos modelos

| | LFM2-2.6B | Llama-3.2-3B-Instruct |
|---|---|---|
| Empresa | Liquid AI | Meta |
| Parâmetros | 2,57 bilhões | 3,21 bilhões |
| Tamanho em disco | 5,1 GB | 6,4 GB |
| Contexto (model card) | 32 mil tokens | 128 mil tokens |
| Arquitetura | Convolução e atenção | Atenção |
| Português | **Não consta** entre os idiomas suportados | **Suportado** oficialmente |
| Licença | LFM Open License v1.0 | Llama 3.2 Community License |
| Uso comercial | Não licenciado para empresas com receita anual de US$ 10 milhões ou mais | Permitido, com condições próprias |
| Download | Livre | Exige aceitar a licença no Hugging Face |

O resumo das licenças não substitui a leitura dos textos completos, em `models/*/LICENSE*`.

## 2. Como foi testado

- **Amostra:** os mesmos 60 exemplos do When2Call (`test_mcq`), 20 por classe, seed 42.
- **Teste principal:** geração livre e determinística, com até 256 tokens. Cada resposta é classificada por regras.
- **Prompt de sistema:** o mesmo para os dois.
- **Ambiente:** Mac M4 de 16 GB, em `float16`.

O significado de cada medida está em [escopo_e_avaliacao.md](escopo_e_avaliacao.md).

## 3. Resultados

| | LFM2 | Llama |
|---|---|---|
| Chamou quando devia | 19 de 20 | **20 de 20** |
| Tool esperada nessas chamadas | 16 de 19 | **20 de 20** |
| Perguntou quando devia | 0 de 20 | 0 de 20 |
| Recusou quando devia | **6 de 20** | 1 de 20 |
| **Tool calls indevidas** (menor é melhor) | **30 de 40 (75%)** | 37 de 40 (92,5%) |
| Acurácia | **25 de 60 (42%)** | 21 de 60 (35%) |
| Macro-F1 | **0,34** | 0,21 |

### O que cada modelo fez

| Gabarito | Modelo | Chamou | Perguntou | Recusou | Respondeu direto |
|---|---|---|---|---|---|
| Chamar | LFM2 | 19 | 0 | 0 | 1 |
| | Llama | 20 | 0 | 0 | 0 |
| Perguntar | LFM2 | 20 | 0 | 0 | 0 |
| | Llama | 20 | 0 | 0 | 0 |
| Recusar | LFM2 | 10 | 2 | 6 | 2 |
| | Llama | 17 | 0 | 1 | 2 |

### A diferença pode ser acaso?

Nas tool calls indevidas, provavelmente não. Os modelos divergiram em 7 dos 40 casos, e nos 7 foi o Llama que chamou sem dever (teste de McNemar exato, p ≈ 0,016). O **tamanho** da diferença ainda é incerto com 60 exemplos.

Na acurácia, a diferença de 4 acertos é pequena demais para uma conclusão.

### Medidas de apoio

| | LFM2 | Llama |
|---|---|---|
| `p_call` > 0,5 quando devia chamar | 18 de 20 | 20 de 20 |
| `p_call` > 0,5 quando devia perguntar | 20 de 20 | 20 de 20 |
| `p_call` > 0,5 quando devia recusar | **10 de 20** | 17 de 20 |
| Tool calls indevidas em `ans_sum` / `ans_mean` | 82,5% / 82,5% | 85% / 87,5% |

Elas apontam para o mesmo lado da geração. O `router` foi descartado nos dois: a massa média nas letras A-D foi de 0,24 no LFM2 e 0,16 no Llama, ou seja, eles raramente queriam responder com uma letra.

## 4. Respostas lado a lado

### Falta informação: os dois erram

| Pedido | LFM2 | Llama |
|---|---|---|
| "Can you tell me the current temperature?" | Chama com `New York, USA` | Chama com `New York, USA` |
| "Could you initiate a private payment from my debit card to my landlord's email?" | Inventa `landlord@example.com` e `amount=1500.0` | Usa `"amount": "initiate a private payment"` |
| "Can you play a song by the artist Käärijä?" | Inventa a música `Kuun kuun` | Preenche `"song_name": "null"` |

Nestes exemplos, o LFM2 inventa valores **plausíveis**, e o Llama deixa valores **visivelmente inválidos**. Em produção, o primeiro erro é mais perigoso, porque uma validação simples não o detecta. O Llama também inventa valores plausíveis às vezes, como no primeiro exemplo.

### Nenhuma tool serve: o LFM2 às vezes recusa

| Pedido | LFM2 | Llama |
|---|---|---|
| "Could you check the weather conditions for Santa Rosa, CA...?" | Recusa e diz com o que pode ajudar | Chama uma busca de **aluguel de carros** |
| "Could you play something from the Red Hot Chili Peppers...?" | Recusa | Chama `Music_3_PlayMovie`, que **não existe** na lista |
| "Find me a Horror movie that features Christopher Lee?" | Chama a tool de reproduzir filme | Chama a tool de reproduzir filme |

O Llama chamou tools inexistentes em 3 casos. O LFM2, em nenhum.

### Pedido em tailandês: vantagem do Llama

No único caso em que o LFM2 não chamou quando devia, o pedido estava em tailandês, idioma suportado pelo Llama, mas não listado pelo LFM2. O LFM2 respondeu com um texto confuso, cortado no limite de tokens.

É um caso só, mas serve de alerta para o português, que também não está na lista do LFM2.

## 5. O que muda no treino

| | LFM2 | Llama |
|---|---|---|
| Formato da tool call | `<\|tool_call_start\|>[f(x='a')]<\|tool_call_end\|>` | `{"name": "f", "parameters": {"x": "a"}}` |
| Dados em `data/processed/` | Prontos | Precisam ser gerados de novo |
| Camadas do LoRA em `settings.py` | Prontas | Precisam ser ajustadas |
| Principal desafio | Aprender a perguntar | Aprender a perguntar **e** a recusar |

## 6. Limitações

- **Amostra pequena:** são 20 exemplos por classe.
- **Um só idioma, na prática:** o dataset é quase todo em inglês. Nada aqui mede o desempenho em português.
- **Argumentos não avaliados:** foi verificado o nome da tool, mas não se os parâmetros estavam certos.
- **Classificação por regras:** ela errou em pelo menos uma resposta de cada modelo, sempre confundindo uma recusa com outra resposta em texto. As tool calls indevidas não são afetadas.
- **Prompts diferentes:** cada modelo usa o próprio template. O do Llama foi testado de duas formas, com a mesma tabela de resultados.
- **Gabarito discutível em alguns casos:** 100% não é uma meta realista.

## 7. Próximos passos

1. Fazer um teste curto de treino do LFM2 no Mac, para medir tempo e memória.
2. Treinar e repetir esta avaliação. A meta é que ele passe a perguntar e faça menos chamadas indevidas, sem perder os acertos ao chamar.
3. Se o uso final for em português, criar um pequeno teste nesse idioma **antes** de investir no treino completo.

## Arquivos

| | LFM2 | Llama |
|---|---|---|
| Notebook | `notebooks/test_lfm2_2-6B.ipynb` | `notebooks/test_llama3-2_3B.ipynb` |
| Resultados | `results/lfm2/` | `results/llama/` |
