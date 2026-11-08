# Continuidade do cadastro PDM: Claude, embeddings e avaliação em português

Data da revisão: 7 de novembro de 2026.

Este documento é uma especificação de continuidade para o Claude Code no VS Code. O código de referência é `cadastro_rag_mvp`, entregue anteriormente. As configurações e schemas deste kit são propostas para implementação; o MVP atual ainda não sabe consumi-los. Nenhuma chamada ao Claude ou a um embedding neural foi executada nesta revisão.

## 1. Objetivo e decisões de arquitetura

Desenvolver a pipeline de cadastro de materiais: pedido → classificação PDM → extração e validação → busca de materiais → comparação de identidade/situação → decisão. O LLM ajuda a interpretar e planejar consultas; o motor de regras mantém a autoridade sobre identidade, obrigatoriedade, status e proposta de cadastro.

Adotar a API do Claude como LLM de execução. O Claude Code é o agente de desenvolvimento que fará as alterações no repositório; a aplicação chama o modelo por um adaptador próprio. Assumimos uma chave da API Anthropic. Credenciais de outros canais, como Bedrock, exigem outro adaptador.

Selecionar o embedding por experimento sobre pedidos do projeto. Manter BM25 como referência e comparar três candidatos locais: `BAAI/bge-m3`, `Qwen/Qwen3-Embedding-0.6B` e `intfloat/multilingual-e5-large-instruct`. `voyage-4` é uma comparação hospedada opcional, com credencial própria. A documentação da Anthropic informa que ela não oferece um modelo próprio de embeddings [S1].

Começar com orquestração explícita e limitada. Os estados, ferramentas disponíveis e condições de parada devem estar no código. Não atribuir ao modelo a capacidade de escrever no cadastro ou de escolher livremente SQL, arquivos ou endpoints.

## 2. Estado real do MVP que deve ser preservado

| Componente | Estado observado |
|---|---|
| Catálogo | 44 classes e 229 definições de atributos compiladas da PDM fornecida. |
| Referência sintética | 264 materiais: 176 ativos, 44 bloqueados e 44 obsoletos. |
| Casos | 660 pedidos, gabarito separado, 38 cenários, 8 fixtures isoladas. |
| Identidades novas reservadas | 88, ausentes da base de referência. |
| Recuperação executada | BM25, LSA local e fusão RRF. |
| Busca de materiais | 472 consultas elegíveis; Recall@1 97,99% BM25, 95,23% LSA, 97,14% híbrido; Recall@10 100% nos três. |
| Pipeline executada | Extrator de regras; ação correta em 657/660 pedidos por modo, sem exceções. |
| Testes existentes | 61 aprovados na entrega anterior. |
| Gravação | SQLite de simulação com identidade única, idempotência e proteção contra concorrência. |
| Neural/LLM | Conectores genéricos existentes, exercitados com mocks. Sem avaliação com modelos reais. |
| Persistência vetorial | Memória + NPZ/manifesto; não há serviço de banco vetorial implantado. |

Fontes desses resultados: `artifacts/evaluation.json`, `artifacts/verification.json`, `artifacts/cli_verification.json` e `data/coverage.json` do MVP. Os índices exportados não incluem o transformador LSA treinado; consultas em outro processo recriam o índice.

Os três desafios registrados na v1 são REQ-00658 (medidas de retentor em frase livre), REQ-00659 (ROLAMNTO com erro de digitação) e REQ-00660 (referência de filtro em frase livre). Preservar o relatório v1 como histórico.

### Limites do benchmark v1

A suíte inteira participou da integração; o conjunto chamado `test` não é um teste cego intocado. A divisão por ordinal concentrou os 44 bloqueados em `dev`, os 44 obsoletos em `test` e os três desafios linguísticos em `dev`. Manter os grupos por identidade, mas criar uma distribuição nova e documentada por cenário para a próxima avaliação.

Há apenas seis materiais por classe. Na pipeline, uma busca filtrada por classe com `k=10` comporta todos eles; por isso é necessário ampliar a referência com vizinhos técnicos difíceis antes de concluir sobre a qualidade da recuperação operacional. A avaliação pura global permanece útil e deve ser preservada como trilha separada.

Nos casos de obrigatório removido, o material usado pelo gerador nem sempre é o único compatível com a entrada que restou. A próxima versão deve avaliar o conjunto de candidatos compatíveis e a pergunta necessária, sem cobrar uma intenção oculta como identidade exata.

Há uma questão de anotação em REQ-00658: a frase "retentor 25MM por 45MM por 7MM" tem gabarito de reutilização, mas a ordem das dimensões dessa narrativa não foi explicitamente estabelecida pela PDM consultada. Submeter a convenção a revisão técnica. Se aprovada, representá-la como regra versionada; se não, a pendência pode ser o comportamento correto em uma v2. Não mudar a v1 silenciosamente para melhorar um percentual.

O resultado 99,55% pertence a regras locais em dados sintéticos controlados. Ele não valida o modo LLM, generalização para pedidos reais ou automação de cadastro em produção.

## 3. Bloqueios concretos encontrados na revisão

| Prioridade | Arquivo/função atual | Problema e alteração necessária |
|---|---|---|
| P0 | `extraction.py: HTTPJSONModel.call` | Usa `/chat/completions`, `response_format=json_object` e `temperature=0`. Implementar adaptador Anthropic nativo. Não basta substituir chave/base URL. |
| P0 | `extraction.py: extract_llm` | Um número literal em um trecho não comprova a associação ao atributo. Adicionar evidência de associação e regras de derivação. |
| P0 | `pipeline.py: Pipeline.process` | Uma resposta LLM pode substituir estado ambíguo por uma única classe com base em um trecho genérico. Preservar múltiplos itens e ambiguidade não resolvida. |
| P0 | `extraction.py: identify_class` | Substantivos curtos e homônimos confirmam classes erradas: LUVA de proteção pode virar conexão; TE pronome pode virar conexão. Usar contexto e evidência discriminante. |
| P0 | `scripts/evaluate.py: evaluate` | Aceita nome do backend, mas não encaminha modelo, revisão, prompts, dispositivo, dimensão ou endpoint aos índices/pipeline. Implementar configuração de experimento. |
| P1 | `retrieval.py: _SentenceTransformerBackend._encode` | `prompt=""` é enviado por padrão, podendo sobrescrever o prompt de consulta do modelo. Diferenciar ausência de override de vazio intencional. |
| P1 | `retrieval.py: Retriever.__init__` e caches do avaliador | Carrega embeddings mesmo para busca textual e cria múltiplas instâncias de modelo por índice/fixture. Separar provider, cache e índice; carregamento sob demanda. |
| P1 | `scripts/evaluate.py` | Métricas precisam distinguir ações, evidências, falso cadastro novo, reutilização incorreta e perguntas necessárias. |

Os testes em `tests_to_add/test_claude_safety_regressions.py` reproduzem falhas atuais com mocks e regras locais. São testes novos de aceitação, intencionalmente vermelhos até a correção. Não usar `expectedFailure`, não removê-los e não alterar o comportamento esperado para esconder o defeito.

## 4. Integração nativa com Claude

### Adaptador

Criar, por exemplo, `src/cadastro_rag/llm/anthropic_provider.py`, com uma interface independente do provedor. A interface deve aceitar instrução de sistema, payload estruturado, schema de saída e orçamento; deve devolver dados validados e metadados de execução. Separar resposta de negócio dos metadados de uso.

Usar o SDK oficial `anthropic` e a Messages API (`client.messages.create`), com `system` e `messages` nas posições nativas. Para JSON estruturado, a documentação atual usa `output_config.format`, `type="json_schema"` e o schema. O conteúdo precisa ser interpretado por tipo de bloco e pela razão de parada. Respostas truncadas ou recusas não viram decisões de negócio [S2, S3].

A compatibilidade OpenAI documenta limitações relevantes: `json_object` é rejeitado; `temperature=0` não é aceito por algumas gerações recentes. O adaptador nativo deve omitir parâmetros de amostragem/thinking não explicitamente suportados pelo modelo escolhido. Não usar uma receita universal copiada de outro provedor [S4].

Configurar `ANTHROPIC_API_KEY` apenas no ambiente local, e um ID de modelo em `CLAUDE_MODEL`. Consultar os modelos e capacidades disponíveis na conta antes de escolher o ID; registrar o ID solicitado e o retornado. Começar com um Sonnet disponível como candidato e comparar um Haiku somente após estabelecer qualidade. Não pressupor que o modelo mais caro ou mais recente vence a tarefa [S5].

Implementar timeout, limite de chamadas por pedido, controle de concorrência e retentativas limitadas para falhas transitórias. Evitar retentativa duplicada entre SDK e aplicação. Erro de credencial/schema é falha de execução; não é evidência de que o material é novo. Registrar `stop_reason`, uso de tokens, latência, ID da chamada quando disponível, versão do SDK/modelo/prompt e erro sanitizado.

O arquivo `config/env.example` contém somente nomes e placeholders. Não registrar chaves em logs, artefatos de benchmark ou Git. Um `.env` não é carregado automaticamente pelo Python: o agente deve implementar carregamento explícito ou usar variáveis do processo.

### Contrato da interpretação

O schema proposto em `schemas/interpretation.schema.json` mantém classificação, fatos e dúvidas separados. Ele não contém campo para o LLM autorizar cadastro.

Estados necessários: `CONFIRMADA`, `AMBIGUA`, `INSUFICIENTE`, `FORA_DA_PDM`, `MULTIPLOS_ITENS`. Uma classe recuperada é uma hipótese até existir evidência suficiente. Uma classe marcada como confirmada pelo reconhecedor lexical deve poder ser revisitada quando houver homônimo, conflito de contexto ou mais de um produto.

Para cada fato extraído, preservar:

- Campo PDM e valor original.
- Fonte (`texto`, `anexo` ou `formulario`) e caminho do campo estruturado quando houver.
- Trecho literal e offsets no texto original, com fim exclusivo.
- Evidência de associação entre valor e atributo.
- Tipo de associação: rótulo explícito, expressão contextual, convenção fornecida ou ainda incerta.
- Identificador da regra usada para qualquer derivação proposta.

O backend calcula o valor normalizado. Um alias como `sext` → `SEXTAVADO` ou `2,5 cm` → `25MM` deve ter regra documentada, contexto de aplicação e rastreabilidade. O LLM pode sugerir a interpretação; o normalizador aplica regras aprovadas. Não exigir que uma expansão normalizada apareça literalmente no texto, mas também não aceitar uma expansão sem derivação justificável.

O verificador precisa checar mais que substring:

1. O trecho existe na fonte original e os offsets são válidos.
2. A citação sustenta o campo e o valor, inclusive negação e correção posterior.
3. O valor passa na validação da classe e não conflita com outra fonte.
4. Conversões e notações compactas referenciam regra disponível.
5. Atributos críticos com associação incerta permanecem pendentes.

Não preencher lacunas do pedido copiando atributos do material mais parecido. A PDM fornece padrões; a base fornece candidatos. Um enriquecimento autorizado por referência inequívoca deve ser uma operação explícita, com fonte e regra próprias, e não ser apresentado como fato dito pelo solicitante.

Exemplo do erro a evitar: encontrar `25MM` e `45MM` em um pedido e aceitar qualquer atribuição entre eixo e alojamento. As duas citações são reais, mas a troca muda a identidade. JSON bem formado não corrige esse problema.

### Classificação e múltiplos itens

Detectar múltiplos itens antes de aplicar uma decisão única. No primeiro incremento, retornar revisão com os itens detectados e a pergunta necessária. Se depois houver decomposição automática, criar pedidos filhos ligados ao pai, com rastreabilidade e idempotência próprias; não descartar itens silenciosamente.

Manter ambiguidade linguística distinta de classe fora da PDM. Um texto pouco reconhecido pelo parser não prova ausência de classe. Exemplos de teste: `luva nitrílica`, `luva roscada`, `TE` como pronome e como conexão, `rol` sem contexto, `NA` e `PN` em famílias diferentes.

## 5. Escolha e implementação dos embeddings

### Shortlist inicial

| Perfil | Dimensões iniciais | Contexto documentado | Particularidade |
|---|---:|---:|---|
| `BAAI/bge-m3` | 1024 | 8192 tokens | MIT, multilíngue. Usar a representação densa, sem instrução adicional na primeira comparação. |
| `Qwen/Qwen3-Embedding-0.6B` | 1024 | 32K tokens | Apache-2.0, multilíngue. Consulta com instrução; documento sem instrução de consulta. |
| `intfloat/multilingual-e5-large-instruct` | 1024 | 512 tokens | MIT, multilíngue. Consulta usa `Instruct: ...` e `Query: ...`; documentos sem essa instrução. |
| `voyage-4` | 1024 | 32000 tokens | Opcional por API; papéis `input_type=query/document` e credencial própria. |

Fontes primárias: [S6–S10]. Os limites documentados não são configurações de truncamento escolhidas para o experimento. Nenhuma dessas capacidades demonstra, por si só, superioridade em português técnico deste cadastro.

As instruções propostas em `config/embedding_profiles.json` distinguem recuperação de PDM e de materiais. São prompts de experimento a validar em desenvolvimento. Registrar o texto efetivo e aplicá-lo exatamente uma vez. Não misturar o E5-instruct com a convenção `query:`/`passage:` de outras variantes.

Começar os três candidatos locais em 1024 dimensões. Uma rodada posterior pode comparar compressão/quantização ou Qwen 4B, desde que desempenho, memória e custo observados justifiquem. Medir no hardware disponível; tamanho dos pesos não é consumo total de memória.

### Provider, cache e índice

Separar três responsabilidades:

- `EmbeddingProvider`: carrega o modelo uma vez e produz vetores para query/document.
- `EmbeddingCache`: reutiliza vetores de texto/configuração idênticos.
- `Retriever`: combina documentos, metadados, vetores e ranking.

Compartilhar o provider entre PDM, materiais e fixtures. Cada fixture modifica uma cópia lógica do corpus e reaproveita embeddings de textos intactos. Recalcular apenas textos novos ou alterados. BM25 isolado não deve carregar modelo neural nem chamar API.

Chave de cache mínima: modelo, revisão resolvida, papel, prompt efetivo, tokenizer/configuração, política de comprimento, dimensão, precisão, normalização e hash do texto. Cache de classificação/extração LLM deve incluir também esquema/PDM, prompt e contexto recuperado. Não reutilizar resposta de uma classificação baseada em candidatos diferentes como se o contexto fosse igual.

Manter índices separados por modelo/configuração. Dois modelos com 1024 dimensões não compartilham necessariamente o mesmo espaço vetorial. Mudança de modelo, revisão, prompt de documento ou representação requer reindexação ou índice separado.

### Documentos e contexto

Preservar documento por classe e documento por material como referência inicial. O texto vetorizado de material deve manter rótulos, números, unidades, referência e fabricante quando definidores. Status e centro continuam como metadados de decisão/filtro, sem excluir bloqueados ou obsoletos da verificação de existência.

Antes de comparar, medir comprimentos com o tokenizer de cada modelo. Se uma classe PDM ultrapassar o limite do E5, não deixar atributos críticos serem cortados silenciosamente. Criar um experimento separado com representação compacta de recuperação ou chunks por classe, agregar por `id_pdm`, e carregar o esquema completo após recuperar a classe. Registrar essa mudança para todos os candidatos da mesma comparação.

A camada lexical pode receber aliases ou busca tolerante a grafia em uma segunda rodada. Preservar uma via exata para part numbers, fabricante, códigos e unidades. Normalização de texto livre e normalização de identificadores precisam de regras diferentes. Não apagar zeros, hífens ou sufixos indiscriminadamente.

## 6. Como comparar sem misturar os efeitos

### Rodada A — recuperação pura

Comparar BM25, cada embedding isolado e BM25 + cada embedding. Manter corpus, entrada, normalização, `k=10`, RRF `c=60`, pesos iguais e pool de 50 candidatos por fonte. Usar cosseno exato neste volume. Não aplicar filtro de classe vindo do gabarito, resolvedor de identidade, LLM, expansão de consulta ou reranker nessa rodada.

Separar recuperação de PDM e de materiais. Medir Recall@1/5/10, MRR@10 e HitRate, com denominadores explícitos, mais resultados por classe, status, fenômeno linguístico e grupo de identidade. Se houver relevância graduada homologada, acrescentar nDCG@10 com o significado de cada grau.

Guardar também ranks, escores, candidatos, consultas e erros. Não registrar só médias. Comparar os mesmos pedidos de forma pareada, e usar reamostragem por grupo de identidade para intervalos quando útil. Variantes do mesmo item não são observações independentes.

### Rodada B — interpretação

Fixar os documentos PDM/candidatos apresentados e comparar extrator de regras com Claude. Um experimento com classe correta fornecida pode diagnosticar extração, desde que rotulado como diagnóstico com classe conhecida e nunca como resultado fim a fim.

Medir precisão e cobertura de atributos, fatos sem suporte, preservação de referências, associação correta de medidas, classificação, itens omitidos e perguntas de esclarecimento. Incluir todos os atributos emitidos na precisão: medir somente os atributos esperados deixa alucinações extras fora da conta.

### Rodada C — pipeline completa

Usar os dois candidatos mais promissores da rodada A com o mesmo Claude/prompt. Medir ação, código escolhido, identidade, revisão e atributos. O resolvedor exato continua protegendo a decisão e deve aparecer separado no trace.

Métricas orientadas ao cadastro:

- Reutilização incorreta: material diferente recomendado como igual / reutilizações emitidas.
- Proposta de cadastro indevida: proposta nova quando já existe identidade, há bloqueio, obsolescência, duplicidade ou dados críticos insuficientes / propostas emitidas.
- Cobertura automática: pedidos resolvidos corretamente sem intervenção / pedidos elegíveis.
- Revisão necessária atendida e revisão desnecessária, em grupos distintos.
- Pergunta de esclarecimento cobre o atributo discriminante sem pressupor resposta.
- Substituto só indicado com vínculo estruturado aprovado.

O avaliador v1 compara código recomendado em `REUTILIZAR` e `ESTENDER_CENTRO`. Estender a comparação também a `INDICAR_SUBSTITUTO`, verificando o destino e a aprovação do vínculo. Para propostas, avaliar identidade, descrição, unidade, NCM no escopo do snapshot e evidências, além da ação.

Denominador zero produz `null`/não aplicável, nunca 100% automático. Reportar contagens e intervalos; zero erros observados em uma amostra não prova risco zero.

### Operação e seleção

Medir indexação/carga a frio separadamente da consulta aquecida. Reportar p50/p95, falhas, truncamentos, RAM/VRAM observadas, tokens e custo por pedido quando houver API. Preços devem ser parâmetros datados obtidos do provedor, não constantes silenciosas no código.

Escolher primeiro configurações que passam nos testes críticos de identidade/evidência. Entre elas, comparar recuperação por classe e fenômeno, cobertura automática correta, latência e custo. BM25 pode permanecer a melhor opção em partes do domínio. Scores de modelos diferentes não usam um limiar universal e não são probabilidades de identidade.

Reescrita de consulta, aliases novos, reranker, outros documentos e outro embedding entram como experimentos separados. Registrar qual mudança causou o ganho.

## 7. Novo conjunto de pedidos em português

Usar os 660 pedidos como regressão histórica. Criar `linguagem_ptbr_v2` com pedidos escritos independentemente dos templates, com revisão por pessoas que conhecem cadastro/PDM. Proposta de volume inicial: 5–10 pedidos por classe (220–440), além de casos críticos de multi-item e conflito. É uma proposta de amostragem, não uma garantia estatística.

Cobrir abreviações locais, erros ortográficos, expressões informais, unidades, negação, correção posterior, informação no anexo, classe homônima, ausência real de especificação e referências quase iguais. Os doze exemplos deste kit são sementes de desenvolvimento que exigem revisão; não são gabarito homologado nem teste cego.

Separar os rótulos:

- Classes compatíveis, sem obrigar classe única quando a entrada não a determina.
- Fatos confirmados e atributos ausentes/conflitantes.
- Códigos de identidade confirmada.
- Candidatos compatíveis que ainda exigem esclarecimento.
- Negativos técnicos próximos.
- Ações permitidas e ações proibidas.
- Perguntas necessárias e motivo técnico.

Pedidos como "igual ao último", sem histórico disponível, não têm código único dedutível. O avaliador não deve cobrar do modelo a intenção escondida do gerador. Em ambíguos, medir qualidade dos candidatos e da pergunta; só medir identidade exata quando a entrada a determina.

Agrupar todas as variantes, paráfrases, anotações e negativos derivados da mesma origem no mesmo split. Estratificar por classe/cenário/status sempre que o volume permitir. O corpus de referência pode estar indexado; os pedidos, gabaritos e rótulos não entram no índice.

Congelar um conjunto independente depois da anotação, antes de ajustar prompts/aliases/limiares. Os rótulos finais devem ser avaliados fora da rotina de ajuste. Mudanças de gabarito exigem versão, justificativa técnica e comparação dos resultados antes/depois.

## 8. Comportamento agêntico proposto

Ferramentas de leitura e validação: `search_pdm`, `get_pdm`, `search_materials`, `get_material`, `get_approved_successors`, `validate_item`. Cada uma recebe argumentos tipados e retorna evidências estruturadas. A busca aceita apenas filtros permitidos; o modelo não escreve consultas SQL livres.

Orquestração proposta:

1. Verificar entrada, fontes e presença de múltiplos itens.
2. Recuperar hipóteses PDM e obter os esquemas completos das classes necessárias.
3. Classificar/extrair com evidência; manter incerteza quando faltar associação.
4. Normalizar e validar em Python.
5. Recuperar materiais em modos configurados; ampliar busca somente com motivo registrado.
6. Comparar identidade, situação e substituição usando regras.
7. Emitir decisão ou pergunta discriminante.
8. Encerrar com trace; a gravação simulada é uma etapa separada e determinística.

Começar com limites configuráveis, por exemplo três chamadas LLM e duas rodadas de recuperação por pedido. São limites iniciais de engenharia, a ajustar com latência/custo observados. Não implementar repetição sem condição de parada. O LLM não deve reinterpretar a própria resposta como nova evidência do solicitante.

## 9. Backlog em incrementos verificáveis

### Incremento 0 — reproduzir e proteger a referência

- Inspecionar README, regras e arquivos do repositório; respeitar instruções locais existentes.
- Reexecutar os 61 testes e o benchmark v1 sem mudar gabaritos.
- Registrar commit/versões/hashes. Preservar artefatos antigos em diretório próprio.
- Executar os novos testes de regressão do kit e registrar as falhas antes da correção.

### Incremento 1 — corrigir interpretação e classificação

- Corrigir evidência de associação valor/campo e conflito de fontes.
- Proteger multi-item e ambiguidade real.
- Corrigir LUVA/TE e abreviações dependentes de contexto.
- Introduzir valor original, normalização por regra e estado de evidência.
- Fazer os novos testes passarem; preservar os existentes. Revisar REQ-00658 em versão separada, sem maquiagem de resultado.

### Incremento 2 — integrar Anthropic

- Criar provider nativo com JSON schema, timeouts e metadados.
- Propagar provider/modelo/prompt pelo CLI e pela pipeline.
- Testar mocks de resposta válida, recusa, truncamento, erro 400/401, 429/5xx e timeout.
- Executar uma chamada real com pedido sintético e depois um lote pequeno, se a chave/modelo estiverem configurados no ambiente. Registrar exatamente o que foi executado.

### Incremento 3 — preparar experimentos neurais

- Implementar o consumidor dos arquivos de configuração deste kit.
- Compartilhar providers e cache; corrigir prompts por papel e truncamentos.
- Garantir que BM25 funciona sem carregar embedding.
- Executar BGE-M3, Qwen0.6B e E5 com a mesma configuração lógica; registrar versão/modelo resolvido e resultados por execução.

### Incremento 4 — homologar dados e comparar a pipeline

- Revisar exemplos e criar conjunto independente.
- Comparar extração e depois pipeline com os finalistas.
- Entregar relatório com erros críticos, métricas por grupo, custos/latência e recomendação fundamentada.
- Manter banco vetorial de produção, integração ERP e validação fiscal atual como incrementos posteriores definidos pelo volume e processo.

## 10. Critérios de aceite

- Testes antigos e novas regressões passam; testes de conectores reais são diferenciados dos mocks.
- Nenhuma ambiguidade relevante ou múltiplo item é resolvido por descarte silencioso.
- Todo atributo que sustenta uma decisão automática tem fonte e associação verificável ou derivação aprovada.
- Nenhum material recebe igualdade apenas por similaridade; zeros/sufixos e atributos críticos são preservados.
- Benchmark configura todos os índices e pipelines, sem usar rótulos como entrada.
- Embeddings/prompt/modelo corretos são comprovados por metadados; sem fallback silencioso para LSA.
- Falha do provedor não produz proposta de cadastro.
- Status bloqueado/obsoleto e duplicidade continuam visíveis na busca e na decisão.
- Resultados por run_id incluem configuração, versões, hashes, contagens e falhas.
- Relatório identifica o que foi medido, o que permanece pendente e em qual amostra cada conclusão se sustenta.

Metas numéricas finais devem ser definidas com custo dos erros e volume do processo. No primeiro incremento, usar tolerância zero observada nos testes críticos como gate de engenharia; não transformar isso em promessa estatística para produção.

## 11. Comandos e ambiente

Comandos já existentes, a partir da raiz do MVP:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/evaluate.py --pipeline-modes textual,semantic,hybrid
python run.py process --request-file data/example_request.json --mode hybrid
```

Instalar o pacote em modo editável antes de executar os testes do kit. Se o kit estiver em `handoff_claude_code/` dentro do projeto:

```bash
python -m unittest discover -s handoff_claude_code/tests_to_add -v
```

Esse último comando deve revelar as falhas novas no MVP atual. Após corrigi-las, deve passar. Não há comando `--config` funcional no avaliador original: implementá-lo como parte do incremento 3 antes de usar os JSON deste kit.

No Windows/PowerShell, criar ambiente com `py -m venv .venv` e ativá-lo com `.\.venv\Scripts\Activate.ps1`; depois usar os mesmos comandos Python em uma linha. Instalar CUDA/torch somente conforme o hardware disponível e a documentação corrente. Não pressupor GPU no VS Code.

## 12. Fontes primárias consultadas

Fontes externas verificadas em 07/11/2026. Elas documentam APIs e modelos; as decisões de projeto, tarefas e metas propostas são desta revisão.

- [S1 — Anthropic: embeddings](https://platform.claude.com/docs/en/build-with-claude/embeddings)
- [S2 — Anthropic: structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs)
- [S3 — Anthropic: Messages API](https://platform.claude.com/docs/en/api/messages)
- [S4 — Anthropic: compatibilidade OpenAI](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk)
- [S5 — Anthropic: modelos e capacidades](https://platform.claude.com/docs/en/models/overview)
- [S6 — BGE-M3: model card](https://huggingface.co/BAAI/bge-m3)
- [S7 — Qwen3-Embedding-0.6B: model card](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [S8 — Qwen3: prompts configurados](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/main/config_sentence_transformers.json)
- [S9 — multilingual-e5-large-instruct: model card](https://huggingface.co/intfloat/multilingual-e5-large-instruct)
- [S10 — Voyage: embeddings](https://docs.voyageai.com/docs/embeddings)

## 13. Mensagem de início para o Claude Code

Leia este documento inteiro, o README do MVP e as instruções locais do repositório. Continue a implementação a partir do estado existente. Primeiro reproduza a referência, rode os novos testes de regressão e corrija os problemas de evidência/classificação. Depois integre a Messages API nativa do Claude e torne o benchmark configurável para os três embeddings locais. Use os arquivos deste kit como contratos propostos; adapte-os com mudanças explícitas e justificadas. Preserve gabaritos e resultados históricos. Não declare que um modelo foi testado se houve apenas mock. Não escolha um embedding vencedor antes da comparação. Ao concluir cada incremento, apresente arquivos alterados, testes executados, resultados observados e pendências concretas.
