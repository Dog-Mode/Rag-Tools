# Relatório dos incrementos — 07/11/2026

Implementação na branch `feat/rag_test_claude_embeddings`, a partir do HEAD
`6508ce5f51b8ff84ce81750f7a7de4efee966d57`. Rag-Test já era uma pasta não rastreada.
A troca para o main remoto foi bloqueada pelo AGENTS.md modificado; a branch preservou
o checkout atual. Não houve commit, staging ou alteração dos submódulos pelo trabalho.
As alterações anteriores do usuário em `.gitmodules`, `AGENTS.md`, `Rag-Tools` e
`auth-service` foram preservadas.

## Incremento 0 — referência reproduzida

Arquivos criados: `.gitignore`, `.claude/specs/claude_embeddings.md`,
`artifacts/history/v1-delivered/`, `artifacts/runs/inc0-reference/`.

Comandos executados no ambiente Python 3.12 local:

```powershell
uv pip install --python .venv/Scripts/python.exe -e .
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m unittest discover -s ../handoff_claude_code/tests_to_add -v
.venv/Scripts/python.exe scripts/evaluate.py --pipeline-modes textual,semantic,hybrid --output-dir artifacts/runs/inc0-reference
```

Observado: 61 testes executados, com três erros de limpeza de SQLite no Windows;
os quatro testes novos falharam antes da correção. Benchmark: 657/660 ações corretas
em cada modo, nove diferenças de pipeline, nenhuma exceção. Recall@1 de materiais
97,9873% / 95,2331% / 97,1398% para BM25 / LSA / híbrido; números históricos reproduzidos.

Pendência identificada: corrigir fechamento das conexões sem afrouxar os testes.
O ambiente recebido não tinha um Python local utilizável; foi criado `.venv` ignorado.
As versões instaladas diferem das históricas e estão registradas nos manifestos.

## Incremento 1 — evidência e classificação corrigidas

Alterados: `src/cadastro_rag/extraction.py`, `pipeline.py`, `registry.py`.
Criados: `src/cadastro_rag/evidence.py`, `tests/test_interpretation_guards.py`.

Observado: os 61 testes antigos passaram após corrigir o fechamento do SQLite;
as quatro regressões do kit passaram sem alteração de seu conteúdo. Testes adicionais
cobrem homônimos LUVA/TE/ROL, multi-item da mesma classe, offsets em texto acentuado,
negação, caminhos de formulário, ambiguidade e parser desconhecido. Valor original,
normalização por regra e estado de evidência são preservados. Citação isolada de número
não comprova a dimensão. Um LLM não elimina a ambiguidade lexical nem um segundo item.

Pendência: a interpretação é conservadora e limitada às associações verificáveis.
Não foi criada regra nova para a narrativa dimensional de REQ-00658. Os três desafios
v1 continuam registrados, sem mudança de gabarito.

## Incremento 2 — Claude nativo implementado; execução real não realizada

Criados: `src/cadastro_rag/llm/__init__.py`, `anthropic_provider.py`,
`interpretation.py`, `interpretation.schema.json`, `scripts/claude_smoke.py`,
`tests/test_anthropic_provider.py`, `tests/test_native_pipeline.py`, `config/env.example`.
Alterados: `pipeline.py`, `cli.py`, `pyproject.toml`.

Observado: seis testes do provider passam, incluindo transporte HTTP simulado no SDK
oficial para 400/401 (sem retry), 429/500/503 (retry limitado), timeout, recusa,
truncamento, schema inválido, orçamento e separação de metadados. Quatro testes da
pipeline nativa cobrem reutilização correta com citações verificadas, medidas trocadas,
offsets falsos, regra inventada, associação incerta, multi-item e falha sem proposta.
**Todos esses testes de Claude usam mocks; não avaliam um modelo real.**

Executado `scripts/claude_smoke.py --output-dir artifacts/runs/inc2-real-smoke`:
**zero chamadas reais**, por ausência de ANTHROPIC_API_KEY no processo; CLAUDE_MODEL
também ausente. Não foi lido `.env` nem escolhido ID por suposição. O artefato
`inc2-real-smoke/execution.json` distingue não execução de sucesso.

Pendência: consultar os modelos da conta, escolher explicitamente um Sonnet disponível,
verificar aceitação real do schema e executar smoke + piloto de 20 pedidos.
Um Haiku só deve ser comparado após estabelecer qualidade. Nenhuma inferência sobre
qualidade/custo do Claude foi feita.

## Incremento 3 — benchmark configurável; matriz neural ainda incompleta

Criados: `src/cadastro_rag/embeddings.py`, `experiments.py`,
`scripts/preflight_embeddings.py`, `config/embedding_profiles.json`,
`config/experiment_plan.json`, `tests/test_embedding_experiments.py`,
`tests/test_evaluation_config.py`, `docs/continuity.md`,
`docs/diagrams/claude_embeddings.drawio`.
Alterados: `retrieval.py`, `scripts/evaluate.py`, `pipeline.py`, `cli.py`,
`pyproject.toml`, `README.md`.

Seis testes de doubles de embeddings e dois do avaliador verificam ausência versus
vazio de prompt, BM25 sem carregar modelo/rede, reuso de cache entre corpora/fixtures,
isolamento de espaço vetorial, overflow explícito, propagação de configuração e
denominadores nulos. Esses doubles **não contam como inferência neural real**.

Execuções reais e tentativas:

| Execução | Resultado observado |
|---|---|
| `inc3-bm25/bm25` | 660 pedidos, recuperação pura, zero falhas; sem carregar neural. |
| `inc3-tokenizer-preflight.json` | Tokenizers reais dos três modelos; sem embeddings. E5: cinco PDM acima de 512 tokens, máximo 1.593. BGE/Qwen sem overflow documentado. O status global deste primeiro arquivo ficou `started`; os estados por perfil estão completos. O script foi corrigido para próximas execuções. |
| `inc3-neural-full-v1` | BM25 concluído; tentativa BGE batch 16 interrompida por pressão de memória/disco antes de métricas neurais completas. Ver `interruption.json`; não contar como benchmark neural concluído. |
| `inc3-bge-cpu-batch1/bge_m3` | **Inferência BGE-M3 real**, revisão `5617a9f61b028005a4858fdac845db406aefb181`, CPU, batch 1, float32, 1.024 dimensões, prompts vazios explícitos. Uma carga do modelo, 852 entradas de cache, 4.194 hits de cache, zero overflow/exceções. |
| `inc3-qwen-local-attempt/qwen3_06b` | Falha explícita BackendUnavailableError; pesos ausentes no cache local. Nenhuma métrica neural de Qwen. Novos downloads foram evitados após a pressão observada de recursos. |
| `inc3-e5-local-attempt/e5_large_instruct` | Falha explícita BackendUnavailableError; pesos ausentes no cache local. Tokenizer já comprovou incompatibilidade de comprimento para cinco PDM completos. Nenhuma métrica neural de E5. |
| `final-rules-regression/legacy` | 657/660 ações por modo, três desafios históricos, zero exceções; destino de substituição aprovado também avaliado. |

Recuperação de materiais no run BGE: 472 consultas elegíveis. Recuperação PDM: 568.

| Corpus/modo | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Materiais BM25 | 97,99% | 100% | 100% | 0,9905 |
| Materiais BGE denso | 93,75% | 99,15% | 100% | 0,9614 |
| Materiais BM25 + BGE | 97,14% | 100% | 100% | 0,9843 |
| PDM BM25 | 100% | 100% | 100% | 1,0000 |
| PDM BGE denso | 92,78% | 98,94% | 99,82% | 0,9555 |
| PDM BM25 + BGE | 95,95% | 100% | 100% | 0,9779 |

Erro de PDM denso: REQ-00616, classe PDM110 ausente do top 10. Rankings, escores e
queries estão em `rankings.jsonl`; não houve filtro por classe do gabarito ou resolvedor
de identidade nesta rodada. **Não foi escolhido um vencedor.** São dados sintéticos
de regressão com poucos vizinhos por classe; Qwen/E5 ainda não foram comparados.

Duração BGE: 432,432 s, carga do modelo 16,788 s, pico RSS amostrado 2.071.764.992 bytes
(amostragem 100 ms). VRAM não foi medida; não houve CUDA. RSS não é memória total do
processo/sistema; foi observada paginação nesta máquina compartilhada. A primeira
tentativa batch 16 chegou a cerca de 1,2 GB de memória física livre e 2,2 GB de disco livre.

As queries neurais foram pré-vetorizadas em batches para aproveitar o cache.
**p50/p95 desses runs medem cache + ranking, sem o tempo de inferência da query.**
Não usar esses percentis como latência neural online. O avaliador passou a rotular esse
escopo e registrar o custo temporal da pré-vetorização; futuras medições online precisam
incluir a codificação de consultas inéditas. Não foi estimado custo monetário sem preços
datados. O wrapper PowerShell registrou warnings em stderr, mas o manifesto e o relatório
do BGE registram execução completa e zero falhas de execução.

Na regressão final de regras, por modo: zero reutilizações incorretas observadas em 277
reutilizações; zero propostas indevidas observadas em 180 propostas no escopo da métrica
implementada. Isso não prova risco zero. A avaliação integral de propostas, perguntas
discriminantes e casos ambíguos ainda requer rótulos revisados; ver pendências abaixo.

## Verificação final e limites

- `verified-unit-tests.log`: **86 testes aprovados**, incluindo os 61 originais.
- `verified-kit-tests.log`: **4/4 aprovados**, mantendo o arquivo original intacto.
- Ajuste posterior apenas na rotulagem de latência/tempo de pré-vetorização e grupo de status
  do avaliador: os dois testes de configuração foram reexecutados e passaram.
- CLI real local: `run.py process --mode hybrid --request-file data/example_request.json`
  devolveu REUTILIZAR, SYN-PDM032-01; artefato `verified-cli-decision.json`.
- CLI BM25 com backend neural indisponível: `final-bm25-without-model.json`, `loaded=false`.
- Diagrama: `xml ok`, `dangling: none`; não foi renderizado. Abra no Draw.io Integration.
- Hashes: 11 arquivos do kit íntegros; dados/gabaritos e artefatos históricos sem alterações.
  Ver `preservation-verification.json` e `environment-versions.json`.
- Não foi encontrada configuração de CI que execute os testes deste Rag-Test; a verificação
  local é o gate atual. Não foi aberto PR nem criado commit.

## Pendências concretas

1. Disponibilizar chave e ID Claude verificado na conta para smoke e piloto reais.
2. Definir representação PDM comum em experimento separado (compacta ou chunks com agregação
   por id_pdm), sem perder atributos; executar os três modelos no mesmo protocolo. O E5 não
   pode ser comparado truncando só seus documentos.
3. Disponibilizar espaço/memória e pesos Qwen/E5; as falhas locais não avaliam sua qualidade.
4. Homologar REQ-00658 e escrever/anotar conjunto independente de português com especialistas,
   novos vizinhos difíceis e splits estratificados por cenário/status mantendo grupos de origem.
5. Implementar rodada B com contexto congelado; escolher finalistas em desenvolvimento para C,
   sem transformar as 12 sementes do kit em teste cego. Comparar pipeline com Claude real.
6. Acrescentar intervalos por identidade, perguntas discriminantes homologadas e avaliação completa
   de proposta (identidade/descrição/unidade/NCM/evidência), além de latência online sem query cache.

Adaptações de contrato e comandos completos: [continuidade](continuity.md).
