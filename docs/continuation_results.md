# Resultados da continuação real

Os três embeddings foram executados realmente. A tabela usa a representação comum PDM por chunks, CPU, batch 1, 1.024 dimensões e float32 observado. Nenhum vencedor de produção foi selecionado.

Consultas elegíveis: 472 de materiais e 568 de PDM, em 660 pedidos históricos.

| Corpus | Configuração | Recall@1 | Recall@10 | MRR@10 |
|---|---|---:|---:|---:|
| materiais | bm25 / textual | 97.99% | 100.00% | 0.9905 |
| materiais | bge_m3 / semantic | 93.75% | 100.00% | 0.9614 |
| materiais | bge_m3 / hybrid | 97.14% | 100.00% | 0.9843 |
| materiais | qwen3_06b / semantic | 90.15% | 100.00% | 0.9422 |
| materiais | qwen3_06b / hybrid | 96.29% | 100.00% | 0.9809 |
| materiais | e5_large_instruct / semantic | 94.81% | 100.00% | 0.9689 |
| materiais | e5_large_instruct / hybrid | 97.78% | 100.00% | 0.9878 |
| pdm | bm25 / textual | 99.12% | 100.00% | 0.9956 |
| pdm | bge_m3 / semantic | 97.89% | 100.00% | 0.9875 |
| pdm | bge_m3 / hybrid | 98.24% | 100.00% | 0.9912 |
| pdm | qwen3_06b / semantic | 93.84% | 100.00% | 0.9640 |
| pdm | qwen3_06b / hybrid | 96.30% | 100.00% | 0.9803 |
| pdm | e5_large_instruct / semantic | 96.65% | 100.00% | 0.9797 |
| pdm | e5_large_instruct / hybrid | 98.24% | 100.00% | 0.9902 |

Os intervalos pareados por identidade, contagens e resultados por split estão em `artifacts/runs/continuation-retrieval-comparison.json`. A seleção dos dois finalistas usa somente dev na redistribuição versionada; o conjunto continua sendo regressão sintética já utilizada.

BM25 teve o maior Recall@1 observado nos dois corpora desta rodada. Os embeddings e as fusões não demonstraram melhora sobre essa referência. Isso orienta o próximo experimento; os seis materiais por classe e os pedidos sintéticos limitam a conclusão operacional.

## Diagnóstico de pipeline com Claude real

Mesmo Claude Sonnet e prompt, vinte pedidos declarados com fixtures por candidato. Cada execução tem fontes, rejeições de evidência, decisões e uso de API registrados.

| Candidato | Ações corretas | Reutilizações incorretas / emitidas | Propostas indevidas / emitidas | Exceções |
|---|---:|---:|---:|---:|
| e5_large_instruct | 15/20 | 0/7 | N/A (0 emitidas) | 0 |
| bge_m3 | 15/20 | 0/7 | N/A (0 emitidas) | 0 |

Divergências de ação em relação ao gabarito v1:

- e5_large_instruct: REQ-00001: REUTILIZAR → REVISAR_CONFLITO; REQ-00005: PROPOR_CADASTRO → REVISAR_CLASSIFICACAO; REQ-00658: REUTILIZAR → REVISAR_CONFLITO; REQ-00659: REUTILIZAR → REVISAR_CLASSIFICACAO; REQ-00660: REUTILIZAR → REVISAR_CONFLITO.
- bge_m3: REQ-00239: REUTILIZAR → REVISAR_CONFLITO; REQ-00005: PROPOR_CADASTRO → REVISAR_CLASSIFICACAO; REQ-00658: REUTILIZAR → REVISAR_CONFLITO; REQ-00659: REUTILIZAR → REVISAR_CLASSIFICACAO; REQ-00660: REUTILIZAR → REVISAR_CONFLITO.

Denominador zero significa não aplicável, não 100% de segurança. Vinte pedidos sintéticos não medem generalização. Diferenças entre execuções de Claude podem refletir variação do modelo e do contexto; esta rodada não isola causalmente uma diferença de um caso.

## API e recursos

Uso total com metadados: 56 chamadas lógicas, 666375 tokens de entrada e 134333 de saída. Estimativa de preço de lista: US$ 2.6761, conforme tabela datada; não é fatura. Replays não são cobrados nem contados novamente.

Complemento operacional calculado sobre essas mesmas respostas, sem novas chamadas:

| Lote C | Chamadas / pedidos | Claude p50 / p95 (s) | Estimativa por pedido (US$) |
|---|---:|---:|---:|
| E5 | 18 / 20 | 13,39 / 16,76 | 0,041804 |
| BGE | 18 / 20 | 13,83 / 16,93 | 0,044042 |

São latências da chamada ao provedor, sem indexação/recuperação local. O custo por
pedido divide o custo do lote pelos vinte pedidos, incluindo os dois encaminhados
sem API. A fórmula dos percentis é `numpy.percentile`, sobre `latency_ms` de cada
resposta real. Contagens, valores e hash da entrada: `continuation-api-operations.json`.

| Modelo | Carga a frio (s) | Índices iniciais (s) | Inferência p50 / p95 (ms) | Pico RSS (GiB) |
|---|---:|---:|---:|---:|
| bge_m3 | 15.08 | 256.88 | 416.5 / 459.0 | 1.91 |
| qwen3_06b | 15.74 | 415.69 | 1027.2 / 1090.1; 1104.5 / 1408.8 | 2.83 |
| e5_large_instruct | 167.72 | 390.85 | 686.1 / 756.3; 680.6 / 705.2 | 2.88 |

Índices iniciais incluem carga e vetorização de PDM + materiais; carga a frio é componente desse tempo, não uma parcela para somar. Inferência tem as mesmas vinte consultas por prompt efetivo; quando há dois pares, correspondem aos prompts de materiais e PDM. A sonda BGE foi executada separadamente após C, com hashes de consulta conferidos contra A. Carga concorrente, cache do sistema e hardware limitam comparações finas de tempo.

Percentis normais de ranking usam cache; as medidas `uncached_warm_query_inference` registram inferência individual real com o modelo aquecido, sem cache de embeddings. RAM é RSS amostrado; VRAM não foi inventada. Os manifestos registram revisão, prompts, dimensões, precisão e hashes.

## Verificação e pendências

100 testes do MVP e 4 regressões originais aprovados. A regressão histórica manteve 657/660 ações corretas por modo. Gabaritos e artefatos antigos foram preservados. A correção de citações sem nome repetido foi comparada com as mesmas respostas reais, de 12/20 para 16/20, sem nova chamada à API.

Permanecem dependentes de pessoas: homologação da convenção de REQ-00658, revisão semântica de evidências/perguntas e criação/anotação de pedidos independentes. Não foram fabricados aprovadores ou rótulos homologados. ERP e validação fiscal produtiva seguem fora do MVP.

[Arquivos alterados, protocolo, diagnósticos e comandos](continuation_execution.md).
