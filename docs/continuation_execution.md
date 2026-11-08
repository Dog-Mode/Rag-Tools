# Execução real da continuação

Continuação autorizada após disponibilizar a chave em `services/Rag-Test/.env`.
Este relatório complementa [os incrementos anteriores](increments.md), sem substituí-los.

## Configuração e credenciais

Implementado `--env-file` no CLI, smoke e avaliador, com `environment.py` e
python-dotenv. O arquivo é selecionado explicitamente; somente nomes permitidos são
carregados, sem interpolação ou execução, preservando precedência do ambiente do
processo. Metadados registram caminho e nomes, nunca valores. `.env` continua ignorado
no Git, inclusive na pasta Rag-Test.

O `.env` local recebeu somente configurações ausentes: `CLAUDE_MODEL` com o Sonnet
verificado na conta, `CLAUDE_MAX_OUTPUT_TOKENS=8192` e `LLM_TIMEOUT_SECONDS=90`.
A chave fornecida foi preservada. O exemplo versionável recomenda esses orçamentos
observados no smoke; isso não cria uma receita universal para outros modelos.

A consulta real à conta confirmou `claude-sonnet-5-5` ativo e com structured outputs.
Capacidades e IDs observados: `artifacts/runs/continuation-claude-models/execution.json`.
Não houve escolha automática de um modelo supostamente superior por preço/recência.

## Smoke e piloto reais

| Execução | Observado |
|---|---|
| `continuation-claude-smoke-initial` | Uma chamada real, saída truncada em 2.048 tokens. Stop `max_tokens`; ERRO_EXECUCAO, sem proposta. |
| `continuation-claude-smoke-8192` | Uma chamada real com limite 8.192/timeout 90 s. Modelo solicitado e retornado `claude-sonnet-5-5`, stop `end_turn`; REUTILIZAR, SYN-PDM032-01, sem issues. O schema foi aceito pelo servidor. |
| `continuation-claude-pilot-20` | Vinte pedidos de desenvolvimento cobrindo oito famílias, situações cadastrais e os três desafios históricos; 18 chamadas reais, dois encaminhamentos pelos guardrails sem modelo. Sem erro de execução. |

O piloto foi declarado em `continuation-pilot-input/selection.json`, antes da execução.
Requests enviados ao modelo não contêm gabarito, cenário, split ou fixture. Seleção
proposital em regressão sintética: não é amostra independente, aleatória nem teste cego.
O primeiro piloto usa base limpa; a avaliação abaixo aplica as fixtures sem reenviar o pedido.

## Diagnóstico com contexto congelado

`evaluate_pilot.py` compara regras com as saídas estruturadas reais gravadas. Para rever
as decisões com fixtures, `RecordedProvider` exige igualdade do hash do payload completo,
system e schema. Mudança de candidatos/contexto causa erro, em vez de reaproveitamento
indevido. Replay é marcado `recorded_api_replay`, com zero novas chamadas e uso zerado;
o metadado da chamada original permanece separado. Não é uma nova execução do modelo
nem um mock apresentado como real.

Foi encontrado e corrigido um defeito no verificador: a citação de um atributo exigia,
indevidamente, que o trecho também identificasse o nome do produto. Em classes com
vários nomes, isso rejeitava evidências como `FABRICANTE: DONALDSON` mesmo com fonte,
offsets, campo e valor corretos. A classe já é verificada no pedido completo; a correção
ignora somente a ausência de NOME na citação isolada. Outras falhas, conflitos,
negativas, valores trocados ou offsets inválidos continuam bloqueados.

| Diagnóstico nos mesmos 20 pedidos | Antes | Depois |
|---|---:|---:|
| Ações corretas, Claude + verificador + regras, com fixtures | 12/20 | 16/20 |
| Citações rejeitadas pelo verificador | 25 | 4 |
| Regras locais, sem LLM | 17/20 | 17/20 |

Arquivos: `continuation-fixed-context-before-fix/` e `continuation-fixed-context-after-fix/`.
O diagnóstico puro das saídas do modelo conta **todos** os fatos PRESENTE emitidos:
84 de 88 concordam com o gabarito v1. Concordância não é precisão homologada em casos
ambíguos/conflitantes; os fatos e rejeições estão disponíveis para revisão. Os 76
atributos emitidos pela pipeline protegida concordam com os atributos anotados.
Os quatro fatos fora dessa concordância são três campos de contexto do pedido de
cadeira (fora do PDM) e um campo UNIDADE_MEDIDA fora da lista de atributos PDM.
Eles continuam no denominador de 88; não foram descartados para elevar a métrica.
Isso não equivale a quatro atributos técnicos comprovadamente inventados.

Persistem: REQ-00005 encaminhado conservadoramente para revisão; REQ-00658 requer
homologar a convenção dimensional; REQ-00659 permanece ambíguo pela grafia; REQ-00660
tem associação de referência em frase livre não comprovada pela gramática aprovada.
Não foi alterado o gabarito para melhorar porcentagens.

## Protocolo neural comum

Novo experimento `pdm_chunks_chars_v1`, separado dos resultados full_document v1:
134 chunks PDM, janelas de 480 caracteres, passo de 360, mais cabeçalho de ID e até
96 caracteres de nomes. O cabeçalho abreviado é suplementar; todo o texto original
continua nos corpos dos chunks, com offsets e hash. Nenhum atributo foi descartado.
Materiais continuam um documento por material, sem alteração de representação.

A busca agrega o melhor chunk de cada classe por fonte **antes** de limitar top-k e
fundir RRF; o esquema completo é carregado do catálogo após recuperar id_pdm. Os testes
impedem que doze chunks da mesma classe ocupem o top-k e inflem a métrica.

Pré-verificação com os três tokenizers reais: nenhum overflow. Máximo de PDM/documento:
BGE 283 tokens, Qwen 351, E5 283. O documento completo anterior chegava a 1.593 no E5.
Os três modelos recebem exatamente os mesmos chunks, sem solução especial só para E5.
Artefato: `continuation-chunks-preflight.json`.

Matriz: CPU, batch 1, 1.024 dimensões, revisões fixas, cosseno exato, k=10, RRF c=60,
pesos iguais e pool de 50 classes/candidatos por fonte. Nenhum gabarito entra na consulta.
Runs são novos; falhas e históricos anteriores continuam intactos.

O Qwen, com precisão nativa, foi diagnosticado como `torch.bfloat16` nesta instalação.
O ensaio de oito queries, sob carga concorrente e duas threads, levou 168,68 s em
batch 1 e 167,24 s em batch 4: não houve ganho suficiente para justificar mudar batch.
Um diagnóstico separado da mesma revisão, convertido para float32, concluiu uma
consulta em 4,67 s. Essas medições exploratórias não são uma comparação de qualidade
nem demonstram um fator universal de aceleração.

A tentativa lenta foi preservada como interrompida, sem métricas Qwen concluídas.
A configuração `config/continuation_float32/` passa a solicitar float32 explicitamente
em todos os modelos; o BGE já concluído registrou float32 real com os mesmos demais
parâmetros. Qwen/E5 são executados separadamente a partir de snapshot imutável de
código, evitando mudar o programa durante a execução. A comparação verifica hashes
dos corpora, dimensões, RRF e precisão real antes de aceitar os runs.

`compare_runs.py` compara pedidos pareados e fornece intervalos por bootstrap de grupos
de identidade, com seed 42. A escolha de dois finalistas para diagnóstico C usa somente
dev, média dos dois corpora de Recall@1 híbrido e desempate por MRR, definidos antes de
concluir a matriz. Não constitui escolha de vencedor para produção.

Foi gerada também `synthetic_v1_regression_splits_v2`, com 329 pedidos dev, 331 test e
os mesmos 184 grupos de origem indivisíveis. O algoritmo equilibra margens de classe,
cenário e status, sem modificar inputs de inferência ou o gabarito. Pedidos referentes
a bloqueados passaram de 50/0 para 24/26 (dev/test); obsoletos, de 0/46 para 22/24,
incluindo fixtures. O manifesto mostra todas as margens e limitações de balanceamento.
Esta versão continua sendo regressão já utilizada, sem alegação de independência.

`analyze_compatible_candidates.py` acrescenta uma trilha de conjuntos compatíveis para
pedidos incompletos. Ausência de resistência não obriga escolher o código original
do gerador: M12 com 8.8 e M12 com 10.9 podem ambos ser candidatos até esclarecer.
Compatibilidade não afirma igualdade, intercambialidade ou autorização de consolidação.
O Recall histórico permanece separado e não é silenciosamente reanotado.

## Custos e latência

`api_usage_report.py` agrega uso observado, deduplica message IDs e exclui replays.
O custo é uma **estimativa de preço de lista**, sem impostos/descontos, não uma fatura.
Fonte e parâmetros: [tabela oficial](https://platform.claude.com/docs/en/about-claude/pricing),
verificada em 07/11/2026 e registrada em `config/api_prices_2026_11_07.json`.
Antes da rodada C: 241.913 tokens de entrada, 47.533 de saída, US$ 0,959156 estimados,
incluindo o smoke truncado; `continuation-api-usage-pilot.json`.

Os percentis normais do benchmark neural medem cache + ranking, pois as queries são
pré-vetorizadas. `--latency-samples` mede também consultas individuais no modelo aquecido,
ignorando o cache e conferindo consistência do vetor. Os escopos são reportados separados.

## Arquivos e verificações

Código: `environment.py`, `representation.py`, `retrieval.py`, `embeddings.py`,
`pipeline.py`, `extraction.py`, `cli.py`, `llm/interpretation.py`,
`llm/recorded_provider.py`, `scripts/claude_smoke.py`, `evaluate.py`,
`preflight_embeddings.py`, `evaluate_pilot.py`, `compare_runs.py`, `api_usage_report.py`.
Também: `build_regression_splits.py`, `analyze_compatible_candidates.py`,
`run_finalists.py` e `build_continuation_summary.py`.
`verify_continuation.py` confere hashes de kit, dados, histórico e snapshots, além
de procurar a chave local nos artefatos em UTF-8/UTF-16 sem revelar seu valor.
`measure_query_latency.py` executa uma sonda real separada, com a mesma seleção de
consultas da rodada A; os hashes das vinte consultas são conferidos entre os modelos.
Configuração: `pyproject.toml`, `config/continuation/`, `config/continuation_float32/`,
tabela de preços e `.gitignore`.
Testes: environment, representation, recorded_provider, comparison e regressões de
associação/latência; verificação final: `continuation-final-unit-tests-100.log`,
**100 aprovados**, mais **4/4** em `continuation-final-kit-tests-100.log`.
As ferramentas adicionais de splits e conjuntos compatíveis têm testes próprios de
determinismo, balanceamento, indivisibilidade e ausência que não seleciona intenção oculta.

A proteção de múltiplos itens também considera a conjunção de classe conhecida com
item conhecido fora do PDM: “retentor e uma cadeira” e “cadeira e um retentor”
permanecem para revisão com ambos os itens. Dois itens fora do PDM também não viram
uma decisão única. O teste cobre essas três entradas; referências a aplicações sem
conjunção não são automaticamente tratadas como um segundo produto.

## Comparação e diagnóstico C

As quatro configurações concluíram recuperação sobre os 660 pedidos. Todos os modelos
locais registraram 1.024 dimensões, float32, uma carga compartilhada e nenhum fallback.
BM25 obteve Recall@1 de materiais de 97,9873%; híbridos E5 97,7754%, BGE 97,1398% e
Qwen 96,2924%. Recall@10 foi 100% em todas as configurações nesta amostra.
Isso não demonstra ganho dos híbridos sobre BM25 nem generalização para pedidos reais.

E5 e BGE foram selecionados provisoriamente pela regra dev previamente declarada.
`continuation-C-source/snapshot.json` congela o código dos dois diagnósticos sequenciais,
com o mesmo Claude/prompt e vinte pedidos sintéticos com fixtures. Os resultados finais,
uso total da API e recursos são consolidados em [continuation_results.md](continuation_results.md)
somente depois de ambos os runs concluírem. Os manifestos originais da recuperação
continuam intactos; `continuation-comparison-input/origins.json` registra as cópias usadas.

Conclusão dos runs: E5 e BGE tiveram **15/20 ações corretas** cada, sem exceções e com
**0/7 reutilizações incorretas** cada. Nenhuma proposta foi emitida; não há estimativa
observada de precisão de propostas nesses lotes. O conjunto não mede risco produtivo.
As divergências e os metadados de cada pedido permanecem nos arquivos de decisão.

A contagem final é **56 chamadas lógicas reais**, 666.375 tokens de entrada e 134.333
de saída; **US$ 2,67608 estimados**, incluindo o smoke truncado e excluindo replays.
O relatório de uso ressalva que retentativas de transporte do SDK não são contadas
independentemente; não se trata de fatura.

Auditoria final: 11 arquivos do kit, 11 arquivos de dados, 11 artefatos históricos e
89 arquivos de snapshots conferidos por hash, sem alterações. Foram examinados 352
arquivos textuais, sem ocorrência da chave; `.env` está ignorado no Git.
O primeiro leitor de auditoria esperava `files` em ambos os snapshots, mas a rodada A
registrava `source_files`. O leitor passou a validar ambos os formatos sem mudar os
snapshots; a falha inicial ficou no log, e a auditoria final passou integralmente.
Artefato: `continuation-preservation-final.json`.

## Limites que exigem pessoas

Homologação de REQ-00658, revisão semântica dos fatos/perguntas e criação/anotação de
pedidos independentes por especialistas não podem ser substituídas por chamadas à API.
As doze sementes do kit não viraram gabarito homologado. Os resultados acima são
desenvolvimento sintético e não autorizam cadastro produtivo, ERP ou decisão fiscal.
