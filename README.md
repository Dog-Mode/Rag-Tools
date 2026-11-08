# Rag-Tools — pipeline de cadastro e recuperação PDM

O MVP validado em Rag-Test substitui a implementação anterior deste repositório.
O código executável fica agora na raiz; a interface desta entrega é a CLI
`cadastro-rag`, sem manter as antigas rotas web de demonstração PDM001.
Veja [migração, instalação e preservação dos dados](docs/migration.md).

Continuidade de 07/11/2026: [implementação, contratos adaptados e comandos](docs/continuity.md).
Os resultados descritos na seção v1 abaixo são históricos. Execuções novas ficam em
`artifacts/runs/<run_id>/`, sem sobrescrever o gabarito ou os artefatos recebidos.
Claude nativo é selecionado por `--extractor anthropic`; depende de chave/modelo no processo.
Execuções reais, piloto, precisão CPU e comparação em continuidade:
[relatório de execução](docs/continuation_execution.md). `--env-file .env` carrega
explicitamente a configuração local; não há descoberta automática de `.env`.
Comparação concluída com três embeddings locais e Claude real:
[resultados, custos e pendências](docs/continuation_results.md).

Este projeto implementa um laboratório reproduzível para a pipeline de cadastro:

**pedido → classe PDM → extração → validação → recuperação → identidade → situação cadastral → parecer → gravação simulada**.

A busca é um componente da pipeline. Há três modos comparáveis: textual (BM25), semântico e híbrido (RRF). Regras executáveis da PDM decidem a identidade e preservam a diferença entre igualdade, equivalência e restrição de uso.

## O que está incluído

- Catálogo compilado das 44 classes e 229 definições de atributos da PDM fornecida.
- Base sintética limpa, com seis materiais por classe, identidade única e descrição padronizada.
- Pedidos sintéticos com gabaritos separados, cenários adversariais aplicados como fixtures e divisão por identidade em `dev` e `test`.
- Pipeline executável em modo local e conector opcional de extração com LLM.
- Recuperação BM25, LSA e RRF, com conectores opcionais de embeddings neurais.
- Avaliação da recuperação pura separada da avaliação da decisão final.
- Registro SQLite de simulação, com idempotência por pedido e proteção transacional contra dois cadastros da mesma identidade.
- Testes automatizados e relatório de execução em `artifacts/`.

| Conteúdo gerado | Quantidade |
|---|---:|
| Classes PDM | 44 |
| Definições de atributos | 229 |
| Materiais de referência | 264 |
| Materiais ativos / bloqueados / obsoletos | 176 / 44 / 44 |
| Pedidos e gabaritos correspondentes | 660 |
| Tipos de cenário | 38 |
| Fixtures adversariais isoladas | 8 |

Há 88 identidades novas reservadas para pedidos, ausentes da base de referência. Os casos por classe exercitam reutilização, ausência de obrigatório, dados em anexo, mudança de identidade, item novo e situação cadastral. Casos adicionais cobrem unidades, referências, duplicidade, substituição, conflitos e limites de entrada.

## Limites medidos e explícitos

O backend semântico executado nesta entrega é **LSA local (TF-IDF + TruncatedSVD)**. Ele aprende coocorrência no corpus de materiais/PDM e é um baseline, sem conhecimento pré-treinado de linguagem industrial. Não é um teste de embeddings neurais. Os conectores neurais e de LLM exigem modelo local ou endpoint configurado; falham explicitamente quando indisponíveis, sem troca silenciosa pelo baseline.

O extrator padrão usa nomes de classes, campos rotulados, valores controlados e algumas gramáticas de medidas. Ele não promete compreender qualquer narrativa informal. O benchmark mantém casos de desafio e registra falhas. Para linguagem livre ampla, configure o conector LLM e faça nova avaliação.

O fluxo local é uma orquestração limitada: consulta a PDM, lê texto e anexo, amplia buscas quando necessário e examina substitutos. O modo LLM participa de classificação/extração, sem liberdade para alterar regras ou executar SQL. A entrega não constitui validação de um agente autônomo em produção.

NCM é resolvido exclusivamente pelas regras do **snapshot fornecido**, não pela tabela oficial vigente. CA, referências e materiais gerados são sintéticos. Não consultar fabricantes para enriquecer referências fictícias. Estados de obsolescência são rótulos explícitos de cenário; não são inferidos por idade ou ausência de movimentação.

## Instalação e primeira execução

Requer Python 3.11 ou superior. Em um ambiente virtual:

```bash
python -m pip install -e .
python run.py search --mode hybrid --query "RETENTOR; DIAMETRO EIXO: 25MM; DIAMETRO ALOJAMENTO: 45MM; LARGURA: 7MM; TIPO: BA; MATERIAL: NBR"
```

Para executar também os novos testes do SDK Claude com transporte simulado, instale
`python -m pip install -e ".[claude]"`. Esses testes não exigem chave nem fazem chamadas pagas.

O projeto não exige serviço de banco externo para executar a primeira comparação. Vetores densos ficam em memória e podem ser exportados em NPZ com manifesto. Isso permite testar a recuperação antes de escolher a infraestrutura de produção. Uma futura adoção de pgvector deve manter os mesmos contratos e repetir os benchmarks.

Os arquivos NPZ permitem auditar os vetores e sua origem; não incluem o transformador LSA treinado. Para novas consultas em outro processo, o CLI recria o índice a partir do corpus e da configuração. Esta versão não implementa um serviço de banco vetorial persistente.

Exemplo de pedido incompleto, que deve gerar pendência específica:

```bash
python run.py process --id DEMO-RET-001 --center 1100 --text "RETENTOR; DIAMETRO EIXO: 60MM; DIAMETRO ALOJAMENTO: 80MM; LARGURA: 15MM; TIPO: BA"
```

Para receber um pedido em JSON:

```bash
python run.py process --request-file data/example_request.json --mode hybrid --output artifacts/example_decision.json
```

O arquivo `example_request.json` é gerado a partir de um material da base, com o centro correspondente. A decisão contém atributos, evidências, candidatos, comparação de identidade, perguntas, origem do backend e trace de etapas.

## Recuperação textual, semântica e híbrida

```bash
python run.py search --mode textual --query "filtro hidraulico"
python run.py search --mode semantic --query "filtro hidraulico"
python run.py search --mode hybrid --query "filtro hidraulico"
python run.py search --corpus pdm --mode hybrid --query "retentor para eixo"
python run.py index --corpus materials --output artifacts/index_materials
python run.py index --corpus pdm --output artifacts/index_pdm
```

BM25 ordena coincidências lexicais. LSA usa similaridade de cosseno entre vetores latentes do corpus. RRF combina posições dos resultados, em vez de somar escores de escalas distintas. Scores de busca não são probabilidades de identidade.

O índice contém documentos de materiais ou de classes. Nunca recebe o gabarito, o rótulo do cenário nem as respostas esperadas. O benchmark de recuperação usa os textos dos pedidos, sem filtro de classe obtido do gabarito e sem o resolvedor de identidade. CLI e benchmark usam 128 componentes LSA solicitados, com redução automática ao limite do corpus; a configuração efetiva está no manifesto.

Na pipeline, depois de extrair a classe e os atributos, uma verificação exata de identidade percorre a base canônica pequena. Essa proteção não é contabilizada como sucesso da recuperação. Em escala maior, pode ser um índice relacional com chave de identidade e controle transacional.

## Regras implementadas

Para classes técnicas, a identidade combina classe, substantivo/qualificador e atributos obrigatórios aplicáveis. Atributos opcionais e fabricante complementar não criam uma nova identidade. Para PDM100/PDM110, o núcleo é classe + fabricante + referência; divergência do tipo de produto é encaminhada para revisão de coerência. Pontuação e sufixos de referências não são descartados arbitrariamente.

A validação diferencia ausência, valor inválido, atributo não aplicável e condição ainda desconhecida. As condições dos atributos são compiladas explicitamente. O gerador usa variantes que exercitam as condições aplicadas e não aplicadas.

Descrições são montadas na ordem da PDM. A unidade de cadastro é validada por classe. Medidas têm conversões controladas; uma caixa ou rolo não é convertido para peça ou metro sem fator informado. O cadastro pode estar identificado e ainda ter pendência de NCM.

## Ações de saída

| Ação | Significado |
|---|---|
| REUTILIZAR | Identidade existente e ativa no centro. |
| ESTENDER_CENTRO | Identidade existente e ativa, mas o centro solicitado não consta do registro. |
| PROPOR_CADASTRO | Nenhuma identidade igual no corpus sintético completo, com dados válidos e NCM resolvido pelo snapshot. |
| PENDENTE_INFORMACAO | Faltam obrigatórios, condição de aplicação ou nome permitido. |
| REVISAR_CONFLITO | Valores conflitantes, inválidos ou inconsistência de origem. |
| REVISAR_DUPLICIDADE | Mais de um código ativo para a mesma identidade. |
| REVISAR_BLOQUEIO | Material existente bloqueado, sem substituto aprovado utilizável. |
| REVISAR_OBSOLESCENCIA | Material existente obsoleto, sem substituto aprovado utilizável. |
| INDICAR_SUBSTITUTO | Vínculo estruturado e aprovado da simulação aponta para material ativo. |
| FORA_DA_PDM | A gramática local não reconheceu uma classe. Deve ser reavaliado em linguagem não coberta antes de ampliar a PDM. |
| REVISAR_CLASSIFICACAO | Classe ambígua ou múltiplos produtos no pedido. |
| REVISAR_FISCAL | NCM divergente ou não resolvido pela regra do snapshot. |
| PEDIDO_INVALIDO | Pedido vazio, malformado ou acima do limite local de 50.000 caracteres. |

Equivalência comprovada entre referências de fabricantes diferentes é informação adicional; não funde identidades. A base limpa não contém duplicidade ativa. Fixtures a introduzem apenas no cenário de teste correspondente.

## Regenerar dados, executar testes e avaliar

```bash
python scripts/build_synthetic.py
python scripts/build_cases.py
python -m unittest discover -s tests -v
python scripts/evaluate.py --pipeline-modes textual,semantic,hybrid
```

Os scripts adicionam `src` ao caminho de importação quando necessário. Instalar o projeto com `pip install -e .` também habilita os testes por import normal.

O relatório de avaliação descreve os denominadores de cada métrica. Recuperação usa Recall@k (fração de documentos relevantes recuperados), HitRate@k (ao menos um relevante) e MRR@10 (inverso da posição do primeiro relevante, com zero quando ausente dos dez resultados). Todos os modos chamam `search(k=10)`, mantendo o pool RRF padrão de 50 candidatos por fonte; as métricas vêm desse mesmo ranking operacional. A chave `mrr` é um alias de `mrr_at_10`. Decisões usam ação, classe, extração de atributos e erros por cenário. Casos sem material existente têm relevância vazia e não entram no denominador de Recall de materiais.

Gabaritos são definidos na geração de casos, separados da inferência. `dev` e `test` agrupam variações pela identidade de origem. Toda esta suíte foi usada para integração e correção de erros gerais: o grupo chamado `test` não é um teste cego intocado. O conjunto é sintético e produzido por regras/templates conhecidos; desempenho nele não estima desempenho em pedidos reais. Mudanças de extrator, modelo, versão da PDM ou parâmetros exigem nova avaliação, seguida de uma amostra independente revisada por especialistas.

Para aplicar adversidades, use o avaliador: ele inicia cada fixture a partir de uma cópia da base limpa. `batch` executa pedidos contra a base informada e não aplica fixtures automaticamente:

```bash
python run.py batch --input data/requests.jsonl --output artifacts/batch_clean_base.jsonl
```

## Resultado observado desta versão

Recuperação de materiais, em 472 consultas elegíveis e 473 documentos relevantes no total. Recall é a média por consulta; uma consulta de duplicidade tem dois documentos relevantes.

| Modo | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---:|---:|---:|---:|
| Textual / BM25 | 97,99% | 100,00% | 100,00% | 0,9905 |
| Semântico / LSA | 95,23% | 99,58% | 100,00% | 0,9704 |
| Híbrido / RRF | 97,14% | 100,00% | 100,00% | 0,9848 |

Na recuperação de classes PDM, 568 consultas foram elegíveis. Recall@1 foi 100,00% para BM25 e 99,30% para LSA e híbrido; Recall@5 foi 100,00% nos três modos. BM25 foi o melhor ranking inicial neste corpus controlado; isso não determina o resultado com linguagem real ou embeddings neurais.

A pipeline acertou a ação em 657 de 660 pedidos por modo (99,55%), sem exceções. Os três modos produziram as mesmas ações porque a decisão combina extração, regras e verificação exata de identidade. Esse resultado não substitui as métricas de recuperação.

Três desafios permanecem registrados, com gabarito de reutilização preservado:

| Pedido | Limite observado | Resultado obtido |
|---|---|---|
| REQ-00658 | Não associa as três medidas da frase livre de retentor aos atributos corretos. | PENDENTE_INFORMACAO |
| REQ-00659 | Nome ROLAMNTO com erro de digitação impede classificação conclusiva. | REVISAR_CLASSIFICACAO |
| REQ-00660 | Referência do filtro escrita em frase livre não é extraída. | PENDENTE_INFORMACAO |

Esses casos expõem limites do extrator local, mesmo quando o material relevante aparece na recuperação. A suíte de unidade/integração tem 61 testes aprovados. O log e as versões executadas estão em `artifacts/unit_tests.log` e `artifacts/verification.json`; métricas detalhadas estão em `artifacts/evaluation.json`, e as nove linhas de regressão correspondem aos três desafios repetidos nos três modos.

## Gravação simulada

```bash
python run.py simulate-commit --request-file data/example_new_request.json --db artifacts/demo.sqlite
```

O comando usa somente SQLite local. Consulta o estado atual, revalida a proposta e grava uma identidade única em transação. Repetir o mesmo pedido retorna o resultado anterior. Reusar o ID com conteúdo diferente produz erro. Dois pedidos concorrentes para a mesma identidade criam apenas um material; o outro recebe `JA_EXISTENTE`.

Materiais bloqueados e obsoletos não são recriados para contornar o status. Casos pendentes ou sujeitos a revisão não geram novo material. A simulação aceita o NCM do snapshot e marca a ausência de validação oficial; uma integração produtiva precisa acrescentar essa verificação e as regras de aprovação da empresa.

## Conectar embeddings neurais

Opção local com Sentence Transformers:

```bash
python -m pip install -e ".[neural]"
python run.py search --backend sentence_transformers --model /caminho/do/modelo --mode semantic --query "retentor para eixo"
```

O padrão usa apenas arquivos locais. `--allow-model-download` permite baixar o modelo explicitamente escolhido quando houver acesso de rede. Configure `--query-prefix` e `--document-prefix` conforme a documentação do modelo; alguns modelos usam instruções diferentes para consulta e documento. Escolha e avalie um modelo multilíngue adequado ao português técnico.

Opção de endpoint de embeddings compatível:

```bash
export EMBEDDINGS_API_KEY='defina-no-seu-ambiente'
python run.py search --backend openai_compatible --base-url https://seu-endpoint/v1 --model seu-modelo --mode hybrid --query "retentor para eixo"
```

Não inclua chaves nos arquivos de dados ou no repositório. O conector mantém o modelo e a configuração no manifesto e interrompe a operação se a chamada falhar. O envio externo ocorre apenas quando esse backend é selecionado.

## Conector LLM genérico legado

```bash
export RAG_LLM_BASE_URL='https://seu-endpoint/v1'
export RAG_LLM_MODEL='seu-modelo'
export RAG_LLM_API_KEY='defina-no-seu-ambiente'
python run.py process --extractor llm --request-file data/example_request.json
```

O endpoint deve oferecer `/chat/completions` e resposta JSON. O modelo recebe a classe recuperada e seu esquema completo, trata texto/anexo como dados e retorna valor, origem e trecho para cada atributo. O código verifica se os trechos existem e sustentam os valores. Inferências sem sustentação são encaminhadas para revisão. A validação e a decisão continuam no motor de regras.

Esse conector não foi exercitado contra um serviço externo nesta entrega. Para validá-lo, use a mesma matriz, sem modificar o gabarito para melhorar o resultado, e registre modelo, versão, custos, falhas e latência.

## Estrutura dos arquivos

| Caminho | Função |
|---|---|
| data/pdm_source.json | Conteúdo extraído das abas da PDM fornecida. |
| data/pdm_catalog.json | Catálogo compilado com origem e versão. |
| data/pdm_documents.jsonl | Documentos por classe para recuperação. |
| data/materials.jsonl | Base canônica para a pipeline. |
| data/materials.csv | Exportação tabular da base sintética. |
| data/requests.jsonl | Entradas de teste, separadas dos resultados esperados. |
| data/expected.jsonl | Gabarito exclusivo da avaliação. |
| data/fixtures.json | Alterações adversariais isoladas por cenário. |
| data/coverage.json | Cobertura de classes e famílias de cenário. |
| src/cadastro_rag/ | Implementação da pipeline, recuperação e registro. |
| tests/ | Testes das regras, recuperação, cenários e gravação. |
| artifacts/ | Resultados observados, regressões e índices exportados. |

A planilha de conferência é uma entrega complementar com quatro abas: visão geral, materiais, pedidos e gabarito. As células de texto/anexo dos pedidos mostram prévias de até 500 caracteres; o texto integral está em `data/requests.jsonl`, inclusive o caso acima de 50.000 caracteres. `scripts/build_review_workbook.mjs` usa o ambiente de autoria `@oai/artifact-tool`; ele não é necessário para executar a pipeline Python.

## Referências técnicas

- Fonte normativa do exercício: `03_padrao_cadastro_PDM.xlsx`, abas REGRAS_GERAIS, CLASSES, ATRIBUTOS, NCM_REFERENCIA e vocabulários. O arquivo de origem foi extraído em `data/pdm_source.json`.
- scikit-learn, TruncatedSVD/LSA: https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html
- Sentence Transformers, semantic search: https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html
- pgvector, busca híbrida e índices: https://github.com/pgvector/pgvector

## Próximos passos para produção

Selecionar um modelo neural e um extrator LLM; medir novamente a matriz; revisar os aliases e políticas de substituição; validar com pedidos escritos independentemente por usuários; conectar a fonte atual de materiais e a validação fiscal; implementar regras de aprovação e observabilidade; então avaliar persistência vetorial e desempenho com volume representativo. A referência limpa permite localizar se um erro está na extração, na recuperação ou na decisão antes de introduzir a complexidade da base legada.
