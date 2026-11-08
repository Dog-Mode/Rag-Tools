# Migração de Rag-Test para Rag-Tools

Esta entrega substitui o código anterior de busca tabular/demo PDM001 pelo MVP
validado em `services/Rag-Test/cadastro_rag_mvp`. O pacote `cadastro_rag`, scripts,
testes e configuração ficam na raiz do Rag-Tools; o kit proposto fica em
`handoff_claude_code/`. Não há endpoint HTTP ou integração produtiva nesta entrega.

## Executar neste checkout

```powershell
uv sync --locked --extra claude
uv run --no-sync python -m unittest discover -s tests -v
uv run --no-sync python -m unittest discover -s handoff_claude_code/tests_to_add -v
uv run --no-sync python run.py process --request-file data/example_request.json --mode textual
```

Para embeddings locais, acrescente `--extra neural` ao `uv sync`. O modo textual
funciona sem carregar modelo neural. O exemplo `.env.example` contém somente
placeholders; `--extractor anthropic --env-file .env` usa a configuração local
explícita, sem expor a chave. Não há chamada paga nos testes unitários.

## Dados e históricos

O snapshot de 660 pedidos, gabaritos, catálogo e 264 materiais foi copiado sem
regeneração. Todos os artefatos históricos também foram copiados integralmente.
Esses arquivos ficam em `data/` e `artifacts/`, ignorados pelo Git conforme as
regras do repositório sobre dados gerados. O commit contém código, contratos,
testes, configurações com placeholders e relatórios Markdown.

Um clone novo precisa receber o mesmo snapshot antes dos testes e benchmarks.
No workspace original, o snapshot foi preservado em
`artifacts/archived-rag-test/retired-workspace/cadastro_rag_mvp/`. Um clone novo deve
receber essa cópia do operador. Se `data/` e `artifacts/` ainda não existirem no clone:

```powershell
$snapshotRoot = '<pasta-do-snapshot-preservado>'
Copy-Item -LiteralPath (Join-Path $snapshotRoot 'data') -Destination . -Recurse
Copy-Item -LiteralPath (Join-Path $snapshotRoot 'artifacts') -Destination . -Recurse
```

Não substitua um snapshot já existente nem gere gabaritos para melhorar resultados.
O diretório `services/Rag-Test` foi retirado do workspace ativo após conferir 315
arquivos de dados/históricos idênticos. A revisão automática bloqueou a exclusão
recursiva; a pasta foi movida de forma reversível para
`artifacts/archived-rag-test/retired-workspace/`, ignorada pelo Git. Antes disso,
87 arquivos de código/contratos foram arquivados e conferidos em `original-source.tar.gz`.
A implementação anterior do Rag-Tools foi preservada e conferida por hash em
`artifacts/archived-rag-test/previous-rag-tools/Rag-Tools-before-migration-20261107-223731/`.
A chave permanece no `.env` ativo do Rag-Tools; o `.env` da pasta arquivada foi
substituído por um aviso sem credenciais, após confirmar igualdade das duas cópias.
Arquivos de Excel e SQLite abertos por outros processos foram mantidos no lugar;
os XLSX e bancos legíveis também têm cópia no backup. Dois arquivos temporários
`~$` do Excel não puderam ser copiados e permanecem intactos no diretório original.
O ambiente virtual anterior foi preservado; o pacote novo foi instalado nele.

## Adaptações de caminhos

Somente os consumidores do kit em testes e scripts passaram de uma pasta irmã
para `PROJECT / "handoff_claude_code"`. O conteúdo do kit e seus testes de aceitação
não foram alterados. Use agora `--env-file .env`, a partir da raiz deste repositório.
O manifesto passa a calcular hashes somente dos onze arquivos do contrato de snapshot;
arquivos legados e temporários do Excel não são entradas do benchmark. Uma regressão
garante que um arquivo alheio e bloqueado não seja sequer aberto para calcular hashes.
Manifestos e logs de execuções antigas preservam os caminhos originais: são registros
históricos e não foram reescritos para aparentar novas execuções.

Os resultados reais anteriores estão em [continuation_results.md](continuation_results.md).
Não foram repetidas chamadas ao Claude nem avaliações neurais durante a migração.
O benchmark histórico com regras e os testes são reexecutados nesta localização.
Cadastro produtivo, ERP, validação fiscal e homologação independente continuam pendentes.

## Verificação na nova localização

- 101 testes do projeto e 4 regressões do kit aprovados, com códigos de saída zero.
- Benchmark com regras: 657/660 ações corretas em textual, semantic/LSA e hybrid;
  nenhuma exceção. Os três desafios históricos permanecem no resultado.
- 315 arquivos de dados/artefatos conferidos contra Rag-Test, sem mudanças.
- Conteúdo preparado para commit examinado: nenhuma ocorrência da chave e nenhum
  diretório gerado. Os bytes originais do kit são preservados por `.gitattributes`.
- Lock de dependências validado com `uv lock --check`.

Logs e resultados locais: `artifacts/runs/migration-test-exits.json` e
`artifacts/runs/rag-tools-migration-regression-verified/legacy/`.
