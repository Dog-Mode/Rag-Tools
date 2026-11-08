# Continuidade verificada em 2026-11-07

Este MVP é um experimento local, separado dos contratos de produção do cadastro/worker.
O kit original está em `../handoff_claude_code` relativamente a este documento.
Nenhum arquivo de dados ou gabarito v1 foi regenerado. O grupo `test` continua sendo
regressão histórica usada na integração, sem alegação de teste cego.

## Arquitetura

```mermaid
flowchart LR
    Entrada[Pedido e fontes originais] --> Guarda[Classificacao contextual e multi-item]
    Guarda --> Interpretacao[Regras ou Claude nativo]
    Interpretacao --> Evidencia[Verificacao de fontes e associacao]
    Interpretacao --> Erro[Erro de execucao sem proposta]
    Evidencia --> Busca[Busca candidatos]
    Busca --> Decisao[Identidade e decisao em Python]
    Decisao --> Revisao[Revisao ou simulacao separada]
    Provider[Provider compartilhado e cache] --> PDM[Indice PDM]
    Provider --> Materiais[Indices de materiais e fixtures]
    PDM --> Interpretacao
    Materiais --> Busca
```

[Diagrama editável](diagrams/claude_embeddings.drawio). XML validado; não foi renderizado.

## Mudanças explícitas nos contratos propostos

| Proposta | Implementação e justificativa |
|---|---|
| Kit dentro do MVP | Na migração para Rag-Tools, o kit passou para `handoff_claude_code/` na raiz. Conteúdo original intacto. |
| Schema com evidência repetida | Cópia empacotada usa `definitions/evidence` e `$ref` local. Mesma estrutura de saída, menos tipos nullable repetidos na gramática. Validação com ambos os schemas nos testes. Aceitação real confirmada no smoke Sonnet com limite 8.192. |
| `valor_original` e normalização | Fonte literal, offsets de caracteres, caminho do formulário, regra `pdm.normalize_value.v1` e estado na evidência. Nenhuma regra inventada pelo modelo é aceita. |
| Associação sugerida pelo LLM | Parser independente verifica a citação e o valor/campo. Trecho numérico isolado é rejeitado. Contextos não suportados exigem revisão. Isso limita a cobertura do LLM deliberadamente. |
| Negação/correção | Encaminhamento conservador; não resolve escopo de negação automaticamente. `NAO FACEADO` é valor controlado do PDM e tem exceção explícita. |
| Estados do schema | Confirmada exige item único, classe conhecida e fonte discriminante. Ambiguidade lexical/multi-item é protegida antes da chamada; parser desconhecido gera revisão, não prova FORA. |
| Anthropic | SDK oficial 2.6.x, Messages, `output_config.format`, sem parâmetros de amostragem. Só o SDK retenta, até o limite; cliente compartilhado e concorrência limitada. Falha retorna ERRO_EXECUCAO. |
| .env | Variáveis do processo por padrão; `--env-file` permite leitura explícita com allowlist, sem interpolação/execução e sem expor valores. Não há descoberta automática. Exemplo em `config/env.example`. |
| Perfis | Cópias em `config/` com revisões imutáveis observadas na pré-verificação. Os JSON originais continuam consumíveis. Voyage não é implementado e é rejeitado explicitamente. |
| Providers/caches | Um provider por experimento, compartilhado pelos corpora/fixtures. Cache em memória, isolado por revisão/papel/prompt/tokenizer/comprimento/dimensão/precisão/L2/texto. Índices não compartilham espaços entre modelos. |
| Prompt ausente/vazio | `None` não sobrescreve prompt do modelo; `""` o desativa intencionalmente. Perfis especificam cada papel; aplicação ocorre uma vez. |
| Carregamento lazy | CLI, avaliador e pipeline são lazy. Construtor direto de Retriever mantém `lazy=False` por compatibilidade dos testes e API anteriores. Use `lazy=True` para BM25 sem carregar neural. |
| Benchmark | A recupera globalmente, sem gabarito como filtro/entrada; grava rankings completos e métricas por classe/status/cenário/identidade. Regressão fim a fim preserva comparação histórica. C exige Claude explícito e um perfil selecionado; não escolhe finalistas. B com contexto congelado ainda depende de dados revisados e não está implementada. |
| Execuções | Diretório novo por run_id; recusa sobrescrita. Manifesto inclui hashes dos dados/fontes/configuração, versões e erros sanitizados. Não registra chaves. |
| Recursos | CPU é explícita neste hardware. `--batch-size` permite alterar o batch com registro. Memória RSS é amostrada a cada 100 ms; VRAM não é inventada. Runs anteriores ao sampler têm apenas snapshot ou observação externa. |
| Métricas | Denominador zero → null. Acrescenta reutilização incorreta, proposta indevida, revisão, precisão de todos os atributos emitidos e destino de substituição com vínculo aprovado. Precisão contra anotação v1 não é homologação semântica de casos ambíguos. |

As regras ainda não comprovam toda expressão de português. Quando associação não é
verificável pelas gramáticas disponíveis, o resultado correto é pendência/revisão.
Um LLM não torna o cadastro produtivo, nem autoriza escrita na base mestre.

Continuação com API real, correção do verificador e representação comum dos embeddings:
[execução e limitações](continuation_execution.md). Os resultados v1 deste documento
continuam históricos; novas configurações e runs não os sobrescrevem.

## Comandos

PowerShell, na raiz `Rag-Tools` (layout atual):

```powershell
py -3.12 -m venv .venv
uv pip install --python .venv/Scripts/python.exe -e '.[claude,neural]'
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m unittest discover -s handoff_claude_code/tests_to_add -v
.venv/Scripts/python.exe scripts/evaluate.py --pipeline-modes textual,semantic,hybrid
.venv/Scripts/python.exe scripts/evaluate.py --config config/experiment_plan.json --stage A_retrieval --profile bm25
.venv/Scripts/python.exe scripts/preflight_embeddings.py --allow-model-download --output artifacts/runs/preflight-new.json
.venv/Scripts/python.exe scripts/evaluate.py --config config/experiment_plan.json --stage A_retrieval --profile all --allow-model-download --device cpu --batch-size 1
```

Instale a variante CPU do torch quando aplicável, seguindo as instruções oficiais.
O último comando requer espaço para os pesos e memória disponível. E5 falha, sem truncar,
com os documentos PDM completos que ultrapassam seu limite de 512 tokens.

Descoberta da conta e execução real são comandos separados:

```powershell
$env:ANTHROPIC_API_KEY = '<chave-local>'
.venv/Scripts/python.exe scripts/claude_smoke.py --list-models --output-dir artifacts/runs/claude-models-new
$env:CLAUDE_MODEL = '<ID-disponivel-na-conta>'
.venv/Scripts/python.exe scripts/claude_smoke.py --output-dir artifacts/runs/claude-real-new --pilot 20
.venv/Scripts/python.exe run.py process --mode textual --extractor anthropic --request-file data/example_request.json
```

Não escolha ID por nome presumido. O script verifica a lista retornada pela conta.
`--claude-model`, `--llm-system-file` e `--llm-prompt-version` propagam modelo/prompt
pelo CLI e pelo avaliador. Orçamentos vêm do ambiente ou dos valores do plano no avaliador.
Mocks nunca contam como chamadas reais; as execuções retornam `execution_kind`.
O smoke interrompe o piloto se a primeira chamada falhar.

## Pendências registradas antes da continuação

Esta lista registra o estado anterior à disponibilização da chave. A continuação
executou Claude real, três embeddings, representação comum, splits versionados,
intervalos por identidade e diagnósticos B/C. Consulte os
[resultados atuais](continuation_results.md) e o [protocolo executado](continuation_execution.md).
Homologação humana e pedidos independentes continuam pendentes.

1. Homologar com especialista a ordem de medidas narrativas de REQ-00658; preservar a v1.
2. Definir representação comum de recuperação PDM (compacta ou chunks agregados por classe),
   em experimento separado para todos os modelos, pois cinco documentos excedem 512 tokens no E5.
   Carregar sempre o schema completo após recuperar a classe. Não cortar atributos silenciosamente.
3. Disponibilizar chave/modelo Claude para smoke e piloto reais. Mocks não avaliam sua qualidade.
4. Garantir espaço/memória para executar a matriz neural completa no mesmo protocolo/hardware.
5. Criar 220–440 pedidos independentes com especialistas, anotar compatíveis/negativos/perguntas,
   ampliar vizinhos técnicos e congelar os grupos antes de ajustar prompts. As 12 sementes do kit
   são desenvolvimento não homologado e não viraram gabarito novo.
6. Implementar rodada B de contexto fixo; depois escolher finalistas em desenvolvimento para C.
   Ainda faltam intervalos por identidade, métricas homologadas de perguntas e validação completa
   de descrição/unidade/NCM/evidência das propostas contra um snapshot de referência revisado.
7. Versão nova dos splits estratificados, com comparação antes/depois e sem alterar v1.
8. Banco vetorial produtivo, ERP, aprovação operacional e vigência fiscal seguem fora do incremento.

Referências primárias verificadas nesta implementação: [Anthropic structured outputs](https://platform.claude.com/docs/en/build-with-claude/structured-outputs),
[Messages](https://platform.claude.com/docs/en/api/messages), [SDK oficial](https://github.com/anthropics/anthropic-sdk-python),
[Sentence Transformers](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html),
[BGE](https://huggingface.co/BAAI/bge-m3), [Qwen](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
[E5](https://huggingface.co/intfloat/multilingual-e5-large-instruct).
