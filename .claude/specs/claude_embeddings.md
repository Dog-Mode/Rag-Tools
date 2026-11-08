# Continuidade Claude e embeddings

## Overview
Continuação do MVP isolado Rag-Test. Não altera contratos entre microserviços nem escreve no ERP.
Kit original em ../handoff_claude_code permanece imutável. Analogia: extraction.py,
pipeline.py, retrieval.py e scripts/evaluate.py. Convenções locais existentes prevalecem.

## Requirements
1. REQ-1: preservar dados/gabaritos e artifacts originais; reexecutar referência e regressões vermelhas.
2. REQ-2: evidência exige associação campo/valor verificável, fonte original e normalização rastreável.
3. REQ-3: multi-item e ambiguidade não podem ser descartados pelo LLM; homônimos exigem contexto.
4. REQ-4: Anthropic nativo opt-in, schema do kit, metadados separados, orçamento, timeout,
   concorrência e retries limitados exclusivamente no SDK. Falhas não são decisões de cadastro.
5. REQ-5: benchmark recebe configurações completas por corpus; provider compartilhado,
   cache por configuração/texto e índices isolados. BM25 não carrega embeddings.
6. REQ-6: runs exclusivos registram configuração, hashes, versões, rankings, falhas e métricas.
7. REQ-7: distinguir mock de execução real; nenhum vencedor antes da comparação.

## Interface
CLI mantém regras locais e conector genérico explícito. Acrescenta extractor=anthropic,
--claude-model e --config/--profile no avaliador. Variáveis lidas do processo, sem carga
implícita de .env. Schema de interpretação copiado sem alterar o contrato proposto.
Perfis do kit continuam entradas propostas: consumidor valida e rejeita recursos não implementados.

## Behaviour
Classificação lexical protege múltiplos itens antes do LLM. Interpretação Anthropic recebe
pedido e contexto PDM completo; Python verifica fontes/offsets e associação conservadora.
Provider → dados + metadados → verificador → normalizador/validador → busca → regras.
Sem regra comprovada, associação incerta vira revisão. Convenção narrativa REQ-00658
continua pendente de revisão técnica; v1 não muda.
Embeddings: provider compartilhado para PDM/materiais/fixtures; cache separado por papel,
prompt efetivo, revisão, tokenizer, comprimento, precisão, dimensão, normalização e texto.
Token overflow falha explicitamente, sem truncar. Nenhum fallback para LSA.

## Test Cases
61 testes originais, quatro regressões do kit, evidência trocada/negada/conflitante,
offsets falsos, multi-item mesma classe, homônimos LUVA/TE/ROL, falhas Anthropic,
prompt ausente versus vazio, carga lazy, cache e propagação de configurações.

## Grilling do plano
| Gravidade | Evidência | Falha | Resolução |
|---|---|---|---|
| Blocker | extraction.py:extract_llm | número isolado atribuído a qualquer dimensão | verificação independente da associação, testes adversariais |
| Blocker | pipeline.py:process | LLM reduz duas classes a uma | multi-item/ambiguidade protegidos antes da interpretação |
| Serious | retrieval.py:Retriever.__init__ | BM25 carrega neural e fixture recarrega pesos | lazy + provider/cache compartilhados |
| Serious | scripts/evaluate.py:evaluate | nome backend sem modelo/prompt efetivo | configuração por corpus e manifesto de execução |
| Serious | ASSUMPTION: checar ambiente sem revelar segredos | credenciais/pesos podem não existir | registrar indisponibilidade; não simular resultado real |
| Minor | git switch bloqueado por AGENTS.md local | branch remota apagaria alterações anteriores | branch criada do HEAD atual, exceção documentada |

Hipótese de maior risco: confundir citação verdadeira com fato verdadeiro. A prova barata é
trocar eixo/alojamento mantendo números literais e exigir revisão. O desenho mais forte
mantém o LLM como proponente e requer validação determinística antes de qualquer decisão.
Não há blocker aceito sem mitigação. Homologação humana e avaliação real são limites explícitos.

## Continuação autorizada com chave local
REQ-8: carregar apenas o .env explicitamente selecionado, sem interpolação/execução,
sem sobrescrever variáveis do processo e sem incluir valores secretos em artefatos.
REQ-9: descobrir modelos/capacidades na conta, executar um smoke e piloto de 20 antes
de ampliar chamadas pagas. Preservar respostas falhas, tokens, truncamentos e revisões.
REQ-10: experimento novo `pdm_chunks_chars_v1`: todos os modelos recebem os mesmos
chunks PDM, preservando o texto integral com offsets. Agregação por classe ANTES do
top-k e RRF, usando o melhor chunk de cada fonte. Esquema completo continua vindo do
catálogo canônico. Não alterar a referência full_document v1 nem usar rótulos no índice.
REQ-11: executar três embeddings em CPU/batch1 de forma sequencial com cache por
configuração; registrar comprimentos e latência de consultas inéditas separada do cache.
REQ-12: rodadas B/C nesta continuação são diagnósticos de desenvolvimento sintético;
não substituem revisão humana, dados independentes ou homologação de REQ-00658.

Grilling adicional: repetir chunks de uma classe pode inflar Recall e RRF
(retrieval.py:search). Mitigação: agrupar cada ranking por id_pdm antes de limitar/fundir,
testar adversarialmente dez chunks da mesma classe e preservar a evidência do chunk vencedor.
Segredo em .env não é configuração de benchmark exportável (experiments.py:manifest).
Mitigação: allowlist de nomes e manifesto contendo apenas caminho/nomes carregados.
