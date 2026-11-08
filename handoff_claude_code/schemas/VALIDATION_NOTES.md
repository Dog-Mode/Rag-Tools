# Validações além do JSON Schema

Este schema é um contrato proposto para a interpretação do Claude. Sua conformidade estrutural não prova correção semântica. O adaptador atual precisa ser alterado para consumi-lo. Confirmar suporte ao schema no modelo/SDK escolhido antes da chamada real.

Regras adicionais em Python:

- CONFIRMADA exige classe existente, evidência discriminante e somente um item conclusivo.
- MULTIPLOS_ITENS não pode virar decisão única que descarte um dos itens; id_pdm global deve ficar nulo.
- Estados inconclusivos mantêm id_pdm nulo; candidatos ficam na lista própria.
- Offsets são índices de caracteres no texto original, início inclusivo e fim exclusivo. Verificar limites e igualdade com trecho; não aplicar offsets do texto normalizado ao original.
- Para formulário, validar caminho e valor na estrutura original, sem exigir offsets textuais.
- PRESENTE exige valor_original e fonte. AUSENTE usa valor nulo e não inventa citação.
- Verificar associação do valor ao campo: trecho real com número isolado é insuficiente.
- Derivação exige regra identificada disponível na versão PDM/normalizador. Uma regra inventada pelo modelo é rejeitada.
- Negação, alternativas e correções posteriores precisam ser representadas; não agregar todos os valores citados como fatos simultâneos.
- Checar conflitos entre fontes e preservar divergências conhecidas pelo extrator local.
- A normalização, identidade e decisão pertencem ao backend. O schema não autoriza escrita no cadastro.
- Classes/campos desconhecidos e propriedades sem contrato produzem revisão ou erro de validação, nunca nova identidade automática.

Listas vazias são estruturalmente permitidas para expressar ausência de informação. O verificador de domínio aplica exigências condicionais. Não acrescentar restrições de schema que a API escolhida não suporte sem verificar documentação e smoke test.
