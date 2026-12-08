# Planejamento — dalheimdall (port Python do heimdall)

> Documento vivo. **Contém só o que resta fazer.** Todo o histórico concluído (incluindo o
> fechamento da **Fase E** de paridade R↔Python) está em `historico.md`; a norma canônica de
> 3 camadas está em `parity.md`; e os resultados/veredictos em `parity_result.md`.

Última atualização: 2026-12-08

---

## O que falta no Python (`dalheimdall`)

Nenhum item de desenvolvimento ou paridade pendente (Fase E 100% encerrada; 119 testes verdes;
66/66 exemplos em paridade 1:1 com o R `heimdall`).

## Manutenção / Pendências externas

- **Submissão ao CRAN (Eduardo faz):** submeter o R `heimdall 1.5.727` (ou alinhado à versão
  vigente `1.5.737`), com vignettes.
- **Sincronização contínua** com futuras versões do R `heimdall`; releases com bump coordenado
  em `pyproject.toml` e `src/dalheimdall/__init__.py` (sequência Boeing conduzida pelo Python).
