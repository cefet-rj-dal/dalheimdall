# Kickoff — dalheimdall v1.0.707 (Produção)

## Estado
- **Versão em produção:** `1.0.707` (`Development Status :: 5 - Production/Stable`), sincronizada em
  `pyproject.toml` e `src/dalheimdall/__init__.py`.
- **Port 100% completo** do R `heimdall` (`1.5.0`): 30 detectores, workflows adaptativos
  (`AdpRetrain`, `AdpRecurrent`), geradores de benchmark (`dsg_*`), docstrings completas com
  citações bibliográficas e DOIs conferidos 1:1 com o R, e **63 exemplos 1:1** renderizados em
  `examples/` com gráficos e links validados.
- **Verificação:** `pytest` (69 passed), `ruff check src tests` (0 erros), `python -m build` +
  `twine check dist/*` aprovados.

## Próximos passos opcionais
- Publicação no PyPI (`twine upload dist/*`) caso ainda não tenha sido disparada.
- Manutenção contínua e sincronização com futuras versões do R `heimdall` (`> 1.5.0`).
