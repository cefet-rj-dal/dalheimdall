# Kickoff — dalheimdall v1.0.717 (Produção)

## Estado
- **Versão atual:** `1.0.717` (`Development Status :: 5 - Production/Stable`), sincronizada em
  `pyproject.toml` e `src/dalheimdall/__init__.py` (versionamento Boeing: `1.0.707` → `1.0.717` →
  `1.0.727` ...).
- **Repositório GitHub:** renomeado de `pyheimdall` para `cefet-rj-dal/dalheimdall`.
- **Port 100% completo** do R `heimdall` (`1.5.0`): 30 detectores, workflows adaptativos
  (`AdpRetrain`, `AdpRecurrent`), geradores de benchmark (`dsg_*`), docstrings completas com
  citações bibliográficas e DOIs conferidos 1:1 com o R, e **62 exemplos + 16 READMEs**
  organizados semanticamente em `examples/` (`detection/`, `online-prediction/`,
  `concept-management/`) em paridade 1:1 com o R.
- **Mudanças da `1.0.717`:**
  - URLs em `pyproject.toml` e `README.md` atualizadas de `pyheimdall` para `dalheimdall`.
  - Link `examples/README.md` no `README.md` convertido para URL absoluta do GitHub (corrigindo o
    link quebrado na página do PyPI) e adicionado `Examples` em `[project.urls]`.
- **Verificação:** `pytest` (69 passed), `ruff check src tests` (0 erros), `python -m build` e
  `twine check dist/*` aprovados.

## Próximos passos
- Commit/push na `main` e publicação da `1.0.717` no PyPI (`twine upload dist/*`).
- Manutenção contínua e sincronização com futuras versões do R `heimdall` (`> 1.5.0`).
