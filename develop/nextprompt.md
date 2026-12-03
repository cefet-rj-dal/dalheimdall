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

## Rollout de paridade R↔Python (continuação — ver `develop/parity.md §6`)
Já committed (13 detectores, guardas R-free em `tests/test_quality_<família>.py` + geradores em
`develop/parity/`): error-based (DDM/EDDM/HDDM/ECDD/CUSUM), ADWIN, PageHinkley, kldist, IKS
(seeded), onlinebcp, dde, LBDD (exato), MCDD (backend). Contrato/higiene e invariantes-scipy
separados em `test_quality_contract.py` / `test_quality_math.py`.

**Pendentes — família "janela grande" (M-E4 restante).** Exigem um stream congelado maior
(≥ ~2–4k pontos) e/ou parâmetros reduzidos, porque os defaults têm janelas/baselines grandes;
são determinísticos → meta de paridade **exata (≤1e-9)**. Para cada um: criar o gerador
`develop/parity/<fam>.R` (lê um `*_stream.csv` congelado, `fit()` + loop `update_state`), o
`<fam>_ref.json` committed e a guarda `tests/test_quality_<fam>.py`:
- `dfr_psi` → `DfrPsi` (PSI; `n_reference`/`window_size` ~1000 → reduzir e/ou stream maior).
- `dfr_cosine` → `DfrCosine` (similaridade cosseno; `n_reference`=1000).
- `dfr_eikmeans` → `DfrEikmeans` (k-means incremental; `n_train`=2000 — checar RNG do k-means:
  se estocástico, tratar como seeded/agreeing-regime, não exato).
- `dfr_mmqt` → `DfrMmqt` (quantis multi-manifold; `n_train_batches`=64 — idem RNG).
- `dfr_greedyks` → `DfrGreedyks` (`reference_size`=1000, `cdf="norm"`).
- `dfr_qts` → `DfrQts` (`window_size`=500, `reference_size`=1500).
- `dfr_llr2` → `DfrLlr2` (`n_baseline`=4096 — stream grande).

**Deferidos (natureza diferente, não "janela grande"):**
- *Estocásticos cross-language*: `DfrKswin` (R `sample` ≠ numpy RNG), `DfrPadd` (rede neural).
  Verdict alvo: agreeing-regime/distribucional, não exato.
- *Torch/pesados*: `dfr_aedd`→`DfrAedd` (autoencoder), `dfr_studd`→`DfrStudd` (teacher/student).
- *Adaptação*: `DriftWorkflow`/`AdpRetrain`/`AdpRecurrent` — invariante = índices de evento
  (retrain/recur) sobre stream congelado.
- Construir o `develop/mapeamento.md` com a matriz autoritativa de detectores quando o rollout
  fechar (M-E5 restante).
