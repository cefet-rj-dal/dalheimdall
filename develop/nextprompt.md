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

## Rollout de paridade R↔Python — plano para FECHAR (ver `develop/parity.md §6`)

> **Contexto dos demais ports (não precisam de ação):** `pytspredit`, `pyharbinger` e
> `pydaltoolboxdp` têm a matriz de paridade **completa** (guardas R-free 1:1 com refs JSON;
> `pydaltoolboxdp` em Profile D, revalidado isolado 2026-11-28). `pydaltoolbox` está completo:
> 3 famílias por ref JSON (feature_selection/patterns/transforms) + 3 por guarda de qualidade
> com tolerância frouxa, por desenho (classification/clustering/regression — invariante é
> pureza/acurácia/R², não byte-level, porque são learners estocásticos). **`dalheimdall` é o
> único com rollout aberto** — é o que este arquivo fecha.

**Já committed (13 detectores)** — guardas R-free em `tests/test_quality_<família>.py` +
geradores + `<fam>_ref.json` em `develop/parity/`: error-based (DDM/EDDM/HDDM/ECDD/CUSUM),
ADWIN, PageHinkley, kldist, IKS (seeded), onlinebcp, dde, LBDD (exato), MCDD (backend).
Contrato/higiene e invariantes-scipy separados em `test_quality_contract.py` /
`test_quality_math.py`.

### Receita por família (repetir para cada item abaixo)
1. **Congelar o stream** adequado em `develop/parity/<fam>_stream.csv` (seeded uma vez,
   committed). Para "janela grande": ≥ ~2–4k pontos **ou** reduzir `n_reference`/`window_size`/
   `n_train` nos construtores para caber no stream de 160 pontos já existente — documentar a
   escolha no header do gerador.
2. **Gerador** `develop/parity/<fam>.R`: `pkgload::load_all("c:/Git/dal/heimdall")`, lê o CSV,
   `fit()` + loop `update_state()` capturando **a coluna numérica por passo E o booleano de
   drift por passo**, grava `<fam>_ref.json` (mesmo esquema das famílias já committed).
3. **Guarda** `tests/test_quality_<fam>.py`: carrega o JSON (R-free em tempo de teste), compara
   a coluna numérica com `np.testing.assert_allclose(atol=1e-9, rtol=0, equal_nan=True)`, o
   vetor de drift exato, o índice do primeiro drift e o sticky `drifted`.
4. **Veredito** na matriz `parity.md §5`: exato (≤1e-9) se determinístico; senão backend/seeded
   com evidência (nunca "benigno" sem re-rodar sob seed/regime).
5. **Regenerar e rodar:** `Rscript develop/parity/<fam>.R` → `pytest -q tests/test_quality_<fam>.py`.

### Fila "janela grande" (M-E4 restante — determinísticos → meta exata ≤1e-9)
- [ ] `dfr_greedyks` → `dfr_greedyks` (`reference_size`=1000, `cdf="norm"`) — começar por este
      (determinístico, já há `ks_sf`==`kstwo` locked em `test_quality_math.py`).
- [ ] `dfr_qts` → `dfr_qts` (`window_size`=500, `reference_size`=1500).
- [ ] `dfr_psi` → `dfr_psi` (PSI; `n_reference`/`window_size` ~1000 → reduzir e/ou stream maior).
- [ ] `dfr_cosine` → `dfr_cosine` (similaridade cosseno; `n_reference`=1000).
- [ ] `dfr_llr2` → `dfr_llr2` (`n_baseline`=4096 — exige stream grande).
- [ ] `dfr_eikmeans` → `dfr_eikmeans` (k-means incremental; `n_train`=2000 — **checar RNG**: se
      estocástico cross-language, tratar como seeded/agreeing-regime, não exato).
- [ ] `dfr_mmqt` → `dfr_mmqt` (quantis multi-manifold; `n_train_batches`=64 — idem RNG).

### Deferidos (natureza diferente — tratar por último, com invariante próprio)
- [ ] *Estocásticos cross-language*: `dfr_kswin` (R `sample` ≠ numpy RNG), `dfr_padd` (rede neural)
      → veredito **agreeing-regime/distribucional**, não exato.
- [ ] *Torch/pesados*: `dfr_aedd`→`dfr_aedd` (autoencoder), `dfr_studd`→`dfr_studd`
      (teacher/student) → fixar seed torch + comparar decisão/regime.
- [ ] *Adaptação*: `DriftWorkflow`/`AdpRetrain`/`AdpRecurrent` → invariante = **índices de evento**
      (retrain/recur) sobre stream congelado.

### Fechamento (M-E5 restante)
- [ ] Construir `develop/mapeamento.md` com a matriz autoritativa de todos os detectores
      (categoria × R → Py × veredito), espelhando `pytspredit/develop/mapeamento.md`.
- [ ] Atualizar `parity.md §6` marcando M-E4/M-E5 como **done** e a tabela §5 sem linhas `(rollout)`.
- [ ] `pytest -q` verde no pacote inteiro; `ruff check src tests` 0 erros; commit + push.

**Pré-requisito de ambiente:** `dalheimdall` instalado editável (`pip install -e .`), R 4.5.0 em
`/c/R/R-4.5.0/bin/Rscript.exe`, checkout R em `c:/Git/dal/heimdall`. Regra de ouro: bug em
qualquer lado corrige-se **nos dois** (pedir OK do Eduardo antes de editar o R).
