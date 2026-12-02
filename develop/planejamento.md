# Planejamento — dalheimdall (port Python do heimdall)

Somente o que vem a seguir. O que já foi feito vai para `historico.md`; a correspondência
de classes e funções R↔Python está em `mapeamento.md`. Ao concluir um passo, mover o relato
para `historico.md` e atualizar este arquivo e `nextprompt.md`.

**Projeto:** port Python do pacote R **heimdall** (CEFET/RJ, lab DAL — *Drift Adaptable Models*),
preservando a **Experiment Line** sobre `pydaltoolbox` (`DalBase`/`DalTransform`/`DalLearner`) e o
contrato uniforme de detecção (`fit`/`update_state`/`reset_state`/`drifter_input`, `drifted`
sticky, `drifter_output` por observação) e de adaptação (`DriftWorkflow`, `AdpRetrain`,
`AdpRecurrent`).

**Princípios (herdados do `pydaltoolbox`):**
- Núcleo leve: `pydaltoolbox`, `numpy`, `pandas`, `scipy`, `scikit-learn` (zero dependências
  pesadas obrigatórias; redes neurais leves e autodiff portados em `numpy` fielmente ao R).
- **Quality-faithful:** parâmetros default, fórmulas, estatísticas e colunas de `drifter_output`
  espelhando o R `heimdall` (versão de referência `1.5.0`).
- **Docstrings obrigatórias:** Teoria + `References:` (paper/autor original) + `Porting:`
  (`Mirrors <arquivo>.R. Fidelity: exact|approximate|adapted`).
- **Bug em qualquer lado → corrigir nos dois** (pedir OK antes de editar o R).
- **Produção (`1.0.707+`):** publicado no PyPI; novas releases exigem bump coordenado de versão
  em `pyproject.toml` e `src/dalheimdall/__init__.py`.

---

## Bloco A / v0.1.0 — Fundação + Núcleo + Detectores Clássicos (✅ CONCLUÍDO — ver `historico.md`)
Scaffolding, núcleo/contrato, métricas, transforms, normalização, memória, `st_drift_examples` e
12 detectores clássicos (error-based + univariados + multivariados). 18 testes verdes, ruff limpo.

---

## Bloco B / v0.2.0 — Workflows Adaptativos (`adp_retrain` e `adp_recurrent`) (✅ CONCLUÍDO — ver `historico.md`)
`AdpRetrain`, `AdpRecurrent`, `Concept`/`ConceptPool`, trainers, políticas, seletores (`SlctPsi`,
`SlctErrorMetrics`, `SlctPsiThenBest`, `SlctPsiThenError`, `SlctAe`), evictors (`EvtLeastUsed`,
`EvtRedundant`), rankers e derivações `adapt_*`/`recurrent_*`. 23 testes verdes, ruff limpo.

---

## Ciclo 1 / v0.3.0 — Detectores Estatísticos e de Sketch Recentes (✅ CONCLUÍDO — ver `historico.md`)
`DfrPsi`, `DfrCosine`, `DfrEikmeans`, `DfrMmqt`, `DfrOnlinebcp`, `DfrFastlr`, `DfrGreedyks`,
`DfrIks` + helpers (`psi`, `cosine_score`, `eikmeans*`, `mmqt*`, `online_bcp`, `fastlr_split`,
`ks_sf`, `GreedyKS`, `iks_ca`, `IKS`).

---

## Ciclo 2 / v0.4.0 — Detectores Multivariados Estruturais, Ensembles e Benchmarks (✅ CONCLUÍDO — ver `historico.md`)
`DfrQts`, `DfrDde`, `DfrLlr2`, `DfrStudd`, `DfrProton`, `DfrEnsemble` (`ensemble_vote`) e
módulo completo `benchmark.py` (`dsg_*`).

---

## Ciclo 3 / v0.5.0 — Detectores Neurais / Change-Point Profundos (✅ CONCLUÍDO — ver `historico.md`)
`DfrPadd`, `DfrMcd`, `DfrIndid` (`indid`, `indid_predict`), `DfrWwAggr` (`wwaggr`,
`cpd_ensemble`, `cpd_ensemble_fit`, `cpd_calibrate`, `cpd_scores`, `tscp2`, `ts2vec`) em `numpy`.

---

## Ciclo 4 / v0.6.0 — Exemplos 1:1 R↔Python + Documentação (✅ CONCLUÍDO — ver `historico.md`)
Pipeline `notebooks/**/*.md` → `examples/**/*.md` via `notebooks/conversor.py` (8 arquivos
gerados com links validados) e `README.md` completo.

---

## Ciclo 5 / v0.7.0 — Guardas de Qualidade / Paridade + Auditoria de Docstrings (✅ CONCLUÍDO — ver `historico.md`)
`tests/test_quality_detectors.py` (contrato Experiment Line, invariantes matemáticas, 0 frases
proibidas e `References:`/`Porting:` em todos os detectores). 67 testes verdes, ruff limpo.

---

## 1.0.707 — Estabilização & Produção (✅ CONCLUÍDO — ver `historico.md`)
- API pública revisada (`__all__`), docstrings completas com `Parameters:`, `References:` (DOIs
  conferidos com o R) e `Porting:`.
- 63 exemplos 1:1 gerados e validados (`examples/1_detection/` + `examples/2_online_prediction/`).
- `Development Status :: 5 - Production/Stable`, versão `1.0.707` em `pyproject.toml` e
  `src/dalheimdall/__init__.py`, build (`sdist` + `wheel`), `twine check` e publicação no PyPI.

---

## Próximos passos — Manutenção
- **Publicação da `1.0.717` no PyPI:** build gerado e validado (`python -m build` +
  `twine check dist/*`) com as URLs de `cefet-rj-dal/dalheimdall` e o link absoluto de
  `examples/README.md`; falta apenas o upload (`twine upload dist/*`).
- **Sincronização contínua** com futuras versões do R `heimdall` (`> 1.5.0`).

---

## Convenções permanentes (valem em todo passo)
- **Nomenclatura:** classes R S3 em `snake_case` viram **PascalCase** (`dfr_adwin` → `DfrAdwin`,
  `adp_retrain` → `AdpRetrain`); genéricos S3 (`fit`/`update_state`/`reset_state`/`evaluate`/
  `transform`/`predict`) viram **métodos de instância**; funções utilitárias puras permanecem em
  `snake_case` (`cm_metrics`, `f1_aggregate`, `drift_step`, `ks_sf`).
- **Contrato `update_state`:** `drift = detector.update_state(value)` atualiza `self` in-place e
  retorna `bool` (`True` se houve drift nesta observação). `self.drifted` é sticky (`True` até
  `self.reset_state()`). `self.last_drifter_output` guarda o diagnóstico da última observação e
  `self.drifter_output` (`pandas.DataFrame`) guarda o histórico de `fit()`.
- **Docstrings obrigatórias:** Teoria + `References:` (paper/autor original) + `Porting:`
  (`Mirrors <arquivo>.R. Fidelity: exact|approximate|adapted`).
  ⛔ **Proibido**: "native implementation", "not a wrapper of X", "no external dependency",
  alfinetadas — a remoção de dependência vai na mensagem de commit, não na docstring.
- **Bug em qualquer lado → corrigir nos dois** (pedir OK antes de editar o R).
- **Branches:** trabalhar em `main`; sem branches órfãs.
- **Deploy (versionamento Boeing):** lançamentos seguem a sequência Boeing (`1.0.707`,
  `1.0.717`, `1.0.727`, `1.0.737`, ...). Fazer bump nos **dois** arquivos de versão
  (`pyproject.toml` **e** `src/dalheimdall/__init__.py`). Verificar publicação com
  `pypi.org/pypi/dalheimdall/<ver>/json`.
