# Planejamento — dalheimdall (port Python do heimdall)

Somente o que vem a seguir. O que já foi feito está em `historico.md`; a correspondência de
classes e funções R↔Python em `parity.md`; a metodologia e a matriz de paridade em
`parity.md` (derivando de `../../pydaltoolbox/develop/parity.md`); e a autoridade de
documentação/auditoria em `documentation_authority.md`. Ao concluir um passo, mover o relato
para `historico.md` e atualizar este arquivo e `nextprompt.md`.

**Projeto:** port Python do pacote R **heimdall** (UFCIRJ, lab DAL — *Drift Adaptable Models*),
preservando a **Experiment Line** sobre `pydaltoolbox` (`DalBase`/`DalTransform`/`DalLearner`) e o
contrato uniforme de detecção (`fit`/`update_state`/`reset_state`/`drifter_input`, `drifted`
sticky, `drifter_output` por observação) e de adaptação (`DriftWorkflow`, `AdpRetrain`,
`AdpRecurrent`).

**Onde estamos:** port completo (Blocos A/B + Ciclos 1–5) e **1.0.0 alcançado** — hoje em
**dalheimdall 1.5.737** (Production/Stable, numeração Boeing), com atualização institucional
`CEFET/RJ → UFCIRJ` aplicada. Referência R: `heimdall 1.5.727`. Detalhe do caminho: `historico.md`.

---

## O que falta — paridade R↔Python (Fase E)

Este é o maior item restante de paridade do ecossistema
(`../../pydaltoolbox/develop/parity.md` §11, **Fase E**): o `dalheimdall` validava contra
`scipy`/invariantes matemáticas, não contra o R. O ritual de paridade committada contra o checkout
do R `heimdall` (`pkgload::load_all("c:/Git/dal/heimdall")`) já está em marcha:

- ✅ Harness R↔Python de detecção de drift: error-based, ECDD/CUSUM, ADWIN/PageHinkley (exatos).
- ✅ M-E4 — guardas exatas: `dfr_kldist`, IKS (sob seed), `onlinebcp`, DDE, LBDD, MCDD.
- ✅ M-E5 — `test_quality_detectors.py` dividido em `test_quality_contract.py` (contrato Experiment
  Line) e `test_quality_math.py` (invariantes scipy/brute-force, mantidas como **extra**, não como
  paridade R↔Python).
- ⬜ Concluir o rollout às famílias restantes (janelas grandes / famílias diferidas), conforme o
  plano de finalização em `nextprompt.md` e `parity.md`.

## Manutenção
- **Sincronização contínua** com futuras versões do R `heimdall` (`> 1.5.727`); releases com bump
  coordenado nos dois arquivos de versão (`pyproject.toml` e `src/dalheimdall/__init__.py`).

---

## Convenções permanentes (valem em todo passo)
- **Nomenclatura:** classes R S3 em `snake_case` viram **PascalCase** (`dfr_adwin` → `dfr_adwin`,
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
- **Autoridade de documentação:** seguir `documentation_authority.md` (docstrings, guardas de
  contrato `test_quality_contract.py`, exemplos, badges dinâmicos sem versão fixa nos READMEs).
- **Deploy (versionamento Boeing conduzido pelo Python):** `dalheimdall` lidera a sequência Boeing
  (sempre ao menos uma sequência à frente do R `heimdall`, salvo quando já adiante). A cada
  atualização do R no CRAN, o R sobe para igualar a versão Python vigente; o próximo avanço volta
  a iniciar no Python. Fazer bump nos **dois** arquivos de versão (`pyproject.toml` **e**
  `src/dalheimdall/__init__.py`). Verificar publicação com
  `pypi.org/pypi/dalheimdall/<ver>/json`.
