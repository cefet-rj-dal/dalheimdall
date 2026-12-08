# Histórico — dalheimdall (port Python do heimdall)

Relato cronológico do trabalho concluído. Os próximos passos estão em `planejamento.md`;
a correspondência de classes e funções em `mapeamento.md`. Ao concluir uma atividade,
registramos aqui.

Projeto: port Python do pacote R **heimdall** (UFCIRJ, lab DAL — *Drift Adaptable Models*),
construído sobre **pydaltoolbox** e preservando a **Experiment Line** (`fit`/`update_state`/
`reset_state`/`drifter_input`/`evaluate`).

## Bloco A / v0.1.0 — Fundação + Núcleo + Detectores Clássicos (2026-12-02)
- Scaffolding completo: `pyproject.toml` (`hatchling`, sdist excluindo `develop/`, `notebooks/`,
  `examples/`, `tests/`), `src/dalheimdall/`, `tests/`, e documentação de trabalho em `develop/`
  (`planejamento.md`, `mapeamento.md`, `historico.md`, `nextprompt.md`).
- Núcleo e contrato (`base.py`, `utils.py`): `Drifter`, `Dummy`, `DfrInactive`, `DfrPassive`,
  `ErrorBased`, `DistBased`, `MvDistBased`, `DfrCrisp` (`or`/`and`/`fuzzy`),
  `DriftWorkflow`, `drift_step`. Contrato Python idiomático: `update_state(value) -> bool`
  muta `self` in-place, `drifted` sticky até `reset_state()`, `drifter_output` em
  `pandas.DataFrame` com uma linha por observação.
- Métricas (`metrics.py`): `Metric`, `MtAccuracy`, `MtPrecision`, `MtRecall`, `MtFscore`,
  `MtRocauc`, `cm_metrics`, `f1_aggregate`.
- Pré-processamento, normalização e memória (`transforms.py`, `norm.py`, `memory.py`):
  `OneHot`, `TransPipeline`, `NrmBase`, `NrmMemory`, `MemoryManager`, `MemoryBasic`,
  `MemoryOversampling` (via `pydaltoolbox.BalOversampling`), `MemoryUndersampling`.
- Datasets (`datasets.py`): `st_drift_examples()` com as 6 séries sintéticas canônicas.
- Detectores clássicos (12):
  - Error-based (`detectors/error.py`): `DfrDdm`, `DfrEddm`, `DfrHddm`, `DfrEcdd`, `DfrCusum`.
  - Univariados (`detectors/univariate.py`): `DfrAdwin`, `DfrPageHinkley`, `DfrKswin`,
    `DfrLbdd`, `DfrMcdd`.
  - Multivariados (`detectors/multivariate.py`): `DfrKldist`, `DfrAedd`.
- Verificação: **18 testes verdes (`pytest`)** e **`ruff check src tests` limpo** (0 erros).

## Bloco B / v0.2.0 — Workflows Adaptativos (`AdpRetrain` e `AdpRecurrent`) (2026-12-02)
- `AdpRetrain` (`adaptive/retrain.py`, espelhando `ac_stealthy.R`): monitoramento prequencial via
  `drift_step`, one-hot + normalização (incluindo `NrmMemory`), buffer de balanceamento,
  estratégias `obsolete_model` (`null`/`majority`/`last_model`), `drifter_output`, `reporting` e
  `history_size`.
- Arquitetura completa do `AdpRecurrent` (`adaptive/concept.py`, `adaptive/policy.py`,
  `adaptive/selectors.py`, `adaptive/recurrent.py`):
  - `Concept` (`project`), `ConceptPool`, `ConceptPoolInactive`.
  - Trainers: `ModelTrainer`, `TrainStatic`, `TrainRetrain`, `TrainIncremental`.
  - Políticas e limites: `RarePolicy`, `RareKeep`, `RareDrop`, `RecordPolicy`, `RecAlways`,
    `RecStable`, `LearnedLimit`.
  - Seletores, evictors e rankers: `Selector`, `SlctInactive`, `SlctPsi`, `SlctErrorMetrics`,
    `SlctPsiThenBest`, `SlctPsiThenError`, `SlctAe`, `Evictor`, `EvtLeastUsed`, `EvtRedundant`,
    `ConceptRanker`, `RankRatio`, `RankPsi`.
  - Derivações de referência (`ac_reference.R`): `adapt_static`, `adapt_retrain`,
    `adapt_incremental`, `adapt_reset`, `recurrent_ensemble`, `recurrent_incremental`.
- Coerção amigável de alvos booleanos para strings no treino de classificadores `pydaltoolbox`/
  `sklearn` (evita erro `Unknown label type` com `dtype=object` booleano).
- Versão atualizada para `0.2.0` nos dois arquivos (`pyproject.toml` + `src/dalheimdall/__init__.py`).
- Verificação: **23 testes verdes (`pytest`)** e **`ruff check src tests` limpo** (0 erros).

## Ciclo 1 / v0.3.0 — Detectores Estatísticos e de Sketch Recentes (2026-12-02)
- `detectors/statistical.py`: `psi`, `DfrPsi`, `cosine_score`, `DfrCosine`, `eikmeans`,
  `eikmeans_test`, `DfrEikmeans`, `mmqt`, `mmqt_test`, `DfrMmqt`, `online_bcp`, `DfrOnlinebcp`.
- `detectors/sketch.py`: `fastlr_split`, `DfrFastlr`, `ks_sf`, `GreedyKS`, `DfrGreedyks`,
  `iks_ca`, `IKS` (treap com lazy propagation), `DfrIks`.
- Testes em `tests/test_detectors_cycle1.py`.

## Ciclo 2 / v0.4.0 — Detectores Estruturais, Ensembles, OOD e Benchmarks (2026-12-02)
- `detectors/structural.py`: `DfrQts`, `dde_curve`, `dde_score`, `dde_feature_drift`, `DfrDde`,
  `spbn`, `spbn_loglik`, `DfrLlr2`.
- `detectors/ensemble.py`: `DfrStudd`, `DfrProton`, `ensemble_vote`, `DfrFedd`.
- `benchmark.py`: `dsg_source`, `dsg_take`, `dsg_drift`, `dsg_stream`, `dsg_mmd_test`,
  `dsg_source_data`, `dsg_source_regions`, `dsg_sea`, `dsg_sine`, `dsg_mixed`, `dsg_agrawal`.
- Testes em `tests/test_detectors_cycle2.py` (37 testes verdes, ruff limpo).

## Ciclo 3 / v0.5.0 — Detectores Neurais e Change-Point Profundos (2026-12-02)
- `detectors/neural.py`: motor Adam/backprop em `numpy`, `DfrPadd`, `DfrMcd`, `indid`,
  `indid_predict`, `DfrIndid`, `tscp2`, `ts2vec`, `cpd_scores`, `cpd_calibrate` (beta e
  temperature), `cpd_ensemble`, `cpd_ensemble_fit`, `wwaggr` (Wasserstein, MMD, mean, min,
  max, median, quantile), `DfrWwAggr`.
- Todos os símbolos dos Ciclos 1–3 e `benchmark` exportados em `dalheimdall.detectors` e no
  top-level `dalheimdall.__all__`.
- Testes em `tests/test_detectors_cycle3.py` (42 testes verdes, ruff limpo).

## Ciclo 4 / v0.6.0 — Pipeline de Exemplos e README (2026-12-02)
- `notebooks/conversor.py` com execução in-process, geração em `examples/` via `jupytext` +
  `nbconvert` e validação automática de links locais.
- 5 notebooks executáveis (`notebooks/1_detection/01..03` e `notebooks/2_online_prediction/01..02`)
  + índices `README.md` convertidos com sucesso em 8 arquivos Markdown sob `examples/`.
- `README.md` completo na raiz com Quickstart (detecção, `AdpRetrain`, `AdpRecurrent`) e tabela
  completa da API.

## Ciclo 5 / v0.7.0 — Guardas de Qualidade, Paridade Matemática e Auditoria de Docstrings (2026-12-02)
- `tests/test_quality_detectors.py`:
  - Contrato Experiment Line (`drifted` sticky, `reset_state()`, `fit() -> self`, tamanho de
    `drifter_output`) em todos os detectores error-based e univariados.
  - Invariantes matemáticas exatas (`IKS.statistic()` vs `scipy.stats.ks_2samp` a `1e-12`,
    `ks_sf` vs `scipy.stats.kstwo.sf`, `cosine_score` vs força bruta a `1e-12`, bound
    `fastlr_split`, `wwaggr` constante, `ensemble_vote` crisp vs fuzzy).
  - Auditoria automatizada de docstrings: 0 frases proibidas em todo `src/dalheimdall/` e
    presença de `References:` + `Porting:` em todas as 30 classes de detectores.
- Versão atualizada para `0.7.0` em `pyproject.toml` e `src/dalheimdall/__init__.py`.
- Verificação final: **67 testes verdes (`pytest`)** e **`ruff check src tests` limpo** (0 erros).

## v1.0.707 — Produção, Auditoria Completa de Citações/Docstrings e Exemplos 1:1 (2026-12-02)
- **Docstrings e citações completas:** enriquecimento de todas as docstrings em `detectors/`
  (30 detectores + 27 funções/classes auxiliares), `benchmark.py` (11 funções `dsg_*`) e
  `adaptive/` (`AdpRetrain`, `AdpRecurrent`) com descrição teórica detalhada (*real* vs *virtual*
  concept drift), `Parameters:`, `Attributes:`/`Returns:` (`drifter_output`), `References:` com
  DOIs conferidos 1:1 com o R `heimdall`, e `Porting:`.
- **Exemplos 1:1 com o R (`notebooks/` → `examples/`):**
  - `notebooks/conversor.py` atualizado para capturar gráficos `matplotlib` em `examples/*/fig/`.
  - **63 arquivos Markdown gerados** e validados: **33 exemplos individuais** em
    `examples/1_detection/` + **28 exemplos `AdpRetrain`** + `adp_recurrent.md` em
    `examples/2_online_prediction/` + `examples/README.md` com tabela completa e trilha de
    aprendizado, todos com citação bibliográfica (`**Reference:**`) e links locais válidos.
- **Guardas de qualidade reforçados** em `tests/test_quality_detectors.py` verificando
  `Parameters:`, `References:`, `Porting:` em todos os detectores, auxiliares, benchmarks e
  workflows, além da presença de `**Reference:**` nos 62 exemplos renderizados.
- **Release `1.0.707` (Produção):** `Development Status :: 5 - Production/Stable` em
  `pyproject.toml`, versão `1.0.707` em `pyproject.toml` e `src/dalheimdall/__init__.py`,
  `pytest` (69 passed), `ruff check src tests` (0 erros), `python -m build` e `twine check dist/*`.
  Pacote publicado no PyPI como `dalheimdall 1.0.707`.

## v1.0.717 — Renomeação do repositório GitHub e correção de links para o PyPI (2026-12-02)
- Repositório GitHub renomeado de `cefet-rj-dal/pyheimdall` para `cefet-rj-dal/dalheimdall`.
- URLs atualizadas em `pyproject.toml` (`Homepage`, `Repository`, `Bug Tracker`, além da adição de
  `Examples`) e no badge de licença do `README.md`.
- Link relativo `[examples/README.md](examples/README.md)` no `README.md` convertido para URL
  absoluta do GitHub (`https://github.com/cefet-rj-dal/dalheimdall/blob/main/examples/README.md`)
  para funcionar corretamente na página do pacote no PyPI (e no GitHub).
- Bump de versão para `1.0.717` (sequência Boeing) em `pyproject.toml` e
  `src/dalheimdall/__init__.py`, com build (`sdist` + `wheel`) e `twine check dist/*` validados.
- **Reorganização semântica de `notebooks/` → `examples/` (paridade 1:1 com o R `heimdall`):**
  - Removida a numeração de pastas (`1_detection/`, `2_online_prediction/`) em favor de uma
    hierarquia semântica no padrão `daltoolbox`/`pydaltoolbox`: `detection/`, `online-prediction/`
    (cada uma subdividida em `baselines/`, `error-based/`, `univariate/`, `multivariate/`,
    `neural/`, `ensemble/`) e `concept-management/recurrent_concepts.md`.
  - Adicionados 16 `README.md` de navegação (raiz, áreas e subfamílias) com explicação didática
    e trilha de leitura; todos os **78 arquivos Markdown** regenerados e validados com 0 links
    quebrados (`python notebooks/conversor.py` no Python e `Rscript notebooks/conversor.R` no R).

## Simuladores de Stream + bump v1.0.727 (2026-12-02)
- **Duas classes de simulador** criadas no núcleo das duas bibliotecas (paridade R↔Python), para
  encapsular os `for` repetitivos dos exemplos e deixá-los focados no uso da ferramenta:
  - `StreamDetection` (`StreamDetection`/`stream_detection()`): loop sequencial com reset-on-drift;
    `fit()` popula `drifts` e `events` (idx/event/type).
  - `StreamPrediction` (`StreamPrediction`/`stream_prediction()`): avaliação **prequential** por batch
    (prediz o batch atual com o modelo treinado nos anteriores, depois faz `fit`), para `AdpRetrain`
    e `AdpRecurrent`; `fit()` popula `results` (tp/fp/tn/fn + accuracy/precision/recall/f1 por batch,
    e `concept` quando disponível), `summary` (métricas agregadas via `cm_metrics`) e `drifts`.
    `metrics=False` só dirige o `fit` (drift/pool).
- Arquivos: `src/dalheimdall/simulation.py` (export em `__init__.py`), `tests/test_simulation.py`
  (13 testes, incl. equivalência vs. loop manual e pool recorrente). No R: `R/stream_detection.R`,
  `R/stream_prediction.R` (S3 `fit`), `NAMESPACE`/`man` via roxygen, `tests/testthat/
  test-stream_detection.R` (9) + `test-stream_prediction.R` (12).
- **Exemplos refatorados e regenerados** nos dois pacotes: detection (índices de drift preservados),
  online-prediction (elevados à paridade de conteúdo com o R — tabela por batch + métricas agregadas
  + plot de acurácia prequential) e concept-management (reutilização de conceito A→B→A: REMIND-I
  `1 2 2 2 1 1` vs baseline `1 1 1 1 1 1`).
- Correção do mapeamento (`mapeamento.md`) e bump **v1.0.717 → v1.0.727** (sequência Boeing;
  `pyproject.toml`, `__init__.py`, teste de versão); R `1.5.707 → 1.5.717` (`DESCRIPTION`, `NEWS.md`).
- **Nota de ambiente:** `Rscript` via Git Bash dá segfault (reticulate sob MSYS2); rodar R via
  PowerShell. Render de exemplos R em processos separados por arquivo (robusto).

## Renomeação dos detectores para `dfr_<método>` (2026-12-06)
- Todas as classes de detectores passam a ter o mesmo nome do R: `DfrDdm` → `dfr_ddm`,
  `DfrPageHinkley` → `dfr_page_hinkley`, `DfrWwAggr` → `dfr_wwaggr`, `DfrCrisp` → `dfr_crisp`,
  `DfrFedd` → `dfr_fedd`, etc. (33 classes). Sem aliases para os nomes antigos.
- Propagado em `src/`, `tests/`, `notebooks/`, `examples/` (`.md` e `.py`), `README.md` e
  `develop/`. No R, `dfr_multi_criteria()`/`dfr_ensemble()` viraram `dfr_crisp()`/`dfr_fedd()`;
  notas de porting atualizadas. `dfr_studd.drifter_input` agora espelha
  `drifter_input.dfr_studd` do R.

## Dados e classificador idênticos entre R e Python (2026-12-06)
- `st_drift_examples` ganhou `mv_recurrent_drift` (A→B→A, 900 linhas), antes gerado dentro do
  exemplo de concept-management, que agora o carrega. Os 8 datasets foram exportados para o
  heimdall (`data-gen/st_drift_examples/*.csv` → `data/st_drift_examples.RData`), então os dois
  pacotes têm dados idênticos.
- Exemplos de online-prediction trocam `ClaDtree` (sklearn vs `tree::tree`) por `ClaKnn(k=1)`, cujas
  previsões são idênticas nos dois lados (o `cla_knn` do R ignora `k` e sempre usa 1-NN).
- Comparação de saídas: 55 de 65 exemplos idênticos (antes 12). Os 10 restantes dependem de
  componentes aleatórios (treino de STUDD, InDiD, MCD-DD, AEDD; simulação do MMQT; pesos do PADD)
  e, no concept-management, do Naive Bayes.

## Governança unificada de documentação/paridade e alinhamento Boeing — 1.5.737 (2026-12-06)

- Adotada a autoridade única `develop/documentation_authority.md` e consolidada a paridade em duas camadas (Design/API + Behavioral) no único `develop/parity.md` (removido `mapeamento.md`).
- Padronizados logo, badges dinâmicos (incluindo `img.shields.io/pypi/dm/dalheimdall`) e `[project.urls]` (`Examples`) sem versões fixas no `README.md`.
- Formalizada a política de versionamento Boeing conduzida pelo Python e alinhada a versão para **1.5.737** (+1 sequência Boeing sobre o R 1.5.727).


## Fechamento da Fase E — Paridade R↔Python completa e exemplo `dfr_proton` (2026-12-08)

- Promovido o exemplo oficial `dfr_proton` em `notebooks/detection/ensemble/dfr_proton.md` → `examples/detection/ensemble/dfr_proton.md` (espelhado 1:1 em `heimdall/examples/detection/ensemble/dfr_proton.md`; **66/66 exemplos** em paridade 1:1) e removida a pasta temporária `develop/proton/`.
- Adicionados os 2 geradores R finais (`develop/parity/extended_detectors.R` e `develop/parity/ensemble_proton.R` + `proton_stream.csv`), suas referências JSON congeladas e os guards R-free `tests/test_quality_extended_detectors.py` (`dfr_fastlr`, `dfr_greedyks`, `dfr_qts`, `dfr_psi`, `dfr_cosine` exatos ≤1e-9 + `dfr_kswin` estocástico em regime concordante) e `tests/test_quality_ensemble_proton.py` (`dfr_proton`, `dfr_crisp`, `dfr_fedd`, `StreamDetection` exatos ≤1e-9).
- **Fase E 100% encerrada**; `planejamento.md` enxugado para conter apenas pendências externas/manutenção.
