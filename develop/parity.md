# Parity Standard & Methodology — DAL Ecosystem (R ↔ Python)

> **Single canonical authority (identical across all five Python ports).**
> This document defines the **normative standard** for verifying R ↔ Python parity across the
> five DAL toolkit pairs (`daltoolbox`/`pydaltoolbox`, `tspredit`/`pytspredit`,
> `daltoolboxdp`/`pydaltoolboxdp`, `harbinger`/`pyharbinger`, `heimdall`/`dalheimdall`).
>
> **Norm vs. Execution:** This file (`develop/parity.md`) holds the **shared standard** (same
> file in all five Python repos; referenced by all five R repos). Package-specific execution
> results — API mapping tables, invariants, case studies, verdict matrices, and audit status —
> live in each repository's companion [`develop/parity_result.md`](parity_result.md).

---

## 0. Execution Mode (Interactive Kickoff Gate)

Whenever this standard is invoked to run a parity check or audit, **ask the user first which
scope to execute** (one option, a subset, or all):

1. **Full (all 3 layers):** Design/API + Behavioral/Results + Documentation/Examples.
2. **Design / API (Layer 1):** 1:1 R↔Python symbol mapping, naming conventions, package
   ownership boundaries, and updating `parity_result.md` §1.
3. **Behavioral / Results (Layer 2):** frozen inputs, R generators (`<family>.R` /
   `<family>_reticulate.R`), committed `*_ref.json`, R-free guards `tests/test_quality_<family>.py`,
   and updating the verdict matrix in `parity_result.md`.
4. **Documentation, Credit & Examples (Layer 3):** Python docstrings / R roxygen (`Parameters:`,
   `References:`, `Porting:`), zero prohibited phrases, `tests/test_quality_contract.py`,
   `notebooks/conversor.py`, and dynamic README badges without hardcoded versions.

Only run the selected scope(s), and record the outcome in `develop/parity_result.md`.

---

## 1. Three Layers of Parity

Parity between an R package and its Python port is verified across **three complementary layers**:

1. **Layer 1 — Design & API Parity (Structural):** 1:1 public API surface equivalence
   (`snake_case` S3 constructors → `PascalCase` classes; S3 generics → instance methods; pure
   functions → `snake_case`; `data.frame` → `pandas.DataFrame`), porting categories (wrapper,
   native mirror, canonical `++` back-implementation, new interface), and cross-package ownership
   boundaries (e.g., TS plots in `pytspredit`, Deep ++ in `pydaltoolboxdp`).
2. **Layer 2 — Behavioral Parity (Numerical / Decision):** differential verification on
   byte-identical frozen inputs, comparing decision-level invariants under mechanism-tied
   tolerances and locking every resolved comparison with an R-free regression guard.
3. **Layer 3 — Documentation, Credit & Examples Parity:** matching scientific citations/DOIs in
   Python docstrings and R roxygen, zero prohibited phrasing, 1:1 executable examples
   (`notebooks/` → `examples/`, zero `.docx`), dynamic README badges without hardcoded versions,
   and automated contract verification (`tests/test_quality_contract.py`).

---

## 2. Layer 1 — Design & API Parity Rules

Recorded in §1 of each repository's [`parity_result.md`](parity_result.md):

- **Naming contract:** R S3 constructors (`snake_case`) → Python `PascalCase` classes (unless a
  repo explicitly aligns class names to `snake_case`, documented in its `parity_result.md`);
  S3 generics (`fit`/`action`/`transform`/`predict`/`detect`/`evaluate`) → instance methods;
  pure utility functions remain `snake_case`.
- **Shared API-mapping status legend:**
  `✅` ported · `++` canonical back-implementation · `✨` new interface · `➡️` moved to sibling
  DAL package · `🎓` course extension (`datamining`) · `🗑` removed/redundant.
- **Ownership boundaries:** concrete Deep ++ classes and their examples belong exclusively to
  `daltoolboxdp`/`pydaltoolboxdp` (zero leakage into base repos; zero `inst/python` or
  `source_python` in R). Time-series plotting belongs to `tspredit`/`pytspredit`.

---

## 3. Layer 2 — Behavioral Parity Methodology

### 3.1 Core principles
1. **Freeze the input.** Export the dataset/split/stream once to CSV; both sides read identical
   bytes in identical order. Never compare runs on independent random splits.
2. **Compare decisions, not representations.** Choose the coarsest output reflecting the method's
   decision (test metric, selected feature *set*, partition agreement, rule *set*, or — for
   deterministic transforms — the **full output matrix** element-for-element to ≤1e-9).
3. **Classify before fixing.** Label every disagreement: *exact*, *benign-stochastic*,
   *benign-numeric/backend*, *weak-default*, *structural*, or *real defect*.
4. **Evidence every benign verdict.** "Approximate" is a claim requiring evidence (a shared seed,
   an agreeing regime, or a formula), never a refuge for an uninvestigated gap.
5. **Fix defects on both sides; the reference is not ground truth.** Ask before editing the R
   reference; re-check every reuse of a shared primitive (ripple verification).
6. **Lock the outcome.** Every verified comparison becomes a committed, R-free pytest guard.

### 3.2 Two relationship profiles
- **Profile R — reimplementation** (`pydaltoolbox`, `pytspredit`, `pyharbinger`, `dalheimdall`):
  R and Python are independent implementations → tolerance is tied to the mechanism (`exact`
  ≤1e-9 / `value-wise` / `selected-set` for deterministic code; `near-exact`, `backend`,
  `stochastic`, `quality`, or `++` where warranted and evidenced).
- **Profile D — delegation / bridge** (`pydaltoolboxdp`): R `daltoolboxdp` delegates to
  `pydaltoolboxdp` through `reticulate` over the same `torch` engine → both sides run the same
  code, so the bar is stricter (**`bridge-exact`**: bit-for-bit `0.0` or `≤1e-7`, CPU/float32),
  enforced by three gates (legacy → new class, Python direct → R/reticulate, scientific invariant).

### 3.3 Shared verdict legend
**exact** (≤~1e-9, deterministic) · **near-exact** (≤~1e-3, same method/float path) ·
**backend** (benign-numeric: params match, solver differs) · **stochastic** (benign-RNG:
algorithm + noise scale faithful, values differ) · **quality** (adaptive/stochastic outcome
check) · **value-wise** (deterministic transform, element-for-element) · **selected-set** (the
decision set, not its order/representation) · **structural** (differing output definitions;
shared sub-structure asserted) · **++** (algorithmic improvement; gate = beats baseline with
evidence) · **✨** (new interface; no R counterpart) · **🐞** (bug fixed on both sides) ·
**bridge-exact** (bit-for-bit / `≤1e-7` over a `reticulate` bridge; Profile D only).

### 3.4 Artifact layout & committed-parity ritual

```text
<pyrepo>/
  develop/
    parity.md                 # THIS normative 3-layer standard (identical in all 5 Python repos)
    parity_result.md          # repo-specific execution results (Design/API, Behavioral, Doc audit)
    parity/
      README.md               # family -> generator -> reference -> guard table
      <family>.R              # R generator (Profile R) via jsonlite::write_json OR
      <family>_reticulate.R   # reticulate bridge gate (Profile D; daltoolboxdp gates live in R)
      <family>_ref.json       # committed JSON reference (R-free at test time)
      <input>.csv             # frozen input(s)
  tests/
    test_quality_<family>.py  # loads <family>_ref.json via _REF + _load() + skipif
    test_quality_contract.py  # Layer 3 docstring/export/example hygiene (separate from numeric parity)
```

- **Co-location:** generators, frozen CSVs, and committed `<family>_ref.json` live in
  `<pyrepo>/develop/parity/`. R generators run via `Rscript --vanilla` and load the sibling R
  checkout with `devtools::load_all` / `pkgload::load_all`. (Profile D exception: `*_reticulate.R`
  gates for `daltoolboxdp` classes live in `daltoolboxdp/develop/parity/`; `events_reticulate.R`
  lives in `pydaltoolboxdp/develop/parity/` because its R contracts live in `harbinger`.)
- **R-free runtime guards:** every JSON-backed guard uses `_REF` + `_load()` +
  `pytest.mark.skipif(not _REF.exists(), reason="run develop/parity/<family>.R")`.
- **Reference = R:** whenever an R counterpart exists, verify against the fixed R package;
  `scipy`/brute-force checks are extra mathematical invariants, never a substitute for R parity.
- **Committed-parity ritual:** every new family lands already paired with its generator,
  committed `<family>_ref.json`, and R-free guard `tests/test_quality_<family>.py`.

---

## 4. Layer 3 — Documentation, Credit & Examples Parity

### 4.1 Docstrings (Python) and Roxygen (R)
Every public algorithm class, modeling/transform/detection function, benchmark generator, and
workflow must include:
1. **Theory:** conceptual summary and exact input/output contract (never advertise columns or
   attributes the implementation does not produce).
2. **`Parameters:`** (Python) / `@param` (R): public parameters, domains, and actual defaults.
3. **`References:`** (Python) / `@references` (R): citation to the **original paper/author**
   (preferably with DOIs matched 1:1 between R and Python). Never cite a replaced third-party
   package. For **`++`** back-implementations, cite **both** the original paper and the papers
   inspiring the improvement, with quantitative evidence of the gain.
4. **`Porting:`** (Python): `Mirrors <file>.R. Fidelity: exact|approximate|adapted.` Every cited
   `<file>.R` **must exist** in the sibling R repo. Do **not** label any class or function as a
   "canonical implementation" or "backport" in public docstrings or R roxygen — credit comes
   exclusively from the theory and scientific `References:` / `@references`. *(Exception:
   `daltoolboxdp` R adapters legitimately document their runtime `reticulate` dependency on
   `pydaltoolboxdp`.)*

*Legitimate exemptions:* abstract base/framework classes (`DalBase`, `Clusterer`, bases of
`Regression`/`RuleFilter`/`DalTune`) and private helpers (`_*`) do not need artificial paper
citations, but remain subject to text hygiene (§4.2).

### 4.2 Text hygiene & prohibited phrases
Public documentation (`src/`, `R/`, `.Rd`, `README.md`, examples) must never contain snipes at
replaced libraries or any of:

```python
FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
    "canonical implementation",
    "backport",
)
```

- Dependency removals belong **only in commit messages** and `develop/historico.md`.
- Institutional name: always **`UFCIRJ`** (replacing `CEFET/RJ`).

### 4.3 Automated contract guard (`tests/test_quality_contract.py`)
Keep documentation/contract hygiene enforceable in CI (reference implementation: `dalheimdall`):
1. `__all__` uniqueness and completeness.
2. Zero occurrences of `FORBIDDEN_DOCSTRING_PHRASES` across `src/<pkg>/**/*.py`.
3. Mandatory `Parameters:`, `References:`, and `Porting:` on all public algorithm classes/helpers.
4. Rendered 1:1 examples count, bibliography citations (`**Reference:**`), and 0 broken links.
5. **Both-sides authorship & `@references` check:** whenever the sibling R checkout is present
   locally, `tests/test_quality_contract.py` and every Layer 3 audit **must** scan all exported
   model/algorithm files in `<rrepo>/R/*.R` (excluding pure utility/base files) to verify
   `@references` is present and aligned with Python `References:` — never audit only the Python
   side.

On the R side: run `devtools::document()` / `roxygen2::roxygenise()` after every roxygen edit,
keep `@references` aligned with Python, and verify `R CMD check --as-cran` (**0E / 0W**).

### 4.4 Executable examples (`notebooks/` → `examples/`)
- **Pipeline:** `python notebooks/conversor.py` (Python) and `Rscript --vanilla notebooks/conversor.R`
  (R, **zero `.docx`**).
- **Criteria:** 0 execution failures, 0 embedded tracebacks, 0 broken links/images, semantic
  folder hierarchy with navigational `README.md` indexes, and 1:1 R↔Python coverage (any
  intentional aggregation documented in `parity_result.md`).

### 4.5 README, dynamic badges & packaging (PyPI & CRAN)
- **No hardcoded versions in `README.md` / `README.Rmd`:** never put fixed version strings
  (`Current package version...`), version-pairing tables, or version-pinned install commands
  (`pip install <pkg>` in Python; `pak::pak("cefet-rj-dal/<pkg>")` in R).
- **Required logo & dynamic badges at top of root README:**
  - **Python (`README.md`):** package logo + `PyPI version` (`img.shields.io/pypi/v/<pkg>.svg`),
    `PyPI Downloads` (`img.shields.io/pypi/dm/<pkg>`), `Python versions`
    (`img.shields.io/pypi/pyversions/<pkg>.svg`), `GitHub Stars`, `License: MIT`.
  - **R (`README.Rmd` / `README.md`):** package logo + `CRAN status`
    (`www.r-pkg.org/badges/version/<pkg>`), `CRAN Downloads`
    (`cranlogs.r-pkg.org/badges/<pkg>`), `GitHub Stars`.
- **Metadata & packaging:** fair Python authorship in `pyproject.toml` (not a blind mirror of R
  `Authors@R`), absolute GitHub URLs in root `README.md`, complete `[project.urls]` (`Homepage`,
  `Repository`, `Examples`, `"Bug Tracker"`), clean sdist (excluding `develop/`, `notebooks/`,
  `examples/`, `tests/`), `twine check dist/*`, and post-upload verification on
  `https://pypi.org/pypi/<pkg>/<ver>/json`.

---

## 5. Release Audit Checklist

- [ ] **Layer 1 (Design/API):** new/changed symbols recorded in `parity_result.md` §1.
- [ ] **Layer 2 (Behavioral):** generator + frozen CSV + `<family>_ref.json` + R-free guard
      `tests/test_quality_<family>.py` passing; verdict recorded in `parity_result.md`.
- [ ] **Layer 3 (Doc/Examples):** docstrings **and R roxygen** audited on **both** sides
      (`References:` in Python AND `@references` in every exported `<rrepo>/R/*.R`),
      `Parameters:`/`Porting:`, 0 forbidden phrases, `UFCIRJ`, `notebooks/conversor.py` clean,
      README has zero hardcoded versions and dynamic badges.
- [ ] **Versioning & release:** Python leads Boeing sequence (`version_py >= next_boeing(version_r)`),
      bump in both `pyproject.toml` and `src/<pkg>/__init__.py`, `ruff` + `pytest` + `twine check`
      green, verified at `pypi.org/pypi/<pkg>/<ver>/json`.
