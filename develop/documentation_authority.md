# Autoridade de Documentação, Verificação e Auditoria — Ecossistema DAL

> **Fonte única de autoridade.** Este documento consolida as regras de documentação, atribuição
> científica, exemplos executáveis, metadados de publicação e auditoria automatizada para os
> **cinco ports Python** (`pydaltoolbox`, `pytspredit`, `pydaltoolboxdp`, `pyharbinger`,
> `dalheimdall`) e seus **cinco pacotes R correspondentes** (`daltoolbox`, `tspredit`,
> `daltoolboxdp`, `harbinger`, `heimdall`).
>
> **Canônico:** `pydaltoolbox/develop/documentation_authority.md` (replicado de forma uniforme em
> `develop/documentation_authority.md` nos cinco repositórios Python). As versões em R seguem
> esta mesma autoridade (referenciada em seus respectivos `develop/planejamento.md`).

---

## 1. Contrato de Docstrings (Python) e Roxygen (R)

Toda classe de algoritmo, função pública de modelagem/transformação/detecção, gerador de
benchmark e workflow público deve documentar explicitamente quatro blocos:

1. **Teoria (resumo conceitual):** o que o método calcula, qual hipótese assume e qual é seu papel
   na *Experiment Line* (`fit` / `action` / `transform` / `predict` / `detect` / `evaluate`).
   Deve refletir exatamente o contrato real de entrada/saída (nunca prometer colunas ou atributos
   inexistentes no objeto retornado — lição do `dalheimdall`).
2. **`Parameters:`** (Python) / `@param` (R): parâmetros públicos, tipos/domínios e defaults reais.
3. **`References:`** (Python) / `@references` (R): citação bibliográfica ao **artigo/autor
   original do método** (preferencialmente com DOI conferido 1:1 entre R e Python).
   - **Nunca** citar o pacote de terceiros substituído como referência científica do algoritmo.
   - Em releituras **`++`** (*back-implementation* com melhoria algorítmica), citar **tanto** o
     paper original **quanto** os papers que inspiraram a melhoria, descrevendo o ganho (`++`)
     com evidência empírica (ex.: SoftED-F1, erro de previsão, complexidade — padrão
     `pyharbinger`/`pydaltoolbox`).
4. **`Porting:`** (Python): rastreabilidade explícita para o lado R:
   - Port fiel/adaptado: `Mirrors <arquivo>.R. Fidelity: exact|approximate|adapted.`
   - Implementação canônica em Python (backportada ao R):
     `Canonical; R <arquivo>.R is a backport of this.`
   - **Integridade de ponteiro:** todo `<arquivo>.R` citado em `Mirrors` ou `Canonical` **deve
     existir** no repositório R correspondente (sem referências mortas a arquivos renomeados ou
     removidos — lição da auditoria `0.24.0` do `pydaltoolbox`).

### Isenções legítimas
Classes-base abstratas ou de infraestrutura (`DalBase`, `Clusterer`, bases de `Regression`/
`RuleFilter`/`DalTune`), helpers privados (`_*`) e heurísticas utilitárias simples não precisam
de citações artificiais de artigo — mas continuam sujeitas à higiene de texto (§2).

---

## 2. Higiene de Texto e Frases Proibidas

A documentação pública (docstrings Python, roxygen R, `.Rd`, `README.md` e exemplos) deve ser
técnica, objetiva e justa com o trabalho original.

**Frases proibidas em qualquer arquivo de `src/` ou `R/`:**

```python
FORBIDDEN_DOCSTRING_PHRASES = (
    "native implementation",
    "not a wrapper",
    "no external dependency",
    "zero external dependency",
)
```

- **Regra de ouro:** remoção ou substituição de dependências externas vai **apenas na mensagem de
  commit** (e no `historico.md`), **nunca** em docstrings, comentários públicos ou alfinetadas a
  outros pacotes.
- **Instituição:** utilizar sempre **`UFCIRJ`** (substituindo `CEFET/RJ`) em cabeçalhos,
  direitos autorais (`cph`) e documentação de projeto.

---

## 3. Auditoria Automatizada (`tests/test_quality_contract.py`)

A auditoria de documentação não deve depender apenas de revisão manual pontual. O padrão do
ecossistema (consolidado no `dalheimdall`, M-E5) separa a **higiene de contrato/documentação**
da paridade numérica em um guarda dedicado `tests/test_quality_contract.py`, que verifica em CI:

1. **Exports públicos (`__all__`):** sem duplicatas (`len(__all__) == len(set(__all__))`) e todo
   símbolo listado existe de fato no módulo raiz.
2. **Zero frases proibidas:** varredura case-insensitive em todos os `.py` de `src/<pkg>/` contra
   `FORBIDDEN_DOCSTRING_PHRASES`.
3. **Seções obrigatórias nas docstrings:** presença de `Parameters:`, `References:` e `Porting:`
   nas classes de algoritmo, helpers públicos, benchmarks e workflows (excluindo isenções de §1).
4. **Exemplos renderizados:** contagem esperada (paridade 1:1 com o R ou equivalência documentada
   em `develop/parity.md`), presença de citação bibliográfica (`**Reference:**` /
   `References`) e ausência de links locais quebrados.

### Verificação no lado R
- `devtools::document()` (ou `roxygen2::roxygenise()`) obrigatório após qualquer edição de
  roxygen, garantindo `NAMESPACE` e `man/*.Rd` sincronizados.
- `R CMD check --as-cran` limpo (**0 ERRORs, 0 WARNINGs**; NOTEs apenas benignos de prazo de
  submissão ao CRAN).
- Conferência cruzada de `@references`: toda função de algoritmo R deve carregar as mesmas
  referências bibliográficas de sua contraparte Python.

---

## 4. Pipeline de Exemplos Executáveis (`notebooks/` → `examples/`)

Os cinco repositórios Python e os cinco repositórios R compartilham o mesmo pipeline de
documentação executável:

- **Fonte:** `notebooks/**/*.md` (Python) e `notebooks/**/*.Rmd` (R).
- **Conversor:** `python notebooks/conversor.py` (Python) e `Rscript --vanilla notebooks/conversor.R`
  (R, sem geração de `.docx`).
- **Saída:** `examples/**/*.md` + figuras (`examples/**/fig/*.png`) + scripts R puros no lado R.
- **Hierarquia semântica:** subpastas organizadas por domínio/família (evitar prefixos numéricos
  artificiais em diretórios), com `README.md` de navegação por área e trilha de leitura (padrão
  `pydaltoolbox` / `dalheimdall`).
- **Didática mínima por exemplo:** contexto do problema (*About / Didactic goal*), setup/carga,
  execução reproduzível, saída comentada (*What to observe*) e referência bibliográfica.
- **Critério de aprovação:** **0 falhas de execução**, **0 tracebacks embutidos** nos `.md`
  renderizados e **0 links ou imagens quebrados**.
- **Paridade 1:1 e exceções documentadas:** regra geral = 1 exemplo Python para cada exemplo R.
  Quando houver agregação intencional (ex.: `pydaltoolboxdp`, 12 casos de eventos R cobertos por
  12 configurações em 3 notebooks Python), a equivalência deve estar explicitada em
  `develop/parity.md`.
- **Fronteira de propriedade Deep ++:** exemplos e classes concretas Deep ++ pertencem
  exclusivamente a `daltoolboxdp` / `pydaltoolboxdp` — auditoria periódica garante ausência de
  vazamento nos pacotes-base (`daltoolbox`, `tspredit`, `harbinger` e ports Python) e ausência de
  `inst/python` / `source_python` no R `daltoolboxdp`.

---

## 5. Metadados, Autoria e Higiene de Empacotamento (PyPI & CRAN)

- **Autoria justa (não é espelho cego):** `pyproject.toml` (`maintainers`/`authors`) lista os
  contribuidores efetivos do port Python (mantendo a semântica de papéis do R: `cre`, `aut`,
  `ths`, `ctb`, `cph = UFCIRJ`), enquanto `DESCRIPTION` lista os contribuidores do pacote R
  (lição `pytspredit` M4).
- **Links absolutos no `README.md` raiz:** links do `README.md` raiz para `examples/` ou outros
  arquivos do repositório devem usar URLs absolutas do GitHub
  (`https://github.com/cefet-rj-dal/<repo>/blob/main/...`) para não quebrarem na página do PyPI
  (lição `dalheimdall 1.0.717`).
- **Sem versão fixada no `README.md` / `README.Rmd`:** **nunca** colocar números de versão fixos
  (`Current package version...`) nem tabelas de pareamento de versão no `README.md` ou
  `README.Rmd` (sempre ficam desatualizados) e **nunca** fixar versão no comando de instalação
  (`pip install <pkg>` no Python; `pak::pak("cefet-rj-dal/<pkg>")` no R).
- **Logo e badges dinâmicos obrigatórios no topo do `README`:**
  - **Python (`README.md`):** logo do pacote + `PyPI version` (`img.shields.io/pypi/v/<pkg>.svg`),
    `PyPI Downloads` (`img.shields.io/pypi/dm/<pkg>`), `Python versions`
    (`img.shields.io/pypi/pyversions/<pkg>.svg`), `GitHub Stars` e `License: MIT`.
  - **R (`README.Rmd` / `README.md`):** logo do pacote + `CRAN status`
    (`www.r-pkg.org/badges/version/<pkg>`), `CRAN Downloads`
    (`cranlogs.r-pkg.org/badges/<pkg>`) e `GitHub Stars`.
- **URLs de projeto em `pyproject.toml`:** manter `Homepage`, `Repository`, `Examples` e
  `"Bug Tracker"` atualizados.
- **Empacotamento limpo (`sdist` / `wheel`):** excluir `develop/`, `notebooks/`, `examples/` e
  `tests/` da distribuição publicada no PyPI; validar sempre com `twine check dist/*` e smoke
  test em ambiente limpo.
- **Verificação pós-publicação:** conferir no endpoint versionado
  `https://pypi.org/pypi/<pkg>/<ver>/json` (nunca apenas no endpoint agregado, que sofre cache).

---

## 6. Checklist de Auditoria por Release

Antes de promover qualquer release ou concluir uma família nova:

- [ ] **Docstrings (Python) e roxygen (R):** Teoria + `Parameters:` + `References:` (DOIs/papers
      originais) + `Porting:` (ponteiros `.R` existentes).
- [ ] **Higiene de texto:** 0 ocorrências de `FORBIDDEN_DOCSTRING_PHRASES` em `src/` e `R/`;
      instituição `UFCIRJ`.
- [ ] **Crédito `++` (se aplicável):** cita paper original + inspiração da melhoria + evidência
      quantitativa de ganho.
- [ ] **Guarda de contrato:** `tests/test_quality_contract.py` verde (ou auditoria equivalente
      enquanto o guarda não for replicado ao repositório).
- [ ] **Exemplos:** `notebooks/conversor.py` (e `conversor.R` no R) com 0 erros, 0 links
      quebrados, sem `.docx`.
- [ ] **Metadados e empacotamento:** `pyproject.toml` + `src/<pkg>/__init__.py` sincronizados,
      links absolutos no `README.md`, `ruff` + `pytest` + `twine check dist/*` verdes; no R,
      `devtools::document()` + `R CMD check --as-cran` limpo.

---

## 7. Mapa de Auditoria nos Cinco Ports Python

| Repositório | Última auditoria de crédito/doc | Guarda automatizado de contrato | Pipeline de exemplos |
|---|---|---|---|
| **pydaltoolbox** | 0.24.0 (Python + R roxygen 1d5f2d1; 0 frases proibidas) | *a replicar* (`test_quality_contract.py`) | `notebooks/conversor.py` (104+ notebooks, 1:1 com R) |
| **pytspredit** | M4/M6 (metadados Python distintos do R; docstrings/roxygen) | *a replicar* (`test_quality_contract.py`) | `notebooks/conversor.py` (104 notebooks, 1:1 com R) |
| **pydaltoolboxdp** | 0.6.0 / 1.7.707 (todas classes exportadas + fronteira Deep ++) | *a replicar* (`test_quality_contract.py`) | `notebooks/conversor.py` (54 notebooks; equivalência em `parity.md`) |
| **pyharbinger** | M6 (todas classes + R `@references` + crédito `++` evidenciado) | *a replicar* (`test_quality_contract.py`) | `notebooks/conversor.py` (97 notebooks + 165 figuras PNG) |
| **dalheimdall** | 1.0.707 / 1.0.717 (DOIs 1:1 + hierarquia semântica + PyPI URLs) | **`tests/test_quality_contract.py` ✔** (referência) | `notebooks/conversor.py` (61 notebooks + 16 `README.md`) |
