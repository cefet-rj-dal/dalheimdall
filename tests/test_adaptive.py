"""Tests for AdpRetrain, AdpRecurrent, ConceptPool, selectors, evictors, and wrappers."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pydaltoolbox import AutoencBaseEd, ClaDtree, ClaNb

import dalheimdall as hd


def _regime_batch(regime: str, n: int = 80, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    if regime == "A":
        x1 = rng.normal(0.0, 1.0, n)
        x2 = rng.normal(0.0, 1.0, n)
        y = (x1 + x2) > 0.0
    else:
        x1 = rng.normal(6.0, 1.0, n)
        x2 = rng.normal(6.0, 1.0, n)
        y = (x1 + x2) < 12.0
    return pd.DataFrame({"x1": x1, "x2": x2}), pd.DataFrame({"target": y})


def test_adp_retrain_detects_and_retrains():
    model = hd.AdpRetrain(
        model=ClaNb("target", [False, True]),
        drift_method=hd.dfr_page_hinkley(target_feat="x1", threshold=15.0),
        warmup_size=40,
        obsolete_model="null",
        reporting=True,
        history_size=200,
    )
    x0, y0 = _regime_batch("A", n=60, seed=1)
    # Before fit -> null predictions
    pre = model.predict(x0)
    assert len(pre) == 60
    assert (pre == False).all().all()

    model.fit(x0, y0)
    assert model.fitted is True
    preds = model.predict(x0)
    assert preds.shape == (60, 2)

    # First post-warmup batch establishes baseline in the detector (still regime A)
    x0b, y0b = _regime_batch("A", n=60, seed=101)
    model.fit(x0b, y0b)
    assert model.drifted is False

    # Feed shifted regime -> drift detected & model reset
    x1, y1 = _regime_batch("B", n=80, seed=2)
    model.fit(x1, y1)
    assert model.drifted is True
    assert len(model.drifter_output) == 200
    assert len(model.drifter_input) == 200


def test_adp_retrain_error_based_and_buffer():
    model = hd.AdpRetrain(
        model=ClaDtree("target", [False, True]),
        drift_method=hd.dfr_ddm(min_instances=10),
        warmup_size=40,
        class_balance="buffer",
        obsolete_model="majority",
    )
    x0, y0 = _regime_batch("A", n=80, seed=10)
    model.fit(x0, y0)
    assert model.fitted is True
    assert model.majority_model is not None

    # Establish low error rate in DDM on regime A before flipping labels
    x0b, y0b = _regime_batch("A", n=80, seed=102)
    model.fit(x0b, y0b)

    # Flip labels completely so DDM detects real concept drift
    x1, y1 = _regime_batch("A", n=120, seed=11)
    y1_flipped = pd.DataFrame({"target": ~y1["target"]})
    model.fit(x1, y1_flipped)
    assert model.drifted is True


def test_adp_recurrent_reuses_concept_on_recurrence():
    # Regime A -> Regime B -> Regime A: concept 1 should be reused when A returns
    model = hd.AdpRecurrent(
        method=ClaNb("target", [False, True]),
        drift_method=hd.dfr_passive(),
        model_manager=hd.ConceptPool(
            model_selector=hd.SlctPsi(max_psi=0.5, n_tiles=5),
            model_deleter=hd.EvtLeastUsed(),
            n_slots=5,
        ),
        memory=hd.MemoryBasic(),
        trainer=hd.TrainStatic(),
        train_size=60,
        warmup_size=30,
        check=hd.SlctPsi(max_psi=0.5, n_tiles=5),
        check_rank=hd.RankRatio(),
    )

    x_a1, y_a1 = _regime_batch("A", n=60, seed=1)
    model.fit(x_a1, y_a1)
    assert model.act_concept.uid == 1

    # Regime B arrives -> stored concept 1 does not match PSI -> new concept 2
    x_b1, y_b1 = _regime_batch("B", n=60, seed=2)
    model.fit(x_b1, y_b1)
    assert model.act_concept.uid == 2
    assert model.n_created == 2

    # Regime A returns -> predict check picks concept 1, and fit reuses concept 1
    x_a2, y_a2 = _regime_batch("A", n=60, seed=3)
    cls_pred = model.predict(x_a2, type="class")
    assert cls_pred.shape == (60,)
    assert model.last_predict_concept_uid == 1

    model.fit(x_a2, y_a2)
    assert model.act_concept.uid == 1
    assert model.n_created == 2  # reused, not recreated


def test_selectors_and_evictors():
    x_a, y_a = _regime_batch("A", n=60, seed=20)
    x_b, y_b = _regime_batch("B", n=60, seed=21)

    for selector in (
        hd.SlctErrorMetrics(tolerance=0.3, metric=hd.MtFscore()),
        hd.SlctPsiThenBest(max_psi=0.5, n_tiles=5, among="approved"),
        hd.SlctPsiThenError(max_psi=0.5, tolerance=0.3, n_tiles=5, pick="min_error"),
    ):
        m = hd.AdpRecurrent(
            method=ClaNb("target", [False, True]),
            drift_method=hd.dfr_passive(),
            model_manager=hd.ConceptPool(selector, hd.EvtRedundant(min_qty=1), n_slots=2),
            train_size=60,
            warmup_size=20,
        )
        m.fit(x_a, y_a)
        m.fit(x_b, y_b)
        m.fit(x_a, y_a)
        assert m.act_concept.model is not None


class _SimpleAeEd(AutoencBaseEd):
    def __init__(self, input_size: int, encoding_size: int, **kwargs) -> None:
        super().__init__(input_size=input_size, encoding_size=encoding_size)
        self._mean: np.ndarray | None = None

    def fit(self, data, **kwargs):
        self._mean = np.mean(np.asarray(data, dtype=float), axis=0)
        return self

    def transform(self, data, **kwargs):
        arr = np.asarray(data, dtype=float)
        return np.tile(self._mean, (arr.shape[0], 1))


def test_slct_ae_and_reference_wrappers():
    x_a, y_a = _regime_batch("A", n=60, seed=30)
    x_b, y_b = _regime_batch("B", n=60, seed=31)

    m_ae = hd.AdpRecurrent(
        method=ClaNb("target", [False, True]),
        drift_method=hd.dfr_passive(),
        model_manager=hd.ConceptPool(
            hd.SlctAe(encoding_size=1, ae_class=_SimpleAeEd, max_psi=0.5, n_tiles=5),
            hd.EvtLeastUsed(),
            n_slots=3,
        ),
        train_size=60,
        warmup_size=20,
    )
    m_ae.fit(x_a, y_a).fit(x_b, y_b)
    assert m_ae.act_concept.model is not None

    # Reference derivation constructors
    clf = ClaNb("target", [False, True])
    for wrapper in (
        hd.adapt_static(clf, train_size=60, memory=hd.MemoryBasic(), warmup_size=20),
        hd.adapt_retrain(clf, train_size=60, memory=hd.MemoryBasic(), warmup_size=20),
        hd.adapt_incremental(clf, train_size=60, memory=hd.MemoryBasic(), warmup_size=20),
        hd.adapt_reset(clf, train_size=60, memory=hd.MemoryBasic(), warmup_size=20),
        hd.recurrent_ensemble(clf, train_size=120, memory=hd.MemoryBasic(), warmup_size=20),
        hd.recurrent_incremental(clf, train_size=120, memory=hd.MemoryBasic(), warmup_size=20),
    ):
        wrapper.fit(x_a, y_a)
        wrapper.fit(x_b, y_b)
        prob = wrapper.predict(x_b, type="prob")
        assert len(prob) == len(x_b)
