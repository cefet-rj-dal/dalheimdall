"""Validation of dalheimdall ``cosine_score()`` / ``dfr_cosine`` against Nigenda et al.
(2022), "Amazon SageMaker Model Monitor: A System for Real-Time Insights into
Deployed Machine Learning Models" (KDD 2022, Section 6.2, NLP data drift), and
the code of that use case (aws-samples/detecting-data-drift-in-nlp-using-amazon-
sagemaker-custom-model-monitor: the notebook and docker/evaluation.py).

The paper prints no numbers for this use case (Figure 4 is a diagram), so the
comparison target is the article's published code: the scores and violations
(threshold 0.5) of the evaluation.py loop on the CoLA embeddings (BERT
bert-base-uncased, computed by heimdall's embed_reference.py and stored with
the reference scores in data-real/smm/embeddings).

1. cosine_score() against the reference loop on the 14 notebook sentences,
   CoLA in-domain dev (527) and out-of-domain dev (516): largest difference,
   number of violations and mean score.
2. dfr_cosine on the stream in-domain -> out-of-domain -> notebook, with
   windows of 1, 10, 50 and thresholds 0.5 and a calibrated one (as heimdall).

Usage: python develop/validation/cosine/validate_cosine.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA, comparison_row, out_dir, write_comparison  # noqa: E402

from dalheimdall.detectors.statistical import cosine_score, dfr_cosine  # noqa: E402

METHOD = "dfr_cosine"
OUT = out_dir("cosine")
EMB = DATA / "smm" / "embeddings"
SETS = ["notebook", "in_domain_dev", "out_of_domain_dev"]
NOTE = "the article prints no numbers for this use case; target = its published code (evaluation.py)"


def read(name: str) -> np.ndarray:
    return np.fromfile(EMB / f"{name}.bin", dtype="<f8").reshape(-1, 768)


def main() -> None:
    reference = json.loads((EMB / "reference_scores.json").read_text())["sets"]
    padded, unpadded = read("baseline_padded"), read("baseline_unpadded")
    embedded = {s: read(s) for s in SETS}
    rows, eq = [], []
    for s in SETS:
        theirs = np.asarray(reference[s]["scores"], float)
        ours = cosine_score(padded, embedded[s])
        viol_ref = int(np.sum(reference[s]["violations"]))
        eq.append({"set": s, "n": len(ours), "max_abs_difference": float(np.max(np.abs(ours - theirs))),
                   "violations": int(np.sum(ours < 0.5)), "violations_reference": viol_ref,
                   "same_violations": bool(np.array_equal(ours < 0.5, np.asarray(reference[s]["violations"], bool)))})
        rows.append(comparison_row(METHOD, f"Section 6.2 code, {s}", "violations at threshold 0.5",
                                   int(np.sum(ours < 0.5)), viol_ref, viol_ref, NOTE))
        rows.append(comparison_row(METHOD, f"Section 6.2 code, {s}", "mean cosine score", float(ours.mean()),
                                   float(theirs.mean()), note=NOTE))
    eq = pd.DataFrame(eq)
    eq.to_csv(OUT / "equivalence.csv", index=False)
    print(eq.to_string(index=False), flush=True)

    scores = []
    for bname, base in (("padded", padded), ("unpadded", unpadded)):
        for s, x in [("baseline (in_domain_train)", unpadded)] + [(k, embedded[k]) for k in SETS]:
            v = cosine_score(base, x)
            scores.append({"baseline": bname, "set": s, "n": len(v), "mean": v.mean(), "sd": v.std(ddof=1),
                           "q01": np.quantile(v, 0.01), "violations_0.5": float(np.mean(v < 0.5))})
    pd.DataFrame(scores).to_csv(OUT / "scores.csv", index=False)

    order = ["in_domain_dev", "out_of_domain_dev", "notebook"]
    stream = pd.DataFrame(np.vstack([embedded[k] for k in order]), columns=[f"e{i}" for i in range(768)])
    segment = np.repeat(order, [len(embedded[k]) for k in order])
    rng = np.random.default_rng(1)
    res = []
    for bname, base in (("padded", padded), ("unpadded", unpadded)):
        own = cosine_score(base, unpadded)
        for w in (1, 10, 50):
            calibrated = float(np.quantile([rng.choice(own, w, replace=False).mean() for _ in range(2000)], 0.01))
            for th in (0.5, calibrated):
                det = dfr_cosine(reference=base, window_size=w, threshold=th).fit(stream)
                ws = det.drifter_output["window_score"].to_numpy(dtype=float)
                ends = np.flatnonzero(~np.isnan(ws))
                for seg in order:
                    inside = segment[ends] == seg
                    res.append({"baseline": bname, "window_size": w,
                                "threshold": "0.5" if th == 0.5 else f"calibrated ({th:.4f})", "segment": seg,
                                "windows": int(inside.sum()),
                                "drift_rate": float(np.mean(ws[ends][inside] < th)) if inside.any() else np.nan})
    res = pd.DataFrame(res)
    res.to_csv(OUT / "stream.csv", index=False)
    print(res.to_string(index=False))
    write_comparison(METHOD, rows)


if __name__ == "__main__":
    main()
