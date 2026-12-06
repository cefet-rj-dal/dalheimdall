import sys, warnings, itertools; sys.path.insert(0, "/work/src"); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, dalheimdall as ph
ex = ph.datasets.st_drift_examples(); F = ["serie1", "serie2"]
D = {k: ex[k][F] for k in ("mv_vct_real_drift", "mv_vdp_real_drift")}
def gen(rng, n, L, p):
    x = rng.standard_normal((n, L, 2)); lab = np.zeros((n, L))
    for i in np.flatnonzero(rng.uniform(size=n) < p):
        c = rng.integers(1, L)
        if rng.uniform() < 0.5: x[i, c:] += rng.choice([-1, 1]) * rng.uniform(3, 6)
        else: x[i, c:] *= rng.uniform(2, 3)
        lab[i, c:] = 1
    return x, lab
def run(fn): return [list((ev := ph.StreamDetection(fn()).fit(d).events).loc[ev["type"]=="drift","idx"]) for d in D.values()]
def show(tag, r):
    ok = all(len(a)==1 and a[0]>=250 for a in r)
    print(("OK  " if ok else "    ") + f"{tag} vct={len(r[0])}:{r[0][:5]} vdp={len(r[1])}:{r[1][:5]}", flush=True)
for p in (0.2, 0.3):
    x, lab = gen(np.random.default_rng(1), 400, 32, p)
    model = ph.indid(x, lab, hidden_size=8, learning_rate=0.02, epochs=100, seed=1)
    ens = ph.cpd_calibrate(ph.cpd_ensemble_fit(x, lab, model="bce", n_models=3, epochs=10, learning_rate=0.01, seed=1), x, lab)
    for ref, th in itertools.product((30, 50), (0.5, 0.8)):
        show(f"InDiD p={p} ref={ref} th={th}", run(lambda: ph.dfr_indid(model, threshold=th, horizon=32, reference_size=ref)))
    for ref, w, th in itertools.product((30, 50), (2, 3), (0.5,)):
        show(f"WWAggr p={p} ref={ref} w={w} th={th}", run(lambda: ph.dfr_wwaggr(ens, window_size=w, threshold=th, horizon=32, reference_size=ref)))
