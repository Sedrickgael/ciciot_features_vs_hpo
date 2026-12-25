"""Shares of the total variance of Macro-F1, with and without logistic regression.

Same model as Table 4 of the article (all main effects and two-way interactions of version, features,
tuning and model; the seed stays in the residual), computed on the runs of the main design.
The design is balanced, so the type II sums of squares equal the sums of squares of the cell means.

Usage: python anova_sans_regression_logistique.py <runs.csv>
Needs numpy only. The first table must reproduce Table 4 (version 52.25%, model 39.62%, features 1.61%,
tuning 0.15%); if it does not, the filter on runs.csv below does not select the 900 runs of the article.
"""
import csv, itertools, sys
import numpy as np

FACT = ["version", "F", "H", "model"]
NAME = {"version": "Version", "F": "Features", "H": "Tuning", "model": "Model"}

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
# configuration of the article: 8-family task, random split, class weights
rows = [r for r in rows if r.get("task", "multiclass8") == "multiclass8" and r.get("split", "random") == "random"
        and r.get("imbalance", "class_weight") == "class_weight"]
# one run per cell (the last one written, as runs.csv is appended over time)
last = {}
for r in rows:
    last[(r["version"], r["F"], r["H"], r["model"], r["seed"])] = r
runs = list(last.values())


def shares(runs):
    y = np.array([float(r["macro_f1"]) for r in runs])
    lv = {f: sorted({r[f] for r in runs}) for f in FACT}
    n_cells = np.prod([len(v) for v in lv.values()]) * len({r["seed"] for r in runs})
    assert len(runs) == n_cells, f"unbalanced design: {len(runs)} runs for {n_cells} cells"
    g = y.mean(); ss_tot = ((y - g) ** 2).sum()
    idx = {f: np.array([lv[f].index(r[f]) for r in runs]) for f in FACT}

    def mean_by(*fs):
        key = np.ravel_multi_index([idx[f] for f in fs], [len(lv[f]) for f in fs])
        s = np.bincount(key, y); n = np.bincount(key)
        return (s / n)[key]

    out, explained = {}, 0.0
    main = {f: mean_by(f) - g for f in FACT}
    for f in FACT:
        out[NAME[f]] = (main[f] ** 2).sum()
    for a, b in itertools.combinations(FACT, 2):
        out[f"{NAME[a]} × {NAME[b]}"] = ((mean_by(a, b) - main[a] - main[b] - g) ** 2).sum()
    explained = sum(out.values())
    out["Residual"] = ss_tot - explained
    return {k: 100 * v / ss_tot for k, v in out.items()}, len(runs)


all_, n_all = shares(runs)
no_lr, n_no = shares([r for r in runs if r["model"] != "logreg"])
print(f"{'Term':<22}{'All models':>12}{'Without LR':>12}")
print(f"{'(runs)':<22}{n_all:>12}{n_no:>12}")
for k in sorted(all_, key=lambda k: -all_[k]):
    print(f"{k:<22}{all_[k]:>11.2f}%{no_lr[k]:>11.2f}%")
