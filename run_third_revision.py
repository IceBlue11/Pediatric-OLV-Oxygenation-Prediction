"""Additional analyses on the archived development cohort; aggregate outputs only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import brentq
from sklearn.model_selection import RepeatedStratifiedKFold
import run_primary_analysis as base
from p8_input import DEFAULT_P8, read_p8


def run(path, out):
    screened = read_p8(path)
    cohort = screened.loc[screened["Screening status"] == "Included"].reset_index(drop=True)
    cohort = cohort.rename(columns={"Outcome (P/F <= 300 mmHg)": base.OUTCOME,
                                    "Base Excess of Blood (OLV-30min)": "Base Excess of Blood (OLV-30min)\t"})
    raw, x, y, checks = base.prepare_data(cohort)
    pd = base.pd
    pa = pd.to_numeric(raw["PaO2 (OLV-30min)"], errors="coerce")
    fio = pd.to_numeric(raw["FiO2 (OLV-30min)"], errors="coerce")
    print("FiO2 recorded range:", fio.min(), fio.max())
    fio = fio.where(fio <= 1, fio / 100).where(lambda z: z.between(.21, 1))
    pf = (pa / fio).where(pa > 0)
    oi = pd.to_numeric(raw["P/F (OLV-30min)"], errors="coerce")
    overlap = pf.notna() & oi.notna()
    print("P/F formula concordance:", int(overlap.sum()),
          float((oi[overlap] - pf[overlap]).abs().median()))
    simple = x[[base.FEATURES[i] for i in (4, 5, 6, 9)]].assign(PF=pf)
    models = {"ridge": x, "pf_only": pf.to_frame("PF"), "ventilation_pf": simple}
    pred = {k: np.full((base.OUTER_REPEATS, len(y)), np.nan)
            for k in (*models, "intercept_only")}
    splitter = RepeatedStratifiedKFold(n_splits=base.OUTER_SPLITS,
                                     n_repeats=base.OUTER_REPEATS, random_state=base.SEED)
    for j, (tr, te) in enumerate(splitter.split(x, y)):
        rep, fold = divmod(j, base.OUTER_SPLITS)
        seed = base.SEED + (rep + 1) * 1000 + fold + 1
        pred["intercept_only"][rep, te] = y.iloc[tr].mean()
        for name, data in models.items():
            xt, yt = data.iloc[tr], y.iloc[tr]
            chosen, _ = base.tune(base.prepare_inner(xt, yt, seed), name, "l2", seed)
            pipe = base.make_pipeline("l2", chosen["C"], None, seed).fit(xt, yt)
            pred[name][rep, te] = pipe.predict_proba(data.iloc[te])[:, 1]
    assert all(np.isfinite(a).all() for a in pred.values())
    metrics = []
    for name, a in pred.items():
        rows = [{"AUC": base.roc_auc_score(y, p), "AUPRC": base.average_precision_score(y, p),
                 "Brier": base.brier_score_loss(y, p)} for p in a]
        if name == "intercept_only":
            rows = [{"Brier": row["Brier"]} for row in rows]
        metrics.append({"model": name, **pd.DataFrame(rows).mean().to_dict()})
    assert abs(metrics[0]["AUC"] - .686) < .00051, metrics[0]
    yv = y.to_numpy()
    p = pred["ridge"].mean(axis=0)
    rng = np.random.default_rng(base.SEED + 714)
    samples = rng.integers(0, len(y), size=(2000, len(y)))

    def calibrate(a, b):
        z = logit(np.clip(b, 1e-6, 1-1e-6))
        citl = brentq(lambda c: np.mean(expit(c + z)) - np.mean(a), -40, 40)
        return [citl, base.calibration_coefficients(a, b)[1]]

    boot = np.array([calibrate(yv[i], p[i]) for i in samples])
    ci = np.percentile(boot, [2.5, 97.5], axis=0)
    cal = list(zip(calibrate(yv, p), *ci.tolist()))
    grid = np.linspace(p.min(), p.max(), 160)
    # Gaussian-kernel estimate on probability scale; fixed bandwidth 0.10.
    weights = np.exp(-0.5 * ((grid[:, None] - p) / .10)**2)
    smooth = (weights @ yv) / weights.sum(axis=1)
    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    ax.plot([0, 1], [0, 1], "--", color=".5", label="Ideal")
    ax.plot(grid, smooth, color="#005a83", label="Kernel smooth")
    ax.plot(p, np.zeros_like(p), "|", color=".4", alpha=.3)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability",
           ylabel="Observed event probability")
    ax.legend()
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "calibration_smooth.png", dpi=300)
    plt.close(fig)
    seed = base.SEED + 900000
    chosen, _ = base.tune(base.prepare_inner(x, y, seed), "ridge", "l2", seed)
    final = base.make_pipeline("l2", chosen["C"], None, seed).fit(x, y)
    imp, scale, fit = (final.named_steps[k] for k in ("imputer", "scaler", "model"))
    manual = expit(fit.intercept_[0] + ((imp.transform(x)-scale.mean_)/scale.scale_) @ fit.coef_[0])
    np.testing.assert_allclose(manual, final.predict_proba(x)[:, 1], atol=1e-12)
    assert chosen["C"] == .2
    params = pd.DataFrame(dict(term=list(x), median=imp.statistics_, mean=scale.mean_,
                               sd=scale.scale_, beta=fit.coef_[0]))
    params.to_csv(out / "frozen_ridge_parameters.csv", index=False)
    peep = x[base.FEATURES[5]]
    vt = pd.to_numeric(raw["Tidal Volume (OLV-30min)"], errors="coerce") / x["Weight (kg)"]
    vent = {}
    for name, ix in (("overall", y.notna()), ("event", y.eq(1)), ("nonevent", y.eq(0))):
        vent[name] = dict(n=int(ix.sum()), peep_n=int(peep[ix].notna().sum()),
                          zero=int(peep[ix].eq(0).sum()), vt_n=int(vt[ix].notna().sum()),
                          vt_quantiles=vt[ix].quantile([.25, .5, .75]).tolist())
    result = dict(metrics=metrics, calibration=cal, intercept=float(fit.intercept_[0]),
                  C=chosen["C"], pf_observed=int(pf.notna().sum()), ventilation=vent)
    (out / "third_revision_aggregate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, default=DEFAULT_P8)
    cli.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = cli.parse_args()
    run(args.input, args.output)
