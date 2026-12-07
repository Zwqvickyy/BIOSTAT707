"""Independent evaluation of the saved Checkpoint 2 model. Run with pixi."""
import json
import hashlib
import os
import sys
import time
from html import escape
from pathlib import Path

sys.dont_write_bytecode = True

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", "output/cp3/matplotlib")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             precision_recall_curve, roc_auc_score)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image

from cp3_utils import construct_features, FORBIDDEN
from checkpoint3_report import report

DATA = Path("data")
OUT = Path("output/cp3")
SEED = 7072026
BOOT = 500
THRESHOLD = 0.20


def calibration(y, p):
    x = logit(np.clip(np.asarray(p), 1e-7, 1 - 1e-7))
    y = np.asarray(y, dtype=float)
    a = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=x).fit()
    b = sm.GLM(y, sm.add_constant(x), family=sm.families.Binomial()).fit()
    if not a.converged or not b.converged or not np.isfinite(a.params).all() or not np.isfinite(b.params).all():
        raise RuntimeError("Calibration regression did not converge")
    return float(a.params[0]), float(b.params[1])


def auc_boot(y, p, rng):
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return np.quantile(vals, [0.025, 0.975])


def smooth(y, p, grid, span=0.40):
    # Robust residual iterations are inappropriate for binary outcomes.
    return lowess(y, p, frac=span, it=0, xvals=grid, return_sorted=False)


def calibration_plot(df, name, rng):
    p, y = df.risk.to_numpy(), df["In-hospital_death"].to_numpy()
    grid = np.linspace(np.quantile(p, .01), np.quantile(p, .99), 80)
    point = smooth(y, p, grid)
    curves = []
    for _ in range(200):
        ix = rng.integers(0, len(y), len(y))
        curves.append(smooth(y[ix], p[ix], grid))
    lo, hi = np.quantile(curves, [.025, .975], axis=0)
    fig, (ax, hist) = plt.subplots(2, 1, figsize=(6.3, 5.4), sharex=True,
                                   gridspec_kw={"height_ratios": [4, 1]})
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Ideal")
    pd.DataFrame({'risk': grid, 'lowess': point, 'low': lo, 'high': hi}).to_csv(OUT / f'calibration_curve_{name}.csv', index=False)
    ax.plot(grid, point, label="LOWESS observed risk")
    ax.fill_between(grid, lo, hi, alpha=.2, label="95% bootstrap band")
    ax.set(ylabel="Observed death rate", title=f"Calibration: set {name.upper()}", ylim=(0, 1))
    ax.legend(fontsize=8, loc="upper left")
    hist.hist(p, bins=30, range=(0, 1), color="steelblue")
    hist.set(xlabel="Predicted risk", ylabel="Stays", xlim=(0, 1))
    fig.tight_layout(); fig.savefig(OUT / f"calibration_{name}.png", dpi=160); plt.close(fig)
    return grid, point


def net_benefit(y, flagged, threshold):
    y, flagged = np.asarray(y), np.asarray(flagged)
    return np.mean(flagged & (y == 1)) - np.mean(flagged & (y == 0)) * threshold / (1 - threshold)


def table_metrics(df, name, rng):
    y = df["In-hospital_death"]
    records = []
    for col, label in [("risk", "Final model"), ("SAPS-I", "SAPS-I"), ("SOFA", "SOFA")]:
        d = df.loc[df[col].notna()]
        lo, hi = auc_boot(d["In-hospital_death"], d[col], rng)
        records.append(dict(set=name.upper(), score=label, n=len(d), deaths=int(d["In-hospital_death"].sum()),
                            auc=roc_auc_score(d["In-hospital_death"], d[col]), low=lo, high=hi))
    return records


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    model_path = DATA / "checkpoint3_artifacts/final_ridge.joblib"
    meta_path = DATA / "checkpoint3_artifacts/model_metadata.json"
    for p in [model_path, meta_path, DATA / "checkpoint3_artifacts/cv_ridge.csv", DATA / 'checkpoint3_artifacts/set_a_reference.npz']:
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Restore the original packaged Checkpoint 2 artifacts; do not retrain on evaluation data.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != meta['model_sha256']:
        raise ValueError('The packaged Checkpoint 2 model does not match its recorded SHA-256.')
    assert meta["selected_model"] == "ridge", "Refusing to silently replace the selected model"
    model = joblib.load(model_path)
    features = meta["feature_sets"]["ridge"]
    assert list(model.feature_names_in_) == features and not set(features) & FORBIDDEN
    assert model.named_steps["model"].C == meta["final_parameters"]["ridge"]["model__C"]
    rng = np.random.default_rng(SEED)
    frames = {}
    ids = {}
    for name in "abc":
        print(f"Constructing set {name.upper()} features", flush=True)
        d, dictionary, audit, _ = construct_features(DATA, name)
        assert dictionary.predictor.tolist() == features
        assert d.RecordID.is_unique and d["In-hospital_death"].isin([0, 1]).all()
        assert list(d[features].columns) == list(model.feature_names_in_)
        d["risk"] = model.predict_proba(d[features])[:, 1]
        assert np.isfinite(d.risk).all() and d.risk.between(0, 1).all()
        frames[name], ids[name] = d, set(d.RecordID)
    assert not (ids['a'] & ids['b'] or ids['a'] & ids['c'] or ids['b'] & ids['c'])
    a, b, c = (frames[x] for x in 'abc')
    reference = np.load(DATA / 'checkpoint3_artifacts/set_a_reference.npz')
    rebuilt = a.sort_values('RecordID')
    np.testing.assert_array_equal(rebuilt.RecordID.to_numpy(), reference['ids'])
    np.testing.assert_allclose(rebuilt.risk.to_numpy(), reference['risk'], rtol=1e-10, atol=1e-10)
    # SOFA is converted to risk using Set A only. Unavailable scores are excluded from DCA comparison.
    train = a.dropna(subset=["SOFA"])
    sofa = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(train[["SOFA"]], train["In-hospital_death"])
    metrics = pd.DataFrame(table_metrics(b, 'b', rng) + table_metrics(c, 'c', rng))
    metrics.to_csv(OUT / "discrimination.csv", index=False)
    common_metrics = pd.DataFrame(table_metrics(b.dropna(subset=['SAPS-I', 'SOFA']), 'b', rng) + table_metrics(c.dropna(subset=['SAPS-I', 'SOFA']), 'c', rng))
    common_metrics.to_csv(OUT / 'discrimination_common.csv', index=False)
    summaries = []
    curves = {}
    for name, d in [('b', b), ('c', c)]:
        y, p = d["In-hospital_death"], d.risk
        intercept, slope = calibration(y, p)
        bs = brier_score_loss(y, p)
        summaries.append(dict(set=name.upper(), n=len(d), deaths=int(y.sum()), prevalence=y.mean(),
                              intercept=intercept, slope=slope, brier=bs, scaled_brier=1-bs/(y.mean()*(1-y.mean()))))
        curves[name] = calibration_plot(d, name, rng)
    cal = pd.DataFrame(summaries); cal.to_csv(OUT / "calibration.csv", index=False)
    # Independent patient bootstrap for the B minus C difference in AUROC.
    diffs = []
    for _ in range(BOOT):
        samples = [d.iloc[rng.integers(0, len(d), len(d))] for d in (b, c)]
        if all(s["In-hospital_death"].nunique() == 2 for s in samples):
            diffs.append(roc_auc_score(samples[0]["In-hospital_death"], samples[0].risk) - roc_auc_score(samples[1]["In-hospital_death"], samples[1].risk))
    diff_ci = np.quantile(diffs, [.025, .975])
    y = b["In-hospital_death"].to_numpy(); p = b.risk.to_numpy()
    precision, recall, _ = precision_recall_curve(y, p)
    ap = average_precision_score(y, p)
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(recall, precision, label=f"Model (AP={ap:.3f})")
    ax.axhline(y.mean(), ls='--', color='grey', label=f"Death rate={y.mean():.3f}")
    ax.set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Set B precision-recall curve", xlim=(0,1), ylim=(0,1)); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'precision_recall.png', dpi=160); plt.close(fig)
    dca = b.dropna(subset=['SOFA']).copy()
    dca['sofa_risk'] = sofa.predict_proba(dca[['SOFA']])[:, 1]
    yy = dca['In-hospital_death'].to_numpy()
    thresholds = np.linspace(.01, .50, 100)
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, pred in [('Model', dca.risk.to_numpy()), ('SOFA', dca.sofa_risk.to_numpy())]:
        ax.plot(thresholds, [net_benefit(yy, pred >= t, t) for t in thresholds], label=label)
    ax.plot(thresholds, [net_benefit(yy, np.ones(len(yy), dtype=bool), t) for t in thresholds], label='Treat all', ls='--')
    ax.axhline(0, color='black', label='Treat none', ls=':')
    ax.set(xlabel='Risk threshold', ylabel='Net benefit per patient', title='Decision curves, set B', ylim=(-.1, .18)); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / 'decision_curve.png', dpi=160); plt.close(fig)
    flag = p >= THRESHOLD
    sens = (flag & (y == 1)).sum()/y.sum(); ppv = y[flag].mean(); flagged = flag.mean()*100
    groups = []
    subgroup_cols = [('Age', pd.cut(b.Age, [-np.inf, 65, np.inf], right=False, labels=['<65', '65+']).astype('object').fillna('Unknown')),
                     ('Sex', b.Gender.map({0:'Female', 1:'Male'}).fillna('Unknown')),
                     ('ICU type', b.ICUType.map({1:'Coronary', 2:'Cardiac surgery', 3:'Medical', 4:'Surgical'}).fillna('Unknown'))]
    for category, labels in subgroup_cols:
        for group in labels.dropna().unique():
            d = b.loc[labels == group]; yy = d['In-hospital_death']
            if yy.nunique() < 2:
                groups.append([category, str(group), len(d), int(yy.sum()), np.nan, np.nan])
            else:
                intercept, _ = calibration(yy, d.risk)
                groups.append([category, str(group), len(d), int(yy.sum()), roc_auc_score(yy, d.risk), intercept])
    subgroup = pd.DataFrame(groups, columns=['Group', 'Level', 'N', 'Deaths', 'AUROC', 'Cal. intercept'])
    subgroup.to_csv(OUT / 'subgroups.csv', index=False)
    names = model.named_steps['preprocess'].get_feature_names_out()
    coefs = model.named_steps['model'].coef_[0]
    coef = pd.DataFrame({'Predictor': names, 'Coefficient': coefs}).sort_values('Coefficient', key=abs, ascending=False)
    coef.to_csv(OUT / 'coefficients.csv', index=False)
    # Standardized feature contribution to linear predictor relative to the model's zero-scaled reference.
    z = model.named_steps['scale'].transform(model.named_steps['preprocess'].transform(b[features]))
    chosen = pd.concat([b.loc[b['In-hospital_death'].eq(0)].nlargest(5, 'risk'), b.loc[b['In-hospital_death'].eq(1)].nsmallest(5, 'risk')])
    cases, evidence = [], []
    case_notes = {
        144653: 'GCS fell from 9 to 3, and lactate remained high. Both contributed to the high predicted risk. The error  here may be caused by missing clinical information after the first 48 hours.',
        142993: 'GCS dropped from 15 to 7, and both bilirubin and BUN were high. Lactate was missing, and this may affect the prediction.',
        147603: 'Age 90 and high WBC increased the predicted risk, and initial bicarbonate lowered it. And the error may be due to the clinical information were not captured by the model.',
        148973: 'High bilirubin, older age and low GCS increased the predicted risk. But GCS improved from 3 to 9. But the model may not fully capture this improvement.',
        144444: 'Low temperature, older age and low last GCS increased the predicted risk. However, temperature later increased to 37.1. The model may not fully capture the change in temp over the time.',
        142675: 'Magnesium dropped from 21 to 2.5 within 53 minutes. The unusually high value lowered the predicted risk and may reflect a data error.',
        150189: "The patient's final GCS score of 15 and cardiac surgery ICU type lowered the predicted risk. Missing data, such as potassium levels, may have affected the prediction.",
        152270: "All 50 weight records showed 295 kg. The patient's high weight and young age lowered the predicted risk. However, the recorded weight may be a data error.",
        152476: 'Frequent temperature measurements, a final GCS score of 15 and cardiac surgery ICU type lowered the predicted risk. But, this does not mean that more frequent monitoring reduces mortality. The model may have relied too much on monitoring frequency.',
        143448: 'The last GCS of 15 and cardiac surgery ICU type lowered the predicted risk regardless of older age. The error may reflect clinical changes after the first 48 hours'}
    for idx, row in chosen.iterrows():
        position = b.index.get_loc(idx)
        contribution = z[position] * coefs
        assert np.isclose(model.named_steps['model'].intercept_[0] + contribution.sum(), model.decision_function(b.loc[[idx], features])[0], atol=1e-10)
        order = np.argsort(-np.abs(contribution))[:3]
        drivers = '; '.join(f'{names[j]} {contribution[j]:+.2f}' for j in order)
        missing = int(row[[f for f in features if f.endswith('_missing')]].sum())
        concerns = []
        if row['Mg_max'] > 10:
            concerns.append(f"Mg maximum {row['Mg_max']:.1f} is an extreme value worth checking against the source")
        if row['Weight'] >= 250:
            concerns.append(f"admission weight {row['Weight']:.0f} kg is extreme and worth checking")
        raw = pd.read_csv(DATA / 'set-b' / f'{int(row.RecordID)}.txt')
        missing_names = [f[:-8] for f in features if f.endswith('_missing') and row[f] == 1]
        summaries = []
        for j in order:
            feature = names[j].split('__', 1)[1]
            parameter = feature.split('_', 1)[0]
            values = raw.loc[raw.Parameter.eq(parameter), ['Time', 'Value']]
            if not values.empty:
                first, last = values.iloc[0], values.iloc[-1]
                summaries.append(f'{parameter}: {first.Value:g} at {first.Time}, {last.Value:g} at {last.Time}, n={len(values)}')
        observed = '; '.join(summaries) if summaries else 'The largest contributions involve encoded or derived features.'
        assessment = case_notes.get(int(row.RecordID), 'The recorded drivers and missing measurements may affect prediction; the later clinical course is unavailable.')
        evidence.append({'RecordID': int(row.RecordID), 'risk': row.risk, 'outcome': int(row['In-hospital_death']), 'drivers': drivers,
                         'raw_observations_with_times': observed, 'missing_features': '; '.join(missing_names),
                         'assessment': assessment})
        cases.append([int(row.RecordID), 'Survived' if row['In-hospital_death'] == 0 else 'Died', row.risk, missing, drivers, assessment])
    cases = pd.DataFrame(cases, columns=['RecordID', 'Outcome', 'Risk', 'Missing indicators', 'Largest signed contributions', 'Assessment'])
    pd.DataFrame(evidence).to_csv(OUT / 'case_evidence.csv', index=False)
    cases.to_csv(OUT / 'confident_mistakes.csv', index=False)
    for name, d in [('b', b), ('c', c)]:
        d[['RecordID', 'In-hospital_death', 'risk']].to_csv(OUT / f'predictions_{name}.csv', index=False)
    cv = pd.read_csv(DATA / 'checkpoint3_artifacts/cv_ridge.csv').set_index('key').loc['ridge']
    report(metrics, common_metrics, cal, subgroup, coef, cases, cv, diff_ci, ap, dca, sens, ppv, flagged, curves)
    elapsed = time.perf_counter() - started
    (OUT / 'run_metadata.json').write_text(json.dumps({'seed': SEED, 'bootstrap_replicates': BOOT, 'calibration_bootstraps': 200, 'threshold': THRESHOLD, 'elapsed_seconds': elapsed, 'sofa_set_a_n':len(train), 'sofa_intercept':float(sofa.intercept_[0]), 'sofa_coefficient':float(sofa.coef_[0,0]), 'auc_difference_ci':diff_ci.tolist()}, indent=2), encoding='utf-8')
    print(f'Checkpoint 3 finished in {elapsed:.1f} seconds', flush=True)



if __name__ == '__main__':
    main()
