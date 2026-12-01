"""
ESE 5420 — final experiments.

Protocol:
  - CV-chosen thresholds on out-of-fold predictions (not in-sample).
  - Per-model best repair chosen by mean CV cost, then locked for test scoring
    (no test-set model selection).
  - Expanded HistGB grid for rare-class fitting.
  - Paired bootstrap differences for headline comparisons.

Writes under results/:
  draft_results.json, draft_bootstrap.json, table_test_metrics.csv,
  table_cv_selection.csv, table_paired_diffs.csv,
  fig_cost_ap.png, fig_calibration.png, fig_paired_diffs.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "creditcard.csv"
RESULTS_DIR = ROOT / "results"
DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_FOLDS = 5
N_BOOT = 1000
C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
COST_RATIOS = [10, 100]
# Expanded grid: longer trees + smaller lr for rare-event no-repair HistGB.
HGB_GRID = [
    {"max_depth": d, "learning_rate": lr, "max_iter": m}
    for d in (3, 6, None)
    for lr in (0.01, 0.05, 0.1)
    for m in (200, 400)
]
THRESHOLD_GRID = np.unique(
    np.concatenate(
        [
            np.array([0.5]),
            np.array([1.0 / (1.0 + r) for r in COST_RATIOS]),
            np.geomspace(1e-4, 0.5, 40),
        ]
    )
)

STRATEGY_ORDER = [
    "no_repair_0.5",
    "formula_tau",
    "cv_tau",
    "class_weight_balanced_0.5",
    "undersample_0.5",
]
MODEL_ORDER = ["logistic_regression", "hist_gradient_boosting"]
SHORT = {"logistic_regression": "LR", "hist_gradient_boosting": "HistGB"}


def expected_cost(y_true, proba, ratio, threshold=0.5, c_fp=1.0):
    c_fn = c_fp * ratio
    pred = (proba >= threshold).astype(int)
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return (c_fp * fp + c_fn * fn) / len(y_true)


def formula_threshold(ratio: float) -> float:
    return 1.0 / (1.0 + ratio)


def choose_threshold(y_true, proba, ratio, grid=THRESHOLD_GRID):
    costs = [expected_cost(y_true, proba, ratio, t) for t in grid]
    return float(grid[int(np.argmin(costs))])


def undersample_indices(y: np.ndarray, random_state: int) -> np.ndarray:
    rng = np.random.RandomState(random_state)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_keep = min(len(pos), len(neg))
    neg_keep = rng.choice(neg, size=n_keep, replace=False)
    idx = np.concatenate([pos, neg_keep])
    rng.shuffle(idx)
    return idx


def make_lr(C: float, class_weight=None) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "lr",
                LogisticRegression(
                    C=C,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=2000,
                    class_weight=class_weight,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_hgb(params: dict, class_weight=None) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        max_iter=params["max_iter"],
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )


def load_data() -> tuple[pd.DataFrame, int]:
    if DATA_CSV.exists():
        print(f"Loading local CSV: {DATA_CSV}")
        df = pd.read_csv(DATA_CSV)
    else:
        print("Fetching OpenML CreditCardFraudDetection (ID 42175)...")
        ds = fetch_openml(data_id=42175, as_frame=True, parser="auto")
        df = ds.data.copy()
        df["Class"] = ds.target.astype(int)
        for c in df.columns:
            if c != "Class":
                df[c] = df[c].astype(float)
        df["Class"] = df["Class"].astype(int)
        df.to_csv(DATA_CSV, index=False)
        print(f"Saved {DATA_CSV}")

    n_before = len(df)
    dup_mask = df.duplicated()
    n_dupes = int(dup_mask.sum())
    df = df.drop_duplicates().reset_index(drop=True)
    print(
        f"Dropped {n_dupes} duplicates from {n_before} -> "
        f"{len(df)} rows, {int(df['Class'].sum())} frauds"
    )
    return df, n_dupes


def fit_predict_proba(model_name, params, X_fit, y_fit, X_score, class_weight=None, under=False):
    if under:
        idx = undersample_indices(y_fit, RANDOM_STATE)
        X_fit = X_fit.iloc[idx] if hasattr(X_fit, "iloc") else X_fit[idx]
        y_fit = y_fit[idx]
        class_weight = None
    if model_name == "logistic_regression":
        model = make_lr(params["C"], class_weight=class_weight)
    else:
        model = make_hgb(params, class_weight=class_weight)
    model.fit(X_fit, y_fit)
    return model.predict_proba(X_score)[:, 1], model


def cv_mean_ap(model_name, params, X, y, class_weight=None, under=False):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    aps = []
    for tr, va in skf.split(X, y):
        proba, _ = fit_predict_proba(
            model_name, params, X.iloc[tr], y[tr], X.iloc[va],
            class_weight=class_weight, under=under,
        )
        aps.append(average_precision_score(y[va], proba))
    return float(np.mean(aps))


def oof_proba_and_fold_costs(model_name, params, X, y, class_weight=None, under=False):
    """Return OOF probabilities and per-fold costs at threshold 0.5."""
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold_i, (tr, va) in enumerate(skf.split(X, y)):
        proba, _ = fit_predict_proba(
            model_name, params, X.iloc[tr], y[tr], X.iloc[va],
            class_weight=class_weight, under=under,
        )
        oof[va] = proba
        row = {
            "fold": fold_i,
            "ap": average_precision_score(y[va], proba),
        }
        for r in COST_RATIOS:
            row[f"cost_ratio{r}"] = expected_cost(y[va], proba, r, 0.5)
        fold_rows.append(row)
    return oof, pd.DataFrame(fold_rows)


def tune_lr(X, y, class_weight=None, under=False, label=""):
    rows = []
    best_C, best_ap = None, -1.0
    print(f"\nTune LR {label}...")
    for C in C_GRID:
        ap = cv_mean_ap("logistic_regression", {"C": C}, X, y, class_weight, under)
        rows.append({"C": C, "mean_ap": ap})
        print(f"  C={C:>8g}  mean AP={ap:.4f}")
        if ap > best_ap:
            best_ap, best_C = ap, C
    print(f"  selected C={best_C} (AP={best_ap:.4f})")
    return {"C": best_C}, rows


def tune_hgb(X, y, class_weight=None, under=False, label=""):
    rows = []
    best_params, best_ap = None, -1.0
    print(f"\nTune HistGB {label} ({len(HGB_GRID)} configs)...")
    for params in HGB_GRID:
        ap = cv_mean_ap("hist_gradient_boosting", params, X, y, class_weight, under)
        row = {**params, "mean_ap": ap}
        rows.append(row)
        print(
            f"  depth={params['max_depth']} lr={params['learning_rate']} "
            f"iter={params['max_iter']}  mean AP={ap:.4f}"
        )
        if ap > best_ap:
            best_ap, best_params = ap, dict(params)
    print(f"  selected {best_params} (AP={best_ap:.4f})")
    return best_params, rows


def summarize_boot(arr):
    arr = np.asarray(arr, dtype=float)
    return {
        "mean": float(arr.mean()),
        "ci95_lo": float(np.percentile(arr, 2.5)),
        "ci95_hi": float(np.percentile(arr, 97.5)),
    }


def paired_bootstrap(y_test, methods, comparisons, n_boot=N_BOOT, seed=RANDOM_STATE):
    """methods: name -> (proba, thr) where thr is float or {ratio: float}.
    comparisons: list of (name_a, name_b, ratio_or_'ap', label)
    """
    rng = np.random.RandomState(seed)
    pos = np.flatnonzero(y_test == 1)
    neg = np.flatnonzero(y_test == 0)

    metric_traces = {
        name: {f"cost_ratio{r}": [] for r in COST_RATIOS} | {"ap": []}
        for name in methods
    }
    diff_traces = {label: [] for _, _, _, label in comparisons}

    for _ in range(n_boot):
        idx = np.concatenate(
            [
                rng.choice(pos, size=len(pos), replace=True),
                rng.choice(neg, size=len(neg), replace=True),
            ]
        )
        y_b = y_test[idx]
        scored = {}
        for name, (proba, thr) in methods.items():
            p_b = proba[idx]
            scored[name] = {"ap": float(average_precision_score(y_b, p_b))}
            metric_traces[name]["ap"].append(scored[name]["ap"])
            for r in COST_RATIOS:
                t = thr[r] if isinstance(thr, dict) else thr
                c = float(expected_cost(y_b, p_b, r, t))
                scored[name][f"cost_ratio{r}"] = c
                metric_traces[name][f"cost_ratio{r}"].append(c)

        for a, b, key, label in comparisons:
            if key == "ap":
                diff_traces[label].append(scored[a]["ap"] - scored[b]["ap"])
            else:
                diff_traces[label].append(
                    scored[a][f"cost_ratio{key}"] - scored[b][f"cost_ratio{key}"]
                )

    boot = {
        name: {k: summarize_boot(v) for k, v in traces.items()}
        for name, traces in metric_traces.items()
    }
    diffs = {label: summarize_boot(vals) for label, vals in diff_traces.items()}
    return boot, diffs


def reliability_bins(y, proba, n_bins=10):
    # Uniform bins avoid piling everything near 0 for rare events; use both.
    frac_q, mean_q = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    frac_u, mean_u = calibration_curve(y, proba, n_bins=n_bins, strategy="uniform")
    return (mean_q, frac_q), (mean_u, frac_u)


def main():
    df, n_dupes = load_data()
    y = df["Class"].astype(int).to_numpy()
    X = df.drop(columns=["Class"]).astype(float).copy()
    X["Time_of_day"] = X["Time"] % 86400.0
    X = X.drop(columns=["Time"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Train: n={len(y_train)}, frauds={int(y_train.sum())}")
    print(f"Test : n={len(y_test)},  frauds={int(y_test.sum())}")

    # ---- hyperparameter selection on train CV only ----
    lr_none_params, lr_none_grid = tune_lr(X_train, y_train, label="no-repair")
    lr_bal_params, lr_bal_grid = tune_lr(
        X_train, y_train, class_weight="balanced", label="balanced"
    )
    lr_under_params, lr_under_grid = tune_lr(
        X_train, y_train, under=True, label="undersample"
    )
    hgb_none_params, hgb_none_grid = tune_hgb(X_train, y_train, label="no-repair")
    hgb_bal_params, hgb_bal_grid = tune_hgb(
        X_train, y_train, class_weight="balanced", label="balanced"
    )
    hgb_under_params, hgb_under_grid = tune_hgb(
        X_train, y_train, under=True, label="undersample"
    )

    param_map = {
        ("logistic_regression", "base"): (lr_none_params, None, False),
        ("logistic_regression", "balanced"): (lr_bal_params, "balanced", False),
        ("logistic_regression", "undersample"): (lr_under_params, None, True),
        ("hist_gradient_boosting", "base"): (hgb_none_params, None, False),
        ("hist_gradient_boosting", "balanced"): (hgb_bal_params, "balanced", False),
        ("hist_gradient_boosting", "undersample"): (hgb_under_params, None, True),
    }

    # ---- OOF predictions for CV costs + OOF threshold selection ----
    print("\nOOF probabilities (threshold selection + CV costs)...")
    oof = {}
    fold_cost_tables = {}
    for (model_name, kind), (params, cw, under) in param_map.items():
        key = f"{model_name}:{kind}"
        oof[key], fold_df = oof_proba_and_fold_costs(
            model_name, params, X_train, y_train, class_weight=cw, under=under
        )
        fold_cost_tables[key] = fold_df
        print(
            f"  {key}: OOF AP={average_precision_score(y_train, oof[key]):.4f} "
            f"mean cost@0.5 r100={fold_df['cost_ratio100'].mean():.5f}"
        )

    # OOF-chosen thresholds for base models
    oof_tau = {}
    for model_name in MODEL_ORDER:
        base = f"{model_name}:base"
        oof_tau[model_name] = {
            r: choose_threshold(y_train, oof[base], r) for r in COST_RATIOS
        }
        print(f"  OOF tau {model_name}: {oof_tau[model_name]}")

    # CV cost for every strategy (mean over folds for @0.5 cells;
    # for threshold cells: cost of OOF scores at OOF/formula tau)
    cv_rows = []
    for model_name in MODEL_ORDER:
        base = f"{model_name}:base"
        bal = f"{model_name}:balanced"
        und = f"{model_name}:undersample"
        for r in COST_RATIOS:
            # no repair
            cv_rows.append(
                {
                    "model": model_name,
                    "strategy": "no_repair_0.5",
                    "ratio": r,
                    "cv_cost_mean": float(fold_cost_tables[base][f"cost_ratio{r}"].mean()),
                    "cv_ap_mean": float(fold_cost_tables[base]["ap"].mean()),
                    "threshold": 0.5,
                }
            )
            # formula
            t_f = formula_threshold(r)
            cv_rows.append(
                {
                    "model": model_name,
                    "strategy": "formula_tau",
                    "ratio": r,
                    "cv_cost_mean": float(
                        expected_cost(y_train, oof[base], r, t_f)
                    ),
                    "cv_ap_mean": float(average_precision_score(y_train, oof[base])),
                    "threshold": t_f,
                }
            )
            # cv tau on OOF
            t_cv = oof_tau[model_name][r]
            cv_rows.append(
                {
                    "model": model_name,
                    "strategy": "cv_tau",
                    "ratio": r,
                    "cv_cost_mean": float(
                        expected_cost(y_train, oof[base], r, t_cv)
                    ),
                    "cv_ap_mean": float(average_precision_score(y_train, oof[base])),
                    "threshold": t_cv,
                }
            )
            # balanced
            cv_rows.append(
                {
                    "model": model_name,
                    "strategy": "class_weight_balanced_0.5",
                    "ratio": r,
                    "cv_cost_mean": float(
                        fold_cost_tables[bal][f"cost_ratio{r}"].mean()
                    ),
                    "cv_ap_mean": float(fold_cost_tables[bal]["ap"].mean()),
                    "threshold": 0.5,
                }
            )
            # undersample
            cv_rows.append(
                {
                    "model": model_name,
                    "strategy": "undersample_0.5",
                    "ratio": r,
                    "cv_cost_mean": float(
                        fold_cost_tables[und][f"cost_ratio{r}"].mean()
                    ),
                    "cv_ap_mean": float(fold_cost_tables[und]["ap"].mean()),
                    "threshold": 0.5,
                }
            )

    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(RESULTS_DIR / "table_cv_selection.csv", index=False)

    # Pick best repair by CV cost (per model, per ratio)
    selected = {}
    print("\nCV-selected repairs (NOT chosen on test):")
    for model_name in MODEL_ORDER:
        selected[model_name] = {}
        for r in COST_RATIOS:
            sub = cv_df[(cv_df.model == model_name) & (cv_df.ratio == r)]
            best = sub.loc[sub.cv_cost_mean.idxmin()]
            selected[model_name][r] = {
                "strategy": best.strategy,
                "cv_cost_mean": float(best.cv_cost_mean),
                "threshold": float(best.threshold),
            }
            print(
                f"  {SHORT[model_name]} r={r}: {best.strategy} "
                f"(CV cost={best.cv_cost_mean:.5f}, tau={best.threshold:.4g})"
            )

    # ---- refit full train; score test once (rescored under corrected protocol) ----
    print("\nRefit on full train and score test once (rescored)...")
    test_proba = {}
    for (model_name, kind), (params, cw, under) in param_map.items():
        key = f"{model_name}:{kind}"
        _, model = fit_predict_proba(
            model_name, params, X_train, y_train, X_train,
            class_weight=cw, under=under,
        )
        test_proba[key] = model.predict_proba(X_test)[:, 1]
        print(f"  fitted {key}")

    def strategy_to_key_thr(model_name, strategy, ratio):
        if strategy in ("no_repair_0.5", "formula_tau", "cv_tau"):
            proba = test_proba[f"{model_name}:base"]
        elif strategy == "class_weight_balanced_0.5":
            proba = test_proba[f"{model_name}:balanced"]
        else:
            proba = test_proba[f"{model_name}:undersample"]
        if strategy == "formula_tau":
            thr = formula_threshold(ratio)
        elif strategy == "cv_tau":
            thr = oof_tau[model_name][ratio]
        else:
            thr = 0.5
        return proba, thr

    # All cells for the full comparison table
    methods = {}
    rows = []
    for model_name in MODEL_ORDER:
        for strat in STRATEGY_ORDER:
            # build threshold object for bootstrap
            if strat == "formula_tau":
                thr_obj = {r: formula_threshold(r) for r in COST_RATIOS}
                proba = test_proba[f"{model_name}:base"]
            elif strat == "cv_tau":
                thr_obj = dict(oof_tau[model_name])
                proba = test_proba[f"{model_name}:base"]
            elif strat == "class_weight_balanced_0.5":
                thr_obj = 0.5
                proba = test_proba[f"{model_name}:balanced"]
            elif strat == "undersample_0.5":
                thr_obj = 0.5
                proba = test_proba[f"{model_name}:undersample"]
            else:
                thr_obj = 0.5
                proba = test_proba[f"{model_name}:base"]
            name = f"{model_name}/{strat}"
            methods[name] = (proba, thr_obj)
            ap = float(average_precision_score(y_test, proba))
            for r in COST_RATIOS:
                t = thr_obj[r] if isinstance(thr_obj, dict) else thr_obj
                pred = (proba >= t).astype(int)
                rows.append(
                    {
                        "model": model_name,
                        "strategy": strat,
                        "ratio": r,
                        "threshold": float(t),
                        "ap": ap,
                        "precision": float(
                            precision_score(y_test, pred, zero_division=0)
                        ),
                        "recall": float(recall_score(y_test, pred, zero_division=0)),
                        "cost": float(expected_cost(y_test, proba, r, t)),
                        "selected_by_cv": strat == selected[model_name][r]["strategy"],
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "table_test_metrics.csv", index=False)
    print("\nTest point estimates:")
    print(table.to_string(index=False))

    # Headline methods: CV-selected pick per model/ratio (same proba stream)
    headline_methods = {}
    for model_name in MODEL_ORDER:
        for r in COST_RATIOS:
            strat = selected[model_name][r]["strategy"]
            proba, thr = strategy_to_key_thr(model_name, strat, r)
            headline_methods[f"{model_name}/selected_r{r}"] = (proba, thr)

    # Also keep explicit pairs for paired diffs
    comparisons = []
    for r in COST_RATIOS:
        a = f"logistic_regression/selected_r{r}"
        b = f"hist_gradient_boosting/selected_r{r}"
        comparisons.append(
            (a, b, r, f"LR_minus_HistGB_cost_r{r}")
        )
    # Baseline LR no-repair vs always useful refs inside methods already

    # Merge headline into methods for bootstrap
    methods_boot = dict(methods)
    methods_boot.update(headline_methods)

    print(f"\nPaired stratified bootstrap (n={N_BOOT})...")
    boot, diffs = paired_bootstrap(y_test, methods_boot, comparisons, n_boot=N_BOOT)

    # Also paired diff: CV-selected HistGB vs LR at r=100, and formula vs no-repair etc.
    # Add selected-vs-baseline paired diffs
    extra_comps = []
    for model_name in MODEL_ORDER:
        for r in COST_RATIOS:
            sel = selected[model_name][r]["strategy"]
            extra_comps.append(
                (
                    f"{model_name}/{sel}",
                    f"{model_name}/no_repair_0.5",
                    r,
                    f"{SHORT[model_name]}_{sel}_minus_norepair_r{r}",
                )
            )
    _, diffs2 = paired_bootstrap(y_test, methods, extra_comps, n_boot=N_BOOT)
    diffs.update(diffs2)

    # Observed point differences on the full test set (centers for reporting);
    # bootstrap means can differ slightly from these point estimates.
    point_diff_lookup = {}
    for a, b, key, label in comparisons + extra_comps:
        if key == "ap":
            continue
        proba_a, thr_a = methods_boot[a] if a in methods_boot else methods[a]
        proba_b, thr_b = methods_boot[b] if b in methods_boot else methods[b]
        t_a = thr_a[key] if isinstance(thr_a, dict) else thr_a
        t_b = thr_b[key] if isinstance(thr_b, dict) else thr_b
        point_diff_lookup[label] = float(
            expected_cost(y_test, proba_a, key, t_a)
            - expected_cost(y_test, proba_b, key, t_b)
        )

    diff_rows = []
    for label, s in diffs.items():
        diff_rows.append(
            {
                "comparison": label,
                "point_diff": point_diff_lookup.get(label, np.nan),
                "mean_diff": s["mean"],
                "ci95_lo": s["ci95_lo"],
                "ci95_hi": s["ci95_hi"],
                "covers_zero": s["ci95_lo"] <= 0 <= s["ci95_hi"],
            }
        )
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(RESULTS_DIR / "table_paired_diffs.csv", index=False)
    print("\nPaired differences (A - B):")
    print(diff_df.to_string(index=False))

    pi_test = float(y_test.mean())
    naive = {
        "always_legitimate": {f"cost_ratio{r}": r * pi_test for r in COST_RATIOS},
        "always_fraud": {f"cost_ratio{r}": float(1.0 - pi_test) for r in COST_RATIOS},
    }

    calib = {
        "logistic_regression": {
            "brier": float(brier_score_loss(y_train, oof["logistic_regression:base"])),
            "ap": float(average_precision_score(y_train, oof["logistic_regression:base"])),
        },
        "hist_gradient_boosting": {
            "brier": float(
                brier_score_loss(y_train, oof["hist_gradient_boosting:base"])
            ),
            "ap": float(
                average_precision_score(y_train, oof["hist_gradient_boosting:base"])
            ),
        },
    }

    summary = {
        "protocol_note": (
            "Thresholds chosen on out-of-fold training predictions; "
            "best repair per model chosen by CV cost; test set rescored once."
        ),
        "duplicates_dropped": n_dupes,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "frauds_train": int(y_train.sum()),
        "frauds_test": int(y_test.sum()),
        "feature_note": "Dropped raw Time; added Time_of_day = Time % 86400",
        "selected_params": {
            "lr_none": lr_none_params,
            "lr_balanced": lr_bal_params,
            "lr_undersample": lr_under_params,
            "hgb_none": hgb_none_params,
            "hgb_balanced": hgb_bal_params,
            "hgb_undersample": hgb_under_params,
        },
        "grids": {
            "lr_none": lr_none_grid,
            "lr_balanced": lr_bal_grid,
            "lr_undersample": lr_under_grid,
            "hgb_none": hgb_none_grid,
            "hgb_balanced": hgb_bal_grid,
            "hgb_undersample": hgb_under_grid,
        },
        "oof_tau": {
            m: {str(r): oof_tau[m][r] for r in COST_RATIOS} for m in MODEL_ORDER
        },
        "cv_selected_repairs": {
            m: {str(r): selected[m][r] for r in COST_RATIOS} for m in MODEL_ORDER
        },
        "calibration_oof": calib,
        "naive_baselines_test": naive,
        "test_point_estimates": rows,
        "bootstrap": boot,
        "paired_differences": diffs,
    }
    with open(RESULTS_DIR / "draft_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(RESULTS_DIR / "draft_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump({"bootstrap": boot, "paired_differences": diffs}, f, indent=2)

    np.savez_compressed(
        RESULTS_DIR / "draft_test_predictions.npz",
        y_test=y_test,
        y_train=y_train,
        oof_lr=oof["logistic_regression:base"],
        oof_hgb=oof["hist_gradient_boosting:base"],
        **{k.replace(":", "_"): v for k, v in test_proba.items()},
    )

    make_cost_ap_figure(boot, naive, selected)
    make_calibration_figure(
        y_train,
        oof["logistic_regression:base"],
        oof["hist_gradient_boosting:base"],
        calib,
    )
    make_paired_diff_figure(diff_df)
    print(f"\nSaved artifacts under {RESULTS_DIR}")


def make_cost_ap_figure(boot, naive, selected):
    """Cost + AP panel sized near NeurIPS text width so labels stay readable in PDF."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.85), dpi=300)
    strategies = STRATEGY_ORDER
    x = np.arange(len(strategies))
    width = 0.35

    for ax_i, r in enumerate(COST_RATIOS):
        # Put both ratios in left panel as grouped? Feedback: fig too small.
        # Use left = cost at r=10 and r=100 as two grouped bar charts stacked? 
        # Better: left panel = cost for BOTH models at BOTH ratios using two sub-groups.
        pass

    # Left: expected cost, facets by ratio via grouped bars
    ax = axes[0]
    # Show only key series: LR and HistGB for each strategy, two ratios as hatch
    # Cleaner: for each ratio, plot LR vs HistGB side by side per strategy
    # Actually do cost for ratio 100 as main (harder) and ratio 10 as twin axis? 
    # Simplest readable: two sets of bars for r=10 and r=100 in one chart with clear legend.
    
    positions = np.arange(len(strategies))
    w = 0.2
    colors = {
        ("logistic_regression", 10): "#4C72B0",
        ("logistic_regression", 100): "#8CB3E2",
        ("hist_gradient_boosting", 10): "#DD8452",
        ("hist_gradient_boosting", 100): "#F0B27A",
    }
    for mi, model in enumerate(MODEL_ORDER):
        for ri, r in enumerate(COST_RATIOS):
            means, los, his = [], [], []
            for strat in strategies:
                key = f"{model}/{strat}"
                b = boot[key][f"cost_ratio{r}"]
                means.append(b["mean"])
                los.append(b["mean"] - b["ci95_lo"])
                his.append(b["ci95_hi"] - b["mean"])
            xpos = positions + (mi * 2 + ri - 1.5) * w
            ax.bar(
                xpos,
                means,
                w,
                yerr=[los, his],
                capsize=2,
                color=colors[(model, r)],
                edgecolor="black",
                linewidth=0.4,
                label=f"{SHORT[model]} r={r}",
            )
            # star CV-selected
            for si, strat in enumerate(strategies):
                if selected[model][r]["strategy"] == strat:
                    ax.plot(
                        xpos[si],
                        means[si],
                        marker="*",
                        color="black",
                        markersize=8,
                        linestyle="None",
                    )

    ax.axhline(
        naive["always_legitimate"]["cost_ratio10"],
        color="gray",
        ls=":",
        lw=1.1,
        label="always-legit r=10",
    )
    ax.axhline(
        naive["always_legitimate"]["cost_ratio100"],
        color="black",
        ls="--",
        lw=1.0,
        alpha=0.5,
        label="always-legit r=100",
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["no repair", "formula τ*", "CV τ (OOF)", "class wt", "undersample"],
        fontsize=8,
        rotation=18,
    )
    ax.set_ylabel("Expected cost / txn", fontsize=8)
    ax.set_title("Test cost (95% CIs; ★ = CV pick)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.set_yscale("log")
    # Keep legend out of the bars (was overlapping / breaking layout).
    cost_handles, cost_labels = ax.get_legend_handles_labels()

    # Right: AP by model/strategy
    ax = axes[1]
    ap_x = np.arange(len(strategies))
    for mi, model in enumerate(MODEL_ORDER):
        means, los, his = [], [], []
        for strat in strategies:
            b = boot[f"{model}/{strat}"]["ap"]
            means.append(b["mean"])
            los.append(b["mean"] - b["ci95_lo"])
            his.append(b["ci95_hi"] - b["mean"])
        ax.bar(
            ap_x + (mi - 0.5) * 0.35,
            means,
            0.35,
            yerr=[los, his],
            capsize=2,
            color="#4C72B0" if mi == 0 else "#DD8452",
            edgecolor="black",
            linewidth=0.4,
            label=SHORT[model],
        )
    ax.set_xticks(ap_x)
    ax.set_xticklabels(
        ["no repair", "formula τ*", "CV τ (OOF)", "class wt", "undersample"],
        fontsize=8,
        rotation=18,
    )
    ax.set_ylabel("Average Precision", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Test AP (secondary)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ap_handles, ap_labels = ax.get_legend_handles_labels()

    fig.legend(
        cost_handles + ap_handles,
        cost_labels + ap_labels,
        loc="lower center",
        ncol=4,
        fontsize=7,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(pad=0.35, rect=(0, 0.08, 1, 1))
    fig.savefig(RESULTS_DIR / "fig_cost_ap.png", bbox_inches="tight")
    fig.savefig(RESULTS_DIR / "fig_cost_ap.pdf", bbox_inches="tight")
    plt.close(fig)


def make_calibration_figure(y_train, oof_lr, oof_hgb, calib):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=160)
    for ax, strategy, title in [
        (axes[0], "quantile", "Quantile bins"),
        (axes[1], "uniform", "Uniform bins (log-log)"),
    ]:
        for name, proba, color, key in [
            ("LR no-repair", oof_lr, "#4C72B0", "logistic_regression"),
            ("HistGB no-repair", oof_hgb, "#DD8452", "hist_gradient_boosting"),
        ]:
            frac, mean = calibration_curve(
                y_train, proba, n_bins=10, strategy=strategy
            )
            # calibration_curve returns (fraction_of_positives, mean_predicted_value)
            # sklearn: fraction_of_positives, mean_predicted_value = calibration_curve(...)
            fp, mp = calibration_curve(y_train, proba, n_bins=10, strategy=strategy)
            brier = calib[key]["brier"]
            ax.plot(
                mp,
                fp,
                marker="o",
                color=color,
                label=f"{name} (Brier={brier:.4f})",
            )
        ax.plot([1e-4, 1], [1e-4, 1], ls="--", color="gray", label="perfect")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Fraction of positives")
        ax.set_title(f"OOF reliability — {title}")
        ax.legend(fontsize=7)
        ax.grid(linestyle=":", alpha=0.5)
        if strategy == "uniform":
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(1e-4, 1)
            ax.set_ylim(1e-4, 1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_calibration.png", bbox_inches="tight")
    fig.savefig(RESULTS_DIR / "fig_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def make_paired_diff_figure(diff_df):
    # Keep only headline LR - HistGB cost diffs; plot observed point Δ with bootstrap CIs.
    sub = diff_df[diff_df.comparison.str.startswith("LR_minus_HistGB")].copy()
    if sub.empty:
        return
    if "point_diff" in sub.columns and sub.point_diff.notna().all():
        center = sub.point_diff
    else:
        center = sub.mean_diff
    # Put r100 above r10 for readability.
    sub = sub.iloc[::-1].reset_index(drop=True)
    center = center.iloc[::-1].reset_index(drop=True) if hasattr(center, "iloc") else center[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 3.6), dpi=160)
    y = np.arange(len(sub))
    ax.errorbar(
        center,
        y,
        xerr=[center - sub.ci95_lo, sub.ci95_hi - center],
        fmt="o",
        color="#4C72B0",
        ecolor="black",
        capsize=4,
    )
    ax.axvline(0, color="gray", ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(sub.comparison.str.replace("LR_minus_HistGB_cost_", "cost "))
    ax.set_xlabel("Paired cost difference (LR selected − HistGB selected)")
    ax.set_title("Headline paired differences with 95% bootstrap CIs")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "fig_paired_diffs.png", bbox_inches="tight")
    fig.savefig(RESULTS_DIR / "fig_paired_diffs.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
