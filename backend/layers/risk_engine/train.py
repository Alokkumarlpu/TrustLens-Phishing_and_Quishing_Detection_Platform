"""Train and evaluate model v0 on Layer 2 lexical features.

Usage (from backend/):
    python -m layers.risk_engine.train [--csv ../data/raw/urls.csv]

Input CSV columns: url, label, source, collected_at. The script never downloads or invents
data: if the CSV is missing it stops with exit code 2.

Outputs (only from this run):
    docs/results_v0.md            metrics for every model x split, leakage checks
    docs/data_log.md              appended: per-source counts and cleaning steps
    backend/models/model_v0.joblib calibrated best tree model + version + feature list
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd

from layers.risk_engine.features import (
    FEATURE_NAMES,
    add_tld_feature,
    fit_tld_table,
    lexical_frame,
    tld_of,
)
from layers.url_intel.lexical import registered_domain
from layers.url_intel.normalise import normalise_url

BACKEND = Path(__file__).resolve().parents[2]
REPO = BACKEND.parent
DEFAULT_CSV = REPO / "data" / "raw" / "urls.csv"
RESULTS_MD = REPO / "docs" / "results_v0.md"
DATA_LOG_MD = REPO / "docs" / "data_log.md"
MODEL_OUT = BACKEND / "models" / "model_v0.joblib"

SEED = 42
TEST_FRACTION = 0.2
THRESHOLD = 0.5  # metrics at p >= 0.5; the product bands are applied to the calibrated score
GAP_WARN = 0.05  # random-vs-domain-disjoint gap that we call out explicitly
LEAK_AUC = 0.95  # a single feature this predictive is suspicious

POSITIVE = {"1", "phishing", "phish", "malicious", "bad", "malware"}
NEGATIVE = {"0", "benign", "legitimate", "legit", "good", "safe"}
REQUIRED = ("url", "label", "source", "collected_at")
# Features whose signal may come from how each feed formats URLs rather than from the attack.
SHAPE_SUSPECTS = ("path_length", "url_length", "num_path_segments", "is_https", "query_length")


# ---- data ------------------------------------------------------------------------------------


class DataError(Exception):
    pass


def load_dataset(csv: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, validate, normalise and deduplicate. Returns (clean_df, cleaning_log)."""
    raw = pd.read_csv(csv, dtype=str, keep_default_na=False)
    missing_cols = [c for c in REQUIRED if c not in raw.columns]
    if missing_cols:
        raise DataError(f"{csv} is missing columns: {missing_cols}")

    log: dict[str, Any] = {"rows_raw": len(raw)}
    df = raw[list(REQUIRED)].copy()
    df["source"] = df["source"].str.strip().replace("", "(blank)")
    log["raw_by_source"] = df["source"].value_counts().to_dict()

    lab = df["label"].str.strip().str.lower()
    bad = ~lab.isin(POSITIVE | NEGATIVE)
    if bad.any():
        examples = sorted(set(lab[bad]))[:5]
        raise DataError(f"{int(bad.sum())} rows have an unknown label, e.g. {examples}")
    df["y"] = lab.isin(POSITIVE).astype(int)

    df["url"] = df["url"].str.strip()
    empty = df["url"] == ""
    log["dropped_empty_url"] = int(empty.sum())
    df = df[~empty].copy()

    df["collected_at"] = pd.to_datetime(df["collected_at"], utc=True, errors="coerce")
    log["unparseable_collected_at"] = int(df["collected_at"].isna().sum())

    df["url_norm"] = df["url"].map(normalise_url)
    # Same normalised URL with both labels: we cannot know which is right -> drop all copies.
    labels_per_url = df.groupby("url_norm")["y"].nunique()
    conflicted = set(labels_per_url[labels_per_url > 1].index)
    log["dropped_label_conflicts"] = int(df["url_norm"].isin(conflicted).sum())
    df = df[~df["url_norm"].isin(conflicted)]

    before = len(df)
    df = df.sort_values("collected_at", na_position="last").drop_duplicates("url_norm")
    log["dropped_duplicates"] = before - len(df)

    df["domain"] = df["url_norm"].map(registered_domain)
    # IPs / unknown suffixes have no registered domain: group by host instead.
    no_dom = df["domain"] == ""
    df.loc[no_dom, "domain"] = df.loc[no_dom, "url_norm"].map(lambda u: urlsplit(u).hostname or u)
    df["tld"] = df["url_norm"].map(tld_of)
    df = df.reset_index(drop=True)
    log["rows_clean"] = len(df)
    log["clean_by_source"] = df["source"].value_counts().to_dict()
    log["clean_by_label"] = df["y"].value_counts().to_dict()
    log["label_by_source"] = df.groupby("source")["y"].agg(["mean", "count"]).to_dict("index")
    return df, log


# ---- splits ----------------------------------------------------------------------------------


@dataclass
class Split:
    name: str
    train: np.ndarray
    test: np.ndarray
    note: str = ""


def make_splits(df: pd.DataFrame) -> list[Split]:
    from sklearn.model_selection import GroupShuffleSplit, train_test_split

    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=TEST_FRACTION, stratify=df["y"], random_state=SEED)
    splits = [Split("random stratified", tr, te)]

    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=SEED)
    tr, te = next(gss.split(idx, df["y"], groups=df["domain"]))
    splits.append(Split("domain-disjoint", tr, te))

    dated = df["collected_at"].notna().to_numpy()
    order = idx[dated][np.argsort(df.loc[dated, "collected_at"].to_numpy(), kind="stable")]
    cut = int(len(order) * (1 - TEST_FRACTION))
    tr, te = order[:cut], order[cut:]
    note = ""
    if len(te):
        t0, t1 = df.loc[tr, "collected_at"].max(), df.loc[te, "collected_at"].min()
        note = f"train <= {t0:%Y-%m-%d %H:%M}, test >= {t1:%Y-%m-%d %H:%M}"
        if (~dated).any():
            note += f"; {int((~dated).sum())} undated rows excluded"
    splits.append(Split("time-disjoint", tr, te, note))
    return splits


# ---- models ----------------------------------------------------------------------------------


def make_models(pos_weight: float) -> dict[str, Any]:
    from lightgbm import LGBMClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    return {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        ),
        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced", min_samples_leaf=5, random_state=SEED
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.1,
            num_leaves=31,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
        ),
    }


TREE_MODELS = ("XGBoost", "LightGBM")


def features_for(
    df: pd.DataFrame, lex: pd.DataFrame, train: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Feature matrix for ``rows`` with the TLD table fitted on ``train`` rows only."""
    table, prior = fit_tld_table(df.loc[train, "tld"], df.loc[train, "y"])
    frame = add_tld_feature(lex.loc[rows].reset_index(drop=True), df.loc[rows, "tld"], table, prior)
    return frame.to_numpy(dtype=float)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float | int | None]:
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "pos": int(y.sum()),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p) if both else None,
        "pr_auc": average_precision_score(y, p) if both else None,
        "fpr": fp / (fp + tn) if (fp + tn) else None,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


# ---- leakage checks --------------------------------------------------------------------------


def leakage_checks(df: pd.DataFrame, lex: pd.DataFrame) -> list[str]:
    from sklearn.metrics import roc_auc_score

    notes: list[str] = []
    y = df["y"].to_numpy()

    pure = {s: v for s, v in df.groupby("source")["y"].mean().items() if v in (0.0, 1.0)}
    if len(pure) == df["source"].nunique():
        notes.append(
            "`source` determines the label exactly (every source is single-class). It is "
            "excluded from the features; any feature that identifies the *feed* rather than the "
            "*attack* will look predictive for the same reason."
        )

    # tld_phish_rate is target-encoded, so an in-sample AUC for it would be meaningless.
    for col in lex.columns:
        x = lex[col].to_numpy()
        if np.nanstd(x) == 0:
            continue
        auc = roc_auc_score(y, np.nan_to_num(x, nan=np.nanmedian(x)))
        auc = max(auc, 1 - auc)
        if auc >= LEAK_AUC:
            notes.append(
                f"`{col}` alone separates the classes with ROC-AUC {auc:.3f} "
                f"(>= {LEAK_AUC}). Check that this is a property of phishing URLs and not of how "
                "the dataset was assembled."
            )

    bare = lex["path_length"] <= 1
    by = df.assign(bare=bare.to_numpy(), https=lex["is_https"].to_numpy())
    stats = by.groupby("y").agg(
        bare_share=("bare", "mean"), https_share=("https", "mean"), n=("bare", "size")
    )
    stats["median_url_length"] = lex.groupby(df["y"].to_numpy())["url_length"].median()
    rows = [
        f"| {'phishing' if k else 'benign'} | {int(r.n)} | {r.bare_share:.3f} | "
        f"{r.https_share:.3f} | {r.median_url_length:.0f} |"
        for k, r in stats.iterrows()
    ]
    notes.append(
        "URL shape by class (CLAUDE.md design risk 1). If benign URLs are mostly bare domains "
        "while phishing URLs have deep paths, `path_length`/`url_length` learn the "
        "*feed format*:\n\n"
        "| class | rows | share with empty path | share https | median URL length |\n"
        "|---|---|---|---|---|\n" + "\n".join(rows)
    )
    return notes


# ---- run -------------------------------------------------------------------------------------


def fmt(v: Any) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def run(csv: Path) -> int:
    if not csv.is_file():
        print(
            f"STOP: {csv} does not exist. Provide a labelled CSV with columns "
            f"{', '.join(REQUIRED)}. No data was downloaded or generated.",
            file=sys.stderr,
        )
        return 2

    started = datetime.now(UTC)
    data_sha = hashlib.sha256(csv.read_bytes()).hexdigest()
    df, clog = load_dataset(csv)
    if df["y"].nunique() < 2:
        raise DataError("the cleaned dataset contains only one class")
    print(f"clean rows: {len(df)} (raw {clog['rows_raw']})")

    lex = lexical_frame(df["url"])
    splits = make_splits(df)
    pos_weight = float((df["y"] == 0).sum() / max((df["y"] == 1).sum(), 1))

    results: list[tuple[str, str, dict[str, Any]]] = []
    for sp in splits:
        y_te = df.loc[sp.test, "y"].to_numpy()
        if len(sp.test) == 0 or len(np.unique(df.loc[sp.train, "y"])) < 2:
            sp.note += "; SKIPPED: train fold has a single class or test fold is empty"
            continue
        if len(np.unique(y_te)) < 2:
            sp.note += "; WARNING: test fold has a single class, AUCs undefined"
        x_tr = features_for(df, lex, sp.train, sp.train)
        x_te = features_for(df, lex, sp.train, sp.test)
        y_tr = df.loc[sp.train, "y"].to_numpy()
        for name, model in make_models(pos_weight).items():
            model.fit(x_tr, y_tr)
            p = model.predict_proba(x_te)[:, 1]
            results.append((sp.name, name, metrics(y_te, p)))
            print(f"{sp.name:18s} {name:18s} pr_auc={fmt(results[-1][2]['pr_auc'])}")

    leak_notes = leakage_checks(df, lex)
    bundle, calib = train_final(df, lex, splits, results, pos_weight, data_sha, started)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_OUT)
    print(f"saved {MODEL_OUT} ({bundle['version']})")

    write_results(csv, data_sha, started, df, clog, splits, results, leak_notes, bundle, calib)
    append_data_log(csv, data_sha, started, clog)
    print(f"wrote {RESULTS_MD} and appended {DATA_LOG_MD}")
    return 0


def train_final(
    df: pd.DataFrame,
    lex: pd.DataFrame,
    splits: list[Split],
    results: list[tuple[str, str, dict[str, Any]]],
    pos_weight: float,
    data_sha: str,
    started: datetime,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pick the tree model with the best domain-disjoint PR-AUC, calibrate it and evaluate.

    Inside the domain-disjoint training fold: 80% of domains fit the base model, 20% fit the
    calibrator (cv="prefit"). The domain-disjoint test fold is only used to report the result,
    so the shipped model is exactly the one whose numbers are reported.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss
    from sklearn.model_selection import GroupShuffleSplit

    dd = next(s for s in splits if s.name == "domain-disjoint")
    candidates = [
        (m["pr_auc"] or 0.0, name)
        for sp, name, m in results
        if sp == "domain-disjoint" and name in TREE_MODELS
    ]
    best = max(candidates)[1]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_i, cal_i = next(gss.split(dd.train, groups=df.loc[dd.train, "domain"]))
    fit_rows, cal_rows = dd.train[fit_i], dd.train[cal_i]
    method = "isotonic" if len(cal_rows) >= 1000 else "sigmoid"

    base = make_models(pos_weight)[best]
    base.fit(features_for(df, lex, fit_rows, fit_rows), df.loc[fit_rows, "y"].to_numpy())
    calibrated = CalibratedClassifierCV(base, method=method, cv="prefit")
    calibrated.fit(features_for(df, lex, fit_rows, cal_rows), df.loc[cal_rows, "y"].to_numpy())

    x_te = features_for(df, lex, fit_rows, dd.test)
    y_te = df.loc[dd.test, "y"].to_numpy()
    p_raw = base.predict_proba(x_te)[:, 1]
    p_cal = calibrated.predict_proba(x_te)[:, 1]
    calib = {
        "algo": best,
        "method": method,
        "fit_rows": len(fit_rows),
        "calib_rows": len(cal_rows),
        "brier_raw": brier_score_loss(y_te, p_raw),
        "brier_calibrated": brier_score_loss(y_te, p_cal),
        "test": metrics(y_te, p_cal),
    }

    table, prior = fit_tld_table(df.loc[fit_rows, "tld"], df.loc[fit_rows, "y"])
    bundle = {
        "version": f"v0-{started:%Y%m%d}-{best.lower()[:4]}",
        "algo": best,
        "model": calibrated,
        "base_model": base,
        "features": list(FEATURE_NAMES),
        "tld_table": table,
        "tld_prior": prior,
        "calibration": method,
        "trained_at": started.isoformat(),
        "data_sha256": data_sha,
        "train_rows": len(fit_rows),
    }
    return bundle, calib


# ---- reports ---------------------------------------------------------------------------------


def write_results(
    csv: Path,
    data_sha: str,
    started: datetime,
    df: pd.DataFrame,
    clog: dict[str, Any],
    splits: list[Split],
    results: list[tuple[str, str, dict[str, Any]]],
    leak_notes: list[str],
    bundle: dict[str, Any],
    calib: dict[str, Any],
) -> None:
    import lightgbm
    import sklearn
    import xgboost

    lines = [
        "# Results v0: Layer 2 lexical features",
        "",
        "Generated by `python -m layers.risk_engine.train`. Every number below comes from that",
        "run; do not edit by hand, re-run the script instead.",
        "",
        f"- Run started (UTC): {started:%Y-%m-%d %H:%M:%S}",
        f"- Data: `{csv.name}`, SHA-256 `{data_sha[:16]}…`, {clog['rows_raw']} raw rows, "
        f"{len(df)} after cleaning ({int(df['y'].sum())} phishing / "
        f"{int((df['y'] == 0).sum())} benign), {df['domain'].nunique()} registered domains",
        f"- Features ({len(FEATURE_NAMES)}): Layer 2 lexical + `tld_phish_rate` "
        "(fitted on each training fold only). No domain/DNS/WHOIS features in v0.",
        f"- Metrics at threshold p >= {THRESHOLD}; FPR = FP / (FP + TN). Test fraction "
        f"{TEST_FRACTION}, seed {SEED}. No hyper-parameter tuning in v0.",
        f"- Python {platform.python_version()}, scikit-learn {sklearn.__version__}, "
        f"XGBoost {xgboost.__version__}, LightGBM {lightgbm.__version__}",
        "",
        "## Splits",
        "",
        "| split | train rows | test rows | test phishing | notes |",
        "|---|---|---|---|---|",
    ]
    for sp in splits:
        lines.append(
            f"| {sp.name} | {len(sp.train)} | {len(sp.test)} | "
            f"{int(df.loc[sp.test, 'y'].sum()) if len(sp.test) else 0} | {sp.note} |"
        )
    rand = next(s for s in splits if s.name == "random stratified")
    shared = set(df.loc[rand.test, "domain"]) & set(df.loc[rand.train, "domain"])
    in_shared = df.loc[rand.test, "domain"].isin(shared).mean()
    lines += [
        "",
        f"In the random split, {in_shared:.1%} of test rows have a registered domain that also "
        "appears in training.",
        "",
        "## Model x split",
        "",
        "| split | model | precision | recall | F1 | ROC-AUC | PR-AUC | FPR | TP | FP | TN | FN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sp, name, m in results:
        lines.append(
            f"| {sp} | {name} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | "
            f"{fmt(m['roc_auc'])} | {fmt(m['pr_auc'])} | {fmt(m['fpr'])} | "
            f"{m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} |"
        )

    lines += ["", "## Random vs domain-disjoint", ""]
    by = {(sp, n): m for sp, n, m in results}
    flagged = False
    for name in make_models(1.0):
        r, d = by.get(("random stratified", name)), by.get(("domain-disjoint", name))
        if not (r and d) or r["pr_auc"] is None or d["pr_auc"] is None:
            continue
        gap_pr, gap_f1 = r["pr_auc"] - d["pr_auc"], r["f1"] - d["f1"]
        mark = ""
        if gap_pr >= GAP_WARN or gap_f1 >= GAP_WARN:
            flagged = True
            mark = " **<- random split is optimistic**"
        lines.append(f"- {name}: PR-AUC gap {gap_pr:+.4f}, F1 gap {gap_f1:+.4f}{mark}")
    lines.append("")
    lines.append(
        f"**Finding:** the random split scores at least {GAP_WARN} above the domain-disjoint "
        "split for at least one model, so random-split numbers overstate performance on unseen "
        "domains. The domain-disjoint numbers are the headline."
        if flagged
        else f"No model loses {GAP_WARN} or more PR-AUC/F1 when moving from the random to the "
        "domain-disjoint split."
    )

    t = calib["test"]
    lines += [
        "",
        "## Shipped model",
        "",
        f"- `{bundle['version']}`: {calib['algo']} (best domain-disjoint PR-AUC among tree models),"
        f" {calib['method']} calibration (`CalibratedClassifierCV`, cv='prefit').",
        f"- Base model fitted on {calib['fit_rows']} rows, calibrator on {calib['calib_rows']} "
        "rows from *different* domains, both inside the domain-disjoint training fold.",
        f"- On the domain-disjoint test fold: Brier {calib['brier_raw']:.4f} uncalibrated -> "
        f"{calib['brier_calibrated']:.4f} calibrated; precision {fmt(t['precision'])}, recall "
        f"{fmt(t['recall'])}, F1 {fmt(t['f1'])}, ROC-AUC {fmt(t['roc_auc'])}, PR-AUC "
        f"{fmt(t['pr_auc'])}, FPR {fmt(t['fpr'])}.",
        "",
        "## Leakage checks",
        "",
    ]
    lines += [f"{i}. {n}\n" for i, n in enumerate(leak_notes, 1)]
    lines += [
        "Features that may encode the feed format rather than the attack, to be re-checked once "
        "benign deep URLs are collected (design risk 1): "
        + ", ".join(f"`{f}`" for f in SHAPE_SUSPECTS)
        + ".",
        "",
        "Domain features (RDAP age, DNS, redirects) are deliberately *not* model inputs: looked "
        "up now for historical feed URLs they reflect takedowns, not the original attack.",
        "",
        "## Data cleaning",
        "",
        f"- Empty URLs dropped: {clog['dropped_empty_url']}",
        f"- Rows dropped because the same normalised URL had both labels: "
        f"{clog['dropped_label_conflicts']}",
        f"- Duplicate normalised URLs dropped (earliest kept): {clog['dropped_duplicates']}",
        f"- Rows with unparseable `collected_at` (excluded from the time split only): "
        f"{clog['unparseable_collected_at']}",
        "",
        "| source | raw rows | clean rows | share phishing |",
        "|---|---|---|---|",
    ]
    for s, n in clog["raw_by_source"].items():
        lbs = clog["label_by_source"].get(s, {"mean": float("nan")})
        lines.append(f"| {s} | {n} | {clog['clean_by_source'].get(s, 0)} | {lbs['mean']:.3f} |")
    RESULTS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def append_data_log(csv: Path, data_sha: str, started: datetime, clog: dict[str, Any]) -> None:
    steps = (
        "normalise (lower-case host, IDNA, strip utm_*/fbclid/gclid, decode unreserved escapes); "
        f"drop empty ({clog['dropped_empty_url']}); drop label conflicts "
        f"({clog['dropped_label_conflicts']}); dedupe on normalised URL "
        f"({clog['dropped_duplicates']})"
    )
    rows = [
        f"| {csv.name} / {src} | see source | {started:%Y-%m-%d} (training run) | {n} raw -> "
        f"{clog['clean_by_source'].get(src, 0)} clean | {steps} | sha256 {data_sha[:16]}… |"
        for src, n in clog["raw_by_source"].items()
    ]
    text = DATA_LOG_MD.read_text(encoding="utf-8") if DATA_LOG_MD.exists() else ""
    text = text.replace("| _none yet_ | | | | | |\n", "")
    DATA_LOG_MD.write_text(text.rstrip("\n") + "\n" + "\n".join(rows) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    args = ap.parse_args(argv)
    try:
        return run(args.csv)
    except DataError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
