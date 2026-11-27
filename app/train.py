"""
Model training:  python -m app.train

1. Dataset load (data/phones.json + data/feedback.jsonl agar ho)
2. Kai algorithms ko Repeated K-Fold cross-validation se compare
3. Sab se behtar (kam error) wala choose
4. Out-of-fold errors se price RANGE (interval) calibrate
5. models/price_model.joblib save
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesRegressor, GradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, build_features

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "phones.json"
FEEDBACK = ROOT / "data" / "feedback.jsonl"
MODEL_PATH = ROOT / "models" / "price_model.joblib"
SEED = 42
INTERVAL_COVERAGE = 0.80  # 80% chance ke asli price range ke andar ho


def load_records() -> tuple[list[dict], dict]:
    raw = json.loads(DATA.read_text())
    records = list(raw["records"])
    if FEEDBACK.exists():  # API se aaye asli sold prices
        for line in FEEDBACK.read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records, raw.get("dataset_metadata", {})


def preprocessor() -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])


def candidate_models() -> dict[str, Pipeline]:
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30))
    gbr = GradientBoostingRegressor(n_estimators=400, learning_rate=0.03, max_depth=3,
                                    subsample=0.8, min_samples_leaf=3, random_state=SEED)
    rf = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.5, random_state=SEED)
    et = ExtraTreesRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.6, random_state=SEED)
    ens = VotingRegressor([("ridge", clone(ridge)), ("gbr", clone(gbr)), ("et", clone(et))])
    ens2 = VotingRegressor([("ridge", clone(ridge)), ("gbr", clone(gbr))], weights=[2, 1])
    return {name: Pipeline([("prep", preprocessor()), ("model", m)])
            for name, m in {"ridge": ridge, "gradient_boosting": gbr, "random_forest": rf,
                            "extra_trees": et, "ensemble_ridge_gbr_et": ens,
                            "ensemble_ridge2_gbr1": ens2}.items()}


def cross_validate(pipe: Pipeline, X: pd.DataFrame, y_log: np.ndarray, n_repeats: int = 5):
    rkf = RepeatedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)
    oof = np.zeros((n_repeats, len(y_log)))
    for i, (tr, te) in enumerate(rkf.split(X)):
        m = clone(pipe).fit(X.iloc[tr], y_log[tr])
        oof[i // 5, te] = m.predict(X.iloc[te])
    pred = oof.mean(axis=0)
    resid = y_log - pred  # log-space residuals
    price, p_pred = np.exp(y_log), np.exp(pred)
    return {
        "mae_pkr": float(np.mean(np.abs(price - p_pred))),
        "mape_pct": float(np.mean(np.abs(price - p_pred) / price) * 100),
        "median_ape_pct": float(np.median(np.abs(price - p_pred) / price) * 100),
        "r2_log": float(1 - np.sum(resid ** 2) / np.sum((y_log - y_log.mean()) ** 2)),
    }, resid, pred


def main() -> dict:
    records, meta = load_records()
    df = pd.DataFrame(records)
    df = df[pd.to_numeric(df["price_pkr"], errors="coerce") > 0].reset_index(drop=True)
    X = build_features(df)
    y_log = np.log(df["price_pkr"].astype(float).values)
    print(f"Training rows: {len(df)}")

    results, best = {}, None
    for name, pipe in candidate_models().items():
        metrics, resid, pred = cross_validate(pipe, X, y_log)
        results[name] = metrics
        print(f"  {name:24s} MAPE {metrics['mape_pct']:5.1f}%  median APE {metrics['median_ape_pct']:5.1f}%  "
              f"MAE Rs {metrics['mae_pkr']:,.0f}  R2(log) {metrics['r2_log']:.3f}")
        if best is None or metrics["mape_pct"] < results[best[0]]["mape_pct"]:
            best = (name, pipe, resid, pred)

    name, pipe, resid, oof_pred = best
    alpha = (1 - INTERVAL_COVERAGE) / 2
    lo_q, hi_q = np.quantile(resid, [alpha, 1 - alpha])
    coverage = float(np.mean((resid >= lo_q) & (resid <= hi_q)))
    print(f"\nBest model: {name}  | {int(INTERVAL_COVERAGE*100)}% range = "
          f"{np.exp(lo_q)*100-100:+.1f}% .. {np.exp(hi_q)*100-100:+.1f}% around prediction")

    final = clone(pipe).fit(X, y_log)

    # Novelty check: naya phone training data se kitna mukhtalif hai
    Z = final.named_steps["prep"].transform(X)
    nn = NearestNeighbors(n_neighbors=4).fit(Z)
    d, _ = nn.kneighbors(Z)
    typical_dist = float(np.quantile(d[:, 1:].mean(axis=1), 0.90))

    bundle = {
        "pipeline": final, "model_name": name, "cv_results": results,
        "interval": {"coverage": INTERVAL_COVERAGE, "lo_log": float(lo_q), "hi_log": float(hi_q),
                     "empirical_coverage": coverage,
                     # 50% "most likely" range (tight) — e.g. 12k-15k jaisa
                     "likely_lo_log": float(np.quantile(resid, 0.25)),
                     "likely_hi_log": float(np.quantile(resid, 0.75))},
        "nn": nn, "nn_typical_dist": typical_dist,
        "train_price_range": [float(df["price_pkr"].min()), float(df["price_pkr"].max())],
        "n_train": len(df), "features": ALL_FEATURES,
        "exchange_rates": meta.get("exchange_rates_used", {"USD_to_PKR": 276.425, "USD_to_INR": 92.688}),
    }
    if hasattr(final.named_steps["model"], "feature_importances_"):
        names = final.named_steps["prep"].get_feature_names_out()
        imp = final.named_steps["model"].feature_importances_
        bundle["feature_importance"] = dict(sorted(zip(names, map(float, imp)), key=lambda kv: -kv[1]))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved -> {MODEL_PATH}")
    return {"best_model": name, "cv_results": results, "n_train": len(df)}


if __name__ == "__main__":
    main()
