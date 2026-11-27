"""
Prediction logic: specs + PhoneProof report -> market price range.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from .condition import assess_report
from .features import STANDARD_RAM, STANDARD_ROM, build_features, normalize_chipset, snap_up

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "price_model.joblib"
CATALOG_PATH = ROOT / "data" / "device_catalog.json"


def _round_price(p: float) -> int:
    step = 500 if p < 100_000 else 1000
    return int(round(p / step) * step)


def _fmt(p: int) -> str:
    return f"Rs {p:,}"


class PricePredictor:
    def __init__(self):
        self.reload()

    def reload(self):
        self.bundle = joblib.load(MODEL_PATH)
        self.catalog = {k.upper(): v for k, v in json.loads(CATALOG_PATH.read_text()).items()
                        if not k.startswith("_")}
        from .train import load_records
        self.records, _ = load_records()

    @staticmethod
    def _key(rec: dict):
        name = str(rec.get("model", "")).lower()
        brand = str(rec.get("brand", "")).lower()
        name = name.replace(brand, "").replace("5g", "").strip()
        try:
            ram = snap_up(float(rec.get("ram_gb")), STANDARD_RAM)
            rom = snap_up(float(rec.get("rom_gb")), STANDARD_ROM)
        except (TypeError, ValueError):
            return None
        return (brand, name, ram, rom, str(rec.get("condition", "")).lower(),
                str(rec.get("pta_status", "")).lower())

    def _exact_matches(self, merged: dict) -> list[float]:
        k = self._key(merged)
        if not k or not k[1]:
            return []
        return [float(r["price_pkr"]) for r in self.records if self._key(r) == k]

    # ------------------------------------------------------------------ merge
    def _merge(self, specs: dict, report: dict | None) -> tuple[dict, list[str]]:
        """Catalog -> report device info -> user specs (baad wala override karta hai)."""
        assumptions: list[str] = []
        specs = {k: v for k, v in (specs or {}).items() if v is not None}
        device = {k: v for k, v in ((report or {}).get("device") or {}).items() if v is not None}

        code = (specs.get("model_code") or device.get("model_code") or device.get("model") or "")
        code = str(code).upper().strip()
        merged: dict = {}
        cat_hit = next((v for k, v in self.catalog.items() if code.startswith(k)), None)
        if cat_hit:
            merged.update(cat_hit)
            assumptions.append(f"Model code {code} matched in catalog: {cat_hit['model']}")

        # report device -> dataset field names
        mapping = {"brand": "brand", "chipset": "chipset", "ram_gb": "ram_gb",
                   "storage_gb": "rom_gb", "refresh_rate_hz": "display_refresh_rate_hz",
                   "battery_health_pct": "battery_health_pct"}
        for src, dst in mapping.items():
            if src in device:
                # report ka chipset code (MT6765V/CB) sirf tab use karo jab catalog mein na ho
                if dst == "chipset" and "chipset" in merged and not normalize_chipset(device[src]).startswith(("helio", "dimensity", "snapdragon")):
                    continue
                merged[dst] = device[src]
        merged.update(specs)
        if isinstance(merged.get("brand"), str):
            merged["brand"] = merged["brand"].strip().title() if merged["brand"].lower() != "iqoo" else "iQOO"

        if "condition" not in merged:
            merged["condition"] = "Used"
            assumptions.append("Condition not provided — assumed 'Used'")
        if "pta_status" not in merged:
            merged["pta_status"] = "PTA Approved"
            assumptions.append("PTA status not provided — assumed 'PTA Approved' (Non-PTA would lower the price significantly)")
        if "release_year" not in merged:
            assumptions.append("Release year unknown — estimated from model median (lower accuracy)")
        if "battery_health_pct" not in merged and str(merged["condition"]).lower() == "used":
            assumptions.append("Battery health % not provided — assumed an average used phone")
        if str(merged["condition"]).lower() == "new":
            merged.setdefault("battery_health_pct", 100)
        return merged, assumptions

    # ---------------------------------------------------------------- predict
    def predict(self, specs: dict, report: dict | None = None) -> dict:
        b = self.bundle
        merged, assumptions = self._merge(specs, report)
        X = build_features([merged])

        missing = [c for c in ["chipset_score", "age_years", "log_ram", "log_rom", "battery_mah"]
                   if np.isnan(X.iloc[0][c])]
        if missing:
            assumptions.append(f"These features were missing and filled with median values: {', '.join(missing)}")

        pipe = b["pipeline"]
        log_pred = float(pipe.predict(X)[0])
        iv = b["interval"]
        lo, hi = iv["lo_log"], iv["hi_log"]
        llo, lhi = iv["likely_lo_log"], iv["likely_hi_log"]

        # Confidence: naya phone training data jaisa hai ya nahi
        z = pipe.named_steps["prep"].transform(X)
        dist = float(b["nn"].kneighbors(z, n_neighbors=3)[0].mean())
        ratio = dist / b["nn_typical_dist"]
        base = float(np.exp(log_pred))
        pmin, pmax = b["train_price_range"]
        confidence = "high" if ratio < 0.8 and not missing else "medium"
        if ratio > 1.2 or base < pmin * 1.1 or base > pmax * 0.95 or len(missing) >= 2:
            confidence = "low"
            widen = 1.35
            lo, hi, llo, lhi = lo * widen, hi * widen, llo * widen, lhi * widen
            assumptions.append("Phones like this are rare in the training data — the price range has been widened")

        # Agar bilkul yahi phone (model+RAM+ROM+condition+PTA) data mein hai to asli price se blend
        matches = self._exact_matches(merged)
        if matches:
            known = float(np.median(matches))
            base = 0.65 * known + 0.35 * base
            confidence = "high" if confidence != "low" else "medium"
            assumptions.append(f"This exact phone was found {len(matches)} time(s) in the dataset (Rs {known:,.0f}) — blended with it")

        # Market rule: used phone apne hi NEW version se mehnga nahi ho sakta
        if str(merged.get("condition", "")).lower() == "used":
            new_X = build_features([{**merged, "condition": "New", "battery_health_pct": 100}])
            new_price = float(np.exp(pipe.predict(new_X)[0]))
            if base > new_price * 0.85:
                base = new_price * 0.85
                assumptions.append(f"Used price capped at 85% of the new price (~{_fmt(_round_price(new_price))})")

        # Report ki condition deduction
        rep = assess_report((report or {}).get("tests"), (report or {}).get("health_score"))
        keep = 1 - rep["deduction"]
        risk = 1 - rep["extra_risk"]

        est = base * keep
        out_min, out_max = base * np.exp(lo) * keep * risk, base * np.exp(hi) * keep
        lk_min, lk_max = base * np.exp(llo) * keep * risk, base * np.exp(lhi) * keep

        rates = b["exchange_rates"]
        usd = est / rates["USD_to_PKR"]
        r = lambda v: _round_price(v)  # noqa: E731
        likely = (r(lk_min), r(lk_max))
        return {
            "device": {k: merged.get(k) for k in ["brand", "model", "release_year", "condition",
                                                   "pta_status", "chipset", "ram_gb", "rom_gb"]},
            "estimated_price_pkr": r(est),
            "likely_range_pkr": {"min": likely[0], "max": likely[1],
                                 "label": f"{_fmt(likely[0])} – {_fmt(likely[1])}", "coverage": "~50%"},
            "safe_range_pkr": {"min": r(out_min), "max": r(out_max),
                               "label": f"{_fmt(r(out_min))} – {_fmt(r(out_max))}",
                               "coverage": f"~{int(iv['coverage']*100)}%"},
            "price_if_fully_healthy_pkr": r(base),
            "price_inr": int(round(usd * rates["USD_to_INR"])),
            "price_usd": round(usd, 2),
            "condition_impact": {
                "total_deduction_pct": round(rep["deduction"] * 100, 1),
                "uncertainty_from_untested_pct": round(rep["extra_risk"] * 100, 1),
                "issues": rep["details"],
            },
            "confidence": confidence,
            "assumptions": assumptions,
            "model": {"algorithm": b["model_name"], "trained_on": b["n_train"],
                      "cv_avg_error_pct": round(b["cv_results"][b["model_name"]]["mape_pct"], 1)},
        }
