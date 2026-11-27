"""
Feature engineering for phone price prediction.

Raw phone specs (brand, chipset, RAM, storage, condition, PTA ...) ko
numbers mein convert karta hai jo ML model samajh sake.
"""
from __future__ import annotations

import re
from datetime import date

import numpy as np
import pandas as pd

CURRENT_YEAR = date.today().year

# ---------------------------------------------------------------------------
# Chipset performance score (approx. AnTuTu v10 / 10,000  -> rough tier 0..300)
# Ye exact benchmark nahi, sirf relative "kitna powerful" ka andaza hai.
# Naya chipset aaye to yahan add kar dein.
# ---------------------------------------------------------------------------
CHIPSET_SCORES = {
    # Apple
    "apple a12": 100, "apple a13": 120, "apple a14": 140, "apple a15": 160,
    "apple a16": 190, "apple a17 pro": 210, "apple a18 pro": 240, "apple a18": 230,
    "apple a19 pro": 280, "apple a19": 260,
    # Snapdragon
    "snapdragon 8 elite": 270, "snapdragon 8 gen 3": 200, "snapdragon 8s gen 3": 150,
    "snapdragon 8 gen 2": 150, "snapdragon 8+ gen 1": 125, "snapdragon 8 gen 1": 115,
    "snapdragon 888": 100, "snapdragon 870": 95, "snapdragon 865+": 88, "snapdragon 865": 85,
    "snapdragon 7 gen 3": 80, "snapdragon 7s gen 3": 75, "snapdragon 7s gen 2": 60,
    "snapdragon 778g+": 72, "snapdragon 778g": 70, "snapdragon 6 gen 1": 60,
    "snapdragon 4 gen 2": 42, "snapdragon 4 gen 1": 40, "snapdragon 732g": 38,
    "snapdragon 720g": 35, "snapdragon 695": 42, "snapdragon 685": 28, "snapdragon 680": 28,
    "snapdragon 665": 20, "snapdragon 662": 20, "snapdragon 460": 13,
    # MediaTek Dimensity
    "dimensity 9400": 280, "dimensity 9300+": 230, "dimensity 9300": 220,
    "dimensity 9200": 170, "dimensity 9000": 140, "dimensity 8300": 145,
    "dimensity 8200": 110, "dimensity 8100": 100, "dimensity 8020": 85,
    "dimensity 7300": 70, "dimensity 7200": 75, "dimensity 7050": 58,
    "dimensity 6300": 42, "dimensity 6100+": 40, "dimensity 6080": 42,
    "dimensity 1200": 85, "dimensity 1080": 55, "dimensity 1050": 60,
    "dimensity 920": 50, "dimensity 900": 48, "dimensity 810": 40, "dimensity 700": 35,
    # MediaTek Helio
    "helio g100": 44, "helio g99": 42, "helio g96": 32, "helio g95": 35,
    "helio g92": 29, "helio g91": 28, "helio g90": 30, "helio g88": 26,
    "helio g85": 26, "helio g81": 25, "helio g80": 24, "helio g70": 22,
    "helio g37": 13, "helio g36": 12, "helio g35": 12, "helio g25": 10,
    "helio p35": 10, "helio p22": 9, "helio a22": 7,
    # Unisoc
    "unisoc t760": 42, "unisoc t620": 28, "unisoc t616": 27, "unisoc t612": 25,
    "unisoc t606": 24, "unisoc sc9863a": 8,
    # Samsung Exynos
    "exynos 2400": 170, "exynos 2200": 105, "exynos 2100": 95, "exynos 1580": 85,
    "exynos 1480": 72, "exynos 1380": 55, "exynos 1280": 42, "exynos 850": 20,
    # Google / Huawei
    "google tensor g5": 160, "google tensor g4": 140, "google tensor g3": 125,
    "google tensor g2": 105, "google tensor": 85,
    "kirin 9010": 120, "kirin 9000s": 110, "kirin 9000": 110, "kirin 990": 75,
    "kirin 810": 40, "kirin 710": 22,
}

# Android report mein aksar MediaTek ka internal code aata hai (MT6765 etc.)
MTK_CODE_MAP = {
    "mt6739": "helio a22", "mt6761": "helio a22", "mt6762": "helio g25",
    "mt6765": "helio p35", "mt6768": "helio g85", "mt6769": "helio g85",
    "mt6781": "helio g96", "mt6785": "helio g90", "mt6789": "helio g99",
    "mt6833": "dimensity 700", "mt6835": "dimensity 6100+", "mt6853": "dimensity 700",
    "mt6855": "dimensity 7050", "mt6877": "dimensity 920", "mt6878": "dimensity 7300",
    "mt6886": "dimensity 7200", "mt6891": "dimensity 1050", "mt6893": "dimensity 1200",
    "mt6895": "dimensity 8100", "mt6896": "dimensity 8200", "mt6897": "dimensity 8300",
    "mt6983": "dimensity 9000", "mt6985": "dimensity 9200", "mt6989": "dimensity 9300",
    "mt6991": "dimensity 9400",
}

# Qualcomm SoC codes (SM8650 = 8 Gen 3 ...)
QCOM_CODE_MAP = {
    "sm8750": "snapdragon 8 elite", "sm8650": "snapdragon 8 gen 3",
    "sm8635": "snapdragon 8s gen 3", "sm8550": "snapdragon 8 gen 2",
    "sm8475": "snapdragon 8+ gen 1", "sm8450": "snapdragon 8 gen 1",
    "sm8350": "snapdragon 888", "sm8250": "snapdragon 865", "sm7675": "snapdragon 7s gen 3",
    "sm7550": "snapdragon 7 gen 3", "sm7325": "snapdragon 778g", "sm6450": "snapdragon 6 gen 1",
    "sm6375": "snapdragon 695", "sm6225": "snapdragon 680", "sm4375": "snapdragon 4 gen 1",
}

BRAND_TIER = {  # resale value / brand premium (Pakistan market)
    "apple": 5, "samsung": 4, "google": 4, "oneplus": 3, "sony": 3, "asus": 3,
    "nothing": 3, "huawei": 3, "honor": 3, "xiaomi": 2, "vivo": 2, "oppo": 2,
    "iqoo": 2, "nubia": 2, "motorola": 2, "realme": 2, "infinix": 1, "tecno": 1, "itel": 0,
}

PTA_MAP = {"pta approved": "PTA", "pta": "PTA", "non-pta": "NON_PTA", "non pta": "NON_PTA",
           "jv": "JV", "cpid": "JV", "patched": "JV"}

STANDARD_RAM = [1, 2, 3, 4, 6, 8, 10, 12, 16, 18, 24]
STANDARD_ROM = [16, 32, 64, 128, 256, 512, 1024]


def _s(x) -> str:
    """NaN/None -> '' (pandas missing values float hote hain)."""
    return x if isinstance(x, str) else ""


def normalize_chipset(chipset: str | None) -> str:
    chipset = _s(chipset)
    if not chipset:
        return ""
    c = chipset.lower().strip()
    c = c.replace("qualcomm", "").replace("mediatek", "").replace("samsung", "").strip()
    m = re.search(r"mt\d{4}", c)
    if m and m.group(0) in MTK_CODE_MAP:
        return MTK_CODE_MAP[m.group(0)]
    m = re.search(r"sm\d{4}", c)
    if m and m.group(0) in QCOM_CODE_MAP:
        return QCOM_CODE_MAP[m.group(0)]
    return c


def chipset_score(chipset: str | None) -> float:
    """Chipset ka performance score. Na mile to NaN (model khud impute karega)."""
    c = normalize_chipset(chipset)
    if not c:
        return np.nan
    # longest key match first ("snapdragon 8 gen 3" before "snapdragon 8 gen 1" etc.)
    for key in sorted(CHIPSET_SCORES, key=len, reverse=True):
        if key in c:
            return float(CHIPSET_SCORES[key])
    return np.nan


def snap_up(value: float | None, standard: list[int]) -> float:
    """Report mein 3.7 GB RAM / 50.4 GB storage aata hai -> 4 GB / 64 GB banao."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    for s in standard:
        if value <= s * 1.02:
            return float(s)
    return float(standard[-1])


def display_tier(display_type: str | None) -> float:
    d = _s(display_type).lower()
    if not d:
        return np.nan
    if "foldable" in d:
        return 4
    if "ltpo" in d:
        return 3
    if any(k in d for k in ["amoled", "oled", "retina"]):
        return 2
    if "lcd" in d or "ips" in d or "tft" in d:
        return 0
    return 1


def storage_tier(storage_type: str | None) -> float:
    s = _s(storage_type).lower()
    if not s:
        return np.nan
    if "nvme" in s or "4." in s:
        return 3
    if "3." in s:
        return 2
    if "2." in s:
        return 1
    return 0  # eMMC


def ram_tier(ram_type: str | None) -> float:
    r = _s(ram_type).lower()
    if not r:
        return np.nan
    if "5x" in r:
        return 3
    if "5" in r:
        return 2
    if "4x" in r:
        return 1
    return 0


def model_line_flags(model: str | None) -> tuple[int, int]:
    m = _s(model).lower()
    flagship_kw = ["pro max", "ultra", "fold", "pro+", " pro", "plus", " xl", "rog", "magic", "edge", "gt"]
    is_flagship_name = int(any(k in m for k in flagship_kw))
    is_foldable = int(any(k in m for k in ["fold", "flip", "razr"]))
    return is_flagship_name, is_foldable


NUMERIC_FEATURES = [
    "age_years", "is_new", "brand_tier", "chipset_score", "log_ram", "log_rom",
    "process_nm", "battery_mah", "battery_health_pct", "main_camera_mp",
    "front_camera_mp", "display_refresh_rate_hz", "is_5g", "display_tier",
    "storage_tier", "ram_tier", "is_flagship_name", "is_foldable", "is_apple",
    # interactions (linear model ke liye): PTA tax mehngay phones pe zyada lagta hai
    "nonpta_x_brand", "nonpta_x_chip", "new_x_age", "used_x_battery_health",
]
CATEGORICAL_FEATURES = ["pta"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_features(rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
    """Raw records -> model features (missing cheezein NaN rehti hain, imputer bharta hai)."""
    df = pd.DataFrame(rows).copy() if not isinstance(rows, pd.DataFrame) else rows.copy()

    def col(name):
        return df[name] if name in df.columns else pd.Series([np.nan] * len(df), index=df.index)

    out = pd.DataFrame(index=df.index)
    brand = col("brand").fillna("").astype(str).str.lower().str.strip()
    out["brand_tier"] = brand.map(BRAND_TIER).astype(float)
    out["is_apple"] = (brand == "apple").astype(int)

    out["age_years"] = (CURRENT_YEAR - pd.to_numeric(col("release_year"), errors="coerce")).clip(lower=0)
    cond = col("condition").fillna("used").astype(str).str.lower()
    out["is_new"] = cond.str.contains("new").astype(int)

    pta = col("pta_status").fillna("").astype(str).str.lower().str.strip()
    out["pta"] = pta.map(lambda p: PTA_MAP.get(p, "UNKNOWN"))

    out["chipset_score"] = col("chipset").map(chipset_score).astype(float)
    ram = pd.to_numeric(col("ram_gb"), errors="coerce").map(lambda v: snap_up(v, STANDARD_RAM))
    rom = pd.to_numeric(col("rom_gb"), errors="coerce").map(lambda v: snap_up(v, STANDARD_ROM))
    out["log_ram"] = np.log2(ram.astype(float))
    out["log_rom"] = np.log2(rom.astype(float))

    for c in ["process_nm", "battery_mah", "battery_health_pct", "main_camera_mp",
              "front_camera_mp", "display_refresh_rate_hz"]:
        out[c] = pd.to_numeric(col(c), errors="coerce").astype(float)

    is5g = col("is_5g")
    out["is_5g"] = is5g.map(lambda v: np.nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(bool(v)))
    out["display_tier"] = col("display_type").map(display_tier).astype(float)
    out["storage_tier"] = col("storage_type").map(storage_tier).astype(float)
    out["ram_tier"] = col("ram_type").map(ram_tier).astype(float)

    flags = col("model").map(model_line_flags)
    out["is_flagship_name"] = flags.map(lambda t: t[0])
    out["is_foldable"] = flags.map(lambda t: t[1])
    non_pta = out["pta"].isin(["NON_PTA", "JV"]).astype(float)
    out["nonpta_x_brand"] = non_pta * out["brand_tier"]
    out["nonpta_x_chip"] = non_pta * out["chipset_score"] / 100
    out["new_x_age"] = out["is_new"] * out["age_years"]
    out["used_x_battery_health"] = (1 - out["is_new"]) * (100 - out["battery_health_pct"])
    return out[ALL_FEATURES]
