"""
PhoneProof test report -> price deduction.

Training data mein "speaker kharab" jaisi info nahi hai, is liye ML model
sirf specs se "healthy phone" ki price nikalta hai. Phir ye module report ke
failed / warning tests ke hisaab se rule-based kati (deduction) lagata hai.
Jab aap ke paas asli bikay huay phones ka data (report + sold price) aa jaye,
to ye weights bhi data se seekhe ja sakte hain.
"""
from __future__ import annotations

# Fail hone par price ka kitna hissa (fraction) kam hota hai — Pakistan used market ka andaza
COMPONENT_WEIGHTS = {
    "display": 0.25, "screen": 0.25, "touch": 0.20, "dead pixel": 0.12,
    "front camera": 0.06, "camera": 0.12,
    "battery": 0.10, "charging": 0.07, "usb": 0.07,
    "speaker": 0.08, "earpiece": 0.05, "microphone": 0.07, "headphone": 0.01,
    "connectivity": 0.10, "wifi": 0.06, "wi-fi": 0.06, "bluetooth": 0.03, "sim": 0.10,
    "network": 0.10, "gps": 0.03, "nfc": 0.02,
    "fingerprint": 0.05, "face": 0.03, "proximity": 0.03, "sensor": 0.03,
    "button": 0.04, "vibration": 0.02, "flashlight": 0.02,
    "temperature": 0.05, "processor": 0.05, "storage": 0.05,
    "os": 0.01, "security patch": 0.01,
}
DEFAULT_WEIGHT = 0.03
MAX_TOTAL_DEDUCTION = 0.45

# Warning jo "test hua hi nahi" ki wajah se hai (cable nahi lagi, wifi off)
INCONCLUSIVE_HINTS = ["not detected", "no active", "turn on", "plug in", "re-test", "retest",
                      "not tested", "no usb connection", "quieter room"]


def _weight_for(test_name: str) -> tuple[str, float]:
    name = test_name.lower()
    for key in sorted(COMPONENT_WEIGHTS, key=len, reverse=True):
        if key in name:
            return key, COMPONENT_WEIGHTS[key]
    return "other", DEFAULT_WEIGHT


def assess_report(tests: list[dict] | None, health_score: float | None = None) -> dict:
    """
    Returns:
      deduction      -> center estimate (0..0.45) price kitni kam karni hai
      extra_risk     -> inconclusive tests ki wajah se lower bound aur kitna neeche
      details        -> har test ka asar (Flutter app mein dikhane ke liye)
    """
    details, keep = [], 1.0
    risk = 0.0

    if tests:
        for t in tests:
            status = str(t.get("status", "")).lower()
            notes = str(t.get("notes", "") or "").lower()
            comp, w = _weight_for(str(t.get("name", "")))
            inconclusive = any(h in notes for h in INCONCLUSIVE_HINTS)

            if status.startswith("fail"):
                factor = w * (0.6 if inconclusive else 1.0)  # "retest karein" wala fail thoda kam
                if inconclusive:
                    risk += w * 0.4
            elif status.startswith("warn"):
                factor = w * (0.1 if inconclusive else 0.4)
                if inconclusive:
                    risk += w * 0.5  # pata nahi chala — buyer ke liye risk
            else:
                continue
            keep *= (1 - factor)
            details.append({
                "test": t.get("name"), "status": status, "component": comp,
                "impact_pct": round(factor * 100, 1),
                "inconclusive": inconclusive,
            })
    elif health_score is not None:
        # Sirf score diya, test list nahi
        keep = 1 - (100 - float(health_score)) / 100 * 0.35

    deduction = min(1 - keep, MAX_TOTAL_DEDUCTION)
    return {
        "deduction": deduction,
        "extra_risk": min(risk, 0.15),
        "details": sorted(details, key=lambda d: -d["impact_pct"]),
    }
