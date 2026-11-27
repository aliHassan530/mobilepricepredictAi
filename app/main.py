"""
FastAPI server:  uvicorn app.main:app --reload --port 8000
Docs (Swagger):  http://localhost:8000/docs
"""
from __future__ import annotations

import json
import threading
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import train
from .predictor import PricePredictor

app = FastAPI(title="PhoneProof Price AI", version="1.0.0",
              description="Mobile specs + test report se Pakistan market price predict karta hai")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

predictor = PricePredictor()
_lock = threading.Lock()


# ----------------------------------------------------------------- schemas
class Specs(BaseModel):
    brand: Optional[str] = Field(None, examples=["Samsung"])
    model: Optional[str] = Field(None, examples=["Galaxy A04e"])
    model_code: Optional[str] = Field(None, examples=["SM-A045F"])
    release_year: Optional[int] = Field(None, ge=2010, le=2035)
    condition: Optional[Literal["New", "Used"]] = None
    pta_status: Optional[Literal["PTA Approved", "Non-PTA", "JV"]] = None
    ram_gb: Optional[float] = None
    rom_gb: Optional[float] = None
    ram_type: Optional[str] = None
    storage_type: Optional[str] = None
    chipset: Optional[str] = None
    cpu_cores: Optional[int] = None
    process_nm: Optional[float] = None
    battery_mah: Optional[int] = None
    battery_health_pct: Optional[float] = Field(None, ge=0, le=100)
    main_camera_mp: Optional[float] = None
    front_camera_mp: Optional[float] = None
    display_refresh_rate_hz: Optional[int] = None
    display_type: Optional[str] = None
    is_5g: Optional[bool] = None


class ReportDevice(BaseModel):
    brand: Optional[str] = None
    model: Optional[str] = Field(None, description="Build.MODEL e.g. SM-A045F")
    android_version: Optional[str] = None
    security_patch: Optional[str] = None
    chipset: Optional[str] = None
    ram_gb: Optional[float] = None
    storage_gb: Optional[float] = None
    resolution: Optional[str] = None
    refresh_rate_hz: Optional[int] = None
    battery_health_pct: Optional[float] = None


class TestResult(BaseModel):
    name: str
    status: Literal["passed", "failed", "warning", "not_tested"]
    notes: Optional[str] = None


class Report(BaseModel):
    report_id: Optional[str] = None
    health_score: Optional[float] = Field(None, ge=0, le=100)
    device: Optional[ReportDevice] = None
    tests: list[TestResult] = []


class PredictRequest(BaseModel):
    specs: Specs = Specs()
    report: Optional[Report] = None


class Feedback(PredictRequest):
    sold_price_pkr: float = Field(..., gt=0, description="Phone asal mein kitne ka bika")


# ------------------------------------------------- simple app-facing schema
# Flutter app seedha ye flat JSON bhejta hai (Auto Test ke baad). Har field
# optional hai — jo mile us se predict, baqi model khud andaza lagata hai.
class AppTestResult(BaseModel):
    name: str = Field(..., examples=["Speaker"])
    status: Literal["passed", "failed", "warning", "not_tested"] = "passed"
    notes: Optional[str] = None


class AppPredictRequest(BaseModel):
    brand: Optional[str] = Field(None, examples=["samsung"])
    model: Optional[str] = Field(None, description="Build.MODEL e.g. SM-A045F")
    chipset: Optional[str] = Field(None, examples=["Mediatek MT6765V/CB"])
    ram_gb: Optional[float] = None
    storage_gb: Optional[float] = None
    refresh_rate_hz: Optional[int] = None
    android_version: Optional[str] = None
    security_patch: Optional[str] = None
    battery_health_pct: Optional[float] = Field(None, ge=0, le=100)
    condition: Literal["New", "Used"] = "Used"
    pta_status: Literal["PTA Approved", "Non-PTA", "JV"] = "PTA Approved"
    release_year: Optional[int] = Field(None, ge=2010, le=2035)
    health_score: Optional[float] = Field(None, ge=0, le=100)
    tests: list[AppTestResult] = []


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    b = predictor.bundle
    return {"status": "ok", "model": b["model_name"], "trained_on": b["n_train"]}


@app.get("/model/info")
def model_info():
    b = predictor.bundle
    return {"algorithm": b["model_name"], "trained_on": b["n_train"], "cv_results": b["cv_results"],
            "interval": b["interval"], "train_price_range_pkr": b["train_price_range"]}


@app.post("/predict")
def predict(req: PredictRequest):
    report = req.report.model_dump() if req.report else None
    specs = req.specs.model_dump(exclude_none=True)
    if not specs and not (report and report.get("device")):
        raise HTTPException(400, "specs ya report.device mein kuch to bhejein")
    return predictor.predict(specs, report)


@app.post("/api/predict")
def api_predict(req: AppPredictRequest):
    """
    Flutter app ke liye simple endpoint: flat JSON (device + tests) -> price.

    Request (sab optional, jitna zyada utni behtar range):
      {
        "brand": "samsung", "model": "SM-A045F", "chipset": "Mediatek MT6765V/CB",
        "ram_gb": 3.7, "storage_gb": 50.4, "refresh_rate_hz": 60,
        "condition": "Used", "pta_status": "PTA Approved", "health_score": 73,
        "tests": [{"name": "Speaker", "status": "failed", "notes": "..."}]
      }
    """
    specs = {
        "brand": req.brand, "model_code": req.model, "chipset": req.chipset,
        "ram_gb": req.ram_gb, "rom_gb": req.storage_gb,
        "display_refresh_rate_hz": req.refresh_rate_hz,
        "battery_health_pct": req.battery_health_pct,
        "condition": req.condition, "pta_status": req.pta_status,
        "release_year": req.release_year,
    }
    specs = {k: v for k, v in specs.items() if v is not None}
    report = {
        "health_score": req.health_score,
        "device": {k: v for k, v in {
            "brand": req.brand, "model": req.model, "chipset": req.chipset,
            "ram_gb": req.ram_gb, "storage_gb": req.storage_gb,
            "refresh_rate_hz": req.refresh_rate_hz,
            "android_version": req.android_version, "security_patch": req.security_patch,
            "battery_health_pct": req.battery_health_pct,
        }.items() if v is not None},
        "tests": [t.model_dump() for t in req.tests],
    }
    if not specs and not report["device"]:
        raise HTTPException(400, "Kam az kam brand/model ya device specs bhejein")

    result = predictor.predict(specs, report)
    # App ke liye chhota, seedha response (poora result bhi saath)
    return {
        "estimated_price_pkr": result["estimated_price_pkr"],
        "likely_range": result["likely_range_pkr"],
        "safe_range": result["safe_range_pkr"],
        "price_if_fully_healthy_pkr": result["price_if_fully_healthy_pkr"],
        "condition_impact": result["condition_impact"],
        "confidence": result["confidence"],
        "assumptions": result["assumptions"],
        "device": result["device"],
        "model": result["model"],
    }


@app.post("/feedback")
def feedback(fb: Feedback):
    """Asli bikay phone ki price save karein — /retrain pe model is se seekhega."""
    merged, _ = predictor._merge(fb.specs.model_dump(exclude_none=True),
                                 fb.report.model_dump() if fb.report else None)
    merged["price_pkr"] = fb.sold_price_pkr
    with _lock, open(train.FEEDBACK, "a") as f:
        f.write(json.dumps(merged) + "\n")
    return {"saved": True, "record": merged}


@app.post("/retrain")
def retrain():
    with _lock:
        summary = train.main()
        predictor.reload()
    return summary
