# PhoneProof Price AI

Mobile ke specs + PhoneProof test report ko FastAPI ke through bhejein, aur ML model
Pakistan market ki current price range bata dega (jaise "Rs 15,500 – Rs 23,500").

## Setup

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m app.train                                  # model train + models/price_model.joblib
uvicorn app.main:app --host 0.0.0.0 --port 8765 --reload
```
Swagger docs: http://localhost:8765/docs

## Kaise kaam karta hai

```
Flutter app (PhoneProof report)
        │  POST /predict
        ▼
1. Merge      model code (SM-A045F) → device_catalog.json se baqi specs
              report (RAM 3.7→4 GB, storage 50.4→64 GB, MT6765→Helio P35)
2. Features   chipset score, phone ki age, brand tier, PTA, RAM/ROM, display, battery health …
3. ML model   Ridge + Gradient Boosting ensemble (log price pe trained)
              → "healthy phone" price
4. Exact match  same model/RAM/ROM/condition/PTA dataset mein ho to us se blend
5. Market rule  used price ≤ 85% of new price
6. Condition  failed/warning tests ke hisaab se kati (app/condition.py)
7. Range      cross-validation errors se calibrated:
              likely_range (~50% sure)  +  safe_range (~80% sure)
```

Training ke waqt 6 algorithms compare hotay hain (Ridge, Gradient Boosting, Random Forest,
Extra Trees, 2 ensembles) aur 5×5 cross-validation mein sab se kam error wala khud select hota hai.

## Endpoints

| Method | Path | Kaam |
|---|---|---|
| GET  | `/health` | server + model status |
| GET  | `/model/info` | har algorithm ka CV error, range calibration |
| POST | `/predict` | price predict |
| POST | `/feedback` | asli bikay phone ki price save (`data/feedback.jsonl`) |
| POST | `/retrain` | feedback ke saath dobara train + model reload |

### `/predict` request
Dekhein `examples/my_phone_report.json`. Dono hissay optional hain, jitna zyada data, utni behtar range:

```json
{
  "specs":  { "condition": "Used", "pta_status": "PTA Approved", "battery_health_pct": 88, "release_year": 2022 },
  "report": {
    "health_score": 73,
    "device": { "brand": "samsung", "model": "SM-A045F", "chipset": "Mediatek MT6765V/CB",
                "ram_gb": 3.7, "storage_gb": 50.4, "refresh_rate_hz": 60 },
    "tests": [ { "name": "Speaker", "status": "failed", "notes": "..." } ]
  }
}
```
`status`: `passed | failed | warning | not_tested`

### Response (important fields)
`estimated_price_pkr`, `likely_range_pkr.label`, `safe_range_pkr.label`,
`price_if_fully_healthy_pkr`, `condition_impact.issues[]`, `confidence` (high/medium/low),
`assumptions[]` (jo cheez user ne nahi di aur model ne maan li).

```bash
curl -X POST localhost:8765/predict -H "Content-Type: application/json" -d @examples/my_phone_report.json
```

## Flutter (Dio) example
```dart
final res = await Dio().post('https://your-server.com/predict', data: {
  'specs': {'condition': 'Used', 'pta_status': 'PTA Approved'},
  'report': report.toJson(),
});
final range = res.data['likely_range_pkr']['label'];   // "Rs 15,500 – Rs 23,500"
```

## Accuracy ko behtar kaise karein (zaroori)
- Abhi sirf **101 phones** pe trained hai → average error ~17–18%. Tight range ke liye data hi asal hal hai.
- Har sale ke baad `/feedback` pe asli price bhejein, 300–500+ records pe range kaafi tight ho jayegi.
- Feedback sirf *theek chalne wale* phones ka bhejein, ya test results bhi store karein —
  kharab phone ki kam price model ko galat seekha degi.
- Sasta/purana segment (Rs 25k se neeche, 2021–2022 budget phones) dataset mein bohat kam hai;
  ye prices sab se kam reliable hain. Is segment ka data pehle barhayein.
- Naya chipset: `app/features.py` → `CHIPSET_SCORES`. Naya model code: `data/device_catalog.json`.
- Kharabi ki kati ke weights: `app/condition.py` → `COMPONENT_WEIGHTS`.
- Exchange rates `data/phones.json` ke metadata se aate hain — update karte rahein.

## Flutter app se connect karna (Auto Test ke baad "Predict Price")

App mein Auto Test complete hone ke baad **Predict Price** button hai jo
`POST /api/predict` ko call karta hai. Server chalayein:

```bash
cd phone_price_ai
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8765
```

App ka server URL `lib/features/price_prediction/data/price_api_config.dart`
mein hai. Default:
- Android emulator → `http://10.0.2.2:8765`
- iOS simulator / desktop → `http://localhost:8765`
- Asli phone (same Wi-Fi) → apne computer ka LAN IP:

```bash
flutter run --dart-define=PRICE_API_BASE_URL=http://192.168.1.20:8765
```

### Request (flat JSON — sab fields optional)

```json
{
  "brand": "samsung", "model": "SM-A045F", "chipset": "Mediatek MT6765V/CB",
  "ram_gb": 3.7, "storage_gb": 50.4, "refresh_rate_hz": 60,
  "android_version": "14", "security_patch": "2025-04-01",
  "condition": "Used", "pta_status": "PTA Approved", "health_score": 73,
  "tests": [
    {"name": "Speaker", "status": "failed", "notes": "retest in a quieter room"},
    {"name": "Camera", "status": "passed"}
  ]
}
```

`status` = `passed | failed | warning | not_tested`.

### Response

```json
{
  "estimated_price_pkr": 20500,
  "likely_range": {"min": 15500, "max": 23500, "label": "Rs 15,500 – Rs 23,500"},
  "safe_range":   {"min": 14000, "max": 27000, "label": "Rs 14,000 – Rs 27,000"},
  "price_if_fully_healthy_pkr": 23000,
  "condition_impact": {"total_deduction_pct": 9.0, "issues": [...]},
  "confidence": "medium",
  "assumptions": ["..."],
  "device": {"brand": "Samsung", "model": "Galaxy A04e", "release_year": 2022},
  "model": {"algorithm": "ensemble_ridge2_gbr1", "trained_on": 101, "cv_avg_error_pct": 17.5}
}
```

Purana nested endpoint (`POST /predict` with `specs` + `report`) bhi kaam karta hai.
Swagger docs: `http://localhost:8765/docs`.
# mobilepricepredictAi
