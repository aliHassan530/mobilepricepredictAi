"""
Vercel serverless entrypoint.

Vercel's Python runtime looks for a module-level `app` (ASGI) in api/index.py.
All routes are rewritten here via vercel.json, so /health, /api/predict etc.
work exactly like the local uvicorn server.

Note: /feedback and /retrain write to disk and therefore do NOT work on
Vercel (read-only filesystem). They are only useful locally.
"""
import sys
from pathlib import Path

# Make the project root importable so `from app.main import app` works.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app  # noqa: E402,F401
