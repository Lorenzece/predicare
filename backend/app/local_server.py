"""Optional single-process local setup: uvicorn app.local_server:app --port 3900"""
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from .main import app

DIST = Path(__file__).resolve().parents[2] / 'frontend' / 'dist'
if not DIST.joinpath('index.html').exists():
    raise RuntimeError('Frontend compilé introuvable : frontend/dist')
app.mount('/', StaticFiles(directory=DIST, html=True), name='frontend')
