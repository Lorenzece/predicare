"""Test complet du compte initial dans une base SQLite isolée."""
from pathlib import Path
import os, re, subprocess, sys, tempfile


def test_initial_admin_fresh_database_and_reboot():
    backend = Path(__file__).resolve().parents[1]
    readme = (backend.parent / "README.md").read_text(encoding="utf-8")
    secret = re.search(r"^\| Mot de passe \| `([^`]+)` \|$", readme, re.MULTILINE)[1]
    with tempfile.TemporaryDirectory(prefix='greccar_seed_test_') as tmp:
        script='''
from app.auth import HASHER
from app.db import Session,SessionLocal,User
from app.bootstrap_admin import PREVIOUS_DEMO_PASSWORD_HASH
from secrets import token_urlsafe
from app.main import startup,app
from sqlalchemy import select
from fastapi.testclient import TestClient
startup()
with SessionLocal() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    assert user is not None
    assert HASHER.verify(user.password_hash, SECRET)
    first=user.password_hash
startup()
with SessionLocal() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    assert user.password_hash==first
with TestClient(app) as client:
    assert client.post('/api/auth/login',json={'username':'admin','password':'wrong'}).status_code==401
    result=client.post('/api/auth/login',json={'username':'admin','password':SECRET})
    assert result.status_code==200,result.text
    assert client.get('/api/reference?cohort=INCAGI').json()['total']==60

# Une base déjà ouverte avec les anciens identifiants de démonstration.
with SessionLocal.begin() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    user.password_hash=PREVIOUS_DEMO_PASSWORD_HASH
    old_session=db.scalar(select(Session).where(Session.user_id==user.id)).token_hash
startup()
with SessionLocal() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    assert HASHER.verify(user.password_hash, SECRET)
    assert db.get(Session, old_session) is None

# Un mot de passe personnalisé reste valable après redémarrage.
with SessionLocal.begin() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    personal=token_urlsafe(24)
    user.password_hash=HASHER.hash(personal)
startup()
with SessionLocal() as db:
    user=db.scalar(select(User).where(User.username=='admin'))
    assert HASHER.verify(user.password_hash, personal)
'''.replace('SECRET',repr(secret))
        env={**os.environ,'GRECCAR_DATA_DIR':tmp,'PYTHONPATH':str(backend)}
        result=subprocess.run([sys.executable,'-c',script],cwd=str(backend),env=env,capture_output=True,text=True,timeout=30)
        assert result.returncode==0,result.stdout+result.stderr
