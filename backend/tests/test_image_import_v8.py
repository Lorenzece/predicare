"""The extra 212 PNGs are separate persistent image-only patient folders."""
import re, os, subprocess, sys, tempfile
from pathlib import Path


def test_all_image_cases_created_once_and_served():
    backend=Path(__file__).resolve().parents[1]
    script=r'''
from fastapi.testclient import TestClient
from app.main import app,startup,LIBRARY_FILES
from app.db import SessionLocal,Patient,ImagingStudy,BootstrapState
from sqlalchemy import select,func
assert len(LIBRARY_FILES)==212
with TestClient(app) as cli:
    assert cli.get('/api/images/1/file').status_code==401
    login=cli.post('/api/auth/login',json={'username':'admin','password':DEMO_SECRET})
    assert login.status_code==200
    h={'X-CSRF-Token':login.json()['csrf']}
    stats=cli.get('/api/dashboard').json()
    assert stats['reference_patients']==632,stats
    assert stats['saved_patients']==212,stats
    assert stats['imaging_cases_count']==212,stats
    assert stats['total_patient_dossiers']==844,stats
    all_patients=cli.get('/api/patients?limit=1500').json()
    assert all_patients['total']==212
    pid=next(x for x in all_patients['items'] if x['patient_id']=='IMAGERIE-'+LIBRARY_FILES[0].rsplit('.',1)[0])
    assert pid['data']['imaging_case_only'] is True
    assert pid['data']['identity_unverified'] is True
    images=cli.get('/api/images',params={'source_type':'saved','source_key':str(pid['id'])}).json()
    assert images['total']==1,images
    image_id=images['items'][0]['id']
    resp=cli.get('/api/images/'+str(image_id)+'/file')
    assert resp.status_code==200 and resp.content[:8]==b'\x89PNG\r\n\x1a\n'
    assert cli.get('/api/imaging/library').status_code==404
    # No phantom NA/clinical variables in the imported dossier.
    assert pid['data'].get('ct_pre') is None
    # Deliberately deleted dossiers must not come back when services reboot.
    deleted=cli.delete('/api/patients/'+str(pid['id']),headers=h)
    assert deleted.status_code==200,deleted.text
startup()
with SessionLocal() as db:
    assert db.scalar(select(func.count(Patient.id)))==211
    assert db.scalar(select(func.count(ImagingStudy.id)))==211
    assert db.get(BootstrapState,'additional_png_212_one_case_per_image_v8') is not None
'''
    with tempfile.TemporaryDirectory(prefix='greccar_v8_img_') as tmp:
        env={**os.environ,'GRECCAR_DATA_DIR':tmp,'PYTHONPATH':str(backend)}
        r=subprocess.run([sys.executable,'-c',script.replace('DEMO_SECRET', repr(re.search(r'mot de passe `([^`]+)`', (backend.parent / 'README.md').read_text(encoding='utf-8'), re.IGNORECASE)[1]))],cwd=backend,env=env,capture_output=True,text=True,timeout=45)
        assert r.returncode==0,r.stdout+r.stderr
