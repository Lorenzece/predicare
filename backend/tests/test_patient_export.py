"""Patient-scoped archive includes available files and never mixes two dossiers."""
from __future__ import annotations
import re
import io, json, os, subprocess, sys, tempfile, zipfile
from pathlib import Path


def test_export_complete_dossier_and_privacy():
    backend = Path(__file__).resolve().parents[1]
    script = r'''
import io, json, zipfile
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app, IMAGE_DIR
from app.db import SessionLocal, ImagingStudy, SegmentationResult, PredictionRun, ClinicalDecision, CareTask, Surveillance
with TestClient(app) as c:
    q={'source_type':'reference','source_key':'INCAGI_001'}
    assert c.get('/api/patient-export',params=q).status_code==401
    assert c.get('/api/export-csv').status_code==404
    login=c.post('/api/auth/login',json={'username':'admin','password':DEMO_SECRET})
    assert login.status_code==200,login.text
    csrf={'X-CSRF-Token':login.json()['csrf']}
    p=c.get('/api/reference?cohort=INCAGI&limit=1').json()['items'][0]['patient_id']
    q={'source_type':'reference','source_key':p}
    # Create two patients to prove a patient cannot receive someone else's records.
    a=c.post('/api/patients',headers=csrf,json={'patient_id':'TEST_A','source_dataset':'INCAGI','data':{'age':54,'cancer_marker':'PRIVATE_A','ct_pre':3}})
    b=c.post('/api/patients',headers=csrf,json={'patient_id':'TEST_B','source_dataset':'TRIUNITE','data':{'age':62,'cancer_marker':'PRIVATE_B'}})
    assert a.status_code==201 and b.status_code==201,(a.text,b.text)
    a_id=a.json()['id']; b_id=b.json()['id']
    qA={'source_type':'saved','source_key':str(a_id)}
    qB={'source_type':'saved','source_key':str(b_id)}
    for qx in (qA,qB):
        r=c.post('/api/care-tasks',headers=csrf,json={**qx,'stage':'diagnostic','task_type':'consultation','title':'ETAPE_'+qx['source_key']})
        assert r.status_code==201,r.text
        r=c.post('/api/clinical-decisions',headers=csrf,json={**qx,'watch_status':'a_evaluer','model_agreement':'indetermine','clinical_confirmed':False,'physician':'Dr TEST','reason':'Note '+qx['source_key'],'decision_date':'2026-10-21'})
        assert r.status_code==201,r.text
    # Seed one prior analysis (no model run required).
    with SessionLocal.begin() as db:
        db.add(PredictionRun(**qA,patient_id='TEST_A',cohort='INCAGI',inputs={'age':54},results={'test':{'score':0.2}},created_by='admin'))
        img=ImagingStudy(**qA,patient_id='TEST_A',cohort='INCAGI',original_name='original_t2.png',stored_name='export_test_t2.png',kind='png',metadata_json={'phase':'PRE'},created_by='admin')
        db.add(img); db.flush()
        db.add(SegmentationResult(image_id=img.id,overlay_file='export_test_overlay.png',metrics={'rectum_area_pixels':67},sequence='T2_SAGITTALE',performed_by='admin'))
        image_id=img.id
    (IMAGE_DIR/'export_test_t2.png').write_bytes(b'PNG_ONLY_A')
    (IMAGE_DIR/'export_test_overlay.png').write_bytes(b'OVERLAY_ONLY_A')
    r=c.get('/api/patient-export',params=qA)
    assert r.status_code==200,(r.status_code,r.text)
    assert r.headers['content-type']=='application/zip'
    assert 'attachment' in r.headers['content-disposition']
    assert r.headers['cache-control']=='no-store'
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        assert z.testzip() is None
        names=set(z.namelist())
        assert 'DOSSIER_PATIENT_COMPLET.json' in names
        assert f'imagerie/IRM_{image_id}.png' in names
        assert z.read(f'imagerie/IRM_{image_id}.png')==b'PNG_ONLY_A'
        overlays=[n for n in names if n.startswith('imagerie/segmentations/')]
        assert len(overlays)==1 and z.read(overlays[0])==b'OVERLAY_ONLY_A'
        dossier=json.loads(z.read('DOSSIER_PATIENT_COMPLET.json'))
        assert dossier['patient_id']=='TEST_A'
        assert dossier['donnees_cliniques']['cancer_marker']=='PRIVATE_A'
        assert len(dossier['analyses_ia'])==1
        assert len(dossier['decisions_medicales'])==1
        assert len(dossier['etapes_parcours'])==1
        assert len(dossier['irm'])==1
        assert len(dossier['irm'][0]['segmentations'])==1
        assert len(dossier['suivi_watch_wait'])==1
        assert not dossier['fichiers_absents']
        assert 'PRIVATE_B' not in str(dossier)
    r2=c.get('/api/patient-export',params=qB)
    assert r2.status_code==200
    with zipfile.ZipFile(io.BytesIO(r2.content)) as z:
        dd=json.loads(z.read('DOSSIER_PATIENT_COMPLET.json'))
        assert dd['patient_id']=='TEST_B'
        assert not dd['irm'] and not dd['analyses_ia']
        assert 'PRIVATE_A' not in str(dd)
        assert len(dd['etapes_parcours'])==1
    rr=c.get('/api/patient-export',params=q)
    assert rr.status_code==200
    with zipfile.ZipFile(io.BytesIO(rr.content)) as z:
        dd=json.loads(z.read('DOSSIER_PATIENT_COMPLET.json'))
        assert dd['patient_id']==p
        assert dd['donnees_cliniques']['patient_id']==p
    assert c.get('/api/patient-export',params={'source_type':'saved','source_key':'9999999'}).status_code==404
    assert c.get('/api/patient-export',params={'source_type':'reference','source_key':'MISSING'}).status_code==404
    assert c.get('/api/patient-export',params={'source_type':'saved','source_key':'../1'}).status_code==422
'''
    with tempfile.TemporaryDirectory(prefix='greccar_export_test_') as tmp:
        env={**os.environ,'GRECCAR_DATA_DIR':tmp,'PYTHONPATH':str(backend),
             'GRECCAR_CARE_SCENARIOS':'0'}
        p=subprocess.run([sys.executable,'-c',script.replace('DEMO_SECRET', repr(re.search(r'mot de passe `([^`]+)`', (backend.parent / 'README.md').read_text(encoding='utf-8'), re.IGNORECASE)[1]))],cwd=backend,env=env,
                          text=True,capture_output=True,timeout=75)
        assert p.returncode==0,p.stdout+p.stderr
