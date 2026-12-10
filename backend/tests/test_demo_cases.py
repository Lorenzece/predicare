"""Run with pytest or as a standalone script inside the backend container."""
import os, subprocess, sys, tempfile
from pathlib import Path

CHECK = r"""
from fastapi.testclient import TestClient
from sqlalchemy import select, func
from app.main import app, startup, REFERENCE, imaging_file_path, analysis_run, AnalysisInput
from app.db import SessionLocal, Patient, ImagingStudy
from app.demo_cases import CASES, NOTE
from app.engine import infer
import app.main as main
def dl_only(kind, row):
    assert kind == 'deep_learning', 'Unexpected inference: ' + kind
    return infer(kind, row)
main.infer = dl_only
from app.demo_cases import demo_inputs
from app.auth import admin, admin_write
app.dependency_overrides[admin] = lambda: {'username':'demo-test'}
app.dependency_overrides[admin_write] = lambda: {'username':'demo-test'}
with TestClient(app) as cli:
    assert len(REFERENCE)==632
    startup()
    with SessionLocal() as db:
        ps=db.scalars(select(Patient).where(Patient.cohort=='DEMO')).all()
        assert len(ps)==4
        assert db.scalar(select(func.count(Patient.id)).where(Patient.cohort=='EXTERNE'))==212
        rows={p.patient_id:(p.id,p.data) for p in ps}
    for name, expected, filename in CASES:
        pk, data=rows[name]
        assert 'target' not in data and 'uid' not in data and data['source_dataset']=='DEMO'
        response=cli.post('/api/analysis-runs',json={'source_type':'saved','source_key':str(pk),'data':data,'model':'deep_learning'})
        assert response.status_code==201,response.text
        result=response.json()['results']; assert set(result)=={'deep_learning'}; b=result['deep_learning']
        assert b['model_version']=='PREDICARE-V2-15-LOGIT'
        if expected is None: assert b['information']['insufficient']
        else:
            assert not b['information']['insufficient']
            assert b['positive']==expected
        images=cli.get('/api/images',params={'source_type':'saved','source_key':str(pk)}).json()['items']
        assert len(images)==1 and images[0]['metadata_json']['association_note']==NOTE
        image=cli.get('/api/images/'+str(images[0]['id'])+'/file')
        assert image.status_code==200 and image.content.startswith(b'\x89PNG')
        print(name, 'INSUFFISANT' if expected is None else expected, 'IRM OK')
"""

def test_demo_cases():
    backend=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='predicare_demo_test_') as d:
        env={**os.environ,'GRECCAR_DATA_DIR':d,'GRECCAR_DEMO_CASES':'1','GRECCAR_CARE_SCENARIOS':'0','PYTHONPATH':str(backend)}
        subprocess.run([sys.executable,'-c',CHECK],cwd=backend,env=env,check=True,timeout=90)

if __name__=='__main__':test_demo_cases()
