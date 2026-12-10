"""Run: GRECCAR_DATA_DIR=<temp> PYTHONPATH=backend pytest -q backend/tests"""
import os,tempfile
os.environ['GRECCAR_DATA_DIR']=tempfile.mkdtemp(prefix='greccar_test_')
from fastapi.testclient import TestClient
from app.db import init_db,SessionLocal,User
from app.auth import HASHER
from app.main import app
from app.engine import infer

init_db()
with SessionLocal.begin() as db:db.add(User(username='admin_test',password_hash=HASHER.hash('LongSecret_123456!'),role='admin'))

def test_protected_and_login():
    with TestClient(app) as cli:
        assert cli.get('/api/health').status_code==200
        assert cli.get('/api/reference').status_code==401
        assert cli.post('/api/auth/login',json={'username':'admin_test','password':'invalid'}).status_code==401
        r=cli.post('/api/auth/login',json={'username':'admin_test','password':'LongSecret_123456!'})
        assert r.status_code==200 and r.cookies.get('greccar_session')
        csrf=r.json()['csrf'];headers={'X-CSRF-Token':csrf}
        assert cli.get('/api/auth/me').json()['role']=='admin'
        assert cli.get('/api/reference?cohort=INCAGI&limit=1500').json()['total']==60
        assert cli.post('/api/predict',json={'model':'both','data':{'source_dataset':'INCAGI'}}).status_code==403
        p=cli.get('/api/reference?cohort=TRIUNITE&limit=3').json()['items'][0]
        data=cli.get('/api/reference/'+p['patient_id']).json()
        out=cli.post('/api/predict',json={'data':data,'model':'both'},headers=headers)
        assert out.status_code==200
        assert out.json()['predictions']['xgboost']['score']==infer('xgboost',data)['score']
        payload={'patient_id':'test_01','source_dataset':'TRIUNITE','data':data}
        created=cli.post('/api/patients',json=payload,headers=headers)
        assert created.status_code==201,created.text
        pid=created.json()['id']
        assert cli.get('/api/patients?cohort=TRIUNITE').json()['total']==1
        assert cli.post(f'/api/patients/{pid}/predict',headers=headers).status_code==200
        assert len(cli.get(f'/api/patients/{pid}/history').json())==1
        assert cli.get(f'/api/patients/{pid}/history').json()[0]['model']=='deep_learning'
        assert cli.get('/api/export-csv').status_code==404
        assert cli.delete(f'/api/patients/{pid}',headers=headers).status_code==200
        assert cli.get('/api/patients?cohort=TRIUNITE').json()['total']==0
        assert cli.post('/api/auth/logout',headers=headers).status_code==200
        assert cli.get('/api/auth/me').status_code==401

def test_csv_import_and_duplicate():
    with TestClient(app) as cli:
        r=cli.post('/api/auth/login',json={'username':'admin_test','password':'LongSecret_123456!'})
        headers={'X-CSRF-Token':r.json()['csrf']}
        csvdata='patient_id,source_dataset,age,ct_pre\nH001,INCAGI,56,3\nH002,TRIUNITE,62,2\n'
        files={'file':('cohort.csv',csvdata.encode(),'text/csv')}
        r=cli.post('/api/import-csv',files=files,headers=headers)
        assert r.status_code==200,r.text
        assert r.json()['imported']==2
        assert cli.post('/api/import-csv',files=files,headers=headers).status_code==409

def test_v9_wide_csv_preserves_columns_and_optional_decision_note():
    """The UI must not lose unfamiliar cohort-specific CSV attributes."""
    with TestClient(app) as cli:
        auth=cli.post('/api/auth/login',json={'username':'admin_test','password':'LongSecret_123456!'})
        headers={'X-CSRF-Token':auth.json()['csrf']}
        columns=['patient_id','age']+[f'variable_{i:03d}' for i in range(218)]
        cells=['WIDE_220', '62']+[str(i) for i in range(218)]
        csvdata=','.join(columns)+'\n'+','.join(cells)+'\n'
        r=cli.post('/api/import-csv?cohort=MSK',files={'file':('wide.csv',csvdata,'text/csv')},headers=headers)
        assert r.status_code==200,r.text
        p=next(x for x in cli.get('/api/patients?limit=1500').json()['items'] if x['patient_id']=='WIDE_220')
        assert p['data']['variable_217']=='217'
        assert len(p['data'])>=221
        # Modifying a known form field must preserve all imported extras.
        updated=cli.put(f"/api/patients/{p['id']}",json={'patient_id':'WIDE_220','source_dataset':'MSK',
            'data':{'age':64}},headers=headers)
        assert updated.status_code==200,updated.text
        assert updated.json()['data']['variable_217']=='217'
        source={'source_type':'saved','source_key':str(p['id'])}
        decision=cli.post('/api/clinical-decisions',json={**source,'watch_status':'non',
            'model_agreement':'non','physician':'Dr test','reason':'',
            'decision_date':'2026-10-17'},headers=headers)
        assert decision.status_code==201,decision.text
        previous=cli.get('/api/clinical-decisions',params=source).json()['items']
        assert previous[0]['reason']=='' and previous[0]['model_agreement']=='non'

def test_care_scenarios_are_preloaded_and_idempotent():
    """The very first launch includes rich care paths without manual API calls."""
    from app.db import CareTask, ClinicalDecision, BootstrapState
    from app.care_scenarios import SCENARIO_SOURCE, SCENARIO_STATE_KEY, ensure_care_scenarios
    from app.main import REFERENCE
    from sqlalchemy import select
    with TestClient(app) as cli:
        login = cli.post('/api/auth/login', json={
            'username': 'admin_test', 'password': 'LongSecret_123456!'})
        assert login.status_code == 200
        headers = {'X-CSRF-Token': login.json()['csrf']}
        assert cli.post('/api/demo/seed', headers=headers).status_code == 404
        with SessionLocal() as db:
            assert db.get(BootstrapState, SCENARIO_STATE_KEY)
            tasks = db.scalars(select(CareTask).where(
                CareTask.created_by == SCENARIO_SOURCE)).all()
            decisions = db.scalars(select(ClinicalDecision).where(
                ClinicalDecision.created_by == SCENARIO_SOURCE)).all()
            assert len(tasks) == 120
            assert len(decisions) == 25
            assert all('(démonstration)' not in e.title and '[DÉMO]' not in e.notes for e in tasks)
            assert all(d.watch_status == 'a_evaluer' and not d.clinical_confirmed
                       for d in decisions)
            assert all('[DÉMO]' not in d.reason for d in decisions)
        assert ensure_care_scenarios(REFERENCE)['created'] == 0
        assert cli.get('/api/reference?cohort=MSK').json()['total'] > 5
    with TestClient(app):
        with SessionLocal() as db:
            assert len(db.scalars(select(CareTask).where(
                CareTask.created_by == SCENARIO_SOURCE)).all()) == 120


def test_upgrade_old_seed_rows_without_duplicates():
    """A V9.2 volume gets sanitized in place, without changing real entries."""
    from app.db import CareTask, ClinicalDecision, BootstrapState
    from app.care_scenarios import SCENARIO_SOURCE, SCENARIO_STATE_KEY, ensure_care_scenarios
    from app.main import REFERENCE
    from sqlalchemy import select
    # Existing app DB is already bootstrapped by the previous test. Simulate an
    # interrupted V9.2 upgrade by turning one scenario row into its old format.
    with SessionLocal.begin() as db:
        task = db.scalar(select(CareTask).where(CareTask.created_by == SCENARIO_SOURCE))
        task.created_by = 'demo_generator'
        task.title += ' (démonstration)'
        task.notes = '[DÉMO] Événement fictif créé pour la présentation.'
        decision = db.scalar(select(ClinicalDecision).where(
            ClinicalDecision.created_by == SCENARIO_SOURCE))
        decision.created_by = 'demo_generator'
        decision.physician = 'Médecin fictif · démonstration'
        decision.reason = '[DÉMO] Avis fictif.'
        db.delete(db.get(BootstrapState, SCENARIO_STATE_KEY))
    result = ensure_care_scenarios(REFERENCE)
    assert result['created'] == 0
    with SessionLocal() as db:
        assert db.scalar(select(CareTask).where(CareTask.created_by == 'demo_generator')) is None
        assert db.scalar(select(ClinicalDecision).where(
            ClinicalDecision.created_by == 'demo_generator')) is None
        assert db.get(BootstrapState, SCENARIO_STATE_KEY)
        tasks = db.scalars(select(CareTask).where(
            CareTask.created_by == SCENARIO_SOURCE)).all()
        assert len(tasks) == 120
