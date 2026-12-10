"""Run watchlist API in a new SQLite database, without touching patient data."""
from pathlib import Path
import re, os, subprocess, sys, tempfile

def test_manual_surveillance_even_if_model_disagrees():
    backend = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix='greccar_watch_test_') as tmp:
        script='''
from fastapi.testclient import TestClient
from app.main import app
with TestClient(app) as cli:
  assert cli.get('/api/surveillance').status_code==401
  login=cli.post('/api/auth/login',json={'username':'admin','password':DEMO_SECRET})
  assert login.status_code==200,login.text
  hdr={'X-CSRF-Token':login.json()['csrf']}
  patient=cli.get('/api/reference?cohort=INCAGI&limit=1').json()['items'][0]['patient_id']
  candidate={'source_type':'reference','source_key':patient,'status':'active','clinical_confirmed':False}
  assert cli.post('/api/surveillance',json=candidate,headers=hdr).status_code==422
  candidate['status']='a_evaluer'
  new=cli.post('/api/surveillance',json=candidate,headers=hdr)
  assert new.status_code==201,new.text
  id=new.json()['id']
  assert cli.post('/api/surveillance',json=candidate,headers=hdr).status_code==409
  assert cli.get('/api/surveillance').json()['total']==1
  changed=cli.put(f'/api/surveillance/{id}',headers=hdr,json={'status':'active','clinical_confirmed':True,'reason':'Validation médicale indépendante du modèle'})
  assert changed.status_code==200,changed.text
  assert changed.json()['status']=='active'
  assert cli.delete(f'/api/surveillance/{id}',headers=hdr).status_code==200
  assert cli.get('/api/surveillance').json()['total']==0
'''
        env={**os.environ,'GRECCAR_DATA_DIR':tmp,'PYTHONPATH':str(backend)}
        result=subprocess.run([sys.executable,'-c',script.replace('DEMO_SECRET', repr(re.search(r'mot de passe `([^`]+)`', (backend.parent / 'README.md').read_text(encoding='utf-8'), re.IGNORECASE)[1]))],cwd=str(backend),env=env,capture_output=True,text=True,timeout=30)
        assert result.returncode==0,result.stdout+result.stderr
