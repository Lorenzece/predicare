"""GRECCAR local API. All identifiable records are protected by admin authentication."""
from __future__ import annotations
import csv, io, json, math, os, time, secrets, hashlib, re, tempfile, zipfile
from pathlib import Path
from PIL import Image, ImageStat, UnidentifiedImageError
from fastapi import FastAPI, Depends, HTTPException, Request, Response, UploadFile, File, Form
from fastapi.responses import StreamingResponse, FileResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, Field
from datetime import date, timedelta, datetime, timezone
from typing import Literal
from sqlalchemy import delete, select, func, update
from .auth import admin, admin_write, authenticate, check_login_limit, reject_login, reset_login, HASHER, set_session, digest, COOKIE, add_audit
from .db import init_db, SessionLocal, User, BootstrapState, Session, Patient, Prediction, Surveillance, CareTask, ImagingStudy, PredictionRun, ClinicalDecision, SegmentationResult, DATA_DIR, now
from .engine import infer,assets,COHORTS
from .bootstrap_admin import INITIAL_ADMIN_USERNAME, INITIAL_ADMIN_PASSWORD_HASH, PREVIOUS_DEMO_PASSWORD_HASH
from .care_scenarios import ensure_care_scenarios
from .demo_cases import seed_demo_cases, demo_inputs

app=FastAPI(title='GRECCAR',version='1.0',docs_url=None,redoc_url=None)
ROOT=Path(__file__).parent
REFERENCE=json.loads((ROOT/'reference_patients.json').read_text())
FORMS=json.loads((ROOT/'form-spec.json').read_text())
from .ensemble_v2 import EXTRA
FEATURES=set(assets()['features'])|set(EXTRA)
VALID_FIELDS={f['key'] for f in FORMS}|FEATURES|{'treatment','rectal_location','source_dataset','patient_id','uid','target'}
ALLOWED_ORIGINS={x.strip() for x in os.getenv('GRECCAR_ALLOWED_ORIGINS','').split(',') if x.strip()}

# Imported PNGs are standalone unidentified imaging dossiers, not patients matched
# to the 632 historical tabular records. Each file gets exactly one dossier at setup.
LIBRARY_ROOT=Path(__file__).parents[1]/'library_images'
LIBRARY_FILES=sorted(json.loads((LIBRARY_ROOT/'manifest.json').read_text())) if (LIBRARY_ROOT/'manifest.json').is_file() else []
BOOTSTRAP_KEY='additional_png_212_one_case_per_image_v8'
BUNDLED_IMAGE_PREFIX='bundled__'

def bundled_image_path(stored_name:str)->Path|None:
    prefix = next((p for p in (BUNDLED_IMAGE_PREFIX, 'demo__') if stored_name.startswith(p)), None)
    if prefix:
        filename=stored_name[len(prefix):]
        if filename not in LIBRARY_FILES:
            raise HTTPException(404,'IRM intégrée inconnue')
        return LIBRARY_ROOT/filename
    return None

def imaging_file_path(stored_name:str)->Path:
    return bundled_image_path(stored_name) or IMAGE_DIR/stored_name

def bootstrap_image_patients():
    """Idempotent one-time import; respects existing data and deleted dossiers."""
    if not LIBRARY_FILES:
        return
    with SessionLocal.begin() as db:
        if db.get(BootstrapState,BOOTSTRAP_KEY):
            return
        for filename in LIBRARY_FILES:
            image_file=LIBRARY_ROOT/filename
            if not image_file.is_file():
                raise RuntimeError('Image du jeu complémentaire absente : '+filename)
            label='IMAGERIE-'+Path(filename).stem
            person=db.scalar(select(Patient).where(Patient.patient_id==label))
            if not person:
                person=Patient(patient_id=label,cohort='EXTERNE',data={
                    'source_dataset':'EXTERNE','imaging_case_only':True,
                    'identity_unverified':True,'original_image':filename})
                db.add(person)
                db.flush()
            # A previously created V7 case is reused instead of being duplicated.
            existing=db.scalar(select(ImagingStudy).where(
                ImagingStudy.source_type=='saved',
                ImagingStudy.source_key==str(person.id),
                ImagingStudy.original_name==filename))
            if existing:
                # V7 sometimes stored image-only cases without the identity marker.
                # Preserve any clinical fields manually entered since their creation.
                previous=person.data or {}
                if previous.get('original_image')!=filename or not previous.get('imaging_case_only'):
                    person.data={**previous,'source_dataset':person.cohort,
                        'imaging_case_only':True,
                        'identity_unverified':previous.get('identity_unverified',True),
                        'original_image':filename}
            elif person.patient_id==label and not (person.data or {}).get('imaging_case_only'):
                # A coincidental identifier match must never link an image to an
                # unrelated manually created patient.
                alternative=label+'-AUTO'
                if db.scalar(select(Patient).where(Patient.patient_id==alternative)):
                    raise RuntimeError('Conflit d’identifiant de dossier IRM : '+alternative)
                person=Patient(patient_id=alternative,cohort='EXTERNE',data={
                    'source_dataset':'EXTERNE','imaging_case_only':True,
                    'identity_unverified':True,'original_image':filename})
                db.add(person)
                db.flush()
            if not existing:
                db.add(ImagingStudy(source_type='saved',source_key=str(person.id),
                    patient_id=person.patient_id,cohort=person.cohort,
                    original_name=filename,stored_name=BUNDLED_IMAGE_PREFIX+filename,
                    kind='png',metadata_json={
                        'phase':'INCONNU','origin':'additional_img_rar',
                        'identity_unverified':True,'image_only_case':True,
                        'size_bytes':image_file.stat().st_size},
                    created_by='system_import'))
        db.add(BootstrapState(key=BOOTSTRAP_KEY))

@app.on_event('startup')
def startup():
    init_db()
    with SessionLocal.begin() as db:
        if db.scalar(select(func.count(User.id))) == 0:
            db.add(User(username=INITIAL_ADMIN_USERNAME,
                        password_hash=INITIAL_ADMIN_PASSWORD_HASH,
                        role='admin', enabled=True))
        else:
            demo = db.scalar(select(User.id).where(
                User.username == INITIAL_ADMIN_USERNAME,
                User.password_hash == PREVIOUS_DEMO_PASSWORD_HASH,
            ))
            if demo is not None:
                # Seul le compte portant encore l’ancienne empreinte de démo est migré.
                result = db.execute(update(User).where(
                    User.id == demo, User.password_hash == PREVIOUS_DEMO_PASSWORD_HASH,
                ).values(password_hash=INITIAL_ADMIN_PASSWORD_HASH))
                if result.rowcount:
                    db.execute(delete(Session).where(Session.user_id == demo))
    bootstrap_image_patients()
    if os.getenv('GRECCAR_DEMO_CASES', '0') == '1':
        seed_demo_cases(REFERENCE, LIBRARY_ROOT, LIBRARY_FILES)
    if os.getenv('GRECCAR_CARE_SCENARIOS', '1') == '1':
        ensure_care_scenarios(REFERENCE)

@app.middleware('http')
async def origin_guard(request:Request,call_next):
    if request.method in {'POST','PUT','PATCH','DELETE'} and request.url.path.startswith('/api/'):
        origin=request.headers.get('origin')
        if origin:
            from urllib.parse import urlsplit
            parsed=urlsplit(origin)
            hostname=parsed.hostname or ''
            expected=request.headers.get('host','').split(':')[0]
            if origin not in ALLOWED_ORIGINS and hostname!=expected:
                return Response(status_code=403,content='Origine non autorisée')
    response=await call_next(request)
    response.headers['Cache-Control']='no-store' if request.url.path.startswith('/api/') else 'private'
    response.headers['X-Content-Type-Options']='nosniff'
    return response

class Login(BaseModel):
    username:str=Field(min_length=1,max_length=80)
    password:str=Field(min_length=1,max_length=1024)
class ChangePassword(BaseModel):
    current_password:str
    new_password:str=Field(min_length=14,max_length=1024)
class Record(BaseModel):
    patient_id:str=Field(min_length=1,max_length=140)
    source_dataset:str=Field(min_length=1,max_length=40)
    data:dict
class PredictInput(BaseModel):
    data:dict
    model:str='deep_learning'

class SurveillanceCreate(BaseModel):
    source_type:Literal['reference','saved']
    source_key:str=Field(min_length=1,max_length=140)
    status:Literal['a_evaluer','active']='a_evaluer'
    clinical_confirmed:bool=False
    reason:str=Field(default='',max_length=3000)
    next_review:date|None=None

class SurveillanceUpdate(BaseModel):
    status:Literal['a_evaluer','active','termine']
    clinical_confirmed:bool=False
    reason:str=Field(default='',max_length=3000)
    next_review:date|None=None

class CareTaskInput(BaseModel):
    source_type:Literal['reference','saved']
    source_key:str=Field(min_length=1,max_length=140)
    stage:Literal['diagnostic','traitement','reevaluation','chirurgie','surveillance','autre']='diagnostic'
    task_type:Literal['irm','endoscopie','consultation','rcp','chirurgie','traitement','autre']='autre'
    title:str=Field(min_length=1,max_length=200)
    due_date:date|None=None
    notes:str=Field(default='',max_length=3000)

class CareTaskUpdate(BaseModel):
    stage:Literal['diagnostic','traitement','reevaluation','chirurgie','surveillance','autre']='diagnostic'
    task_type:Literal['irm','endoscopie','consultation','rcp','chirurgie','traitement','autre']='autre'
    title:str=Field(min_length=1,max_length=200)
    due_date:date|None=None
    status:Literal['a_faire','realise','reporte','annule']='a_faire'
    notes:str=Field(default='',max_length=3000)

class AnalysisInput(BaseModel):
    source_type:Literal['reference','saved']
    source_key:str=Field(min_length=1,max_length=140)
    model:Literal['both','xgboost','deep_learning']='deep_learning'
    data:dict

class ClinicalDecisionInput(BaseModel):
    source_type:Literal['reference','saved']
    source_key:str=Field(min_length=1,max_length=140)
    watch_status:Literal['non','a_evaluer','active','termine']='non'
    model_agreement:Literal['oui','non','indetermine']='indetermine'
    clinical_confirmed:bool=False
    physician:str=Field(min_length=1,max_length=160)
    reason:str=Field(default='',max_length=3000)
    decision_date:date
    next_review:date|None=None



def clean_row(raw):
    out={}
    for k,v in raw.items():
        if not isinstance(k,str) or not k or len(k)>180 or k.startswith('__'):continue
        # Unknown CSV fields are retained as provided; the prediction engine
        # only uses its own fixed feature list (unchanged).
        if isinstance(v,str):
            v=v.strip()
            if v.upper() in ('NA','N/A','NULL','NONE','-',''):v=None
            elif k in FEATURES-{ 'rectal_lower','rectal_middle','rectal_upper' }:
                try:v=float(v.replace(',','.'))
                except ValueError:raise HTTPException(422,f'Valeur numérique incorrecte pour {k}')
        if isinstance(v,float) and (math.isnan(v) or math.isinf(v)):raise HTTPException(422,'Nombre non fini')
        out[k]=v
    if out.get('treatment') is not None:out['treatment']=str(out['treatment']).upper()
    if out.get('rectal_location') is not None:out['rectal_location']=str(out['rectal_location']).lower()
    if out.get('source_dataset') is not None:out['source_dataset']=str(out['source_dataset']).upper()
    return out

def check_data(row):
    """Non-destructive data-quality alerts; never modify the model inputs."""
    warnings=[]
    for f in FORMS:
        v=row.get(f['key'])
        if v is None or v=='':continue
        if f['kind']=='number':
            try:value=float(v)
            except (TypeError,ValueError):warnings.append(f"{f['label']} : valeur numérique incorrecte");continue
            if ('min' in f and value<f['min']) or ('max' in f and value>f['max']):
                warnings.append(f"{f['label']} : hors limites du formulaire")
        elif f['kind']=='enum':
            if str(v) not in {str(x) for x in f.get('values',[])}:
                warnings.append(f"{f['label']} : modalité inconnue")
    def number(k):
        try:return float(row[k]) if row.get(k) is not None else None
        except (ValueError,TypeError):return None
    pre,post=number('tumor_size_mm'),number('tumor_size_post_mm')
    if pre is not None and post is not None:
        diff=pre-post
        abs_change=number('tumor_reduction_abs_mm')
        pct=number('tumor_reduction_pct')
        if abs_change is not None and abs(abs_change-diff)>0.6:
            warnings.append('Réduction tumorale absolue incompatible avec les deux tailles')
        if pct is not None and (pre==0 or abs(pct-100*diff/pre)>1.1):
            warnings.append('Réduction tumorale relative incompatible avec les deux tailles')
    return warnings


def serialize(p):
    return {'id':p.id,'patient_id':p.patient_id,'source_dataset':p.cohort,'data':p.data,
            'created_at':p.created_at,'updated_at':p.updated_at}

def model_names(s):
    if s=='both':return ['xgboost','deep_learning']
    if s in ('xgboost','deep_learning'):return [s]
    raise HTTPException(422,'Modèle inconnu')

@app.get('/api/health')
def health():return {'status':'ok'}

@app.post('/api/auth/login')
def login(body:Login,request:Request,response:Response):
    username=body.username.strip();key=request.client.host+':'+username if request.client else username
    check_login_limit(key)
    with SessionLocal() as db:
        user=db.scalar(select(User).where(User.username==username))
        try:
            verified=bool(user and user.enabled and HASHER.verify(user.password_hash,body.password))
        except (Exception,):verified=False
        if not verified:
            reject_login(key);raise HTTPException(401,'Identifiant ou mot de passe incorrect')
        reset_login(key);id=user.id;role=user.role
    csrf=set_session(response,id);add_audit(username,'login')
    return {'username':username,'role':role,'csrf':csrf}

@app.get('/api/auth/me')
def me(u=Depends(admin)):return {'username':u['username'],'role':u['role'],'csrf':u['csrf']}

@app.post('/api/auth/logout')
def logout(response:Response,u=Depends(admin_write)):
    with SessionLocal.begin() as db:db.query(Session).filter(Session.token_hash==u['token_hash']).delete()
    response.delete_cookie(COOKIE,path='/api');add_audit(u['username'],'logout')
    return {'ok':True}

@app.post('/api/auth/change-password')
def password_change(body:ChangePassword,response:Response,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        user=db.get(User,u['id'])
        try:HASHER.verify(user.password_hash,body.current_password)
        except Exception:raise HTTPException(403,'Mot de passe actuel incorrect')
        user.password_hash=HASHER.hash(body.new_password)
        db.query(Session).filter(Session.user_id==u['id']).delete()
    response.delete_cookie(COOKIE,path='/api');add_audit(u['username'],'change_password')
    return {'ok':True,'message':'Mot de passe modifié. Reconnectez-vous.'}

@app.get('/api/config')
def config(u=Depends(admin)):
    return {'fields':FORMS,'features':assets()['features'],'cohorts':list(COHORTS),'total_reference':len(REFERENCE),'models':['deep_learning']}

@app.get('/api/reference')
def reference(cohort:str|None=None,offset:int=0,limit:int=50,u=Depends(admin)):
    if limit<1 or limit>1500 or offset<0:raise HTTPException(422,'Pagination incorrecte')
    patients=[r for r in REFERENCE if not cohort or r.get('source_dataset')==cohort.upper()]
    return {'total':len(patients),'items':[{'patient_id':r.get('patient_id') or r.get('uid'),
      'source_dataset':r.get('source_dataset'),'target':r.get('target')} for r in patients[offset:offset+limit]]}

@app.get('/api/reference/{patient_id}')
def reference_one(patient_id:str,u=Depends(admin)):
    item=next((r for r in REFERENCE if str(r.get('patient_id') or r.get('uid'))==patient_id),None)
    if not item:raise HTTPException(404,'Patient de référence introuvable')
    return item

@app.get('/api/patients')
def patients(cohort:str|None=None,offset:int=0,limit:int=50,u=Depends(admin)):
    if not 1<=limit<=1500 or offset<0:raise HTTPException(422,'Pagination incorrecte')
    with SessionLocal() as db:
        stmt=select(Patient)
        if cohort:stmt=stmt.where(Patient.cohort==cohort.upper())
        total=db.scalar(select(func.count()).select_from(stmt.subquery()))
        items=db.scalars(stmt.order_by(Patient.updated_at.desc()).offset(offset).limit(limit)).all()
        return {'total':total,'items':[serialize(p) for p in items]}

@app.post('/api/patients',status_code=201)
def create_patient(body:Record,u=Depends(admin_write)):
    data=clean_row(body.data);cohort=body.source_dataset.upper();data['source_dataset']=cohort
    with SessionLocal.begin() as db:
        if db.scalar(select(Patient).where(Patient.patient_id==body.patient_id)):
            raise HTTPException(409,'Identifiant patient déjà utilisé')
        p=Patient(patient_id=body.patient_id,cohort=cohort,data=data);db.add(p);db.flush();out=serialize(p)
    add_audit(u['username'],'create_patient',body.patient_id);return out

@app.get('/api/patients/{id}')
def get_patient(id:int,u=Depends(admin)):
    with SessionLocal() as db:
        p=db.get(Patient,id)
        if not p:raise HTTPException(404,'Patient introuvable')
        return serialize(p)

@app.put('/api/patients/{id}')
def edit_patient(id:int,body:Record,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        p=db.get(Patient,id)
        if not p:raise HTTPException(404,'Patient introuvable')
        other=db.scalar(select(Patient).where(Patient.patient_id==body.patient_id,Patient.id!=id))
        if other:raise HTTPException(409,'Identifiant déjà utilisé')
        db.query(Surveillance).filter(Surveillance.source_type=='saved',Surveillance.source_key==str(id)).update({'patient_id':body.patient_id,'cohort':body.source_dataset.upper()})
        db.query(CareTask).filter(CareTask.source_type=='saved',CareTask.source_key==str(id)).update({'patient_id':body.patient_id,'cohort':body.source_dataset.upper()})
        db.query(ImagingStudy).filter(ImagingStudy.source_type=='saved',ImagingStudy.source_key==str(id)).update({'patient_id':body.patient_id,'cohort':body.source_dataset.upper()})
        p.patient_id=body.patient_id;p.cohort=body.source_dataset.upper()
        # A partial manual edit cannot silently erase CSV-only attributes.
        previous=p.data or {}
        p.data={**previous,**clean_row(body.data),'source_dataset':p.cohort};p.updated_at=now()
        db.flush();out=serialize(p)
    add_audit(u['username'],'edit_patient',body.patient_id);return out

@app.delete('/api/patients/{id}')
def delete_patient(id:int,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        p=db.get(Patient,id)
        if not p:raise HTTPException(404,'Patient introuvable')
        name=p.patient_id;db.query(Prediction).filter(Prediction.patient_id==id).delete();db.query(PredictionRun).filter(PredictionRun.source_type=='saved',PredictionRun.source_key==str(id)).delete();db.query(ClinicalDecision).filter(ClinicalDecision.source_type=='saved',ClinicalDecision.source_key==str(id)).delete();db.query(Surveillance).filter(Surveillance.source_type=='saved',Surveillance.source_key==str(id)).delete();db.query(CareTask).filter(CareTask.source_type=='saved',CareTask.source_key==str(id)).delete(); images_to_delete=db.scalars(select(ImagingStudy).where(ImagingStudy.source_type=='saved',ImagingStudy.source_key==str(id))).all();db.query(SegmentationResult).filter(SegmentationResult.image_id.in_([im.id for im in images_to_delete])).delete(synchronize_session=False) if images_to_delete else None;db.query(ImagingStudy).filter(ImagingStudy.source_type=='saved',ImagingStudy.source_key==str(id)).delete();db.delete(p)
    for image in images_to_delete:
        if not bundled_image_path(image.stored_name):(IMAGE_DIR/image.stored_name).unlink(missing_ok=True)
    add_audit(u['username'],'delete_patient',name);return {'ok':True}

def resolve_source(db, source_type,source_key):
    if source_type=='saved':
        try: pk=int(source_key)
        except ValueError: raise HTTPException(422,'Identifiant de dossier invalide')
        p=db.get(Patient,pk)
        if not p:raise HTTPException(404,'Dossier patient introuvable')
        return p.patient_id,p.cohort
    if source_type=='reference':
        p=next((r for r in REFERENCE if str(r.get('patient_id') or r.get('uid'))==source_key),None)
        if not p:raise HTTPException(404,'Patient de référence introuvable')
        return source_key,p['source_dataset']
    raise HTTPException(422,'Type de source inconnu')

def task_dict(t):
    return {k:getattr(t,k) for k in ('id','source_type','source_key','patient_id','cohort','stage',
            'task_type','title','due_date','status','notes','created_by','created_at','updated_at')}

def image_dict(t):
    return {k:getattr(t,k) for k in ('id','source_type','source_key','patient_id','cohort',
            'original_name','kind','metadata_json','created_by','created_at')}

def _safe_export_filename(patient_id: str) -> str:
    # Never let a patient-supplied identifier become a filesystem/ZIP path.
    name = re.sub(r'[^A-Za-z0-9_-]+', '_', patient_id).strip('_')[:90]
    return name or 'patient'


def _export_file(zip_archive, source: Path, destination: str, missing: list[str]):
    if source.is_file():
        zip_archive.write(source, destination)
    else:
        missing.append(destination)


@app.get('/api/patient-export')
def export_patient(source_type: Literal['reference', 'saved'], source_key: str,
                   u=Depends(admin)):
    """Download a *single* patient's complete stored dossier, including image binaries."""
    with SessionLocal() as db:
        patient_id, cohort = resolve_source(db, source_type, source_key)
        if source_type == 'reference':
            record = next(p for p in REFERENCE if str(p.get('patient_id') or p.get('uid')) == source_key)
            clinical = dict(record)
            saved_details = None
        else:
            patient = db.get(Patient, int(source_key))
            clinical = {**(patient.data or {}), 'patient_id': patient.patient_id,
                        'source_dataset': patient.cohort}
            saved_details = serialize(patient)

        scoped = lambda model: select(model).where(model.source_type == source_type,
                                                  model.source_key == source_key)
        runs = db.scalars(scoped(PredictionRun).order_by(PredictionRun.id.asc())).all()
        decisions = db.scalars(scoped(ClinicalDecision).order_by(ClinicalDecision.id.asc())).all()
        tasks = db.scalars(scoped(CareTask).order_by(CareTask.id.asc())).all()
        surveillance = db.scalars(scoped(Surveillance).order_by(Surveillance.id.asc())).all()
        images = db.scalars(scoped(ImagingStudy).order_by(ImagingStudy.id.asc())).all()
        old_predictions = (db.scalars(select(Prediction).where(Prediction.patient_id == int(source_key))
                            .order_by(Prediction.id.asc())).all() if source_type == 'saved' else [])

        def attributes(row, fields):
            return {field: getattr(row, field) for field in fields}

        analyses = [attributes(x, ('id', 'inputs', 'results', 'model_version',
                                 'created_by', 'created_at')) for x in runs]
        medical_decisions = [attributes(x, ('id', 'decision_date', 'watch_status',
            'model_agreement', 'clinical_confirmed', 'physician', 'reason',
            'created_by', 'created_at')) for x in decisions]
        care_steps = [task_dict(x) for x in tasks]
        watch = [serialize_surveillance(x) for x in surveillance]
        historic = [attributes(x, ('id', 'model', 'output', 'created_at'))
                    for x in old_predictions]
        scans = []
        for x in images:
            segs = db.scalars(select(SegmentationResult).where(SegmentationResult.image_id == x.id)
                              .order_by(SegmentationResult.id.asc())).all()
            scans.append((x, segs))

    # Zip only the selected record and its linked objects; no global database export.
    # Temporary file stays outside the shared Docker database volume.
    fd, temp_path = tempfile.mkstemp(prefix='greccar_export_', suffix='.zip')
    os.close(fd)
    missing = []
    try:
        with zipfile.ZipFile(temp_path, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True) as archive:
            for img, segs in scans:
                safe_ext = '.jpg' if img.kind in ('jpeg', 'jpg') else '.png'
                original_dest = f'imagerie/IRM_{img.id}{safe_ext}'
                if Path(img.stored_name).name != img.stored_name:
                    missing.append(original_dest)
                else:
                    try:
                        image_path = imaging_file_path(img.stored_name)
                        _export_file(archive, image_path, original_dest, missing)
                    except HTTPException:
                        missing.append(original_dest)
                segmentations = []
                for seg in segs:
                    overlay_dest = f'imagerie/segmentations/masque_{img.id}_{seg.id}.png'
                    if Path(seg.overlay_file).name == seg.overlay_file:
                        _export_file(archive, IMAGE_DIR / seg.overlay_file, overlay_dest, missing)
                    else:
                        missing.append(overlay_dest)
                    segmentations.append({**attributes(seg, ('id', 'metrics', 'sequence',
                                          'performed_by', 'created_at')),
                                          'fichier_masque': overlay_dest})
                scans_data = {**image_dict(img), 'fichier_irm': original_dest,
                              'segmentations': segmentations}
                if Path(img.stored_name).name != img.stored_name:
                    scans_data['fichier_irm_manquant'] = True
                if not scans_data.get('segmentations'):
                    scans_data['segmentations'] = []
                archive.writestr(f'imagerie/IRM_{img.id}_informations.json',
                                 json.dumps(scans_data, ensure_ascii=False, indent=2, default=str))

            content = {
                'format': 'GRECCAR dossier patient complet',
                'export_date_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'patient_id': patient_id,
                'cohorte': cohort,
                'origine': source_type,
                'donnees_cliniques': clinical,
                'metadata_dossier': saved_details,
                'analyses_ia': analyses,
                'predictions_historiques': historic,
                'decisions_medicales': medical_decisions,
                'etapes_parcours': care_steps,
                'suivi_watch_wait': watch,
                'irm': [{**image_dict(img),
                         'segmentations': [attributes(seg, ('id', 'metrics', 'sequence',
                                           'performed_by', 'created_at')) for seg in segs]}
                        for img, segs in scans],
                'fichiers_absents': missing,
            }
            archive.writestr('DOSSIER_PATIENT_COMPLET.json',
                             json.dumps(content, ensure_ascii=False, indent=2, default=str))
            archive.writestr('LIRE_MOI.txt',
                'Export GRECCAR - Un seul dossier patient\n'
                'DOSSIER_PATIENT_COMPLET.json contient les informations cliniques, '
                'analyses IA, decisions, suivi et metadonnees des IRM.\n'
                'Le sous-dossier imagerie contient les images et les masques disponibles.\n'
                'La liste fichiers_absents signale les fichiers non retrouves.\n'
                'Attention : donnees medicales sensibles. Conserver ce ZIP de maniere securisee.\n')
        add_audit(u['username'], 'export_patient', patient_id)
        return FileResponse(temp_path, media_type='application/zip',
                 filename=f'GRECCAR_Dossier_{_safe_export_filename(patient_id)}.zip',
                 headers={'Cache-Control': 'no-store'},
                 background=BackgroundTask(lambda: Path(temp_path).unlink(missing_ok=True)))
    except Exception:
        Path(temp_path).unlink(missing_ok=True)
        raise


@app.get('/api/analysis-runs')
def analysis_runs(source_type:Literal['reference','saved'],source_key:str,u=Depends(admin)):
    with SessionLocal() as db:
        resolve_source(db,source_type,source_key)
        runs=db.scalars(select(PredictionRun).where(PredictionRun.source_type==source_type,PredictionRun.source_key==source_key).order_by(PredictionRun.id.desc()).limit(150)).all()
        return {'items':[{'id':x.id,'created_at':x.created_at,'inputs':x.inputs,'results':x.results,
                'model_version':x.model_version,'created_by':x.created_by} for x in runs]}

@app.post('/api/analysis-runs',status_code=201)
def analysis_run(body:AnalysisInput,u=Depends(admin_write)):
    row=clean_row(body.data)
    with SessionLocal.begin() as db:
        patient_label,cohort=resolve_source(db,body.source_type,body.source_key)
        row['source_dataset']=cohort
        model_row=demo_inputs(row, patient_label, cohort) if body.source_type=='saved' else row
        out={kind:infer(kind,model_row) for kind in model_names(body.model)}
        rec=PredictionRun(source_type=body.source_type,source_key=body.source_key,patient_id=patient_label,
            cohort=cohort,inputs=row,results=out,model_version=out.get('deep_learning',{}).get('model_version','GRECCAR-V7-632'),created_by=u['username'])
        db.add(rec);db.flush();result={'id':rec.id,'created_at':rec.created_at,'results':out,'warnings':check_data(row)}
    add_audit(u['username'],'analysis_run',patient_label)
    return result

@app.get('/api/clinical-decisions')
def clinical_decisions(source_type:Literal['reference','saved'],source_key:str,u=Depends(admin)):
    with SessionLocal() as db:
        resolve_source(db,source_type,source_key)
        rows=db.scalars(select(ClinicalDecision).where(ClinicalDecision.source_type==source_type,ClinicalDecision.source_key==source_key).order_by(ClinicalDecision.id.desc())).all()
        return {'items':[{'id':x.id,'created_at':x.created_at,'decision_date':x.decision_date,
          'watch_status':x.watch_status,'model_agreement':x.model_agreement,'clinical_confirmed':x.clinical_confirmed,
          'physician':x.physician,'reason':x.reason} for x in rows]}

@app.post('/api/clinical-decisions',status_code=201)
def clinical_decision(body:ClinicalDecisionInput,u=Depends(admin_write)):
    if body.watch_status=='active' and not body.clinical_confirmed:
        raise HTTPException(422,'Watch & Wait actif nécessite une confirmation clinique.')
    with SessionLocal.begin() as db:
        patient_label,cohort=resolve_source(db,body.source_type,body.source_key)
        record=ClinicalDecision(source_type=body.source_type,source_key=body.source_key,
           patient_id=patient_label,watch_status=body.watch_status,model_agreement=body.model_agreement,
           clinical_confirmed=body.clinical_confirmed,physician=body.physician.strip(),reason=body.reason.strip(),
           decision_date=body.decision_date.isoformat(),created_by=u['username'])
        db.add(record)
        watch=db.scalar(select(Surveillance).where(Surveillance.source_type==body.source_type,
                                                   Surveillance.source_key==body.source_key))
        if body.watch_status!='non':
            if not watch:
                watch=Surveillance(source_type=body.source_type,source_key=body.source_key,
                    patient_id=patient_label,cohort=cohort,created_by=u['username'])
                db.add(watch)
            watch.status=body.watch_status;watch.clinical_confirmed=body.clinical_confirmed
            watch.reason=body.reason.strip();watch.next_review=body.next_review.isoformat() if body.next_review else None
            watch.updated_at=now()
        elif watch:
            watch.status='termine';watch.reason=body.reason.strip();watch.updated_at=now()
        db.flush();pk=record.id
    add_audit(u['username'],'clinical_decision',patient_label)
    return {'id':pk,'ok':True}

@app.get('/api/dashboard')
def dashboard(u=Depends(admin)):
    today=date.today().isoformat()
    with SessionLocal() as db:
        watches=db.scalars(select(Surveillance)).all()
        tasks=db.scalars(select(CareTask)).all()
        return {'reference_patients':len(REFERENCE),
                'saved_patients':db.scalar(select(func.count(Patient.id))),
                'imaging_cases_count':sum(1 for p in db.scalars(select(Patient)).all() if (p.data or {}).get('imaging_case_only')),
                'total_patient_dossiers':len(REFERENCE)+db.scalar(select(func.count(Patient.id))),
                'surveillance_active':sum(x.status=='active' for x in watches),
                'treatment_in_progress':len({(x.source_type,x.source_key) for x in tasks if x.stage=='traitement' and x.status=='a_faire'}),
                'surveillance_to_evaluate':sum(x.status=='a_evaluer' for x in watches),
                'tasks_pending':sum(x.status=='a_faire' for x in tasks),
                'tasks_overdue':sum(x.status=='a_faire' and x.due_date and x.due_date<today for x in tasks),
                'images_count':db.scalar(select(func.count(ImagingStudy.id))),
                'analyses_count':db.scalar(select(func.count(PredictionRun.id))),
                'decisions_count':db.scalar(select(func.count(ClinicalDecision.id))),
                'next_tasks':[task_dict(x) for x in sorted((x for x in tasks if x.status=='a_faire' and x.due_date),key=lambda t:t.due_date)[:12]]}

@app.get('/api/care-tasks')
def care_tasks(source_type:Literal['reference','saved']|None=None,source_key:str|None=None,u=Depends(admin)):
    with SessionLocal() as db:
        stmt=select(CareTask)
        if source_type:stmt=stmt.where(CareTask.source_type==source_type)
        if source_key:stmt=stmt.where(CareTask.source_key==source_key)
        rows=db.scalars(stmt.order_by(CareTask.due_date.asc(),CareTask.id.desc())).all()
        return {'total':len(rows),'items':[task_dict(x) for x in rows]}

@app.post('/api/care-tasks',status_code=201)
def care_task_add(body:CareTaskInput,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        label,cohort=resolve_source(db,body.source_type,body.source_key)
        obj=CareTask(source_type=body.source_type,source_key=body.source_key,
                     patient_id=label,cohort=cohort,stage=body.stage,task_type=body.task_type,
                     title=body.title.strip(),due_date=body.due_date.isoformat() if body.due_date else None,
                     notes=body.notes.strip(),created_by=u['username'])
        db.add(obj);db.flush();out=task_dict(obj)
    add_audit(u['username'],'care_task_add',label)
    return out

@app.put('/api/care-tasks/{id}')
def care_task_update(id:int,body:CareTaskUpdate,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        obj=db.get(CareTask,id)
        if not obj:raise HTTPException(404,'Action introuvable')
        obj.status=body.status;obj.stage=body.stage;obj.task_type=body.task_type
        obj.title=body.title.strip();obj.due_date=body.due_date.isoformat() if body.due_date else None
        obj.notes=body.notes.strip();obj.updated_at=now();db.flush();out=task_dict(obj)
    add_audit(u['username'],'care_task_update',out['patient_id'])
    return out

@app.delete('/api/care-tasks/{id}')
def care_task_delete(id:int,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        obj=db.get(CareTask,id)
        if not obj:raise HTTPException(404,'Action introuvable')
        label=obj.patient_id;db.delete(obj)
    add_audit(u['username'],'care_task_delete',label)
    return {'ok':True}

@app.get('/api/activity')
def activity(u=Depends(admin)):
    with SessionLocal() as db:
        preds=db.scalars(select(Prediction).order_by(Prediction.created_at.desc()).limit(60)).all()
        names={p.id:p.patient_id for p in db.scalars(select(Patient)).all()}
        return {'items':[{'patient_id':names.get(p.patient_id,'Dossier supprimé'),
            'date':p.created_at,'model':p.model,'result':p.output} for p in preds]}

# Les images supplémentaires ont chacune un dossier patient créé au démarrage.
# Aucune bibliothèque parallèle n'est exposée dans l'interface.
MAX_IMAGE_BYTES=20*1024*1024
IMAGE_DIR=DATA_DIR/'images'
IMAGE_DIR.mkdir(parents=True,exist_ok=True)

@app.get('/api/images')
def images(source_type:Literal['reference','saved']|None=None,source_key:str|None=None,u=Depends(admin)):
    with SessionLocal() as db:
        stmt=select(ImagingStudy)
        if source_type:stmt=stmt.where(ImagingStudy.source_type==source_type)
        if source_key:stmt=stmt.where(ImagingStudy.source_key==source_key)
        rows=db.scalars(stmt.order_by(ImagingStudy.id.desc())).all()
        return {'total':len(rows),'items':[image_dict(x) for x in rows]}

@app.post('/api/images',status_code=201)
async def image_upload(source_type:Literal['reference','saved'],source_key:str,
                       file:UploadFile=File(...),phase:Literal['PRE','POST','INCONNU']=Form('INCONNU'),u=Depends(admin_write)):
    data=await file.read(MAX_IMAGE_BYTES+1)
    if not data or len(data)>MAX_IMAGE_BYTES:
        raise HTTPException(413,'Image vide ou supérieure à 20 Mo')
    # Format déterminé par décodage réel, pas par extension envoyée.
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG'):
                raise HTTPException(422,'Utiliser une image PNG ou JPEG')
            if im.width*im.height>30_000_000:
                raise HTTPException(413,'Dimensions trop importantes')
            gray=im.convert('L')
            stat=ImageStat.Stat(gray)
            desc={'width':im.width,'height':im.height,'grayscale_mean':round(stat.mean[0],1),
                  'grayscale_std':round(stat.stddev[0],1),'size_bytes':len(data),
                  'analysis_type':'technical_only','phase':phase,'interpretation':'Aucune analyse tumorale ou de réponse clinique'}
            typ=im.format.lower();suffix='.jpg' if typ=='jpeg' else '.png'
    except (UnidentifiedImageError,OSError,ValueError) as exc:
        raise HTTPException(422,'Image PNG/JPEG non reconnue') from exc
    with SessionLocal.begin() as db:
        label,cohort=resolve_source(db,source_type,source_key)
        stored=secrets.token_hex(20)+suffix
        path=IMAGE_DIR/stored
        path.write_bytes(data)
        try:
            image=ImagingStudy(source_type=source_type,source_key=source_key,patient_id=label,
                   cohort=cohort,original_name=Path(file.filename or 'image').name[:200],
                   stored_name=stored,kind=typ,metadata_json=desc,created_by=u['username'])
            db.add(image);db.flush();out=image_dict(image)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    add_audit(u['username'],'image_upload',label)
    return out

@app.get('/api/images/{id}/file')
def image_file(id:int,u=Depends(admin)):
    with SessionLocal() as db:
        obj=db.get(ImagingStudy,id)
        if not obj:raise HTTPException(404,'Image introuvable')
        target=imaging_file_path(obj.stored_name)
        if not target.is_file():raise HTTPException(404,'Fichier introuvable')
        return FileResponse(target,media_type='image/jpeg' if obj.kind=='jpeg' else 'image/png',headers={'Cache-Control':'no-store'})

@app.get('/api/images/{id}/segmentation')
def image_segmentation(id:int,u=Depends(admin)):
    with SessionLocal() as db:
        if not db.get(ImagingStudy,id):raise HTTPException(404,'Image inconnue')
        x=db.scalar(select(SegmentationResult).where(SegmentationResult.image_id==id).order_by(SegmentationResult.id.desc()))
        return {'result':{'id':x.id,'metrics':x.metrics,'sequence':x.sequence,'created_at':x.created_at} if x else None}

@app.get('/api/images/{id}/overlay')
def image_overlay(id:int,u=Depends(admin)):
    with SessionLocal() as db:
        if not db.get(ImagingStudy,id):raise HTTPException(404,'Image inconnue')
        x=db.scalar(select(SegmentationResult).where(SegmentationResult.image_id==id).order_by(SegmentationResult.id.desc()))
        if not x:raise HTTPException(404,'Segmentation non disponible')
        path=IMAGE_DIR/x.overlay_file
        if not path.is_file():raise HTTPException(404,'Masque introuvable')
        return FileResponse(path,media_type='image/png',headers={'Cache-Control':'no-store'})

@app.post('/api/images/{id}/segment',status_code=201)
def image_segment(id:int,sequence:Literal['T2_SAGITTALE'],
                  clinician_confirmed_sequence:bool=False,u=Depends(admin_write)):
    if not clinician_confirmed_sequence:
        raise HTTPException(422,'Confirmer que le fichier est une IRM T2 sagittale avant segmentation.')
    with SessionLocal() as db:
        obj=db.get(ImagingStudy,id)
        if not obj:raise HTTPException(404,'Image inconnue')
        path=imaging_file_path(obj.stored_name)
        patient_label=obj.patient_id
    if not path.is_file():raise HTTPException(404,'Image introuvable')
    try:
        from .vision import segment
        content,metrics=segment(path)
    except (RuntimeError,ImportError) as exc:
        raise HTTPException(503,'Modèle RECTA-SEG indisponible : '+str(exc)) from exc
    except (ValueError,OSError) as exc:
        raise HTTPException(422,str(exc)) from exc
    stored=secrets.token_hex(20)+'.png';(IMAGE_DIR/stored).write_bytes(content)
    with SessionLocal.begin() as db:
        new=SegmentationResult(image_id=id,overlay_file=stored,metrics=metrics,sequence=sequence,
                               performed_by=u['username'])
        db.add(new);db.flush();out={'id':new.id,'metrics':metrics,'created_at':new.created_at}
    add_audit(u['username'],'segment_image',patient_label)
    return out

@app.delete('/api/images/{id}')
def image_delete(id:int,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        obj=db.get(ImagingStudy,id)
        if not obj:raise HTTPException(404,'Image introuvable')
        path=(None if bundled_image_path(obj.stored_name) else IMAGE_DIR/obj.stored_name);label=obj.patient_id
        overlays=db.scalars(select(SegmentationResult).where(SegmentationResult.image_id==id)).all()
        overlay_names=[x.overlay_file for x in overlays]
        for x in overlays:db.delete(x)
        db.delete(obj)
    if path is not None:path.unlink(missing_ok=True)
    for name in overlay_names:(IMAGE_DIR/name).unlink(missing_ok=True)
    add_audit(u['username'],'image_delete',label)
    return {'ok':True}

def serialize_surveillance(r):
    return {'id':r.id,'source_type':r.source_type,'source_key':r.source_key,
            'patient_id':r.patient_id,'cohort':r.cohort,'status':r.status,
            'clinical_confirmed':r.clinical_confirmed,'reason':r.reason,
            'next_review':r.next_review,'created_by':r.created_by,
            'created_at':r.created_at,'updated_at':r.updated_at}

@app.get('/api/surveillance')
def watch_list(u=Depends(admin)):
    with SessionLocal() as db:
        items=db.scalars(select(Surveillance).order_by(Surveillance.id.desc())).all()
        return {'total':len(items),'items':[serialize_surveillance(r) for r in items]}

@app.post('/api/surveillance',status_code=201)
def watch_add(body:SurveillanceCreate,u=Depends(admin_write)):
    if body.status=='active' and not body.clinical_confirmed:
        raise HTTPException(422,'La surveillance active nécessite une validation clinique explicite')
    with SessionLocal.begin() as db:
        if db.scalar(select(Surveillance).where(Surveillance.source_type==body.source_type,Surveillance.source_key==body.source_key)):
            raise HTTPException(409,'Ce patient figure déjà dans la surveillance')
        if body.source_type=='saved':
            try:key=int(body.source_key)
            except ValueError:raise HTTPException(422,'Référence de patient enregistré invalide')
            p=db.get(Patient,key)
            if not p:raise HTTPException(404,'Dossier patient introuvable')
            label,cohort=p.patient_id,p.cohort
        else:
            p=next((r for r in REFERENCE if str(r.get('patient_id') or r.get('uid'))==body.source_key),None)
            if not p:raise HTTPException(404,'Patient de référence introuvable')
            label,cohort=body.source_key,p['source_dataset']
        r=Surveillance(source_type=body.source_type,source_key=body.source_key,
                       patient_id=label,cohort=cohort,status=body.status,
                       clinical_confirmed=body.clinical_confirmed,reason=body.reason.strip(),
                       next_review=body.next_review.isoformat() if body.next_review else None,
                       created_by=u['username'])
        db.add(r);db.flush();out=serialize_surveillance(r)
    add_audit(u['username'],'watch_add',label)
    return out

@app.put('/api/surveillance/{id}')
def watch_update(id:int,body:SurveillanceUpdate,u=Depends(admin_write)):
    if body.status=='active' and not body.clinical_confirmed:
        raise HTTPException(422,'La surveillance active nécessite une validation clinique explicite')
    with SessionLocal.begin() as db:
        r=db.get(Surveillance,id)
        if not r:raise HTTPException(404,'Patient non suivi')
        r.status=body.status;r.clinical_confirmed=body.clinical_confirmed
        r.reason=body.reason.strip();r.next_review=body.next_review.isoformat() if body.next_review else None
        r.updated_at=now();db.flush();out=serialize_surveillance(r)
    add_audit(u['username'],'watch_update',out['patient_id'])
    return out

@app.delete('/api/surveillance/{id}')
def watch_delete(id:int,u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        r=db.get(Surveillance,id)
        if not r:raise HTTPException(404,'Patient non suivi')
        label=r.patient_id;db.delete(r)
    add_audit(u['username'],'watch_delete',label)
    return {'ok':True}

@app.post('/api/predict')
def predict(body:PredictInput,u=Depends(admin_write)):
    row=clean_row(body.data)
    return {'predictions':{kind:infer(kind,row) for kind in model_names(body.model)},'warnings':check_data(row)}

@app.post('/api/patients/{id}/predict')
def predict_saved(id:int,model:str='deep_learning',u=Depends(admin_write)):
    with SessionLocal.begin() as db:
        p=db.get(Patient,id)
        if not p:raise HTTPException(404,'Patient introuvable')
        out={kind:infer(kind,demo_inputs(p.data,p.patient_id,p.cohort)) for kind in model_names(model)}
        for kind,res in out.items():db.add(Prediction(patient_id=p.id,model=kind,output=res))
        name=p.patient_id
    add_audit(u['username'],'predict',name)
    return {'predictions':out}

@app.get('/api/patients/{id}/history')
def history(id:int,u=Depends(admin)):
    with SessionLocal() as db:
        p=db.get(Patient,id)
        if not p:raise HTTPException(404,'Patient introuvable')
        preds=db.scalars(select(Prediction).where(Prediction.patient_id==id).order_by(Prediction.id.desc()).limit(30)).all()
        return [{'date':q.created_at,'model':q.model,'result':q.output} for q in preds]

@app.post('/api/import-csv')
async def import_csv(file:UploadFile=File(...),cohort:str|None=None,u=Depends(admin_write)):
    blob=await file.read(20_000_001)
    if len(blob)>20_000_000:raise HTTPException(413,'CSV trop volumineux')
    try:
        text=blob.decode('utf-8-sig');dialect=csv.Sniffer().sniff(text[:8192],delimiters=',;')
        rows=list(csv.DictReader(io.StringIO(text),dialect=dialect))
    except Exception:raise HTTPException(422,'Format CSV incorrect')
    if not 1<=len(rows)<=1500:raise HTTPException(422,'Importer entre 1 et 1 500 lignes')
    existing=set();normalized=[]
    default_cohort=cohort
    for n,row in enumerate(rows,2):
        # Recognize common identifier headers while keeping every original column.
        name=str(next((row.get(k) for k in ('patient_id','uid','id_patient','ID_patient','id','ID','identifiant') if row.get(k)), '')).strip()
        cohort=str(row.get('source_dataset') or default_cohort or '').strip().upper()
        if not name or not cohort or len(name)>140 or len(cohort)>40:
            raise HTTPException(422,f'Ligne {n}: identifiant patient et type de dossier requis (source_dataset ou choix dans l’interface)')
        if name in existing:raise HTTPException(422,f'Ligne {n}: identifiant dupliqué')
        existing.add(name)
        values=clean_row(row);values.update({'source_dataset':cohort,'patient_id':name});normalized.append((name,cohort,values))
    with SessionLocal.begin() as db:
        matches=set(db.scalars(select(Patient.patient_id).where(Patient.patient_id.in_(existing))).all())
        if matches:raise HTTPException(409,'Identifiants déjà enregistrés: '+', '.join(sorted(matches)[:5]))
        db.add_all([Patient(patient_id=n,cohort=c,data=d) for n,c,d in normalized])
    add_audit(u['username'],'import_csv',str(len(rows))+' lignes')
    return {'imported':len(rows)}

