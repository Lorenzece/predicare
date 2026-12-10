"""Demo-only copies of existing clinical inputs; no training or matching of MRIs."""
from sqlalchemy import select
from .db import SessionLocal, Patient, ImagingStudy, BootstrapState
from .engine import infer, assets
from .ensemble_v2 import EXTRA

BOOTSTRAP_KEY = 'predicare_demo_v1'
NOTE = 'Association IRM-patient fictive'
CASES = (
    ('DEMO-01', (True, True), '103IMG00010.png'),
    ('DEMO-02', (False, False), '113IMG00015.png'),
    ('DEMO-03', (False, True), '123IMG00013.png'),
    ('DEMO-04', None, '133IMG00015.png'),
)

def demo_inputs(row, patient_id, cohort):
    # The display category is distinct from the model's original cohort context.
    result = dict(row, source_dataset=cohort)
    if cohort == 'DEMO' and patient_id in {x[0] for x in CASES}:
        result['source_dataset'] = 'TRIUNITE'
    return result

def seed_demo_cases(reference, library_root, library_files):
    with SessionLocal.begin() as db:
        if db.get(BootstrapState, BOOTSTRAP_KEY):
            return
        # Only copy predictors already used by the models, never outcomes or identifiers.
        keys = set(assets()['features']) | set(EXTRA)
        candidates = {}
        for record in reference:
            if record.get('source_dataset') != 'TRIUNITE':
                continue
            row = {k: record[k] for k in keys if k in record and record[k] is not None}
            row['source_dataset'] = 'TRIUNITE'
            a, b = (infer(kind, row) for kind in ('xgboost', 'deep_learning'))
            if a['information']['insufficient'] or b['information']['insufficient']:
                continue
            group = (a['positive'], b['positive'])
            margin = min(abs(x['score'] - x['threshold']) for x in (a, b))
            candidate = (margin, str(record['patient_id']), row)
            if group not in candidates or candidate[:2] > candidates[group][:2]:
                candidates[group] = candidate
        for name, expected, image in CASES:
            if db.scalar(select(Patient).where(Patient.patient_id == name)):
                raise RuntimeError('Identifiant DEMO deja utilise : ' + name)
            if image not in library_files or not (library_root / image).is_file():
                raise RuntimeError('IRM DEMO absente : ' + image)
            if expected is not None and expected not in candidates:
                raise RuntimeError('Combinaison DEMO indisponible : ' + name)
            values = dict(candidates[expected][2]) if expected is not None else {}
            values.update(source_dataset='DEMO', patient_id=name)
            p = Patient(patient_id=name, cohort='DEMO', data=values)
            db.add(p); db.flush()
            db.add(ImagingStudy(source_type='saved', source_key=str(p.id), patient_id=name,
                cohort='DEMO', original_name=image, stored_name='demo__'+image, kind='png',
                metadata_json={'phase':'INCONNU','origin':'demo','identity_unverified':True,
                    'association_note':NOTE}, created_by='system_demo'))
        db.add(BootstrapState(key=BOOTSTRAP_KEY))
