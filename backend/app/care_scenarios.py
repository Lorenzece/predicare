"""One-time, opt-out local presentation scenarios for patient care pathways.

Never changes reference patient clinical data or links unmatched IRM images to
clinical records. Scenario provenance is kept in created_by, without repeating
presentation labels inside every clinical event shown on screen.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from sqlalchemy import select
from .db import BootstrapState, CareTask, ClinicalDecision, Patient, SessionLocal, now

SCENARIO_SOURCE = 'scenario_seed'
SCENARIO_STATE_KEY = 'care_scenarios_v93_seeded_once'
COHORTS = ('MSK', 'CUI', 'INCAGI', 'TRIUNITE', 'WU')

# Dates are relative to installation and are retained afterwards in SQLite.
# Notes describe workflow, never examinations, diagnoses, or treatment outcomes.
CLINICAL_PATH = (
    ('diagnostic', 'consultation', 'Consultation initiale', -52, 'realise',
     'Recueil des éléments du dossier et préparation du parcours thérapeutique.'),
    ('traitement', 'traitement', 'Consultation de suivi thérapeutique', -21, 'realise',
     'Point de suivi du traitement et coordination des prochaines étapes.'),
    ('reevaluation', 'irm', 'IRM de réévaluation', 8, 'a_faire',
     'Examen de réévaluation à programmer. Compte rendu attendu.'),
    ('surveillance', 'consultation', 'Consultation de suivi', 30, 'a_faire',
     'Bilan clinique à planifier après la réévaluation.'),
)
IMAGING_PATH = (
    ('diagnostic', 'irm', 'IRM de référence', -42, 'realise',
     'Examen enregistré au dossier d’imagerie.'),
    ('reevaluation', 'autre', 'Relecture radiologique', -17, 'realise',
     'Revue des séquences disponibles au dossier.'),
    ('reevaluation', 'rcp', 'Discussion du dossier en RCP', 9, 'a_faire',
     'Présentation de l’imagerie à inscrire à l’ordre du jour.'),
    ('surveillance', 'irm', 'IRM de contrôle', 28, 'a_faire',
     'Examens complémentaires à coordonner si indiqués.'),
)
NOTES_BY_TITLE = {title: note for template in (CLINICAL_PATH, IMAGING_PATH)
                  for _, _, title, _, _, note in template}


def _upgrade_legacy(db):
    """Clean only pre-existing scenario entries, never clinician-authored events."""
    old_tasks = db.scalars(select(CareTask).where(CareTask.created_by == 'demo_generator')).all()
    for task in old_tasks:
        task.title = task.title.replace(' (démonstration)', '')
        task.notes = NOTES_BY_TITLE.get(task.title, 'Étape de suivi à vérifier lors de la consultation.')
        task.created_by = SCENARIO_SOURCE
    old_decisions = db.scalars(select(ClinicalDecision).where(
        ClinicalDecision.created_by == 'demo_generator')).all()
    for decision in old_decisions:
        decision.physician = 'À attribuer'
        decision.reason = 'Orientation à discuter en réunion de concertation pluridisciplinaire.'
        decision.clinical_confirmed = False
        decision.created_by = SCENARIO_SOURCE
    return len(old_tasks), len(old_decisions)


def _targets(reference, db):
    selected = []
    for cohort in COHORTS:
        candidates = [row for row in reference if row.get('source_dataset') == cohort]
        for row in candidates[:5]:
            identifier = str(row.get('patient_id') or row.get('uid') or '')
            if identifier:
                selected.append(('reference', identifier, cohort, identifier))
    imaging = db.scalars(select(Patient).where(
        Patient.cohort.in_(['EXTERNE', 'IRM'])).order_by(Patient.id)).all()
    image_only = [p for p in imaging if (p.data or {}).get('imaging_case_only')]
    for patient in (image_only or imaging)[:5]:
        selected.append(('saved', str(patient.id), 'IRM', patient.patient_id))
    return selected


def ensure_care_scenarios(reference):
    """Seed once at app startup, including a V9.2 persistent volume upgrade.

    Atomic and restart-safe. BootstrapState prevents re-creation after deletions.
    """
    with SessionLocal.begin() as db:
        if db.get(BootstrapState, SCENARIO_STATE_KEY):
            return {'created': 0, 'already_initialized': True}
        _upgrade_legacy(db)
        today = date.today()
        created = 0
        for source_type, source_key, cohort, patient_id in _targets(reference, db):
            existing = db.scalars(select(CareTask).where(
                CareTask.source_type == source_type,
                CareTask.source_key == source_key)).all()
            existing_titles = {task.title for task in existing}
            template = IMAGING_PATH if cohort == 'IRM' else CLINICAL_PATH
            # Small, reproducible variation of appointment dates across patients.
            stagger = (sum(ord(char) for char in patient_id) % 9) - 4
            for stage, kind, title, offset, status, note in template:
                if title in existing_titles:
                    continue
                due = today + timedelta(days=offset + stagger)
                observed = (datetime.combine(due, datetime.min.time(),
                             tzinfo=timezone.utc).isoformat(timespec='seconds')
                            if offset < 0 else now())
                db.add(CareTask(source_type=source_type, source_key=source_key,
                    patient_id=patient_id, cohort=cohort,
                    stage=stage, task_type=kind, title=title, due_date=due.isoformat(),
                    status=status, notes=note, created_by=SCENARIO_SOURCE,
                    created_at=observed, updated_at=now()))
                created += 1
            if cohort != 'IRM':
                prior = db.scalar(select(ClinicalDecision.id).where(
                    ClinicalDecision.source_type == source_type,
                    ClinicalDecision.source_key == source_key,
                    ClinicalDecision.created_by == SCENARIO_SOURCE))
                if not prior:
                    db.add(ClinicalDecision(source_type=source_type, source_key=source_key,
                        patient_id=patient_id, watch_status='a_evaluer',
                        model_agreement='indetermine', clinical_confirmed=False,
                        physician='À attribuer',
                        reason='Orientation à discuter en réunion de concertation pluridisciplinaire.',
                        decision_date=today.isoformat(), created_by=SCENARIO_SOURCE))
        db.add(BootstrapState(key=SCENARIO_STATE_KEY))
        return {'created': created, 'already_initialized': False}
