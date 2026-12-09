"""SQLite persistence: authenticated users, sessions, patient records and audit events."""
import os
from pathlib import Path
from datetime import datetime, timezone
from sqlalchemy import create_engine, String, Integer, Boolean, JSON, ForeignKey, Text, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATA_DIR=Path(os.getenv('GRECCAR_DATA_DIR',str(Path(__file__).parents[1]/'data'))).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)
engine=create_engine('sqlite:///'+str(DATA_DIR/'greccar.db'),connect_args={'check_same_thread':False},pool_pre_ping=True)
SessionLocal=sessionmaker(bind=engine,expire_on_commit=False)
def now():return datetime.now(timezone.utc).isoformat(timespec='seconds')
class Base(DeclarativeBase):pass
class BootstrapState(Base):
    """Tracks one-time installation imports so deleting an image dossier stays deleted."""
    __tablename__='bootstrap_state'
    key:Mapped[str]=mapped_column(String(120),primary_key=True)
    created_at:Mapped[str]=mapped_column(String(40),default=now)

class User(Base):
    __tablename__='users'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    username:Mapped[str]=mapped_column(String(80),unique=True,index=True)
    password_hash:Mapped[str]=mapped_column(String(500))
    role:Mapped[str]=mapped_column(String(30),default='admin')
    enabled:Mapped[bool]=mapped_column(Boolean,default=True)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
class Session(Base):
    __tablename__='sessions'
    token_hash:Mapped[str]=mapped_column(String(64),primary_key=True)
    user_id:Mapped[int]=mapped_column(ForeignKey('users.id',ondelete='CASCADE'))
    csrf:Mapped[str]=mapped_column(String(100))
    expires:Mapped[int]=mapped_column(Integer)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
class Patient(Base):
    __tablename__='patients'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    patient_id:Mapped[str]=mapped_column(String(140),unique=True,index=True)
    cohort:Mapped[str]=mapped_column(String(40),index=True)
    data:Mapped[dict]=mapped_column(JSON,default=dict)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    updated_at:Mapped[str]=mapped_column(String(40),default=now)
class Prediction(Base):
    __tablename__='predictions'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    patient_id:Mapped[int]=mapped_column(ForeignKey('patients.id',ondelete='CASCADE'),index=True)
    model:Mapped[str]=mapped_column(String(30))
    output:Mapped[dict]=mapped_column(JSON)
    created_at:Mapped[str]=mapped_column(String(40),default=now)
class Surveillance(Base):
    """Manual clinical tracking. Unrelated to the automatic prediction class."""
    __tablename__='surveillance'
    __table_args__=(UniqueConstraint('source_type','source_key',name='uq_watch_patient'),)
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    source_type:Mapped[str]=mapped_column(String(15))  # reference | saved
    source_key:Mapped[str]=mapped_column(String(140))
    patient_id:Mapped[str]=mapped_column(String(140))
    cohort:Mapped[str]=mapped_column(String(40))
    status:Mapped[str]=mapped_column(String(25),default='a_evaluer')
    clinical_confirmed:Mapped[bool]=mapped_column(Boolean,default=False)
    reason:Mapped[str]=mapped_column(Text,default='')
    next_review:Mapped[str|None]=mapped_column(String(10),nullable=True)
    created_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    updated_at:Mapped[str]=mapped_column(String(40),default=now)

class CareTask(Base):
    """Actions planifiées pendant TOUTES les étapes du parcours, indépendantes du suivi Watch & Wait."""
    __tablename__='care_tasks'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    source_type:Mapped[str]=mapped_column(String(15))
    source_key:Mapped[str]=mapped_column(String(140))
    patient_id:Mapped[str]=mapped_column(String(140))
    cohort:Mapped[str]=mapped_column(String(40))
    stage:Mapped[str]=mapped_column(String(35),default='diagnostic')
    task_type:Mapped[str]=mapped_column(String(35),default='autre')
    title:Mapped[str]=mapped_column(String(200))
    due_date:Mapped[str|None]=mapped_column(String(10),nullable=True)
    status:Mapped[str]=mapped_column(String(20),default='a_faire')
    notes:Mapped[str]=mapped_column(Text,default='')
    created_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)
    updated_at:Mapped[str]=mapped_column(String(40),default=now)

class ImagingStudy(Base):
    __tablename__='imaging_studies'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    source_type:Mapped[str]=mapped_column(String(15))
    source_key:Mapped[str]=mapped_column(String(140))
    patient_id:Mapped[str]=mapped_column(String(140))
    cohort:Mapped[str]=mapped_column(String(40))
    original_name:Mapped[str]=mapped_column(String(200))
    stored_name:Mapped[str]=mapped_column(String(80),unique=True)
    kind:Mapped[str]=mapped_column(String(15))
    metadata_json:Mapped[dict]=mapped_column(JSON,default=dict)
    created_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)

class PredictionRun(Base):
    """Immutable patient-specific analysis, snapshots and model version."""
    __tablename__='prediction_runs'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    source_type:Mapped[str]=mapped_column(String(15))
    source_key:Mapped[str]=mapped_column(String(140))
    patient_id:Mapped[str]=mapped_column(String(140))
    cohort:Mapped[str]=mapped_column(String(40))
    inputs:Mapped[dict]=mapped_column(JSON)
    results:Mapped[dict]=mapped_column(JSON)
    model_version:Mapped[str]=mapped_column(String(80),default='GRECCAR-V7-632')
    created_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)

class ClinicalDecision(Base):
    __tablename__='clinical_decisions'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    source_type:Mapped[str]=mapped_column(String(15))
    source_key:Mapped[str]=mapped_column(String(140))
    patient_id:Mapped[str]=mapped_column(String(140))
    watch_status:Mapped[str]=mapped_column(String(30))
    model_agreement:Mapped[str]=mapped_column(String(15))
    clinical_confirmed:Mapped[bool]=mapped_column(Boolean,default=False)
    physician:Mapped[str]=mapped_column(String(160),default='')
    reason:Mapped[str]=mapped_column(Text,default='')
    decision_date:Mapped[str]=mapped_column(String(10))
    created_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)

class SegmentationResult(Base):
    __tablename__='segmentation_results'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    image_id:Mapped[int]=mapped_column(ForeignKey('imaging_studies.id',ondelete='CASCADE'),index=True)
    overlay_file:Mapped[str]=mapped_column(String(100))
    metrics:Mapped[dict]=mapped_column(JSON)
    sequence:Mapped[str]=mapped_column(String(60))
    performed_by:Mapped[str]=mapped_column(String(80))
    created_at:Mapped[str]=mapped_column(String(40),default=now)

class Audit(Base):
    __tablename__='audit'
    id:Mapped[int]=mapped_column(Integer,primary_key=True)
    username:Mapped[str]=mapped_column(String(80))
    action:Mapped[str]=mapped_column(String(80))
    subject:Mapped[str]=mapped_column(String(140),default='')
    created_at:Mapped[str]=mapped_column(String(40),default=now)

def init_db():
    Base.metadata.create_all(engine)
