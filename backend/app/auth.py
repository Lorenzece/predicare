"""One admin role today; schema supports roles later. Sessions are revocable HTTP-only cookies."""
from __future__ import annotations
import hashlib, os, secrets, time, hmac
from collections import defaultdict, deque
from fastapi import Cookie, Depends, Header, HTTPException, Request
from argon2 import PasswordHasher, exceptions
from sqlalchemy import select
from .db import SessionLocal, User, Session, Audit

HASHER=PasswordHasher(time_cost=3,memory_cost=65536,parallelism=2)
COOKIE='greccar_session'; SESSION_TTL=8*3600
SECURE_COOKIES=os.getenv('GRECCAR_SECURE_COOKIES','0')=='1'
FAILURES=defaultdict(deque)
def digest(t):return hashlib.sha256(t.encode()).hexdigest()
def check_login_limit(key):
    q=FAILURES[key];cutoff=time.monotonic()-15*60
    while q and q[0]<cutoff:q.popleft()
    if len(q)>=8:raise HTTPException(429,'Trop de tentatives. Réessayez plus tard.')
def reject_login(key):FAILURES[key].append(time.monotonic())
def reset_login(key):FAILURES.pop(key,None)

def authenticate(request:Request, token: str | None=Cookie(None,alias=COOKIE)):
    if not token:raise HTTPException(401,'Connexion requise')
    with SessionLocal() as db:
        session=db.get(Session,digest(token))
        if not session or session.expires<int(time.time()):raise HTTPException(401,'Session expirée')
        user=db.get(User,session.user_id)
        if not user or not user.enabled:raise HTTPException(401,'Accès désactivé')
        request.state.user=user.username
        return {'id':user.id,'username':user.username,'role':user.role,'csrf':session.csrf,'token_hash':session.token_hash}

def admin(user=Depends(authenticate)):
    if user['role']!='admin':raise HTTPException(403,'Permission administrateur requise')
    return user

def admin_write(request:Request,csrf:str|None=Header(None,alias='X-CSRF-Token'),user=Depends(admin)):
    if not csrf or not hmac.compare_digest(csrf,user['csrf']):raise HTTPException(403,'Jeton de requête invalide')
    return user

def set_session(response,user_id):
    token=secrets.token_urlsafe(48);csrf=secrets.token_urlsafe(36)
    with SessionLocal.begin() as db:db.add(Session(token_hash=digest(token),user_id=user_id,csrf=csrf,expires=int(time.time())+SESSION_TTL))
    response.set_cookie(COOKIE,token,httponly=True,secure=SECURE_COOKIES,samesite='strict',max_age=SESSION_TTL,path='/api')
    return csrf

def add_audit(user,action,subject=''):
    with SessionLocal.begin() as db:db.add(Audit(username=user,action=action,subject=str(subject)[:140]))
