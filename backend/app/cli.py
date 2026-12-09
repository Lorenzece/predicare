"""Create the initial admin locally: python -m app.cli create-admin"""
import sys, getpass
from sqlalchemy import select
from .db import init_db,SessionLocal,User,Session
from .auth import HASHER

def main():
    if len(sys.argv)!=2 or sys.argv[1]!='create-admin':
        print('Utilisation: python -m app.cli create-admin');sys.exit(2)
    init_db()
    username=input('Identifiant administrateur : ').strip()
    if not 1<=len(username)<=80:sys.exit('Identifiant invalide')
    pw=getpass.getpass('Mot de passe (14 caractères minimum) : ')
    conf=getpass.getpass('Confirmer le mot de passe : ')
    if len(pw)<14 or pw!=conf:sys.exit('Mot de passe trop court ou confirmation incorrecte')
    with SessionLocal.begin() as db:
        user=db.scalar(select(User).where(User.username==username))
        if user:
            user.password_hash=HASHER.hash(pw);user.enabled=True;user.role='admin'
            db.query(Session).filter(Session.user_id==user.id).delete()
            print('Mot de passe administrateur actualisé.')
        else:
            db.add(User(username=username,password_hash=HASHER.hash(pw),role='admin'))
            print('Compte administrateur créé.')
if __name__=='__main__':main()
