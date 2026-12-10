"""Comparaison EXPLORATOIRE de candidats GRECCAR (sélection par cohorte).
Reproduction des résultats de validation croisée interne (PAS des poids historiques).
La cible est la réponse pathologique complète pCR (PAS guérison à 2 ans).
Ne pas publier le CSV de prédictions patient par patient sans vérification appropriée.
"""
from pathlib import Path
import json, zipfile, math, time
import numpy as np
import pandas as pd
import torch
from torch import nn

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, confusion_matrix

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

START=time.monotonic()
import argparse, hashlib, platform, sys, os
parser=argparse.ArgumentParser(description="Reproduire la revalidation tabulaire de GRECCAR sur 5 folds x 5 seeds")
parser.add_argument('--archive',required=True,help="ZIP GRECCAR V9.4 ou dossier GRECCAR extrait")
parser.add_argument('--output',required=True,help="Dossier ou enregistrer les résultats")
parser.add_argument('--mode', choices=['all','fit','validate','prepare'], default='all')
parser.add_argument('--export', type=Path, required=True, help='JSON du candidat deployable')
parser.add_argument('--reports', type=Path, required=True, help='Dossier des seuls resultats agreges')
parser.add_argument('--no-check-hash', action='store_true',help="Autorise des données différentes de la référence")
args=parser.parse_args()
OUT=Path(args.output); OUT.mkdir(parents=True,exist_ok=True)
ARCHIVE=Path(args.archive)
EXPECTED_PATIENTS_SHA256='b28cb291e50f0e11d879'
EXPECTED_ASSETS_SHA256='56f9fabaeeae2e9be671'
if ARCHIVE.is_dir():
    path_a=ARCHIVE/'backend/app/assets.json'; path_r=ARCHIVE/'backend/app/reference_patients.json'
    if not path_a.is_file():
        paths=list(ARCHIVE.glob('*/backend/app/assets.json'))
        if len(paths)!=1:raise FileNotFoundError('assets.json introuvable ou ambigu')
        path_a=paths[0];path_r=path_a.with_name('reference_patients.json')
    raw_a=path_a.read_bytes().replace(b'\r\n',b'\n');raw_r=path_r.read_bytes().replace(b'\r\n',b'\n')
else:
    with zipfile.ZipFile(ARCHIVE) as z:
        path_a=next((n for n in z.namelist() if n.endswith('/backend/app/assets.json')),None)
        path_r=next((n for n in z.namelist() if n.endswith('/backend/app/reference_patients.json')),None)
        if not path_a or not path_r:raise FileNotFoundError('assets.json ou reference_patients.json manquant dans le ZIP')
        raw_a=z.read(path_a);raw_r=z.read(path_r)
sha_a=hashlib.sha256(raw_a).hexdigest();sha_r=hashlib.sha256(raw_r).hexdigest()
if not args.no_check_hash and (not sha_a.startswith(EXPECTED_ASSETS_SHA256) or not sha_r.startswith(EXPECTED_PATIENTS_SHA256)):
    raise ValueError('Empreintes des données différentes de la référence. Utiliser --no-check-hash si cela est volontaire.')
a=json.loads(raw_a);records=json.loads(raw_r)
import sklearn
metadata={
 'archive':str(ARCHIVE),'patients_sha256':sha_r,'assets_sha256':sha_a,
 'versions':{'python':platform.python_version(),'numpy':np.__version__,
            'pandas':pd.__version__,'torch':torch.__version__,
            'scikit_learn':sklearn.__version__},
 'protocoles':{'5':[11,23,37,51,79],'4':[101,131,173,211,257]}, 'folds_internes_calibration':[2],
 'cible':'pCR', 'population_test':'INCAGI + TRIUNITE, n=116',
 'protocole':'Ensemble 15 (5 standard, 5 pondérés ×3, 5 enrichis prétraitement); correction logit apprise; calibration OOF 2 plis; objectif 85%; aucune validation externe'
}
(OUT/'ENVIRONNEMENT_ET_DONNEES.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
print('Données vérifiées:',len(records),'patients; données',sha_r[:20],'; artefacts',sha_a[:20],flush=True)
features=a['features']
cohort=np.array([str(r['source_dataset']) for r in records]);y=np.array([int(r['target']) for r in records],dtype=int)
X=np.array([[r.get(f) if r.get(f) is not None else np.nan for f in features] for r in records],dtype=np.float32)
assert len(y)==632 and X.shape==(632,24)
strata=np.array([f'{c}|{v}' for c,v in zip(cohort,y)])
assert min(np.unique(strata,return_counts=True)[1])>=5
# XGBoost historical treatment-based threshold buckets; cohort results within test folds.
def protocol_of(r):
    for k,g in [('tx_crt_only','CRT'),('tx_consolidation','CONSOLIDATION'),('tx_induction','INDUCTION')]:
        if r.get(k)==1 or r.get(k)==1.0: return g
    return 'OTHER'
protocol=np.array([protocol_of(r) for r in records]);
PRE0=a['models']['deep_learning']['preidx'];POST0=a['models']['deep_learning']['postidx']
df=pd.DataFrame(records)
BASE=X.copy()
EX_PRE=['bmi','cea_value','cea_high','ca199_high','obstruction','emvi_any','crm_pre_pos','chemo_cycles']
EX_POST=['cea_post']
EX_STAGE=['ct_post','cn_post','t_downstage','n_downstage','mri_stage_regression']
df['log_cea_ratio']=np.log((df.cea_post.clip(lower=0)+0.1)/(df.cea_value.clip(lower=0)+0.1))
def set_design(pre,post):
    global X,PRE,POST
    X=np.column_stack([BASE,df[pre+post].to_numpy(dtype=np.float32)])
    PRE=PRE0+list(range(24,24+len(pre)))
    POST=POST0+list(range(24+len(pre),24+len(pre)+len(post)))
set_design([],[])

class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=nn.Linear(2*len(PRE),16)
        self.post=nn.Linear(2*len(POST),16)
        self.fuse=nn.Linear(32,16)
        self.base=nn.Linear(16,1)
        self.heads=nn.ModuleDict({c:nn.Linear(16,1) for c in ['INCAGI','TRIUNITE']})
        for head in self.heads.values():
            nn.init.zeros_(head.bias)
    def forward(self,x,miss,coh):
        # Equal to exported V9.2 inference pre/post/fuse/head equations.
        pre=torch.relu(self.pre(torch.cat([x[:,PRE],miss[:,PRE]],dim=1)))
        post=torch.relu(self.post(torch.cat([x[:,POST],miss[:,POST]],dim=1)))
        h=torch.relu(self.fuse(torch.cat([pre,post],dim=1)))
        z=self.base(h).flatten()
        for c,head in self.heads.items():
            mask=torch.from_numpy((coh==c).astype(np.float32))
            z=z+0.2*head(h).flatten()*mask
        return z

def dl_predict(train,test,rs,weight=1,hard_weight=1,mask_rate=0.,rank_weight=0.,export=False):
    torch.manual_seed(int(rs));torch.set_num_threads(1)
    d=X[train];ok=np.isfinite(d)
    med=np.array([np.median(d[ok[:,j],j]) if ok[:,j].any() else 0.0 for j in range(X.shape[1])],dtype=np.float32)
    filled=np.where(ok,d,med)
    mean=filled.mean(axis=0);sd=filled.std(axis=0);sd=np.where(sd<1e-6,1.,sd)
    def trans(index):
        x=X[index];nan=~np.isfinite(x)
        vals=np.clip((np.where(nan,med,x)-mean)/sd,-8.,8.)
        return torch.tensor(vals,dtype=torch.float32),torch.tensor(nan,dtype=torch.float32)
    xt,mt=trans(train);xv,mv=trans(test)
    col=features.index('post_tumor_disappearance')
    if mask_rate==1.:
        xt[:,col]=0;mt[:,col]=1;xv[:,col]=0;mv[:,col]=1
    mod=Dual();opt=torch.optim.Adam(mod.parameters(),lr=.001,weight_decay=.0001)
    labels=torch.tensor(y[train],dtype=torch.float32)
    rng=np.random.default_rng(rs)
    mod.train()
    for _ in range(17):
        for batch in np.array_split(rng.permutation(len(train)),math.ceil(len(train)/64)):
            opt.zero_grad()
            xb=xt[batch].clone();mb=mt[batch].clone()
            if 0.<mask_rate<1.:
                drop=torch.rand(len(batch))<mask_rate;xb[drop,col]=0.;mb[drop,col]=1.
            logits=mod(xb,mb,cohort[train][batch]);
            weights=torch.tensor(np.where(np.isin(cohort[train][batch],["INCAGI","TRIUNITE"]),weight,1.),dtype=torch.float32)
            weights=weights*torch.tensor(np.where(hard[train][batch],hard_weight,1.),dtype=torch.float32)
            loss=(nn.functional.binary_cross_entropy_with_logits(logits,labels[batch],reduction="none")*weights).sum()/weights.sum();
            if rank_weight:
                inds=train[batch]; obs=disappearance[inds]; c=cohort[inds]; t=y[inds]
                pairs=(c[:,None]==c[None,:]) & (obs[:,None]==obs[None,:]) & targets[inds,None] & (t[:,None]==1) & (t[None,:]==0)
                pi,pj=np.where(pairs)
                if len(pi):loss=loss+rank_weight*nn.functional.softplus(-(logits[pi]-logits[pj])).mean()
            loss.backward();opt.step()
    mod.eval()
    with torch.no_grad(): scores=torch.sigmoid(mod(xv,mv,cohort[test])).numpy().astype(float)
    if not export: return scores
    def layer(l): return {'W':l.weight.detach().tolist(),'b':l.bias.detach().tolist()}
    model={'features':features+(EX_PRE if X.shape[1]==32 else []), 'medians':med.tolist(), 'means':mean.tolist(), 'scales':sd.tolist(), 'preidx':list(PRE),'postidx':list(POST),'pre':layer(mod.pre),'post':layer(mod.post),'fuse':layer(mod.fuse),'base':layer(mod.base),'heads':{c:layer(h) for c,h in mod.heads.items()},'headWeight':.2}
    return scores,model

disappearance=BASE[:,features.index('post_tumor_disappearance')]
targets=np.isin(cohort,['INCAGI','TRIUNITE'])
hard=targets & (disappearance!=y)
OFFSETS=(0,100000,200000,300000,400000)
MODELS=['DL historique','Ensemble 3 standard','Ensemble mixte 10','Enrichi pre x5','Ensemble mixte enrichi 15']
def predictions(train,test,rs):
    set_design([],[])
    normal=[dl_predict(train,test,rs+o) for o in OFFSETS]
    weighted=[dl_predict(train,test,rs+o,3) for o in OFFSETS]
    set_design(EX_PRE,[])
    enriched=[dl_predict(train,test,rs+o) for o in OFFSETS]
    set_design([],[])
    return dict(zip(MODELS,[normal[0],np.mean(normal[:3],axis=0),np.mean(normal+weighted,axis=0),np.mean(enriched,axis=0),np.mean(normal+weighted+enriched,axis=0)]))
def threshold_for_specificity(neg_scores,goal):
    """Calibrates on negative inner-OOF scores only, never validation labels."""
    x=np.sort(np.asarray(neg_scores,dtype=float))[::-1]
    assert len(x)>0
    allowance=math.floor((1-goal)*len(x)+1e-9)
    if allowance>=len(x):return 0.0
    return float(np.nextafter(x[allowance],np.inf))



from scipy.special import expit, logit
from scipy.optimize import minimize

relief=BASE[:,features.index("endoscopic_relief")]
def fit_offset(p,idx):
    l=logit(np.clip(p,1e-6,1-1e-6)); e=(relief[idx]==0).astype(float); t=y[idx]
    def loss(v):
        z=l+v[0]-v[1]*e
        return np.sum(np.logaddexp(0,z)-t*z)+.5*v[1]**2
    r=minimize(loss,[0.,0.],method='L-BFGS-B',bounds=[(None,None),(0,None)])
    assert r.success,r.message
    return r.x

def offset(p,idx,b,pen):
    z=p.copy(); mask=cohort[idx]=='TRIUNITE';z[mask]=expit(logit(np.clip(z[mask],1e-6,1-1e-6))+b-pen*(relief[idx[mask]]==0));return z

PROTOCOLS={5:[11,23,37,51,79],4:[101,131,173,211,257]}
NAME='Mixte 15 + correction endoscopique apprise'

def inner_scores(train, seed, fold):
    ip=np.full(len(train),np.nan)
    inner=StratifiedKFold(n_splits=2,shuffle=True,random_state=seed*10+fold)
    for j,(it,iv) in enumerate(inner.split(BASE[train],strata[train]),1):
        ip[iv]=predictions(train[it],train[iv],seed*1000+fold*100+j)['Ensemble mixte enrichi 15']
    assert np.isfinite(ip).all()
    return ip

def calibrate(ip,train):
    tri=cohort[train]=='TRIUNITE'; b,lam=fit_offset(ip[tri],train[tri]); adjusted=offset(ip,train,b,lam)
    th={c:threshold_for_specificity(adjusted[(cohort[train]==c)&(y[train]==0)],.85) for c in ['INCAGI','TRIUNITE']}
    return float(b),float(lam),th

def validate():
    rows=[]; coefficients=[]
    for folds,seeds in PROTOCOLS.items():
        for seed in seeds:
            outer=StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed)
            for fold,(train,test) in enumerate(outer.split(BASE,strata),1):
                tp=predictions(train,test,seed*1000+fold*100+91)['Ensemble mixte enrichi 15']
                ip=inner_scores(train,seed,fold); b,lam,th=calibrate(ip,train)
                q=offset(tp,test,b,lam)
                coefficients.append(dict(plis=folds,seed=seed,fold=fold,intercept=b,logit_penalty=lam,**th))
                for k,i in enumerate(test):
                    if targets[i]: rows.append(dict(plis=folds,seed=seed,fold=fold,index=int(i),cohorte=cohort[i],pcr=int(y[i]),score=float(q[k]),pred=int(q[k]>=th[cohort[i]]),hard=bool(hard[i])))
                print(f'Validation {folds} plis / graine {seed} / pli {fold} : lambda={lam:.4f}',flush=True)
    dfp=pd.DataFrame(rows); assert len(dfp)==1160 and len(coefficients)==45
    dfp.to_csv(OUT/'predictions_LOCALES.csv',index=False)
    pd.DataFrame(coefficients).to_csv(OUT/'coefficients.csv',index=False)
    stats=[]
    for (folds,seed),d in dfp.groupby(['plis','seed']):
        for c in ['Tous','INCAGI','TRIUNITE']:
            v=d if c=='Tous' else d[d.cohorte==c]; t=v.pcr; pred=v.pred; ok=t==pred
            sens=pred[t==1].mean(); spec=1-pred[t==0].mean()
            stats.append(dict(plis=folds,seed=seed,modele=NAME,cohorte=c,n=len(v),pcr=int(t.sum()),sens=sens,spec=spec,ba=(sens+spec)/2,auc=roc_auc_score(t,v.score),acc=ok.mean(),hard=ok[v.hard].mean(),easy=ok[~v.hard].mean()))
    stats=pd.DataFrame(stats); args.reports.mkdir(parents=True,exist_ok=True)
    stats.to_csv(args.reports/'tabulaire_v2_par_graine.csv',index=False)
    agg=stats.groupby(['modele','cohorte'],as_index=False).mean(numeric_only=True).drop(columns=['plis','seed'])
    agg.to_csv(args.reports/'tabulaire_v2_moyenne.csv',index=False)
    stats.groupby(['plis','modele','cohorte'],as_index=False).mean(numeric_only=True).drop(columns='seed').to_csv(args.reports/'tabulaire_v2_par_protocole.csv',index=False)
    print(agg.to_string(index=False),flush=True)
    # Fail closed if actual reproduction no longer satisfies global contract.
    g=agg.loc[agg.cohorte=='Tous'].iloc[0]
    if g.ba<.80 or g.spec<.85: raise RuntimeError('Le candidat ne satisfait pas les exigences globales #204; publication interrompue.')
    return agg

def fit():
    # A fixed release seed, not selected from the test performance. The fitted weights
    # are different from the CV folds; all 632 records contribute to the final fit.
    train=np.arange(len(y)); seed=11; fold=1
    ip=inner_scores(train,seed,fold); b,lam,th=calibrate(ip,train)
    models=[]; expected=[]
    for pre,weight in [([],1),([],3),(EX_PRE,1)]:
        set_design(pre,[])
        for o in OFFSETS:
            scores,m=dl_predict(train,train,seed*1000+fold*100+91+o,weight,export=True)
            models.append(m);expected.append(scores)
    set_design([],[])
    raw=np.mean(expected,axis=0); corrected=offset(raw,train,b,lam)
    background={}
    for f in features+EX_PRE:
        values=pd.to_numeric(df[f],errors='coerce').to_numpy(dtype=float); valid=values[np.isfinite(values)]
        background[f]={'present':float(len(valid)/len(values)), 'quantiles':np.quantile(valid,np.linspace(0,1,21)).tolist() if len(valid) else [0.]}
    artifact=dict(background=background,version='PREDICARE-V2-15-LOGIT',features=features+EX_PRE,models=models,thresholds=th,intercept=b,logit_penalty=lam,objective_specificity=.85,training_patients=632,fit_seed=seed,source_patients_sha256=sha_r,source_assets_sha256=sha_a,validation_scope='INCAGI/TRIUNITE uniquement; scores CV et non test independant des poids finaux')
    args.export.parent.mkdir(parents=True,exist_ok=True)
    temp=args.export.with_suffix('.tmp'); temp.write_text(json.dumps(artifact,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8');temp.replace(args.export)
    # Private parity fixture: expected outputs of the actual fitted PyTorch models.
    pd.DataFrame({'index':train,'score_raw':raw,'score_corrected':corrected}).to_csv(OUT/'parite_LOCALE.csv',index=False)
    print(f'Export {args.export}, lambda={lam:.4f}, seuils={th}',flush=True)

if args.mode in ('all','validate'): validate()
if args.mode in ('all','fit'): fit()
print('COMPLETE',flush=True)
