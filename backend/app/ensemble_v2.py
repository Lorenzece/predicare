"""Experimental pCR ensemble. Exported JSON weights, no clinical calibration claim."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

VERSION='PREDICARE-V2-15-LOGIT'
COHORTS=('INCAGI','TRIUNITE')
EXTRA=['bmi','cea_value','cea_high','ca199_high','obstruction','emvi_any','crm_pre_pos','chemo_cycles']
TX=['tx_crt_only','tx_consolidation','tx_induction','tx_other']
PATH=Path(__file__).parent/'models'/'ensemble_v2.json'

@lru_cache(maxsize=1)
def model():
    a=json.loads(PATH.read_text(encoding='utf-8'))
    if a['version']!=VERSION or len(a['models'])!=15 or len(a['features'])!=32:
        raise ValueError('Artefact V2 incompatible')
    if a['logit_penalty']<0 or not all(0<=a['thresholds'][c]<=1 for c in COHORTS):
        raise ValueError('Calibrage V2 incompatible')
    for m in a['models']:
        m['_indices']=[a['features'].index(f) for f in m['features']]
        for k in ('medians','means','scales'):m[k]=np.asarray(m[k],dtype=np.float32)
        for layer in [m['pre'],m['post'],m['fuse'],m['base'],*m['heads'].values()]:
            layer['W']=np.asarray(layer['W'],dtype=np.float32);layer['b']=np.asarray(layer['b'],dtype=np.float32)
    return a

def number(v):
    try:
        if isinstance(v,bool):return np.nan
        v=float(v);return v if np.isfinite(v) else np.nan
    except (ValueError,TypeError,OverflowError):return np.nan

def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-80,80)))

def score_batch(x,cohort,correct=True):
    a=model();x=np.atleast_2d(np.asarray(x,dtype=np.float32));pred=[]
    def lin(v,l):return v@l['W'].T+l['b']
    for m in a['models']:
        raw=x[:,m['_indices']];miss=~np.isfinite(raw)
        z=np.clip((np.where(miss,m['medians'],raw)-m['means'])/m['scales'],-8,8)
        i,j=m['preidx'],m['postidx']
        pre=np.maximum(lin(np.concatenate((z[:,i],miss[:,i]),axis=1),m['pre']),0)
        post=np.maximum(lin(np.concatenate((z[:,j],miss[:,j]),axis=1),m['post']),0)
        h=np.maximum(lin(np.concatenate((pre,post),axis=1),m['fuse']),0)
        logits=lin(h,m['base']).ravel()
        if cohort in m['heads']:logits+=m['headWeight']*lin(h,m['heads'][cohort]).ravel()
        pred.append(sigmoid(logits).astype(float))
    p=np.mean(pred,axis=0)
    if correct and cohort=='TRIUNITE':
        q=np.clip(p,1e-6,1-1e-6)
        p=sigmoid(np.log(q/(1-q))+a['intercept']-a['logit_penalty']*(x[:,a['features'].index('endoscopic_relief')]==0))
    return p

def explain(x,cohort,legacy_assets,n=48):
    """Approximate grouped permutation Shapley values on corrected log-odds.
    Background is marginal aggregate distributions, not clinical causal effects.
    The treatment one-hot columns are perturbed as a group.
    """
    a=model();fs=a['features'];rng=np.random.default_rng(87239)
    tx=[fs.index(k) for k in TX];groups=[[j] for j in range(len(fs)) if j not in tx]+[tx]
    bg=np.full((n,len(fs)),np.nan,dtype=np.float32)
    for i,f in enumerate(fs):
        if i in tx:continue
        d=a['background'][f]; keep=rng.random(n)<d['present']; bg[keep,i]=rng.choice(d['quantiles'],size=int(keep.sum()))
    patterns=legacy_assets['background_treatments'];w=np.array([t['count'] for t in patterns],dtype=float);w/=w.sum()
    bg[:,tx]=np.asarray([t['flags'] for t in patterns])[rng.choice(len(patterns),size=n,p=w)]
    paths=[];orders=[]
    for row in bg:
        order=rng.permutation(len(groups));orders.append(order);states=[row.copy()]
        for j in order:
            g=groups[j];row[g]=x[g];states.append(row.copy())
        paths.extend(states)
    p=np.clip(score_batch(paths,cohort),1e-6,1-1e-6);v=np.log(p/(1-p)).reshape(n,len(groups)+1)
    contrib=np.zeros(len(fs))
    for order,delta in zip(orders,np.diff(v,axis=1)):
        for j,d in zip(order,delta):contrib[groups[j][0]]+=d/n
    return {'features':fs,'contributions':contrib.tolist(),'baseline':float(v[:,0].mean()),'actual':float(v[:,-1].mean()),'method':'Shapley approxime par permutations; log-odds du score corrige V2'}

def infer(a,r,cohort,base_vector,info):
    m=model();x=np.array([*base_vector,*[number(r.get(k)) for k in EXTRA]],dtype=np.float32)
    p=float(score_batch(x,cohort)[0]);t=m['thresholds'][cohort];positive=p>=t
    # Preserve the existing missing-data abstention gate; the old confidence
    # calibrator is NOT applicable to this new score.
    info=dict(info)
    if cohort=='TRIUNITE' and not np.isfinite(x[m['features'].index('endoscopic_relief')]):
        info['caution']=True
    ex=None if info['insufficient'] else explain(x,cohort,a)
    return {'model':'deep_learning','model_version':VERSION,'decision':'pCR prédite' if positive else 'Non-pCR prédite',
            'positive':bool(positive),'confidence':None,'confidence_raw':None,'confidence_v5':None,
            'score':p,'threshold':t,'score_type':'uncalibrated','confidence_status':info['status'],'information':info,
            'calibration_source':'V2_SCORE_NON_CALIBRE_CLINIQUEMENT','cohort':cohort,'missing':int((~np.isfinite(x)).sum()),'explanation':ex}
