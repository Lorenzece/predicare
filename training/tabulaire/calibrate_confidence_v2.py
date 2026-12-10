"""Direct correctness calibration on held-out V2 scores, including simulated omissions.
Only the calibration artefact is exported. All individual scores remain local.
"""
import argparse, sys, importlib.util, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
F=['margin','coverage','extra_coverage','post_coverage','positive','tri','positive_tri']
EX=[['bmi'],['cea_value','cea_high'],['ca199_high'],['obstruction'],['emvi_any'],['crm_pre_pos'],['chemo_cycles']]
POST={'post_geom','disappearance','endoscopy','recist'}
def load(repo,out):
    path=Path(__file__).with_name('train_v2.py'); spec=importlib.util.spec_from_file_location('train',path); t=importlib.util.module_from_spec(spec)
    argv=sys.argv; sys.argv=[str(path),'--archive',str(repo),'--output',str(out),'--mode','prepare','--export',str(out/'unused.json'),'--reports',str(out)]
    try:spec.loader.exec_module(t)
    finally:sys.argv=argv
    return t

def fit(d):
    x=d[F].to_numpy(float); y=d.correct.to_numpy(float); w=1/d.groupby('index')['index'].transform('size').to_numpy();w*=d['index'].nunique()/w.sum()
    def loss(v):
        z=x@v[1:]+v[0]; delta=w*(expit(z)-y)
        return np.sum(w*(np.logaddexp(0,z)-y*z))+2*np.sum(v[1:]**2),np.r_[delta.sum(),x.T@delta+4*v[1:]]
    r=minimize(loss,np.zeros(len(F)+1),jac=True,method='L-BFGS-B',bounds=[(None,None)]+[(0,None)]*4+[(None,None)]*3)
    assert r.success,r.message
    return r.x

def profile(t,repo):
    p=json.loads((repo/'backend/app/information_profile.json').read_text()); fs=t.features+t.EX_PRE; raw=np.column_stack([t.BASE,t.df[t.EX_PRE].to_numpy(dtype=np.float32)]); groups={}
    for c in ('INCAGI','TRIUNITE'):
        known=p['observedAvailability'][c]; keys=[k for k in p['groups'] if known.get(k,0)>=p['expectedPresenceMin']]; imp=p['deletionSensitivity']['deep_learning'][c]; mx=max(1e-10,*[imp.get(k,0) for k in keys])
        groups[c]={'legacy':[dict(key=k,idx=[fs.index(f) for f in p['groups'][k]],weight=1+2*np.sqrt(max(0,imp.get(k,0)/mx)),all=k in ('treatment','location')) for k in keys], 'extra':[dict(key='+'.join(g),idx=[fs.index(f) for f in g],weight=1.,all=False) for g in EX if np.isfinite(raw[t.cohort==c][:,[fs.index(f) for f in g]]).any(axis=1).mean()>=.9]}
    return p,groups,raw

def info(x,c,p,groups):
    def has(g):return bool(np.isfinite(x[g['idx']]).all() if g['all'] else np.isfinite(x[g['idx']]).any())
    gl=groups[c]['legacy']; ge=groups[c]['extra']; pres=[has(g) for g in gl]; w=np.array([g['weight'] for g in gl]); cov=float(w@pres/w.sum()); post=[has(g) for g in gl if g['key'] in POST] if c=='TRIUNITE' else []; pc=float(np.mean(post)) if post else 1.; ec=float(np.mean([has(g) for g in ge])) if ge else 1.
    insuff=sum(pres)<p['minGroupCount'] or cov<p['minWeightedCoverage'] or (c=='TRIUNITE' and not any(post))
    return cov,ec,pc,insuff

def predict(t,train,ids,rs,raw,groups,maskseed):
    xx=[]; ii=[]; kinds=[]
    for i in ids:
        base=raw[i]; gs=[g for g in groups[t.cohort[i]]['legacy']+groups[t.cohort[i]]['extra'] if np.isfinite(base[g['idx']]).any()]; order=np.random.default_rng(maskseed*10000+int(i)).permutation(len(gs))
        for kind,n in [('natural',0),('drop_one',1),('drop_25',max(1,round(len(gs)*.25))),('drop_40',max(1,round(len(gs)*.40)))]:
            x=base.copy()
            for j in order[:n]:x[gs[j]['idx']]=np.nan
            xx.append(x);ii.append(i);kinds.append(kind)
    xx=np.asarray(xx); ii=np.asarray(ii); preds=[]
    for extra,weight in [([],1),([],3),(t.EX_PRE,1)]:
        t.set_design(extra,[])
        for o in t.OFFSETS:
            _,m=t.dl_predict(train,ids,rs+o,weight,export=True); v=xx[:,:len(m['features'])]; miss=~np.isfinite(v); med=np.asarray(m['medians'],np.float32); z=np.clip((np.where(miss,med,v)-np.asarray(m['means'],np.float32))/np.asarray(m['scales'],np.float32),-8,8)
            def lin(x,l):return x@np.asarray(l['W'],np.float32).T+np.asarray(l['b'],np.float32)
            pre,post=m['preidx'],m['postidx']; h1=np.maximum(lin(np.concatenate([z[:,pre],miss[:,pre]],axis=1),m['pre']),0); h2=np.maximum(lin(np.concatenate([z[:,post],miss[:,post]],axis=1),m['post']),0); h=np.maximum(lin(np.concatenate([h1,h2],axis=1),m['fuse']),0); logits=lin(h,m['base']).ravel()
            for c,head in m['heads'].items():
                mask=t.cohort[ii]==c;logits[mask]+=.2*lin(h[mask],head).ravel()
            preds.append(expit(logits).astype(float))
    t.set_design([],[])
    return pd.DataFrame({'index':ii,'kind':kinds,'raw':np.mean(preds,axis=0),'cohorte':t.cohort[ii],'pcr':t.y[ii]}),xx

def adjust(d,x,t,b,lam,th,p,groups):
    c=d.cohorte.to_numpy(); q=d.raw.to_numpy().copy(); tri=c=='TRIUNITE'; q[tri]=expit(logit(np.clip(q[tri],1e-6,1-1e-6))+b-lam*(x[tri,t.features.index('endoscopic_relief')]==0)); threshold=np.array([th[k] for k in c]); pos=q>=threshold; z=np.abs(logit(np.clip(q,1e-6,1-1e-6))-logit(np.clip(threshold,1e-6,1-1e-6))); a=np.array([info(r,k,p,groups) for r,k in zip(x,c)])
    return d.assign(score=q,threshold=threshold,positive=pos.astype(int),correct=(pos==d.pcr.to_numpy()).astype(int),margin=np.minimum(z,8),coverage=a[:,0],extra_coverage=a[:,1],post_coverage=a[:,2],tri=tri.astype(int),positive_tri=(pos&tri).astype(int),insufficient=a[:,3].astype(bool))

def run(repo,out,seed,folds):
    t=load(repo,out); p,groups,raw=profile(t,repo); rows=[]
    for fold,(train,test) in enumerate(StratifiedKFold(n_splits=folds,shuffle=True,random_state=seed).split(t.BASE,t.strata),1):
        inn=[]; xx=[]
        for j,(it,iv) in enumerate(StratifiedKFold(n_splits=2,shuffle=True,random_state=seed*10+fold).split(t.BASE[train],t.strata[train]),1):
            ids=train[iv]; ids=ids[t.targets[ids]];d,x=predict(t,train[it],ids,seed*1000+fold*100+j,raw,groups,seed+1000*fold+j);inn.append(d);xx.append(x)
        d=pd.concat(inn,ignore_index=True); x=np.concatenate(xx); nat=d[d.kind=='natural']; tri=nat.cohorte=='TRIUNITE'; b,lam=t.fit_offset(nat.loc[tri,'raw'].to_numpy(),nat.loc[tri,'index'].to_numpy()); adj=t.offset(nat.raw.to_numpy(),nat['index'].to_numpy(),b,lam); th={c:t.threshold_for_specificity(adj[(nat.cohorte==c)&(nat.pcr==0)],.85) for c in ('INCAGI','TRIUNITE')}; d=adjust(d,x,t,b,lam,th,p,groups); v=fit(d[~d.insufficient]); ids=test[t.targets[test]];d,x=predict(t,train,ids,seed*1000+fold*100+91,raw,groups,seed+2000*fold);d=adjust(d,x,t,b,lam,th,p,groups);d['cv_confidence']=expit(d[F].to_numpy()@v[1:]+v[0]);d['seed']=seed;d['fold']=fold;rows.append(d);pd.concat(rows).to_csv(out/'private.csv',index=False);print(seed,fold,'/',folds,flush=True)
    (out/'groups.json').write_text(json.dumps(groups))

def finalize(inputs,dest):
    from sklearn.metrics import brier_score_loss,log_loss
    d=pd.concat([pd.read_csv(p/'private.csv') for p in inputs],ignore_index=True); valid=d[~d.insufficient].copy(); v=fit(valid); groups=json.loads((inputs[0]/'groups.json').read_text()); metrics=[]
    for name,x in [('natural',valid[valid.kind=='natural']),('masked',valid[valid.kind!='natural']),('all',valid)]:
        metrics.append(dict(scope=name,rows=len(x),patients=int(x['index'].nunique()),accuracy=float(x.correct.mean()),mean_confidence=float(x.cv_confidence.mean()),brier=float(brier_score_loss(x.correct,x.cv_confidence)),log_loss=float(log_loss(x.correct,x.cv_confidence,labels=[0,1]))))
    artifact=dict(version='V2-DIRECT-CORRECTNESS-1',features=F,intercept=float(v[0]),coefficients=v[1:].tolist(),groups=groups,validation=metrics,seeds=sorted(map(int,d.seed.unique())),outer_folds=int(d.groupby(['seed','fold']).ngroups),n_patients=int(d['index'].nunique()),method='Regularized direct correctness; nested OOF and synthetic group omissions. No independent clinical validation.')
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(artifact,indent=2,allow_nan=False));print(json.dumps({k:v for k,v in artifact.items() if k!='groups'},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--repo',type=Path);a.add_argument('--output',type=Path);a.add_argument('--seed',type=int);a.add_argument('--folds',type=int);a.add_argument('--finalize',nargs='+',type=Path);a.add_argument('--export',type=Path);args=a.parse_args()
    if args.finalize:finalize(args.finalize,args.export)
    else:args.output.mkdir(parents=True,exist_ok=True);run(args.repo,args.output,args.seed,args.folds)
