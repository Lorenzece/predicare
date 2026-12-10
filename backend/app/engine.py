"""Port Python du moteur GRECCAR V7 (mêmes poids et règles, sans réentraînement)."""
from __future__ import annotations
import json, math, struct
from functools import lru_cache
from pathlib import Path

BASE = Path(__file__).parent
COHORTS = ('INCAGI', 'TRIUNITE', 'MSK', 'CUI', 'WU')
TX_KEYS = ['tx_crt_only','tx_consolidation','tx_induction','tx_other']
TX_NAMES = ['CRT','CONSOLIDATION','INDUCTION','OTHER']
OFFSETS = {'xgboost': {'positive': .2833151130463293, 'negative': .45898366694543435},
           'deep_learning': {'positive': .317713890358544, 'negative': .333937365429584}}
INCAGI_MASK = {'age':False,'sex_male':False,'ct_pre':False,'cn_pre':False,'tumor_size_mm':True,
 'distance_anal_verge_cm':False,'rectal_lower':True,'rectal_middle':True,'rectal_upper':True,
 'ecog':True,'tx_crt_only':False,'tx_consolidation':False,'tx_induction':False,'tx_other':False,
 'crt_capecitabine':False,'crt_5fu':False,'rt_dose_gy':False,'tumor_size_post_mm':True,
 'tumor_reduction_abs_mm':True,'tumor_reduction_pct':True,'post_tumor_disappearance':False,
 'endoscopic_relief':True,'recist_score':True,'pdl1_cps':True}

@lru_cache(maxsize=1)
def assets():
    return json.loads((BASE/'assets.json').read_text())

@lru_cache(maxsize=1)
def profile():
    return json.loads((BASE/'information_profile.json').read_text())


def sigmoid(z):
    return 1/(1+math.exp(-z)) if z >= 0 else math.exp(z)/(1+math.exp(z))

def clip(x,lo,hi):
    return min(hi,max(lo,x))

def finite(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)

def vector(a,r):
    treatment = str(r.get('treatment') or '').upper()
    treatment_idx = TX_NAMES.index(treatment) if treatment in TX_NAMES else -1
    result=[]
    for k in a['features']:
        if k in TX_KEYS and treatment_idx >= 0:
            v = int(TX_KEYS.index(k) == treatment_idx)
        else:
            v = r.get(k)
        if v is None or v=='':result.append(float('nan'));continue
        try: result.append(float(v))
        except (ValueError, TypeError):result.append(float('nan'))
    return result

def _f32(v):
    return struct.unpack('<f',struct.pack('<f',v))[0]

def xgb(x,m):
    z=m['bias']
    for tree in m['trees']:
        while 'v' not in tree:
            v=x[tree['f']]
            if finite(v):
                tree=tree['y'] if _f32(v)<_f32(tree['t']) else tree['n']
            else: tree=tree['y'] if tree['m'] else tree['n']
        z+=tree['v']
    return z

def linear(x,lay):
    return [b+sum(w*v for w,v in zip(row,x)) for b,row in zip(lay['b'],lay['W'])]

def relu(x):return [max(v,0) for v in x]

def nn(x,m,coh):
    sc=[clip(((v if finite(v) else m['medians'][i])-m['means'][i])/m['scales'][i],-8,8) for i,v in enumerate(x)]
    miss=[0 if finite(v) else 1 for v in x]
    pre=[sc[i] for i in m['preidx']]+[miss[i] for i in m['preidx']]
    post=[sc[i] for i in m['postidx']]+[miss[i] for i in m['postidx']]
    fuse=relu(linear(relu(linear(pre,m['pre']))+relu(linear(post,m['post'])),m['fuse']))
    z=linear(fuse,m['base'])[0]
    if coh in m['heads']: z+=m['headWeight']*linear(fuse,m['heads'][coh])[0]
    return z

def calibration(a,kind,r,p,monotone=True):
    cal=a['confidence'][kind];x=vector(a,r);post=a['models']['deep_learning']['postidx']
    pre=[i for i,f in enumerate(a['features']) if i not in post and not f.startswith('tx_')]
    miss=[0 if finite(v) else 1 for v in x]
    pr=clip(p,1e-9,1-1e-9);z=clip(math.log(pr/(1-pr)),-8,8)
    if monotone:
        c0,c1=cal['coefficients'][:2]
        if c1>0 and c0-16*c1<0 and c0+16*c1>=0:z=max(z,-c0/(2*c1))
        elif c1<0 and c0+16*c1<0 and c0-16*c1>=0:z=min(z,-c0/(2*c1))
        elif c0-16*abs(c1)<0 and c0+16*abs(c1)<0:raise ValueError('Calibrateur non monotone')
    features=[z,z*z,sum(miss[i] for i in pre)/len(pre),sum(miss[i] for i in post)/len(post),*miss,
              *[int(str(r.get('source_dataset') or 'OTHER').strip().upper()==c) for c in COHORTS]]
    if len(features)!=len(cal['coefficients']):raise ValueError('Schéma de calibration incompatible')
    return sigmoid(cal['intercept']+sum(f*c for f,c in zip(features,cal['coefficients'])))

def _sufficiency(a,kind,r):
    coh=str(r.get('source_dataset') or 'OTHER').strip().upper();p=profile();known=p['observedAvailability'].get(coh)
    g=p['groups'];v=vector(a,r)
    standard={'age','sex','ct_pre','cn_pre','distance','treatment','capecitabine','fu5','dose'}
    expected=[k for k in g if (known.get(k,0)>=p['expectedPresenceMin'] if known is not None else k in standard)]
    imp=p['deletionSensitivity'][kind].get(coh,{})
    maximp=max(1e-10,*[imp.get(k,0) for k in expected]);details=[]
    for key in expected:
        values=[v[a['features'].index(k)] for k in g[key]]
        present=all(map(finite,values)) if key in ('treatment','location') else any(map(finite,values))
        rel=max(0,imp.get(key,0)/maximp); weight=1+2*math.sqrt(rel)
        details.append({'key':key,'present':present,'weight':weight})
    total=sum(d['weight'] for d in details); available=sum(d['weight'] for d in details if d['present'])
    coverage=available/total if total else 0;count=sum(d['present'] for d in details)
    post_keys={'post_geom','disappearance','endoscopy','recist'}
    expected_post=[d for d in details if d['key'] in post_keys] if coh=='TRIUNITE' else []
    post_present=sum(d['present'] for d in expected_post)
    post_absent=coh=='TRIUNITE' and len(expected_post)==4 and post_present==0
    severely_partial=coh=='TRIUNITE' and len(expected_post)==4 and post_present==1
    insufficient=count<p['minGroupCount'] or coverage<p['minWeightedCoverage'] or post_absent
    caution=not insufficient and (coverage<p['cautionWeightedCoverage'] or severely_partial)
    status='BLOC_POST_CRITIQUE_ABSENT' if post_absent else 'INFORMATIONS_INSUFFISANTES' if insufficient else 'BLOC_POST_TRES_INCOMPLET' if severely_partial else 'INFORMATIONS_PARTIELLES' if caution else 'INFORMATIONS_SUFFISANTES'
    return {'coverage':coverage,'present':count,'expected':len(details),'insufficient':insufficient,'caution':caution,
            'status':status,'post':{'expected':len(expected_post),'present':post_present,'blockAbsent':post_absent,
            'severelyPartial':severely_partial},'absent':[d['key'] for d in sorted(details,key=lambda d:-d['weight']) if not d['present']]}

def infer_legacy(kind,r):
    a=assets()
    if kind not in ('xgboost','deep_learning'):raise ValueError('Modèle inconnu')
    coh=str(r.get('source_dataset') or 'OTHER').strip().upper();x=vector(a,r)
    margin=xgb(x,a['models'][kind]) if kind=='xgboost' else nn(x,a['models'][kind],coh)
    p=sigmoid(margin);threshold=a['thresholds'][kind].get(coh,a['thresholds'][kind]['OTHER'])
    positive=p>=threshold;q=calibration(a,kind,r,p)
    applicable=coh=='INCAGI' and all((not finite(x[i]))==INCAGI_MASK[key] for i,key in enumerate(a['features']))
    raw=q if positive else 1-q
    if applicable and kind=='xgboost' and positive:
        raw=sigmoid(math.log(clip(raw,1e-9,1-1e-9)/clip(1-raw,1e-9,1-1e-9))+.9244676950099187)
    v5=raw
    if applicable:
        logit=math.log(clip(raw,1e-9,1-1e-9)/clip(1-raw,1e-9,1-1e-9))
        raw=sigmoid(logit+OFFSETS[kind]['positive' if positive else 'negative'])
    info=_sufficiency(a,kind,r)
    return {'model':kind,'decision':'cCR prédite' if positive else 'Non-cCR prédite',
            'positive':positive,'confidence':None if info['insufficient'] else raw,
            'confidence_raw':raw,'confidence_v5':v5,'score':p,'threshold':threshold,
            'confidence_status':info['status'],'information':info,
            'calibration_source':'DIRECT_CORRECTNESS_INCAGI' if applicable else 'V5_PCR_CALIBREE',
            'cohort':coh,'missing':sum(not finite(v) for v in x)}


def infer(kind,r):
    # V2 only for the two evaluated cohorts. Outside this scope retain the
    # historical implementation, with its original limitations.
    coh=str(r.get('source_dataset') or 'OTHER').strip().upper()
    if kind=='deep_learning' and coh in ('INCAGI','TRIUNITE'):
        from .ensemble_v2 import infer as infer_v2
        a=assets()
        return infer_v2(a,r,coh,vector(a,r),_sufficiency(a,kind,r))
    result=infer_legacy(kind,r)
    result['model_version']='GRECCAR-V7-632'
    return result
