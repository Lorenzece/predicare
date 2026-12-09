
'use strict';
export const GreccarEngine=(()=>{
 const finite=v=>typeof v==='number'&&Number.isFinite(v),sigmoid=z=>z>=0?1/(1+Math.exp(-z)):Math.exp(z)/(1+Math.exp(z));
 const clip=(v,a,b)=>Math.min(b,Math.max(a,v));
 const cohName=r=>String(r.source_dataset||'OTHER').trim().toUpperCase();
 const txKeys=['tx_crt_only','tx_consolidation','tx_induction','tx_other'];
 const txVals=['CRT','CONSOLIDATION','INDUCTION','OTHER'];
 function vec(A,r){const t=txVals.indexOf(String(r.treatment||'').toUpperCase());return A.features.map(k=>{const j=txKeys.indexOf(k);const v=j>=0&&t>=0?(j===t?1:0):r[k];if(v===null||v===undefined||v==='')return NaN;const n=Number(v);return Number.isFinite(n)?n:NaN;});}
 function xgb(x,m){let z=m.bias;for(let tree of m.trees){while(tree.v===undefined){const v=x[tree.f];tree=finite(v)?((Math.fround(v)<Math.fround(tree.t))?tree.y:tree.n):(tree.m?tree.y:tree.n);}z+=tree.v;}return z;}
 function linear(x,lay){return lay.b.map((b,i)=>{let v=b;for(let j=0;j<x.length;j++)v+=lay.W[i][j]*x[j];return v;});}
 const relu=a=>a.map(v=>Math.max(0,v));
 function nn(x,m,coh){const sc=x.map((v,i)=>clip(((finite(v)?v:m.medians[i])-m.means[i])/m.scales[i],-8,8));const miss=x.map(v=>finite(v)?0:1);
 const pre=[...m.preidx.map(i=>sc[i]),...m.preidx.map(i=>miss[i])],post=[...m.postidx.map(i=>sc[i]),...m.postidx.map(i=>miss[i])];
 const f=relu(linear([...relu(linear(pre,m.pre)),...relu(linear(post,m.post))],m.fuse));let z=linear(f,m.base)[0];if(m.heads[coh])z+=m.headWeight*linear(f,m.heads[coh])[0];return z;}
 function margin(A,kind,x,coh){return kind==='xgboost'?xgb(x,A.models[kind]):nn(x,A.models[kind],coh);}
 function threshold(A,kind,coh){return A.thresholds[kind][coh]??A.thresholds[kind].OTHER;}
 // V3 : calcul historique conservé, avec protection contre le repli de la courbe
 // de calibration XGBoost pour les très petites probabilités de pCR.
 // La correction ne change ni les poids du modèle, ni ses seuils, ni les NA utilisés.
 function calibration(A,kind,r,p,monotone=true){
  const cal=A.confidence[kind],x=vec(A,r),ixPost=A.models.deep_learning.postidx;
  const ixPre=A.features.map((f,i)=>({f,i})).filter(o=>!ixPost.includes(o.i)&&!o.f.startsWith('tx_')).map(o=>o.i);
  const miss=x.map(v=>finite(v)?0:1),pr=clip(p,1e-9,1-1e-9);
  const z=clip(Math.log(pr/(1-pr)),-8,8);
  let zSafe=z;
  if(monotone){
   const a=cal.coefficients[0],b=cal.coefficients[1];
   // La dérivée a+2*b*z doit rester positive sur l'intervalle [-8,8].
   // Une projection sur la partie croissante retire l'inversion locale ;
   // s'il existait deux zones inversées, la méthode ne serait pas appliquée silencieusement.
   if(b>0 && a-16*b<0 && a+16*b>=0)zSafe=Math.max(z,-a/(2*b));
   else if(b<0 && a+16*b<0 && a-16*b>=0)zSafe=Math.min(z,-a/(2*b));
   else if(a-16*Math.abs(b)<0 && a+16*Math.abs(b)<0)throw new Error('Calibrateur non monotone sur le domaine entier : correction nécessaire.');
  }
  const feature=[zSafe,zSafe*zSafe,ixPre.reduce((v,i)=>v+miss[i],0)/ixPre.length,
   ixPost.reduce((v,i)=>v+miss[i],0)/ixPost.length,...miss,...['INCAGI','TRIUNITE','MSK','CUI','WU'].map(c=>cohName(r)===c?1:0)];
  if(feature.length!==cal.coefficients.length)throw new Error('Schéma de calibration incompatible.');
  return sigmoid(cal.intercept+feature.reduce((v,f,i)=>v+f*cal.coefficients[i],0));
 }

 // V7 : calibration de la JUSTESSE de décision sur INCAGI (positifs ET négatifs).
 // Apprise à partir de décisions OOF avec 60 patients distincts, évaluées 5 fois
 // sur l'archive et 2 fois avec la validation supplémentaire. Les répétitions
 // sont pondérées pour que chaque patient pèse une fois dans le calibrage.
 // La correction déplace les log-odds de la confiance V5 selon la CLASSE prédite.
 // Coefficients conservateurs : fréquence de décision correcte lissée vers la
 // confiance historique (16 dossiers équivalents), contrôle CV par patient.
 // On préserve le score, le classement et les NA du modèle prédictif.
 // Les masques incomplets inédits et les autres cohortes utilisent V5, car
 // aucune amélioration indépendante n'est démontrée pour ces profils.
 const INCAGI_DECISION_OFFSETS=Object.freeze({
   xgboost: Object.freeze({positive:0.2833151130463293,negative:0.45898366694543435}),
   deep_learning: Object.freeze({positive:0.317713890358544,negative:0.333937365429584})
 });
 const INCAGI_MASK = {"age":false,"sex_male":false,"ct_pre":false,"cn_pre":false,"tumor_size_mm":true,"distance_anal_verge_cm":false,"rectal_lower":true,"rectal_middle":true,"rectal_upper":true,"ecog":true,"tx_crt_only":false,"tx_consolidation":false,"tx_induction":false,"tx_other":false,"crt_capecitabine":false,"crt_5fu":false,"rt_dose_gy":false,"tumor_size_post_mm":true,"tumor_reduction_abs_mm":true,"tumor_reduction_pct":true,"post_tumor_disappearance":false,"endoscopic_relief":true,"recist_score":true,"pdl1_cps":true};
 function correctionApplicable(A,kind,cohort,x){
   if(cohort!=='INCAGI'||!INCAGI_DECISION_OFFSETS[kind])return false;
   return A.features.every((key,i)=>(!Number.isFinite(x[i]))===INCAGI_MASK[key]);
 }
 function infer(A,kind,r){
  const cohort=cohName(r),x=vec(A,r),modelMargin=margin(A,kind,x,cohort);
  const p=sigmoid(modelMargin),t=threshold(A,kind,cohort),positive=p>=t;
  const q=calibration(A,kind,r,p,true),qHistoric=calibration(A,kind,r,p,false);
  const corrected=correctionApplicable(A,kind,cohort,x);
  // Base comparative : version stable précédente, incluant l’ajustement XGBoost INCAGI positif.
  const rawClassConfidence=positive?q:1-q;
  const confidenceV5=corrected&&kind==='xgboost'&&positive?
   sigmoid(Math.log(clip(rawClassConfidence,1e-9,1-1e-9)/clip(1-rawClassConfidence,1e-9,1-1e-9))+0.9244676950099187):rawClassConfidence;
  const offset=corrected?INCAGI_DECISION_OFFSETS[kind][positive?'positive':'negative']:0;
  const confidence=corrected?
   sigmoid(Math.log(clip(confidenceV5,1e-9,1-1e-9)/clip(1-confidenceV5,1e-9,1-1e-9))+offset):confidenceV5;
  return {positive,confidence,confidenceV5,confidenceCorrectionApplied:corrected,
   confidenceSource:corrected?'DIRECT_CORRECTNESS_INCAGI_'+(positive?'POS':'NEG'):'V5_PCR_CALIBREE',
   confidencePcr:q,confidenceHistorique:positive?qHistoric:1-qHistoric,
   missing:x.reduce((n,v)=>n+!finite(v),0),used:x.length,p,t,margin:modelMargin,cohort};
 }
 function drawRand(seed){let a=seed|0;return ()=>{a|=0;a=a+0x6d2b79f5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return ((t^t>>>14)>>>0)/4294967296;};}
 function shap(A,kind,r,n=48){const cohort=cohName(r),x=vec(A,r),txidx=txKeys.map(t=>A.features.indexOf(t)),included=A.features.map((f,i)=>txKeys.includes(f)?-1:i).filter(i=>i>=0),rand=drawRand(87239+x.filter(finite).reduce((a,b)=>a+Math.round(b*100),0));
 included.push(-1); // one *group* for treatment; don't break exclusive one-hot encoding
 const contrib=Array(A.features.length).fill(0),txSlot=txidx[0];let baseline=0;const iterations=Math.min(128,Math.max(10,n));
 const bgT=A.background_treatments,tot=bgT.reduce((a,t)=>a+t.count,0);
 for(let k=0;k<iterations;k++){
  const draw=rand()*tot;let accum=0,pattern=bgT[bgT.length-1].flags;
  for(const row of bgT){accum+=row.count;if(draw<accum){pattern=row.flags;break;}}
  let bg=x.map((v,i)=>{if(txKeys.includes(A.features[i]))return pattern[txidx.indexOf(i)];const ref=A.background[A.features[i]];if(rand()>ref.present)return NaN;return ref.quantiles[Math.floor(rand()*ref.quantiles.length)];});
  let old=margin(A,kind,bg,cohort);baseline+=old;const order=included.slice();for(let j=order.length-1;j>0;j--){const p=Math.floor(rand()*(j+1));[order[j],order[p]]=[order[p],order[j]];}
  for(let j of order){if(j===-1){for(const ix of txidx)bg[ix]=x[ix];}else bg[j]=x[j];const next=margin(A,kind,bg,cohort);contrib[j===-1?txSlot:j]+=next-old;old=next;}
 }
 return {baseline:baseline/iterations,actual:margin(A,kind,x,cohort),contributions:contrib.map(v=>v/iterations),method:'Shapley groupé approximatif par permutations, échelle log-odds'};}
 function csv(text){const s=String(text).replace(/^\uFEFF/,'');const first=s.split(/\r?\n/)[0]||'',delimiter=(first.match(/;/g)||[]).length>(first.match(/,/g)||[]).length?';':',';let rows=[],row=[],cell='',quoted=false;for(let i=0;i<s.length;i++){const ch=s[i];if(ch==='"'){if(quoted&&s[i+1]==='"'){cell+='"';i++;}else quoted=!quoted;}else if(!quoted&&ch===delimiter){row.push(cell);cell='';}else if(!quoted&&(ch==='\n'||ch==='\r')){if(ch==='\r'&&s[i+1]==='\n')i++;row.push(cell);if(row.some(c=>c!==''))rows.push(row);row=[];cell='';}else cell+=ch;}if(quoted)throw Error('Guillemets CSV non fermés.');row.push(cell);if(row.some(c=>c!==''))rows.push(row);if(rows.length<2)throw Error('CSV vide ou sans ligne patient.');let names=rows.shift().map(s=>s.trim());if(names.some(n=>!n))throw Error('En-tête vide dans le CSV.');if(new Set(names).size!==names.length)throw Error('Colonnes en double.');return rows.map((r,i)=>{if(r.length!==names.length)throw Error('Ligne '+(i+2)+' : '+r.length+' colonnes au lieu de '+names.length+'.');return Object.fromEntries(names.map((n,k)=>[n,r[k].trim()]));});}

  // Aucun scénario hypothétique supplémentaire de NA n'est exécuté.
  // Le calibrateur prend exclusivement en compte le masque NA réel du dossier.

  // V4 : information disponible. Aucun malus numérique arbitraire n'est appliqué
  // au calibrateur historique. Si les entrées sont trop lacunaires, on suspend
  // l'interprétation de sa valeur : une probabilité calculable n'est pas une fiabilité.
  const INFORMATION_PROFILE = {"groups":{"age":["age"],"sex":["sex_male"],"ct_pre":["ct_pre"],"cn_pre":["cn_pre"],"tumor_size_pre":["tumor_size_mm"],"distance":["distance_anal_verge_cm"],"location":["rectal_lower","rectal_middle","rectal_upper"],"ecog":["ecog"],"treatment":["tx_crt_only","tx_consolidation","tx_induction","tx_other"],"capecitabine":["crt_capecitabine"],"fu5":["crt_5fu"],"dose":["rt_dose_gy"],"post_geom":["tumor_size_post_mm","tumor_reduction_abs_mm","tumor_reduction_pct"],"disappearance":["post_tumor_disappearance"],"endoscopy":["endoscopic_relief"],"recist":["recist_score"],"pdl1":["pdl1_cps"]},"observedAvailability":{"INCAGI":{"age":1.0,"sex":1.0,"ct_pre":1.0,"cn_pre":1.0,"tumor_size_pre":0.0,"distance":1.0,"location":0.0,"ecog":0.0,"treatment":1.0,"capecitabine":1.0,"fu5":1.0,"dose":1.0,"post_geom":0.0,"disappearance":1.0,"endoscopy":0.0,"recist":0.0,"pdl1":0.0},"TRIUNITE":{"age":1.0,"sex":1.0,"ct_pre":1.0,"cn_pre":1.0,"tumor_size_pre":1.0,"distance":1.0,"location":1.0,"ecog":1.0,"treatment":1.0,"capecitabine":1.0,"fu5":1.0,"dose":1.0,"post_geom":1.0,"disappearance":1.0,"endoscopy":1.0,"recist":1.0,"pdl1":0.8571},"MSK":{"age":1.0,"sex":1.0,"ct_pre":0.7417,"cn_pre":0.9801,"tumor_size_pre":0.9205,"distance":0.9834,"location":0.9901,"ecog":0.0,"treatment":0.9967,"capecitabine":0.8344,"fu5":0.8344,"dose":0.5364,"post_geom":0.0,"disappearance":0.0,"endoscopy":0.0,"recist":0.0,"pdl1":0.0},"CUI":{"age":1.0,"sex":1.0,"ct_pre":1.0,"cn_pre":1.0,"tumor_size_pre":0.0,"distance":0.0,"location":0.0,"ecog":1.0,"treatment":1.0,"capecitabine":0.0,"fu5":0.0,"dose":0.0,"post_geom":0.0,"disappearance":0.0,"endoscopy":0.0,"recist":0.0,"pdl1":0.0},"WU":{"age":1.0,"sex":1.0,"ct_pre":0.9714,"cn_pre":0.9857,"tumor_size_pre":0.0,"distance":0.0,"location":0.8857,"ecog":0.0,"treatment":1.0,"capecitabine":0.9857,"fu5":0.9857,"dose":0.0,"post_geom":0.0,"disappearance":0.0,"endoscopy":0.0,"recist":0.0,"pdl1":0.0}},"deletionSensitivity":{"xgboost":{"INCAGI":{"age":0.023794,"sex":0.012118,"ct_pre":0.057056,"cn_pre":0.00196,"tumor_size_pre":0,"distance":0.006013,"location":0,"ecog":0,"treatment":0.012917,"capecitabine":0.003909,"fu5":0,"dose":0.003049,"post_geom":0,"disappearance":0.057823,"endoscopy":0,"recist":0,"pdl1":0},"TRIUNITE":{"age":0.045464,"sex":0.014856,"ct_pre":0.033612,"cn_pre":0.007918,"tumor_size_pre":0.020308,"distance":0.006936,"location":0.005278,"ecog":0.006664,"treatment":0.064887,"capecitabine":0.004055,"fu5":0,"dose":0.025674,"post_geom":0.076038,"disappearance":0.053835,"endoscopy":0.174292,"recist":0,"pdl1":0.004488},"MSK":{"age":0.008055,"sex":0.018276,"ct_pre":0.077923,"cn_pre":0.012394,"tumor_size_pre":0.039749,"distance":0.008053,"location":0.011205,"ecog":0,"treatment":0.064175,"capecitabine":0.004564,"fu5":0,"dose":0.012106,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0},"CUI":{"age":0.006937,"sex":0.010348,"ct_pre":0.0542,"cn_pre":0.001705,"tumor_size_pre":0,"distance":0,"location":0,"ecog":0.014839,"treatment":0.04026,"capecitabine":0,"fu5":0,"dose":0,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0},"WU":{"age":0.007361,"sex":0.011335,"ct_pre":0.061519,"cn_pre":0.001891,"tumor_size_pre":0,"distance":0,"location":0.041868,"ecog":0,"treatment":0.085693,"capecitabine":0.010456,"fu5":0,"dose":0,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0}},"deep_learning":{"INCAGI":{"age":0.004925,"sex":0.013956,"ct_pre":0.008129,"cn_pre":0.004594,"tumor_size_pre":0,"distance":0.01853,"location":0,"ecog":0,"treatment":0.037105,"capecitabine":0.013914,"fu5":0.014143,"dose":0.01638,"post_geom":0,"disappearance":0.031849,"endoscopy":0,"recist":0,"pdl1":0},"TRIUNITE":{"age":0.00252,"sex":0.006055,"ct_pre":0.00521,"cn_pre":0.005761,"tumor_size_pre":0.020731,"distance":0.007649,"location":0.018998,"ecog":0.007275,"treatment":0.042233,"capecitabine":0.010499,"fu5":0.003002,"dose":0.040305,"post_geom":0.049075,"disappearance":0.03768,"endoscopy":0.042657,"recist":0.065727,"pdl1":0.020156},"MSK":{"age":0.006776,"sex":0.014628,"ct_pre":0.007334,"cn_pre":0.008266,"tumor_size_pre":0.029142,"distance":0.015592,"location":0.035689,"ecog":0,"treatment":0.0294,"capecitabine":0.011625,"fu5":0.018133,"dose":0.018052,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0},"CUI":{"age":0.003536,"sex":0.010389,"ct_pre":0.004521,"cn_pre":0.003047,"tumor_size_pre":0,"distance":0,"location":0,"ecog":0.020651,"treatment":0.040444,"capecitabine":0,"fu5":0,"dose":0,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0},"WU":{"age":0.010288,"sex":0.009237,"ct_pre":0.007829,"cn_pre":0.009963,"tumor_size_pre":0,"distance":0,"location":0.021986,"ecog":0,"treatment":0.035956,"capecitabine":0.010313,"fu5":0.015573,"dose":0,"post_geom":0,"disappearance":0,"endoscopy":0,"recist":0,"pdl1":0}}},"expectedPresenceMin":0.9,"minWeightedCoverage":0.5,"cautionWeightedCoverage":0.7,"minGroupCount":4,"method":"Couverture du profil habituel de la cohorte, pondérée par sensibilité moyenne du modèle au retrait de groupes d'entrées; seuils heuristiques de sécurité (pas une probabilité de justesse)."};
  function sufficiency(A,kind,r){
    const cohort=cohName(r),known=INFORMATION_PROFILE.observedAvailability[cohort];
    const g=INFORMATION_PROFILE.groups, v=vec(A,r);
    const standard=['age','sex','ct_pre','cn_pre','distance','treatment','capecitabine','fu5','dose'];
    const expected=Object.keys(g).filter(k=>known?
      known[k]>=INFORMATION_PROFILE.expectedPresenceMin:standard.includes(k));
    const imp=INFORMATION_PROFILE.deletionSensitivity[kind][cohort]||{};
    const maxImportance=Math.max(1e-10,...expected.map(k=>imp[k]||0));
    const details=expected.map(key=>{
      const values=g[key].map(k=>v[A.features.indexOf(k)]);
      // Un traitement ou une localisation one-hot incomplets ne valent pas
      // une information catégorielle fiable. Pour la géométrie POST, les mesures
      // sont redondantes et comptent pour UN seul groupe.
      const present=(key==='treatment'||key==='location')?
        values.every(finite):values.some(finite);
      const rel=Math.max(0,(imp[key]||0)/maxImportance);
      const weight=1+2*Math.sqrt(rel); // Pondération de priorité, PAS une calibration.
      return {key,present,weight};
    });
    const total=details.reduce((a,d)=>a+d.weight,0),available=details.reduce((a,d)=>a+(d.present?d.weight:0),0);
    const coverage=total>0?available/total:0,count=details.filter(d=>d.present).length;
    // Les quatre groupes POST ci-dessous sont documentés à 100 % dans TRIUNITE.
   // Le test OOF a montré qu'en supprimant TOUT ce bloc, la justesse chutait
   // vers 41-43 %. Dans cette situation, la confiance chiffrée est suspendue,
   // même si la couverture générale reste > 50 %. Aucun malus numérique.
   // Les autres cohortes ne sont pas pénalisées pour leurs NA structurels.
   const postKeys=['post_geom','disappearance','endoscopy','recist'];
   const expectedPost=cohort==='TRIUNITE'?details.filter(d=>postKeys.includes(d.key)):[];
   const postPresent=expectedPost.filter(d=>d.present).length;
   const postMissing=expectedPost.filter(d=>!d.present).map(d=>d.key);
   const postBlockAbsent=cohort==='TRIUNITE'&&expectedPost.length===4&&postPresent===0;
   const postBlockSeverelyPartial=cohort==='TRIUNITE'&&expectedPost.length===4&&postPresent===1;
   const insufficient=count<INFORMATION_PROFILE.minGroupCount||coverage<INFORMATION_PROFILE.minWeightedCoverage||postBlockAbsent;
   const caution=!insufficient&&(coverage<INFORMATION_PROFILE.cautionWeightedCoverage||postBlockSeverelyPartial);
   return {coverage,present:count,expected:details.length,insufficient,caution,
     status:postBlockAbsent?'BLOC_POST_CRITIQUE_ABSENT':insufficient?'INFORMATIONS_INSUFFISANTES':
       postBlockSeverelyPartial?'BLOC_POST_TRES_INCOMPLET':caution?'INFORMATIONS_PARTIELLES':'INFORMATIONS_SUFFISANTES',
     post: {expected:expectedPost.length,present:postPresent,missing:postMissing,blockAbsent:postBlockAbsent,
       severelyPartial:postBlockSeverelyPartial},
     absent:details.filter(d=>!d.present).sort((a,b)=>b.weight-a.weight).map(d=>d.key),
      details,calibrationUsable:!insufficient};
  }

  function assess(A,kind,r){
   const result=infer(A,kind,r),info=sufficiency(A,kind,r),v=vec(A,r),coh=cohName(r),reasons=[],critical={
    INCAGI:['post_tumor_disappearance'],
    TRIUNITE:['endoscopic_relief','post_tumor_disappearance','recist_score','tumor_size_post_mm','tumor_reduction_abs_mm','tumor_reduction_pct']
   }[coh]||[];
   const criticalAbsent=critical.filter(k=>!finite(v[A.features.indexOf(k)]));
   if(!['INCAGI','TRIUNITE','MSK','CUI','WU'].includes(coh))reasons.push('Cohorte externe ou non documentée : seuil de repli et calibration non évalués.');
   if(v.filter((a,i)=>A.features[i].startsWith('tx_')).every(a=>!finite(a)))reasons.push('Traitement non renseigné.');
   if(info.post.blockAbsent)reasons.unshift('BLOC POST ESSENTIEL ABSENT (TRIUNITE) : les groupes géométrie POST, disparition tumorale, endoscopie et RECIST sont tous manquants. La confiance chiffrée est suspendue : une évaluation hors pli a montré un fort effondrement des performances dans ce scénario.');
   else if(info.insufficient)reasons.unshift('INFORMATIONS INSUFFISANTES : la confiance n’est pas interprétable pour ce profil ('+info.present+'/'+info.expected+' groupes habituellement disponibles ; couverture pondérée '+Math.round(info.coverage*100)+' %).');
   else if(info.post.severelyPartial)reasons.push('Bloc POST TRIUNITE très incomplet (un groupe sur quatre disponible). La confiance peut être fragile ; compléter la réévaluation si disponible.');
   else if(info.caution)reasons.push('Informations partielles dans '+coh+' : '+info.present+'/'+info.expected+' groupes usuels présents ('+Math.round(info.coverage*100)+' % de couverture pondérée). La confiance doit être lue avec prudence.');
   if(criticalAbsent.length)reasons.push('Variables habituellement documentées et sensibles manquantes dans '+coh+' : '+criticalAbsent.join(', ')+'.');
   if(kind==='deep_learning'&&['MSK','CUI','WU'].includes(coh))reasons.push('Performance du DL insuffisamment validée pour cette cohorte.');
   return {result,reasons,information:info,confidenceShown:info.insufficient?null:result.confidence,
     confidenceStatus:info.post.blockAbsent?'BLOC_POST_CRITIQUE_ABSENT':info.insufficient?'INFORMATIONS_INSUFFISANTES':
       'EXPLORATOIRE_NON_VALIDEE',
     criticalAbsent,rawScore:result.p,experimentalThreshold:result.t};
  }
 return {infer,vec,margin,shap,csv,assess,calibration,sufficiency};
})();
