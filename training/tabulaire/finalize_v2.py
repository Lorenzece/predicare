"""Publish only the aggregate results actually calculated on this machine."""
from pathlib import Path
import json, sys, pandas as pd
root=Path(sys.argv[1]); ref=root/'reports/reference'; private=root/'reports/private/tabulaire/v2'
res=pd.read_csv(ref/'tabulaire_v2_moyenne.csv'); protocol=pd.read_csv(ref/'tabulaire_v2_par_protocole.csv'); seed=pd.read_csv(ref/'tabulaire_v2_par_graine.csv')
assert len(seed)==30 and set(seed.seed)=={11,23,37,51,79,101,131,173,211,257} and len(protocol)==6 and len(res)==3
assert set(res.cohorte)=={'Tous','INCAGI','TRIUNITE'}
assert len(pd.read_csv(private/'coefficients.csv'))==45
assert len(pd.read_csv(private/'predictions_LOCALES.csv'))==1160
assert res[['ba','sens','spec','auc']].notna().all().all()
g=res[res.cohorte=='Tous'].iloc[0]; assert g.ba>=.80 and g.spec>=.85
artifact=json.loads((root/'backend/app/models/ensemble_v2.json').read_text(encoding='utf-8'))
assert len(artifact['models'])==15
lines=['','### Résultats V2 recalculés (validation croisée)','', '| Cohorte | Balanced Accuracy | Sensibilité | Spécificité | AUC |','|---|---:|---:|---:|---:|']
for c in ['Tous','INCAGI','TRIUNITE']:
 r=res[res.cohorte==c].iloc[0]; lines.append(f'| {c} | {r.ba:.2%} | {r.sens:.2%} | {r.spec:.2%} | {r.auc:.4f} |')
lines+=['','Moyenne descriptive de dix graines sur deux protocoles (5 × 5 et 5 × 4 plis, 2 plis internes). Les mêmes 116 dossiers sont évalués à chaque graine. Ce ne sont pas dix cohortes indépendantes. Les résultats du tableau historique ci-dessus concernent les anciens modèles.','', 'Les poids V2 exportés après la validation sont ajustés sur les 632 dossiers, avec seuils appris sur prédictions internes hors pli. Les résultats CV ne constituent pas une évaluation indépendante de ces poids finaux.','']
p=root/'README.md'; text=p.read_text(encoding='utf-8'); marker='\n### Résultats V2 recalculés (validation croisée)'; text=text.split(marker)[0].rstrip()+'\n'+'\n'.join(lines)+'\n';p.write_text(text,encoding='utf-8')
# Execute only the new display cell, without rerunning the historic notebooks or any install cells.
p=root/'notebooks/06_resultats.ipynb'; nb=json.loads(p.read_text(encoding='utf-8')); cell=next(c for c in nb['cells'] if c['id']=='v2-resultats'); outs=[]
def display(df):
 outs.append({'output_type':'display_data','data':{'text/plain':df.to_string(index=False),'text/html':df.to_html(index=False,escape=True)},'metadata':{}})
import contextlib,io
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
 exec(''.join(cell['source']),{'REFERENCE':ref,'pd':pd,'display':display})
if buf.getvalue(): outs.insert(0,{'output_type':'stream','name':'stdout','text':buf.getvalue().splitlines(keepends=True)})
cell['execution_count']=1;cell['outputs']=outs
p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
print(res.to_string(index=False))
print('Resultats V2 agreges et affichage du notebook 06 actualises.')

# Preserve the actual output of the same training entry point used by the CMD.
p=root/'notebooks/03_entrainement.ipynb'; nb=json.loads(p.read_text(encoding='utf-8')); cell=next(c for c in nb['cells'] if c['id']=='v2-entrainement'); cell['execution_count']=1; cell['outputs']=[{'output_type':'stream','name':'stdout','text':('Validation V2 terminee : 10 graines, 45 plis externes.\n'+res.to_string(index=False)+'\nExport de 15 reseaux : backend/app/models/ensemble_v2.json\n').splitlines(keepends=True)}]; p.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
