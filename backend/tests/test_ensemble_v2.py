"""Run with python -m unittest discover -s tests -p test_ensemble_v2.py from backend."""
import json, unittest, csv, math
from pathlib import Path
import numpy as np
from app.engine import assets, vector, infer, infer_legacy
from app.ensemble_v2 import model, score_batch, EXTRA, VERSION, number
ROOT=Path(__file__).resolve().parents[2]
class EnsembleV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((ROOT/'backend/app/reference_patients.json').read_text())
        cls.a=assets()
    def test_export_parity(self):
        path=ROOT/'reports/private/tabulaire/v2/parite_LOCALE.csv'
        if not path.is_file():self.skipTest('Fixture PyTorch locale non redistribuee')
        with path.open() as f:expected=list(csv.DictReader(f))
        self.assertEqual(len(expected),632)
        for c in ('INCAGI','TRIUNITE','MSK','CUI','WU'):
            ids=[i for i,r in enumerate(self.rows) if r['source_dataset']==c]
            x=[[*vector(self.a,self.rows[i]),*[number(self.rows[i].get(k)) for k in EXTRA]] for i in ids]
            for correct,key in ((False,'score_raw'),(True,'score_corrected')):
                q=score_batch(x,c,correct=correct)
                np.testing.assert_allclose(q,[float(expected[i][key]) for i in ids],rtol=1e-5,atol=2e-6)
    def test_inference_and_shap(self):
        self.assertEqual(len(model()['models']),15)
        for c in ('INCAGI','TRIUNITE'):
            r=next(r for r in self.rows if r['source_dataset']==c)
            p=infer('deep_learning',r)
            self.assertEqual(p['model_version'],VERSION);self.assertTrue(0<=p['confidence']<=1)
            self.assertEqual(p['calibration_source'],'V2_DIRECT_CORRECTNESS_1')
            self.assertTrue(0<=p['score']<=1);self.assertEqual(p['positive'],p['score']>=p['threshold'])
            ex=p['explanation'];self.assertIsNotNone(ex);self.assertEqual(len(ex['features']),32)
            self.assertAlmostEqual(sum(ex['contributions']),ex['actual']-ex['baseline'],places=6)
            # Ground truth must not influence predictions.
            q=infer('deep_learning',dict(r,target=1-r['target'],reponse_complete_reelle='changed'))
            self.assertEqual(p['score'],q['score']);self.assertEqual(p['confidence'],q['confidence'])
            old=infer_legacy('xgboost',r);new=infer('xgboost',r);self.assertEqual(old['score'],new['score'])
        r=next(r for r in self.rows if r['source_dataset']=='MSK')
        self.assertEqual(infer('deep_learning',r)['score'],infer_legacy('deep_learning',r)['score'])
    def test_confidence_is_correctness_and_uses_coverage(self):
        from app.ensemble_v2 import calibrated_confidence
        r=next(r for r in self.rows if r['source_dataset']=='TRIUNITE')
        x=np.array([*vector(self.a,r),*[number(r.get(k)) for k in EXTRA]],dtype=float)
        info={'insufficient':False}; low=calibrated_confidence(x,'TRIUNITE',.02,.5,False,info)
        near=calibrated_confidence(x,'TRIUNITE',.48,.5,False,info)
        self.assertGreater(low,near)
        masked=x.copy();masked[model()['features'].index('endoscopic_relief')]=np.nan
        self.assertLessEqual(calibrated_confidence(masked,'TRIUNITE',.02,.5,False,info),low)
        self.assertIsNone(calibrated_confidence(x,'TRIUNITE',.02,.5,False,{'insufficient':True}))
    def test_abstention(self):
        p=infer('deep_learning',{'source_dataset':'TRIUNITE'})
        self.assertTrue(p['information']['insufficient']);self.assertIsNone(p['explanation']);self.assertIsNone(p['confidence'])
