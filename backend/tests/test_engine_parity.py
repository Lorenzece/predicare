import json, math
from pathlib import Path
from app.engine import infer

ROOT=Path(__file__).resolve().parents[1]/'app'

def test_identical_to_original_html_on_632_reference_patients():
    rows=json.loads((ROOT/'reference_patients.json').read_text())
    expected=json.loads((Path(__file__).parent/'baseline_v7.json').read_text())
    assert len(rows)==len(expected)==632
    count=0
    for row,exp in zip(rows,expected):
        for kind in ('xgboost','deep_learning'):
            observed=infer(kind,row);target=exp[kind]
            assert observed['positive']==target['positive']
            assert observed['confidence_status']==target['status']
            assert math.isclose(observed['score'],target['score'],abs_tol=1e-12)
            assert math.isclose(observed['confidence_raw'],target['confidence'],abs_tol=1e-12)
            assert (observed['confidence'] is None)==(target['shown'] is None)
            count+=1
    assert count==1264
