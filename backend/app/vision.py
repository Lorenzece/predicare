"""RECTA-SEG E4, faithful inference from original RECTA code.
Outputs research masks only, NOT staging, pCR, cCR or clinical biomarkers.
T2 sagittal single PNG/JPEG slices only. CPU mode by default.
"""
from functools import lru_cache
from pathlib import Path
import io,json
import numpy as np
from PIL import Image
ROOT=Path(__file__).parent/'models'/'e4_seg'
@lru_cache(maxsize=1)
def load_model():
    try:
        import torch
        from monai.networks.nets import UNet
    except ImportError as exc:
        raise RuntimeError('Module de segmentation indisponible : installer PyTorch CPU et MONAI (requirements-vision.txt).') from exc
    cfg=json.loads((ROOT/'config.json').read_text())
    model=UNet(spatial_dims=2,in_channels=1,out_channels=3,channels=(16,32,64,128,256),strides=(2,2,2,2),num_res_units=2,norm='INSTANCE',dropout=0.05)
    saved=torch.load(ROOT/'best_model.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(saved['model_state'],strict=True)
    model.eval()
    return model,cfg

def segment(path):
    import torch
    import torch.nn.functional as F
    model,cfg=load_model()
    with Image.open(path) as im: source=im.convert('L');width,height=source.size
    if max(width,height)>4096:raise ValueError('Taille de l’image trop importante')
    size=int(cfg['image_size'])
    resized=np.asarray(source.resize((size,size),Image.Resampling.BILINEAR),dtype=np.float32)/255.0
    tensor=torch.from_numpy((resized-cfg['train_mean'])/cfg['train_std']).float()[None,None]
    with torch.inference_mode():
        logits=model(tensor)
        logits=F.interpolate(logits,size=(height,width),mode='bilinear',align_corners=False)
        probabilities=torch.softmax(logits,dim=1)[0].numpy()
    labels=probabilities.argmax(axis=0).astype(np.uint8)
    # Semi-transparent mask, original image remains visible below in UI.
    overlay=np.zeros((height,width,4),dtype=np.uint8)
    overlay[labels==1]=[32,201,151,110]
    overlay[labels==2]=[255,145,48,165]
    buf=io.BytesIO();Image.fromarray(overlay,'RGBA').save(buf,format='PNG')
    rectum=int((labels==1).sum());tumor=int((labels==2).sum())
    qc=rectum>0.002*width*height
    metrics={'rectum_area_px':rectum,'tumour_area_px':tumor,
             'tumour_fraction_of_segmented_regions':round(tumor/(rectum+tumor),4) if rectum+tumor else None,
             'image_size':[width,height], 'qc_passed':qc,
             'qc_reason':None if qc else 'Région rectale insuffisamment détectée : segmentation à vérifier.',
             'model':'RECTA-SEG E4','model_kind':'2D_UNet_T2_sagittal',
             'clinically_validated_for_post':False,
             'clinical_fields_autofilled':[],
             'interpretation':'Segmentation exploratoire 2D. Surfaces en pixels seulement, pas de cT/cN ni prédiction de réponse.'}
    return buf.getvalue(),metrics
