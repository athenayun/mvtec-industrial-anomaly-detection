import json
from pathlib import Path
import streamlit as st
import torch
from PIL import Image
from baseline import Autoencoder,image_tensor,score_map
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/models'
st.title('Bottle anomaly inspection — baseline')
st.caption('Experimental model for top-view bottle images; not a production quality decision.')
@st.cache_resource
def load():
    cfg=json.loads((OUT/'calibration.json').read_text())
    model=Autoencoder(); model.load_state_dict(torch.load(OUT/'bottle_ae.pt',map_location='cpu',weights_only=True)); model.eval()
    return model,cfg
try: model,cfg=load()
except FileNotFoundError:
    st.error('Run training and evaluation notebooks first.'); st.stop()
f=st.file_uploader('Upload a bottle image',type=['png','jpg','jpeg'])
if f:
    try: x=image_tensor(Image.open(f),cfg['image_size']).unsqueeze(0)
    except Exception: st.error('Unable to read image.'); st.stop()
    with torch.no_grad(): recon=model(x); score,err=score_map(x,recon)
    value=score.item(); threshold=cfg['threshold']
    st.metric('Anomaly score',f'{value:.6f}'); st.write('Threshold:',threshold)
    st.warning('Potential anomaly') if value>threshold else st.success('Normal according to baseline')
    cols=st.columns(3)
    cols[0].image(x[0].permute(1,2,0).numpy(),caption='Input')
    cols[1].image(recon[0].permute(1,2,0).numpy(),caption='Reconstruction')
    cols[2].image((err[0]/cfg['heatmap_max']).clamp(0,1).numpy(),caption='Error map (fixed scale)')
