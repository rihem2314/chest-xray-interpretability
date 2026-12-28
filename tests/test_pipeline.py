import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from src.datasets import PneumoniaDataset, SegmentedPneumoniaDataset, RandomBorderMask, make_transform
from src.robustness import occlude
from src.evaluation import metrics
from src.explainability import gradcam
from torchvision.models import resnet18

def test_dataset_and_fallback(tmp_path):
    data=tmp_path/'images'; masks=tmp_path/'masks'
    for p in (data,masks): (p/'NORMAL').mkdir(parents=True)
    Image.fromarray(np.full((32,32),128,np.uint8)).save(data/'NORMAL'/'a.jpeg')
    frame=pd.DataFrame({'Class':['NORMAL'],'Filename':['a.jpeg']})
    mask=np.zeros((512,512),np.uint8)
    Image.fromarray(mask).save(masks/'NORMAL'/'a.png')
    raw=PneumoniaDataset(frame,data,make_transform())[0][0]
    ds=SegmentedPneumoniaDataset(frame,data,masks,make_transform())
    x,y=ds[0]
    assert x.shape==(3,224,224) and y==0 and torch.equal(x,raw)
    mask[:,128:384]=255
    Image.fromarray(mask).save(masks/'NORMAL'/'a.png')
    assert not torch.equal(ds[0][0],raw)

def test_occlusion_and_augmentation():
    x=torch.arange(3*16*16,dtype=torch.float32).reshape(1,3,16,16)
    original=x.clone()
    b,c=occlude(x,2)
    assert torch.equal(x,original) and torch.equal(b[...,2:-2],x[...,2:-2])
    assert torch.equal(c[...,:6],x[...,:6])
    t=RandomBorderMask(p=1,min_width=2,max_width=2)(x[0])
    assert torch.equal(t,b[0])

def test_metrics():
    m=metrics('example',{'y_true':[0,0,1,1],'y_pred':[0,1,1,1],'y_prob':[.1,.6,.7,.9]})
    assert m['Accuracy']==.75 and m['False Positives']==1 and m['False Negatives']==0

def test_gradcam_shape_and_hook_cleanup():
    net=resnet18(weights=None); net.fc=nn.Linear(512,2); net.requires_grad_(False)
    layer=net.layer4[-1]; before=len(layer._forward_hooks)
    cam=gradcam(net,torch.randn(3,64,64),1)
    assert cam.shape==(64,64) and torch.isfinite(cam).all()
    assert cam.min()>=0 and cam.max()<=1
    assert len(layer._forward_hooks)==before
