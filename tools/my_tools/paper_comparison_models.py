"""SUIM comparison adapters. Upstream attribution: total_train/comparisons/README.md."""
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from mmengine.model import BaseModule
from mmseg.registry import MODELS
from mmseg.models.decode_heads.decode_head import BaseDecodeHead


ROOT = Path(__file__).resolve().parents[2]

def run_block(block, x, enabled):
    if enabled and torch.is_grad_enabled():
        return checkpoint(block, x, use_reentrant=False)
    return block(x)

def conv_block(cin, cout, count=2, bn=False):
    layers = []
    for _ in range(count):
        layers.append(nn.Conv2d(cin, cout, 3, padding=1))
        if bn:
            layers.append(nn.BatchNorm2d(cout))
        layers.append(nn.ReLU(inplace=True))
        cin = cout
    return nn.Sequential(*layers)

class PlainUNet(nn.Module):
    """2015 U-Net channels and transposed convolutions, padded for dense full-image labels."""
    def __init__(self, classes=8, with_cp=True):
        super().__init__()
        self.with_cp = with_cp
        self.encoder = nn.ModuleList([conv_block(a, b) for a, b in
                                    [(3,64),(64,128),(128,256),(256,512),(512,1024)]])
        self.up = nn.ModuleList([nn.ConvTranspose2d(a, b, 2, stride=2) for a,b in
                                 [(1024,512),(512,256),(256,128),(128,64)]])
        self.decoder = nn.ModuleList([conv_block(2*c,c) for c in [512,256,128,64]])
        self.final = nn.Conv2d(64, classes, 1)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = run_block(block, x, self.with_cp)
            if i < 4:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            x = run_block(block, torch.cat([skip, x], dim=1), self.with_cp)
        return self.final(x)

class PaperSegNet(nn.Module):
    """VGG16-BN encoder / mirrored decoder with saved max-pooling indices."""
    def __init__(self, classes=8, with_cp=True):
        super().__init__()
        self.with_cp = with_cp
        self.encoder = nn.ModuleList([conv_block(a,b,n,True) for a,b,n in
                                    [(3,64,2),(64,128,2),(128,256,3),(256,512,3),(512,512,3)]])
        self.decoder = nn.ModuleList([
            conv_block(512,512,3,True),
            nn.Sequential(conv_block(512,512,2,True),conv_block(512,256,1,True)),
            nn.Sequential(conv_block(256,256,2,True),conv_block(256,128,1,True)),
            nn.Sequential(conv_block(128,128,1,True),conv_block(128,64,1,True)),
            nn.Sequential(conv_block(64,64,1,True),nn.Conv2d(64,classes,3,padding=1))])

    def forward(self, x):
        sizes, indices = [], []
        for block in self.encoder:
            x = run_block(block, x, self.with_cp)
            sizes.append(x.size())
            x, idx = F.max_pool2d(x, 2, stride=2, return_indices=True)
            indices.append(idx)
        for block, idx, size in zip(self.decoder, reversed(indices), reversed(sizes)):
            x = F.max_unpool2d(x, idx, 2, stride=2, output_size=size)
            x = run_block(block, x, self.with_cp)
        return x

class PaperSUIMNetVGG(nn.Module):
    """PyTorch translation of author's get_model_VGG16 (four VGG pooling stages)."""
    def __init__(self, classes=8, with_cp=True):
        super().__init__()
        self.with_cp = with_cp
        self.encoder = nn.ModuleList([conv_block(a,b,n) for a,b,n in
                                    [(3,64,2),(64,128,2),(128,256,3),(256,512,3)]])
        self.decoder = nn.ModuleList([nn.Sequential(nn.Upsample(scale_factor=2,mode='nearest'),
            nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.BatchNorm2d(b,momentum=.2,eps=.001))
            for a,b in [(512,512),(768,256),(384,128)]])
        self.final = nn.Conv2d(192,classes,3,padding=1)

    def forward(self, x):
        features=[]
        for block in self.encoder:
            x=F.max_pool2d(run_block(block,x,self.with_cp),2)
            features.append(x)
        for block,skip in zip(self.decoder,reversed(features[:-1])):
            x=torch.cat([run_block(block,x,self.with_cp),skip],1)
        return self.final(F.interpolate(x,scale_factor=2,mode='nearest'))

def vgg_init(network, path):
    state=torch.load(path,map_location='cpu')
    weights=[]
    for key in sorted((k for k in state if k.startswith('features.') and k.endswith('.weight')
                       and state[k].ndim==4),key=lambda k:int(k.split('.')[1])):
        weights.append((state[key],state[key[:-6]+'bias']))
    convs=[m for block in network.encoder for m in block.modules() if isinstance(m,nn.Conv2d)]
    with torch.no_grad():
        for module,(weight,bias) in zip(convs,weights):
            module.weight.copy_(weight)
            module.bias.copy_(bias)
    assert len(convs)<=len(weights)
    return len(convs)*2

def reverse_mit(state, target):
    output={}
    for key in target:
        match=re.match(r'patch_embed(\d+)\.(.*)',key)
        if match:
            source=f'layers.{int(match[1])-1}.0.'+match[2].replace('proj.','projection.')
            output[key]=state[source]
            continue
        match=re.match(r'block(\d+)\.(\d+)\.(.*)',key)
        if match:
            prefix=f'layers.{int(match[1])-1}.1.{match[2]}.'
            tail=match[3]
            if tail.startswith(('attn.q.','attn.kv.')):
                value=state[prefix+'attn.attn.in_proj_'+tail.rsplit('.',1)[-1]]
                split=value.shape[0]//3
                output[key]=value[:split] if tail.startswith('attn.q.') else value[split:]
                continue
            tail=tail.replace('attn.proj.','attn.attn.out_proj.')
            tail=tail.replace('mlp.fc1.','ffn.layers.0.').replace('mlp.dwconv.dwconv.','ffn.layers.1.').replace('mlp.fc2.','ffn.layers.4.')
            value=state[prefix+tail]
            output[key]=value.reshape(target[key].shape)
            continue
        match=re.match(r'norm(\d+)\.(.*)',key)
        if match:
            output[key]=state[f'layers.{int(match[1])-1}.2.{match[2]}']
    return output

@MODELS.register_module()
class PaperWholeNetwork(BaseModule):
    def __init__(self, kind, num_classes=8, pretrained=None, with_cp=True, init_cfg=None):
        super().__init__(init_cfg=init_cfg)
        self.kind=kind
        self.pretrained=pretrained
        self.with_cp=with_cp
        self.loaded_pretrained_tensors=0
        if kind=='unet':
            self.net=PlainUNet(num_classes,with_cp)
        elif kind=='segnet':
            self.net=PaperSegNet(num_classes,with_cp)
        elif kind=='suimnet_vgg':
            self.net=PaperSUIMNetVGG(num_classes,with_cp)
        elif kind=='uissnet':
            from .paper_comparisons.uissnet.UISS_Net import UISS_Net
            self.net=UISS_Net(num_classes=num_classes,pretrained=False)
        elif kind=='uwsegformer':
            from .paper_comparisons.uw_head import PaperUWMAAHead  # noqa: F401
            from .paper_comparisons.uw_backbone import mit_b0_e
            self.net=mit_b0_e()
        else:
            raise ValueError(kind)

    def init_weights(self):
        if self._is_init:
            return
        if self.pretrained:
            path=ROOT/self.pretrained
            if self.kind in ('segnet','suimnet_vgg'):
                self.loaded_pretrained_tensors=vgg_init(self.net,path)
            elif self.kind=='uissnet':
                state=torch.load(path,map_location='cpu')
                result=self.net.resnet.load_state_dict(state,strict=False)
                assert not result.missing_keys, result
                assert set(result.unexpected_keys)<= {'fc.weight','fc.bias'}, result
                self.loaded_pretrained_tensors=len(self.net.resnet.state_dict())
            elif self.kind=='uwsegformer':
                state=torch.load(path,map_location='cpu')
                state=state.get('state_dict',state)
                converted=reverse_mit(state,self.net.state_dict())
                result=self.net.load_state_dict(converted,strict=False)
                assert all(k.startswith('mtc.') for k in result.missing_keys), result
                assert not result.unexpected_keys, result
                self.loaded_pretrained_tensors=len(converted)
        self._is_init=True

    def forward(self,x):
        if self.kind in ('uissnet','uwsegformer'):
            result=run_block(self.net,x,self.with_cp)
        else:
            result=self.net(x)
        return result if isinstance(result,(list,tuple)) else (result,)

@MODELS.register_module()
class PaperLogitsHead(BaseDecodeHead):
    """Expose upstream logits to the standard MMSeg loss/validation pipeline."""
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.conv_seg=nn.Identity()
    def forward(self,inputs):
        return inputs[self.in_index]
