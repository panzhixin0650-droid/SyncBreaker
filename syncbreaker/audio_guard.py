"""Lightweight audio-only guard for public Hallo.
The only optimization inputs are a waveform and frozen speech / audio projection
weights. No portrait, video, diffusion denoiser, or SyncNet is read here.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
from typing import Optional
import math,time,json
import torch
from torch import nn
import torch.nn.functional as F

@dataclass(frozen=True)
class GuardConfig:
    steps:int=100
    mode:str='variance'
    snr_db:float=27.5
    peak_db:float=-30.01
    step_fraction:float=.065
    momentum:float=.55
    power:float=.6
    envelope_floor:float=.28
    ctc_weight:float=0.
    lag:int=0
    orthogonal:bool=False
    kl_tol:float=.02
    def validate(self):
        if not (1<=self.steps<=100 and self.peak_db<=-30 and self.snr_db>0):raise ValueError('invalid audio budget')
        if self.mode not in ('variance','quiet','blank','novel','relu','pre','cosine','silence','decorrelate','energy','hidden','mixed','selective','split'):raise ValueError(self.mode)
        if not(0<=self.envelope_floor<=1 and 0<=self.momentum<1 and 0<=self.power<=1 and self.step_fraction>0):raise ValueError('invalid optimizer settings')

class Projection(nn.Module):
    """Same window and parameter names as Hallo AudioProjModel."""
    def __init__(self):
        super().__init__()
        self.proj1=nn.Linear(5*12*768,512)
        self.proj2=nn.Linear(512,512)
        self.proj3=nn.Linear(512,32*768)
        self.norm=nn.LayerNorm(768)
    def forward(self,z):
        n=z.shape[1]
        idx=(torch.arange(n,device=z.device)[:,None]+torch.arange(-2,3,device=z.device)[None,:]).clamp(0,n-1)
        h1=F.relu(self.proj1(z[:,idx].flatten(2)))
        h2=F.relu(self.proj2(h1))
        tokens=self.norm(self.proj3(h2).unflatten(-1,(32,768)))
        return tokens,h1,h2
def normalize(x):
    return (x-x.mean(-1,keepdim=True))*torch.rsqrt(x.var(-1,keepdim=True,unbiased=False)+1e-7)
def dispersion(x):
    return (x-x.mean(1,keepdim=True)).square().flatten(1).mean(-1)
def unit(x):
    return x/x.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-12)
def envelope(x,floor):
    # 40 ms local power, with a floor so pauses can still carry some signal.
    if floor==1:return torch.ones_like(x)
    s=F.avg_pool1d(F.pad(x.unsqueeze(1).square(),(320,319),mode='reflect'),640,1).squeeze(1).sqrt()
    return floor+(1-floor)*(s/s.quantile(.75,dim=1,keepdim=True).clamp_min(1e-7)).clamp_max(1.)

class Guard:
    def __init__(self,models,device='cuda',projection=None):
        from transformers import Wav2Vec2ForCTC
        self.device=torch.device(device)
        root=Path(models)
        path=root/'wav2vec/wav2vec2-base-960h'
        self.asr=Wav2Vec2ForCTC.from_pretrained(path,local_files_only=True,attn_implementation='eager').to(self.device).eval().requires_grad_(False)
        self.encoder=self.asr.wav2vec2
        self.proj=Projection()
        ck=Path(projection) if projection else root/'hallo/net.pth'
        st=torch.load(str(ck),weights_only=True,map_location='cpu',mmap=True)
        if 'audioproj.proj1.weight' in st:
            st={k[len('audioproj.'):]:v for k,v in st.items() if k.startswith('audioproj.')}
        self.proj.load_state_dict(st,strict=True)
        self.proj.to(self.device).eval().requires_grad_(False)
        self.seed=20261213
    def extract(self,x):
        # Match the public 25 fps encoder. The ASR decoder retains its native frame rate.
        w=self.encoder
        f=w.feature_extractor(normalize(x))
        f=F.interpolate(f,size=math.ceil(x.shape[-1]/640),mode='linear',align_corners=True).transpose(1,2)
        y,_=w.feature_projection(f)
        ys=w.encoder(y,output_hidden_states=True,output_attentions=False,return_dict=True)
        z=torch.stack(ys.hidden_states[1:],dim=2)
        return *self.proj(z),z
    def logits(self,x):
        return self.asr(normalize(x)).logits
    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)
    def metrics(self,x):
        with torch.no_grad():
            tok,h1,h2,z=self.extract(x)
            vals={'var':dispersion(tok),'slope':(tok[:,1:]-tok[:,:-1]).square().flatten(1).mean(1),
                  'activity':h2.square().mean((1,2)),'spread':dispersion(h2),'hidden_spread':dispersion(z)}
            return {k:v.cpu().tolist() for k,v in vals.items()}
    def protect(self,x,config=GuardConfig(),callback=None):
        config.validate()
        self.sync(); tic=time.perf_counter()
        x=torch.as_tensor(x,dtype=torch.float32,device=self.device).detach()
        if x.ndim==1:x=x[None,:]
        if x.ndim!=2 or x.shape[1]<1280 or x.shape[1]%640!=0 or not torch.isfinite(x).all():
            raise ValueError('Expected finite, mono 16 kHz clips with a whole number of 25 fps frames')
        peak=x.abs().amax(1,keepdim=True)
        if (peak<=1e-7).any():raise ValueError('silent signal')
        eps=peak*10**(config.peak_db/20)
        rms=x.square().mean(-1,keepdim=True).sqrt()*10**(-config.snr_db/20)
        env=envelope(x,config.envelope_floor)
        bound=eps*env
        d=torch.zeros_like(x);m=torch.zeros_like(x)
        with torch.no_grad():
            token0,h10,h20,z0=self.extract(x)
            clean_var=dispersion(token0).clamp_min(1e-8)
            if config.mode=='quiet':
                energy=x.unflatten(1,(-1,640)).square().mean(-1)
                idx=energy.argsort(1)[:,:max(1,energy.shape[1]//8)]
                target=token0[torch.arange(x.shape[0],device=x.device)[:,None],idx].mean(1,keepdim=True)
            if config.mode in ('silence','blank'):
                silence,*_=self.extract(torch.zeros_like(x))
                target=silence.mean(1,keepdim=True) if config.mode=='silence' else silence
            if config.ctc_weight>0:
                teacher=(self.logits(x)/2.).softmax(-1)
        hist=[]
        for i in range(config.steps):
            a=(x+d).detach().requires_grad_(True)
            tok,h1,h2,z=self.extract(a)
            v=dispersion(tok)
            loss=v/clean_var
            if config.mode in ('quiet','silence','blank'):
                loss=.25*loss+.75*(tok-target).square().flatten(1).mean(-1)/clean_var
            elif config.mode in ('mixed','selective','split'):
                # Temporal variation of pre-normalization content and of the residual
                # mean value visible even under spatially uniform attention.
                pre=dispersion(h2)/dispersion(h20).clamp_min(1e-8)
                common=dispersion(tok.mean(2))/dispersion(token0.mean(2)).clamp_min(1e-8)
                if config.mode=='mixed':loss=.55*loss+.45*pre
                if config.mode=='selective':loss=.45*loss+.30*pre+.25*common
                if config.mode=='split':loss=.30*loss+.70*common
            elif config.mode=='pre':
                loss=dispersion(h2)/dispersion(h20).clamp_min(1e-8)
            elif config.mode=='relu':
                loss=h2.square().mean((1,2))/h20.square().mean((1,2)).clamp_min(1e-8)
            elif config.mode=='cosine':
                loss=dispersion(F.normalize(h2,dim=-1))/dispersion(F.normalize(h20,dim=-1)).clamp_min(1e-8)
            elif config.mode=='novel':
                loss=loss-.20*(tok-token0).square().flatten(1).mean(-1)/clean_var
            elif config.mode=='decorrelate':
                zc=token0-token0.mean(1,keepdim=True)
                loss=loss+.6*((tok-tok.mean(1,keepdim=True))*zc).flatten(1).mean(1)/clean_var
            elif config.mode=='energy':
                loss=.25*loss+.75*dispersion(h1)/dispersion(h10).clamp_min(1e-8)
            elif config.mode=='hidden':
                loss=.25*loss+.75*dispersion(z)/dispersion(z0).clamp_min(1e-8)
            if config.lag>0:
                k=config.lag
                per=(tok[:,k:]-tok[:,:-k]).square().flatten(2).mean(-1)
                ref=(token0[:,k:]-token0[:,:-k]).square().flatten(2).mean(-1)
                loss=.5*loss+.5*per.mean(1)/ref.mean(1).clamp_min(1e-7)
            grad=torch.autograd.grad(loss.sum(),a)[0]
            with torch.no_grad():g=unit(grad)
            if config.ctc_weight>0:
                kl=F.kl_div((self.logits(a)/2.).log_softmax(-1),teacher,reduction='none').sum(-1).mean(-1)
                kg=unit(torch.autograd.grad(kl.sum(),a)[0])
                weight=(kl.detach()/config.kl_tol).clamp(0,1)[:,None]
                if config.orthogonal:
                    g=g-weight*(g*kg).mean(-1,keepdim=True).clamp_max(0.)*kg
                g=g+config.ctc_weight*kg*weight
            with torch.no_grad():
                m=config.momentum*m+g
                direction=unit(m.sign()*m.abs().clamp_min(1e-15).pow(config.power)*env)
                lr=eps*config.step_fraction*(.10+.90*.5*(1+math.cos(math.pi*i/config.steps)))
                d=(d-lr*direction).clamp(-bound,bound)
                d=d*(rms/d.square().mean(1,keepdim=True).sqrt().clamp_min(1e-12)).clamp_max(1.)
                lim=peak.clamp_min(1.)
                d=(x+d).clamp(-lim,lim)-x
                if i in [0,4,9,19,39,59,79,config.steps-1]:
                    hist.append((i+1,v.detach().clone()))
                if callback is not None:callback(i+1,x+d)
        if not torch.isfinite(d).all():raise ArithmeticError('nonfinite perturbation')
        if not (d.abs().amax(1,keepdim=True)<=eps+1.5e-7).all():raise ArithmeticError('peak budget')
        self.sync(); sec=time.perf_counter()-tic
        return (x+d).detach(),dict(config=asdict(config),seconds=sec,batch_size=len(x),
                                 before_step_var={str(k):val.tolist() for k,val in hist})

