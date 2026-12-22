"""Minimize temporal variance on multiple 25-fps clocks, with an optional 50 Hz speech constraint."""
try:
    from .audio_guard import Guard, dispersion, unit, normalize, envelope
except ImportError:
    from audio_guard import Guard, dispersion, unit, normalize, envelope
from dataclasses import dataclass,asdict
import torch, math, time
import torch.nn.functional as F

@dataclass(frozen=True)
class PhaseConfig:
    steps:int=100
    snr_db:float=31.
    peak_db:float=-30.01
    step_fraction:float=.05
    offsets:tuple=(0,320)
    jitter:int=0
    beta:float=1.
    power:float=.65
    ctc_weight:float=.28
    kl_tol:float=.02
    momentum:float=.60
    floor:float=.28
    loss:str='pre'
    mix:float=.75
    blank:float=0.
    warmup:int=0
    def validate(self):
        if self.steps!=100 or self.snr_db<=0 or self.peak_db>-30 or self.step_fraction<=0:raise ValueError('bad budget')
        if not self.offsets or self.offsets[0]!=0 or any(abs(t)>=640 for t in self.offsets): raise ValueError('expected phase offsets')
        if self.loss not in ['pre','token','mixed','hidden','lag']: raise ValueError('loss')

def offset_copy(x,t):
    if t==0:return x
    if t<0:return F.pad(x[:, -t:],(0,-t))
    return F.pad(x[:, :-t],(t,0))
def windows(x,ts):
    return torch.cat([offset_copy(x,t) for t in ts],0)

def protect_phase(g:Guard,x,cfg:PhaseConfig):
    """Optimization reads only the source wave and the frozen models in g."""
    cfg.validate()
    device=g.device
    x=torch.as_tensor(x,dtype=torch.float32,device=device).detach()
    if x.ndim==1:x=x[None]
    if x.shape[-1]!=51200 or not torch.isfinite(x).all():raise ValueError('Expected 51200 float samples')
    g.sync();start=time.perf_counter()
    peak=x.abs().amax(1,keepdim=True)
    if (peak<1e-6).any():raise ValueError('silent input')
    eps=peak*10**(cfg.peak_db/20)
    radius=x.square().mean(1,keepdim=True).sqrt()*10**(-cfg.snr_db/20)
    env=envelope(x,cfg.floor)
    n=len(x)
    with torch.no_grad():
        p,_,h,z=g.extract(x)
        vp0=dispersion(p).clamp_min(1.e-6)
        vh0=dispersion(h).clamp_min(1.e-6)
        vz0=dispersion(z).clamp_min(1.e-6)
        if cfg.blank:
            _,_,sil,_=g.extract(torch.zeros_like(x[:1]))
            sil=sil.mean(1)
        if cfg.ctc_weight>0:teacher=(g.logits(x)/2.).softmax(-1)
    d=torch.zeros_like(x);m=torch.zeros_like(x)
    rng=torch.Generator('cpu').manual_seed(20261213)
    hist={}
    for i in range(cfg.steps):
        a=(x+d).detach().requires_grad_(True)
        ts=list(cfg.offsets)
        if cfg.jitter:
            # Antithetic coverage of distinct time phases. Always include the uncut waveform.
            ts=[0]+[((t+int(torch.randint(-cfg.jitter,cfg.jitter+1,(1,),generator=rng))+320)%640)-320 for t in ts[1:]]
        views=windows(a,ts)
        p,_,h,z=g.extract(views)
        vp=dispersion(p).reshape(-1,n)/vp0
        vh=dispersion(h).reshape(-1,n)/vh0
        if cfg.loss=='pre':val=vh
        if cfg.loss=='mixed':val=cfg.mix*vh+(1-cfg.mix)*vp
        if cfg.loss=='token':val=vp
        if cfg.loss=='hidden':val=cfg.mix*dispersion(z).reshape(-1,n)/vz0+(1-cfg.mix)*vp
        if cfg.loss=='lag':
            sup=(h[:,2:]-h[:,:-2]).square().flatten(1).mean(1).reshape(-1,n)/vh0
            val=cfg.mix*vh+(1-cfg.mix)*sup
        if cfg.blank:
            tgt=(h.mean(1)-sil).square().mean(-1).reshape(-1,n)/vh0
            val=val+cfg.blank*tgt
        weights=torch.softmax(cfg.beta*val.detach(),dim=0)
        loss=(weights*val).sum()
        grad=unit(torch.autograd.grad(loss,a)[0])
        if cfg.ctc_weight>0 and i>=cfg.warmup:
            kl=F.kl_div((g.logits(a)/2.).log_softmax(-1),teacher,reduction='none').sum(-1).mean(-1)
            guide=unit(torch.autograd.grad(kl.sum(),a)[0])
            alpha=(kl.detach()/cfg.kl_tol).clamp(0,1)[:,None]
            grad=grad+alpha*(cfg.ctc_weight-(grad*guide).mean(-1,keepdim=True).clamp_max(0.))*guide
        with torch.no_grad():
            m=cfg.momentum*m+grad
            direction=unit(m.sign()*m.abs().clamp_min(1e-16).pow(cfg.power)*env)
            lr=eps*cfg.step_fraction*(.1+.90*.5*(1+math.cos(math.pi*i/cfg.steps)))
            d=(d-lr*direction).clamp(-eps*env,eps*env)
            d=d*(radius/d.square().mean(1,keepdim=True).sqrt().clamp_min(1e-12)).clamp_max(1.)
            lim=peak.clamp_min(1.)
            d=(x+d).clamp(-lim,lim)-x
            if i in [0,4,9,19,39,59,79,99]:hist[str(i+1)]=(vp[0]*vp0).tolist()
    g.sync()
    if not torch.isfinite(d).all() or not (d.abs().amax(1,keepdim=True)<=eps+1.5e-7).all():raise ArithmeticError()
    return (x+d).detach(),dict(config=asdict(cfg),seconds=time.perf_counter()-start,batch_size=len(x),before_step_var=hist)

