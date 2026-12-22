"""Correct excess temporal variation after vocal separation. The weighting compares
two versions of the same current speech perturbation. It never depends on a person ID,
video, alignment score, or any measurement from the downstream evaluator.
"""
try:
    from .audio_guard import Guard,dispersion,unit,envelope
    from .phase_guard import PhaseConfig
except ImportError:
    from audio_guard import Guard,dispersion,unit,envelope
    from phase_guard import PhaseConfig
import torch
import torch.nn.functional as F
import math,time
from dataclasses import dataclass,asdict

@dataclass(frozen=True)
class Blend:
    native_from:int=50
    rule:str='excess'
    def validate(self):
        assert self.rule in ('excess','average','direct','vocal') and self.native_from==50

def recipe(key):
    return PhaseConfig(offsets=(0,),blank=.085,snr_db=31.,step_fraction=.045),Blend(rule={
        'ratio31':'excess','half31':'average','off31':'direct','on31':'vocal'}[key])

def mix_weight(first,second,rule):
    """The relative loss of suppression attributable to the vocal channel."""
    if rule=='direct':return torch.zeros_like(first)
    if rule=='vocal':return torch.ones_like(first)
    if rule=='average':return torch.full_like(first,.5)
    if rule=='excess':return (1.-first/second.clamp_min(1.e-12)).clamp(0.,1.)
    raise ValueError(rule)

def protect_blend(g:Guard,x,cfg:PhaseConfig,route:Blend,separator,callback=None):
    cfg.validate();route.validate()
    assert cfg.steps==100 and tuple(cfg.offsets)==(0,)and cfg.jitter==0
    assert cfg.loss=='pre' and cfg.ctc_weight>0 and cfg.warmup==0
    assert separator is not None
    x=torch.as_tensor(x,device=g.device,dtype=torch.float32).detach()
    if x.ndim==1:x=x.unsqueeze(0)
    if x.ndim!=2 or x.shape[1]!=51200 or not torch.isfinite(x).all():raise ValueError('Expected mono 16 kHz, 51200 samples.')
    g.sync();tic=time.perf_counter()
    peak=x.abs().amax(1,keepdim=True)
    if (peak<1.e-6).any():raise ValueError('Silent input.')
    eps=peak*10**(cfg.peak_db/20)
    radius=x.square().mean(1,keepdim=True).sqrt()*10**(-cfg.snr_db/20)
    env=envelope(x,cfg.floor)
    def project(u):
        return g.extract(u)[2]
    with torch.no_grad():
        teacher=(g.logits(x)/2.).softmax(-1)
        center=project(torch.zeros_like(x[:1])).mean(1)
        origin=dispersion(project(x)).clamp_min(1.e-6)
        if route.native_from<100:
            native=dispersion(project(separator(x))).clamp_min(1.e-6)
    d=torch.zeros_like(x);m=torch.zeros_like(x);history=[]
    for i in range(cfg.steps):
        a=(x+d).detach().requires_grad_(True)
        post=i>=route.native_from
        def loss_parts(wave,scale):
            q=project(wave)
            var=dispersion(q)
            bias=(q.mean(1)-center).square().mean(-1)
            loss=var/scale+cfg.blank*bias/scale
            g1=unit(torch.autograd.grad(loss.sum(),a)[0])
            return g1,loss.detach(),var.detach(),bias.detach()
        primary,raw,var,bias=loss_parts(a,origin)
        blend=torch.zeros_like(raw)
        base=None
        agreement=None
        if post:
            sensitive,other,pv,pb=loss_parts(separator(a),native)
            blend=mix_weight(raw,other,route.rule)
            base=other.tolist()
            agreement=(primary*sensitive).mean(1).tolist()
            if route.rule=='direct':grad=primary
            elif route.rule=='vocal':grad=sensitive
            else:grad=unit((1.-blend[:,None])*primary+blend[:,None]*sensitive)
        else:
            grad=primary
        kl=F.kl_div((g.logits(a)/2.).log_softmax(-1),teacher,reduction='none').sum(-1).mean(-1)
        guide=unit(torch.autograd.grad(kl.sum(),a)[0])
        alpha=(kl.detach()/cfg.kl_tol).clamp(0,1)[:,None]
        grad=grad+alpha*(cfg.ctc_weight-(grad*guide).mean(-1,keepdim=True).clamp_max(0.))*guide
        with torch.no_grad():
            m=cfg.momentum*m+grad
            direction=m.sign()*m.abs().clamp_min(1.e-16).pow(cfg.power)*env
            lr=eps*cfg.step_fraction*(.1+.90*.5*(1+math.cos(math.pi*i/cfg.steps)))
            d=(d-lr*unit(direction)).clamp(-eps*env,eps*env)
            d=d*(radius/d.square().mean(1,keepdim=True).sqrt().clamp_min(1.e-12)).clamp_max(1.)
            lim=peak.clamp_min(1.)
            d=(x+d).clamp(-lim,lim)-x
            if i in (0,4,9,19,39,49,50,59,79,89,99):
                history.append(dict(before=i,channel=post,raw=raw.tolist(),vocal=base,weight=blend.tolist(),cosine=agreement,variance=var.tolist(),distance=bias.tolist(),kl=kl.tolist(),
                                    seconds=time.perf_counter()-tic))
            if callback:
                callback(i, history[-1] if history else None)
    g.sync()
    assert torch.isfinite(d).all() and (d.abs().amax(1,keepdim=True)<=eps+1.5e-7).all()
    return (x+d).detach(),dict(config=asdict(cfg),refine=asdict(route),history=history,seconds=time.perf_counter()-tic)

