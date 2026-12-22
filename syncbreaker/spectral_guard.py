"""Source-weighted time-frequency allocation for Hallo temporal suppression.
S is evaluated on a handful of 3.2s waveforms. Its internals need not be differentiable.
Speech recognition uses the resulting input wave, never the separated track or a transcript.
"""
try:
    from .audio_guard import GuardConfig,Guard,envelope,unit,dispersion
except ImportError:
    from audio_guard import GuardConfig,Guard,envelope,unit,dispersion
from dataclasses import asdict,dataclass
import math,time,torch
import torch.nn.functional as F
@dataclass(frozen=True)
class LocalModel:
    raw_share:float=.2
    gain:float=.92
    refresh:tuple=(0,15,40,67,85)
    def validate(self,steps):
        if not(0<=self.raw_share<=1 and 0<self.gain<2):raise ValueError('Invalid surrogate')
        if not self.refresh or self.refresh[0]!=0 or max(self.refresh)>=steps:raise ValueError('Invalid schedule')

@dataclass(frozen=True)
class Masking(LocalModel):
    # Relative power used for perceptual allocation. 0 is the original Euclidean metric.
    exponent:float=.45
    floor_db:float=-40.
    phase:float=0.
    iterations:int=1
    cap:float=0.
    def validate(self,steps):
        super().validate(steps)
        if not(0<=self.exponent<=1 and 0<=self.phase<1 and self.floor_db<0 and self.iterations in [1,2,3] and self.cap>=0):
            raise ValueError('Invalid spectral allocation parameters')

class FrameMetric:
    """Time-frequency geometry computed once from the original mono wave.
    W denotes an STFT with 75 percent overlap and a Hann window. Normalized
    local power controls the update in each time-frequency cell. The optional
    phase component discounts movement parallel to the local spectral radius.
    The optional final projection caps spikes in low-energy regions.
    """
    def __init__(self,x,spec,rms):
        self.n=x.size(-1)
        self.cfg=spec
        self.win=torch.hann_window(512,device=x.device,dtype=x.dtype)
        X=self.transform(x)
        power=X.abs().square()
        eps=power.mean((1,2),keepdim=True).clamp_min(1.e-20)
        local=.55*self.smooth(power,3,3)+.45*self.smooth(power,11,3)
        reg=eps*(10.**(spec.floor_db/10))
        self.weight=((local+reg)/eps).pow(spec.exponent)
        self.radial=X/(power+.1*local+reg).sqrt()
        self.amount=spec.phase
        level=(self.win.square().sum()*rms.square()).unsqueeze(-1)
        self.bound=(level*self.weight/self.weight.mean((1,2),keepdim=True)).sqrt()*spec.cap
    def transform(self,x):
        return torch.stft(x,512,hop_length=128,window=self.win,pad_mode='constant',return_complex=True)
    def inverse(self,x):
        return torch.istft(x,512,hop_length=128,window=self.win,length=self.n)
    @staticmethod
    def smooth(power,freq,time):
        return F.avg_pool2d(power.unsqueeze(1),(freq,time),stride=1,padding=(freq//2,time//2),count_include_pad=False)[:,0]
    def tangent(self,d):
        D=self.transform(d)
        if self.amount:
            D=D-self.amount*self.radial*(self.radial.conj()*D).real
        return self.inverse(D*self.weight)
    def project(self,d):
        if not self.cfg.cap:return d
        for _ in range(self.cfg.iterations):
            D=self.transform(d)
            d=self.inverse(D*(self.bound/D.abs().clamp_min(1.e-20)).clamp_max(1.))
        return d

def apply(g:Guard,x,cfg:GuardConfig,local:Masking,channel,callback=None):
    cfg.validate();local.validate(cfg.steps)
    if cfg.mode!='pre' or cfg.lag!=0:raise ValueError('Expected intermediate temporal objective.')
    x=torch.as_tensor(x,dtype=torch.float32,device=g.device).detach()
    if x.ndim==1:x=x[None]
    if x.shape[-1]!=51200 or not torch.isfinite(x).all():raise ValueError('Expected 3.2 s mono audio')
    g.sync();start=time.perf_counter()
    peak=x.abs().amax(1,keepdim=True)
    if (peak<=1e-7).any():raise ValueError('Silent input')
    eps=peak*10**(cfg.peak_db/20)
    rms=x.square().mean(-1,keepdim=True).sqrt()*10**(-cfg.snr_db/20)
    env=envelope(x,cfg.envelope_floor)
    bound=eps*env
    geometry=FrameMetric(x,local,rms)
    d=torch.zeros_like(x);m=torch.zeros_like(x)
    def signal(y):
        _,_,h,_=g.extract(y)
        return dispersion(h)
    with torch.no_grad():
        if cfg.ctc_weight>0:teacher=(g.logits(x)/2.).softmax(-1)
        raw=signal(x).clamp_min(1.e-8)
    hist=[];probes=0
    for i in range(cfg.steps):
        if local.raw_share<1 and i in local.refresh:
            # Refresh the local forward model. theta, the intercept, is detached.
            with torch.no_grad():
                actual=channel(x+d).detach()
                probes+=len(x)
                error=None if not i else ((actual-(theta+local.gain*d)).square().mean(-1).sqrt()/x.square().mean(-1).sqrt())
                theta=(actual-local.gain*d).detach()
                obs=signal(actual)
                if i==0:ref=obs.clamp_min(1.e-8)
                hist.append(dict(at_step=i,measured_dispersion=obs.tolist(),
                                 normalized_error=error.tolist() if error is not None else None))
        a=(x+d).detach().requires_grad_(True)
        if local.raw_share==1:loss=signal(a)/raw
        elif local.raw_share==0:loss=signal(theta+local.gain*(a-x))/ref
        else:
            both=torch.cat([a,theta+local.gain*(a-x)])
            p,q=signal(both).chunk(2)
            loss=local.raw_share*p/raw+(1.-local.raw_share)*q/ref
        grad=torch.autograd.grad(loss.sum(),a)[0]
        direction=unit(grad)
        if cfg.ctc_weight>0:
            kl=F.kl_div((g.logits(a)/2.).log_softmax(-1),teacher,reduction='none').sum(-1).mean(-1)
            kg=unit(torch.autograd.grad(kl.sum(),a)[0])
            weight=(kl.detach()/cfg.kl_tol).clamp(0,1)[:,None]
            if cfg.orthogonal:direction=direction-weight*(direction*kg).mean(-1,keepdim=True).clamp_max(0.)*kg
            direction=direction+cfg.ctc_weight*kg*weight
        with torch.no_grad():
            m=cfg.momentum*m+direction
            base=m.sign()*m.abs().clamp_min(1e-15).pow(cfg.power)*env
            v=unit(geometry.tangent(base))
            lr=eps*cfg.step_fraction*(.10+.90*.5*(1+math.cos(math.pi*i/cfg.steps)))
            d=geometry.project(d-lr*v).clamp(-bound,bound)
            d=d*(rms/d.square().mean(1,keepdim=True).sqrt().clamp_min(1e-12)).clamp_max(1.)
            lim=peak.clamp_min(1.)
            d=(x+d).clamp(-lim,lim)-x
            if callback is not None:callback(i+1,x+d)
    if not torch.isfinite(d).all() or not (d.abs().amax(1,keepdim=True)<=eps+1.5e-7).all():raise ArithmeticError('Invalid output')
    g.sync()
    return (x+d).detach(),dict(config=asdict(cfg),model=asdict(local),seconds=time.perf_counter()-start,
                              batch_size=len(x),observations=hist,total_separator_calls=probes)

