"""A differentiable replica of the fixed 3.2 s vocal path used for training only.
All scoring and all presented samples use actual native synthesis and native separation.

For the exact length here the first 256-column MDX window covers every kept
sample. The second starts at 195840 while the last kept index is 144959.
The nonzero Hann overlap weights cancel over the kept region.
"""
from pathlib import Path
import torch,torch.nn.functional as F
import numpy as np
import subprocess
import functools

@functools.lru_cache(maxsize=2)
def response(rise):
    """Recover the interior linear polyphase filters directly from the installed resamplers.
    Probes are Kronecker deltas, never a training or test voice.
    """
    up,down,M=(441,160,2)if rise else(160,441,1)
    width=2*M+1
    interval=2*width+1
    groups=(down+2)*interval
    centers=(np.arange(down)+1)*interval
    impulse=np.zeros(groups*down,np.float32)
    impulse[centers*down+np.arange(down)]=1.
    if rise:
        import soxr
        ref=soxr.resample(impulse,16000,44100,quality='HQ')
    else:
        raw=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-f','f32le','-ar','44100','-ac','1','-i','pipe:0',
                                     '-ar','16000','-f','f32le','pipe:1'],input=impulse.tobytes())
        ref=np.frombuffer(raw,np.float32)
    assert len(ref)==groups*up
    ref=ref.reshape(groups,up)
    bank=np.concatenate([ref[centers-i,:].T for i in range(-M,M+1)],axis=-1)
    # Identity response at DC is a simple check on indexing and truncation.
    assert np.max(np.abs(bank.sum(-1)-1))<.003
    return torch.from_numpy(np.ascontiguousarray(bank.copy())),up,down,M*down

@functools.lru_cache(maxsize=1)
def start_filter():
    """The soxr initial state is not shift invariant at the very start."""
    import soxr
    matrix=[]
    for i in range(0,480,16):
        block=np.zeros((1600,16),np.float32)
        block[i:i+16]=np.eye(16,dtype=np.float32)
        matrix.append(soxr.resample(block,16000,44100,quality='HQ')[:441])
    return torch.from_numpy(np.ascontiguousarray(np.concatenate(matrix,axis=1)))

class Rate(torch.nn.Module):
    def __init__(self,rise):
        super().__init__()
        coeff,self.up,self.down,self.pad=response(rise)
        self.register_buffer('coeff',coeff);self.mode='constant'if rise else 'reflect'
        if rise:self.register_buffer('intro',start_filter())
    def forward(self,x):
        assert x.size(-1)%self.down==0
        if self.mode=='constant':
            y=F.pad(x,(self.pad,self.pad),mode='constant')
        else:
            # swresample mirrors excluding the first sample at the left boundary,
            # including the last sample at the right boundary.
            y=torch.cat([x[:,1:self.pad+1].flip(-1),x,x[:,-self.pad:].flip(-1)],dim=1)
        parts=y.unfold(1,self.coeff.shape[1],self.down)
        result=F.linear(parts,self.coeff).flatten(1)
        if self.mode=='constant':
            start=F.linear(x[:,:self.intro.size(1)],self.intro)
            return torch.cat((start,result[:,self.up:]),dim=-1)
        return result
def peak(x):
    val=x.abs().flatten(1).amax(1)
    scale=.90/val.clamp_min(.90)
    return x*scale.view(len(x),*([1]*(x.ndim-1)))
def pcm16(x,trunc=False,ste=True):
    z=(x*32767).trunc()/32768 if trunc else torch.round(x*32768)/32768
    return x+(z-x).detach() if ste else z

class VocalReplica(torch.nn.Module):
    def __init__(self,models,device='cpu',quantized=True):
        super().__init__()
        import onnx2torch
        p=Path(models)/'audio_separator/Kim_Vocal_2.onnx'
        self.net=onnx2torch.convert(str(p)).eval().requires_grad_(False)
        self.forward_rate=Rate(True)
        self.back_rate=Rate(False)
        self.n=7680;self.hop=1024;self.bins=3072;self.quantized=quantized
        self.register_buffer('hann',torch.hann_window(self.n))
        self.eval().to(device)
    def forward(self,x):
        assert x.ndim==2 and x.size(1)==51200 and x.dtype==torch.float32
        # Both input channels are identical. Their real/imaginary components are interleaved.
        mono=peak(self.forward_rate(x))
        width=mono.size(1)
        start=self.n//2
        last=self.hop*255
        assert width+start<last*.75 and width==141120
        chunk=F.pad(mono,(start,last-start-width))
        X=torch.stft(chunk,self.n,hop_length=self.hop,window=self.hann,return_complex=True,center=True)[:,:self.bins]
        clean=F.pad(torch.view_as_real(X[:,3:]).permute(0,3,1,2),(0,0,3,0))
        inp=clean.repeat(1,2,1,1)
        Y=self.net(inp)
        assert Y.size()==inp.size()
        pred=F.pad(Y.view(-1,2,self.bins,256),(0,0,0,self.n//2+1-self.bins))
        spec=torch.complex(pred[:,0],pred[:,1])
        signal=torch.istft(spec,self.n,hop_length=self.hop,window=self.hann,center=True)
        signal=peak(signal[:,start:start+width].reshape(len(x),2,width)*1.009)
        if self.quantized:signal=pcm16(signal,trunc=True)
        z=self.back_rate(signal.flatten(0,1))
        if self.quantized:z=pcm16(z)
        return z.reshape(len(x),2,-1).mean(1)

