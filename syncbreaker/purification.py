"""Purifiers cited in section 4.3; presets not given there are recorded here."""
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


IMAGE_PRESETS={
    'jpeg':{'quality':75,'subsampling':2},
    'resize':{'method':'Xie et al. random resize then zero pad',
              'min_size':462,'max_size_exclusive':512,'output_size':512},
    'diffpure':{'model':'google/ddpm-celebahq-256','noise_steps':100,
                'sampler':'DDPM reverse, fixed_small variance, no x0 clipping',
                'native_resolution':256,'output_resolution':512},
    'diffshortcut':{'source':'vendor/DiffShortcut/README.md simple purification',
                    'codeformer_fidelity':0.5,'codeformer_upscale':2,'sr_input_size':128,
                    'sr_model':'stabilityai/stable-diffusion-x4-upscaler',
                    'sr_prompt':'A photo of a person','sr_steps':75,'sr_guidance':9.0,'sr_noise_level':20},
}
AUDIO_PRESETS={
    'spectral_gating':{'implementation':'noisereduce.reduce_noise defaults (nonstationary)','sample_rate':16000},
    'spectral_subtraction':{'n_fft':512,'win_length':320,'hop_length':160,
                            'noise_estimate':'first 0.25 seconds','floor':0.02,
                            'subtraction_factor':1.0,'domain':'magnitude'},
    'diffwave':{'source':'AudioPure DDPM waveform purifier, public SC09 DiffWave checkpoint',
                'sample_rate':16000,'noise_steps':3,'training_diffusion_steps':200,
                'beta_start':0.0001,'beta_end':0.02,'schedule':'linear',
                'note':'3 steps is the released AudioPure evaluation default; fully convolutional inference on each 3.2-second clip'},
    'wavepurifier':{'source':'vendor/WavePurifier_public at be11ef711bae00990dc1f63206704546c44ddfd0',
                    'sample_rate':16000,'noise_steps_by_band':[56,40,40],
                    'model':'author-linked model100000.pt,256px spectral guided diffusion',
                    'postprocessing':'released PNG/PCM16 path and noisereduce2.0.1'},
}


class Purifiers:
    def __init__(self,device='cuda'):
        self.device=torch.device(device)
        self.diffpure_model=None
        self.diffshortcut_model=None
        self.diffwave_model=None
        self.wavepurifier_model=None

    def image(self,image,method,seed,overrides=None):
        array=np.rint(image.permute(1,2,0).cpu().numpy().clip(0,1)*255).astype(np.uint8)
        pil=Image.fromarray(array)
        rng=np.random.default_rng(seed)
        details=dict(IMAGE_PRESETS[method])
        allowed={'resize':{'min_size','max_size_exclusive'},
                 'diffshortcut':{'codeformer_fidelity','sr_noise_level'}}
        if overrides:
            if set(overrides)-allowed.get(method,set()):
                raise ValueError(f'Unsupported image purifier overrides: {method}, {overrides}')
            details.update(overrides)
        if method=='jpeg':
            buffer=BytesIO();pil.save(buffer,format='JPEG',quality=details['quality'],subsampling=details['subsampling'])
            buffer.seek(0);result=np.asarray(Image.open(buffer).convert('RGB')).copy()
        elif method=='resize':
            if not 1 <= details['min_size'] < details['max_size_exclusive'] <= 513:
                raise ValueError('Resize bounds must fit the unchanged 512px output canvas')
            size=int(rng.integers(details['min_size'],details['max_size_exclusive']))
            resized=pil.resize((size,size),Image.Resampling.BILINEAR)
            left=int(rng.integers(0,513-size));top=int(rng.integers(0,513-size))
            canvas=Image.new('RGB',(512,512));canvas.paste(resized,(left,top))
            result=np.asarray(canvas).copy();details.update(size=size,left=left,top=top)
        elif method=='diffpure':
            result=self._diffpure(image,seed,details['noise_steps'])
            return result,details
        elif method=='diffshortcut':
            from .learned_purifiers import DiffShortcut
            if self.diffshortcut_model is None:self.diffshortcut_model=DiffShortcut(self.device)
            result,extra=self.diffshortcut_model(image,seed,fidelity=details['codeformer_fidelity'],
                                                noise_level=details['sr_noise_level'])
            details.update(extra)
            return result,details
        else:raise ValueError(method)
        return torch.from_numpy(result).permute(2,0,1).float()/255,details

    @torch.no_grad()
    def _diffpure(self,image,seed,noise_steps):
        from diffusers import UNet2DModel,DDPMScheduler
        if self.diffpure_model is None:
            self.diffpure_model=UNet2DModel.from_pretrained('assets/purifiers/ddpm-celebahq-256',local_files_only=True).to(self.device).eval()
        scheduler=DDPMScheduler(num_train_timesteps=1000,beta_start=0.0001,beta_end=0.02,
                                beta_schedule='linear',variance_type='fixed_small',clip_sample=False,
                                prediction_type='epsilon')
        scheduler.set_timesteps(1000,device=self.device)
        generator=torch.Generator(device=self.device).manual_seed(seed)
        original=F.interpolate(image.unsqueeze(0).to(self.device),size=(256,256),mode='bilinear',align_corners=False,antialias=True)*2-1
        noise=torch.randn(original.shape,generator=generator,device=self.device)
        value=scheduler.add_noise(original,noise,torch.tensor([noise_steps-1],device=self.device))
        for t in range(noise_steps-1,-1,-1):
            prediction=self.diffpure_model(value,t).sample
            value=scheduler.step(prediction,t,value,generator=generator).prev_sample
        value=(value/2+0.5).clamp(0,1)
        return F.interpolate(value,size=(512,512),mode='bicubic',align_corners=False).clamp(0,1)[0].cpu()

    def audio(self,waveform,method,seed,overrides=None,artifact_dir=None):
        wave=waveform.cpu().numpy().astype(np.float32)
        details=dict(AUDIO_PRESETS[method])
        if overrides:
            allowed={'diffwave':{'noise_steps'},
                     'spectral_subtraction':{'subtraction_factor','noise_estimate'}}
            if set(overrides)-allowed.get(method,set()):
                raise ValueError(f'Unsupported audio purifier overrides: {method}, {overrides}')
            if method=='diffwave' and not 1 <= int(overrides.get('noise_steps',3)) <= 200:
                raise ValueError('DiffWave steps outside its published training schedule')
            details.update(overrides)
        if method=='spectral_subtraction':
            if (not 0 < float(details['subtraction_factor']) <= 16
                    or details['noise_estimate'] not in ('first 0.25 seconds','whole clip mean')):
                raise ValueError('Unsupported spectral-subtraction estimate or factor')
        if method=='spectral_gating':
            import noisereduce as nr
            result=nr.reduce_noise(y=wave,sr=16000)
        elif method=='spectral_subtraction':
            import librosa
            spectrum=librosa.stft(wave,n_fft=512,hop_length=160,win_length=320,window='hann',center=True)
            magnitude=np.abs(spectrum)
            estimation=magnitude if details['noise_estimate']=='whole clip mean' else magnitude[:,:max(1,round(.25*16000/160))]
            noise=estimation.mean(axis=1,keepdims=True)
            cleaned=np.maximum(magnitude-float(details['subtraction_factor'])*noise,0.02*noise)
            result=librosa.istft(cleaned*np.exp(1j*np.angle(spectrum)),hop_length=160,win_length=320,
                                 window='hann',center=True,length=len(wave))
        elif method=='diffwave':
            from .learned_purifiers import DiffWave
            if self.diffwave_model is None:self.diffwave_model=DiffWave(self.device)
            result=self.diffwave_model(waveform,seed,details['noise_steps']).numpy()
        elif method=='wavepurifier':
            from .wavepurifier import WavePurifier
            if artifact_dir is None:
                raise ValueError('WavePurifier requires a persistent directory for its public intermediate artifacts')
            if self.wavepurifier_model is None:
                self.wavepurifier_model=WavePurifier(self.device)
            result,extra=self.wavepurifier_model(waveform,seed,artifact_dir)
            details.update(extra)
            return result,details
        else:raise ValueError(method)
        result=np.asarray(result,dtype=np.float32)
        if result.shape!=wave.shape or not np.isfinite(result).all():raise ValueError('Purifier output invalid')
        return torch.from_numpy(result),details
