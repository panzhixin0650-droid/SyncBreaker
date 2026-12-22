"""AdvDM, Mist and SDS +/- ports from the released Diff-Protect implementation.

The transfer surrogate is Stable Diffusion 1.4, as in the released code. The
protected portraits are then passed to the same fixed Hallo used by MIS/CAF.
"""
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from .attacks import _initial_state, _save_state, _sample_interval
from .io import atomic_json, load_image, log_record, save_image


class SDReference:
    def __init__(self, device, config):
        root=Path(config.get('sd_model','assets/pretrained_models/stable-diffusion-v1-4'))
        self.device=device
        self.vae=AutoencoderKL.from_pretrained(root/'vae',local_files_only=True).to(device).eval().requires_grad_(False)
        self.unet=UNet2DConditionModel.from_pretrained(root/'unet',local_files_only=True).to(device).eval().requires_grad_(False)
        self.scheduler=DDPMScheduler.from_pretrained(root/'scheduler',local_files_only=True)
        tokenizer=CLIPTokenizer.from_pretrained(root/'tokenizer',local_files_only=True)
        encoder=CLIPTextModel.from_pretrained(root/'text_encoder',local_files_only=True).to(device).eval().requires_grad_(False)
        tokens=tokenizer(config.get('sd_prompt','a photo'),padding='max_length',
                         max_length=tokenizer.model_max_length,truncation=True,return_tensors='pt')
        with torch.no_grad():
            self.condition=encoder(tokens.input_ids.to(device))[0]
        del encoder
        target=Image.open(config.get('mist_target','vendor/Diff-Protect/test_images/target/MIST.png')).convert('RGB').resize((512,512),Image.Resampling.BICUBIC)
        self.target=torch.from_numpy(np.asarray(target).copy()).permute(2,0,1).unsqueeze(0).to(device,dtype=torch.float32)/255

    def encode(self, pixels, rng):
        return self.vae.encode(pixels*2-1).latent_dist.sample(generator=rng)*0.18215


def run_sd_baseline(victim,image,waveform,face,output_dir,seed,stop_at,max_steps=None,kind='advdm'):
    if kind not in ('advdm','mist','sds_plus','sds_minus'):
        raise ValueError(kind)
    victim.clear_reference()
    config=dict(victim.config)
    directory=Path(output_dir)/kind
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=image.to(victim.device,dtype=torch.float32).reshape(1,3,512,512)
    adversarial,step,rng=_initial_state(path,original,seed,config,kind)
    if not hasattr(victim,'sd_reference'):
        victim.sd_reference=SDReference(victim.device,config)
    model=victim.sd_reference
    epsilon=float(config['image_epsilon'])
    iterations=int(config['iterations'])
    end=min(iterations,step+max_steps) if max_steps else iterations
    is_sds=kind.startswith('sds_')
    if step==0 and not path.exists() and not is_sds:
        # advertorch LinfPGDAttack's default random start, clamped before PGD.
        adversarial=(original+(torch.rand(original.shape,generator=rng)*2-1).to(victim.device)*epsilon).clamp(0,1)
    started=time.time()
    while step<end and time.time()<stop_at-30:
        step_started=time.time()
        adversarial=adversarial.detach().requires_grad_(True)
        latent=model.encode(adversarial,rng)
        t=_sample_interval([0,1000],rng)
        timestep=torch.tensor([t],device=victim.device,dtype=torch.long)
        noise=torch.randn(latent.shape,generator=rng).to(victim.device)
        extra={}
        if is_sds:
            # No denoising Jacobian, no extra temporal weighting in the source.
            with torch.no_grad():
                noisy=model.scheduler.add_noise(latent.detach(),noise,timestep)
                prediction=model.unet(noisy,timestep,encoder_hidden_states=model.condition).sample
                residual=prediction-noise
                objective=float(residual.norm())
            gradient=torch.autograd.grad(latent,adversarial,grad_outputs=residual)[0]
            direction=1 if kind=='sds_plus' else -1
        else:
            noisy=model.scheduler.add_noise(latent,noise,timestep)
            prediction=model.unet(noisy,timestep,encoder_hidden_states=model.condition).sample
            semantic=F.mse_loss(prediction,noise)
            loss=-semantic
            extra['semantic_loss']=float(semantic.detach())
            if kind=='mist':
                with torch.no_grad():target_latent=model.encode(model.target,rng)
                texture=F.mse_loss(latent,target_latent,reduction='sum')
                loss=texture-float(config.get('mist_semantic_weight',10000))*semantic
                extra['texture_loss']=float(texture.detach())
            gradient=torch.autograd.grad(loss,adversarial)[0]
            objective=float(loss.detach())
            direction=-1
        if not torch.isfinite(gradient).all() or not gradient.abs().max()>0:
            raise FloatingPointError(f'{kind} invalid gradient at {step+1}')
        step_size=float(config.get('sd_step',1/255))
        with torch.no_grad():
            adversarial=adversarial+direction*step_size*gradient.sign()
            adversarial=(original+(adversarial-original).clamp(-epsilon,epsilon)).clamp(0,1)
        step+=1
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'timestep':t,
                   'loss':objective,'gradient_l1_mean':float(gradient.abs().mean()),
                   'linf':float((adversarial-original).abs().max()),'step_size':step_size,
                   'seconds':time.time()-step_started,**extra})
        if step%int(config['checkpoint_every'])==0:
            _save_state(path,adversarial,step,rng,config,kind)
    _save_state(path,adversarial,step,rng,config,kind)
    save_image(directory/'image.png',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'image':str(directory/'image.png'),'seconds_this_call':time.time()-started,
            'image_linf':float((adversarial-original).abs().max()),
            'source':'vendor/Diff-Protect/code/diff_mist.py; code/attacks.py',
            'surrogate':'CompVis/stable-diffusion-v1-4','prompt':config.get('sd_prompt','a photo'),
            'precision':'float32','random_start':not is_sds}
    atomic_json(directory/'status.json',result)
    return result
