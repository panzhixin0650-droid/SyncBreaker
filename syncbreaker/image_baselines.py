"""Image baseline ports, with source-specific behavior and saved PGD states."""
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler
from .attacks import _initial_state,_save_state,_sample_interval
from .io import atomic_json,log_record,save_image


def run_photoguard(victim,image,waveform,face,output_dir,seed,stop_at,max_steps=None,kind='photoguard'):
    """PhotoGuard encoder attack: minimize the norm of the VAE posterior mean.

    Released notebook pgd defaults use step=.015 on [-1,1], hence .0075 here.
    SyncBreaker fixes the shared image budget to 16/255 and iterations to 100.
    """
    config=dict(victim.config)
    directory=Path(output_dir)/kind;directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=image.to(victim.device,dtype=torch.float32).reshape(1,3,512,512)
    adversarial,step,rng=_initial_state(path,original,seed,config,kind)
    epsilon=float(config['image_epsilon']);iterations=int(config['iterations'])
    end=min(iterations,step+max_steps) if max_steps else iterations
    if step==0 and not path.exists():
        adversarial=original+(torch.rand(original.shape,generator=rng)*2-1).to(victim.device)*epsilon
    started=time.time()
    while step<end and time.time()<stop_at-30:
        adversarial=adversarial.detach().requires_grad_(True)
        loss=torch.linalg.vector_norm(victim.vae.encode(adversarial*2-1).latent_dist.mean)
        gradient=torch.autograd.grad(loss,adversarial)[0]
        if not torch.isfinite(gradient).all():raise FloatingPointError('PhotoGuard gradient')
        actual_step=float(config.get('photoguard_step',0.0075))*(1-0.99*step/iterations)
        with torch.no_grad():
            adversarial=adversarial-actual_step*gradient.sign()
            adversarial=(original+(adversarial-original).clamp(-epsilon,epsilon)).clamp(0,1)
        step+=1
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'loss':float(loss.detach()),
                   'linf':float((adversarial-original).abs().max()),'step_size':actual_step})
        if step%int(config['checkpoint_every'])==0:_save_state(path,adversarial,step,rng,config,kind)
    _save_state(path,adversarial,step,rng,config,kind)
    save_image(directory/'image.png',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'image':str(directory/'image.png'),'seconds_this_call':time.time()-started,
            'image_linf':float((adversarial-original).abs().max()),
            'source':'vendor/photoguard/notebooks/demo_simple_attack_img2img.ipynb'}
    atomic_json(directory/'status.json',result)
    return result


def run_silencer(victim,image,waveform,face,output_dir,seed,stop_at,max_steps=None,kind='silencer_i'):
    """Port of Silencer-I/protect/protect_hallo.py and attacks.py.

    The attack code sets clip_length=1 (the training YAML's 14 is unused).
    It detaches the sampled static target, uses a sampled reference posterior,
    sets the two history images to normalized zero, and follows velocity loss
    with the scaled-linear training schedule, noise offset and min-SNR weight.
    We use this protocol's paired audio instead of its hard-coded example audio.
    """
    config=dict(victim.config)
    directory=Path(output_dir)/kind
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=image.to(victim.device,dtype=torch.float32).reshape(1,3,512,512)
    adversarial,step,rng=_initial_state(path,original,seed,config,kind)
    epsilon=float(config['image_epsilon'])
    iterations=int(config['iterations'])
    end_step=min(iterations,step+max_steps) if max_steps else iterations
    if step==0 and not path.exists():
        # Same random start as official Linf_PGD_Hallo.pgd_sds_hallo.
        perturbation=torch.rand(original.shape,generator=rng)*2*epsilon-epsilon
        adversarial=original+perturbation.to(victim.device)
    scheduler=DDIMScheduler.from_config(victim.scheduler.config,beta_schedule='scaled_linear')
    victim.collector.clear();victim.reset_controls(False)
    with torch.no_grad():
        features,_=victim.audio_features(waveform)
        condition=victim.prepare_condition(face,1,False)
    started=time.time()
    while step<end_step and time.time()<stop_at-30:
        step_started=time.time()
        adversarial=adversarial.detach().requires_grad_(True)
        with torch.no_grad():
            latent=victim.vae.encode(adversarial*2-1).latent_dist.sample(generator=rng)*0.18215
            static_latent=latent.unsqueeze(2)
            noise=torch.randn(static_latent.shape,generator=rng).to(victim.device)
            noise+=0.05*torch.randn((1,4,1,1,1),generator=rng).to(victim.device)
            t=_sample_interval(config.get('silencer_interval',[200,300]),rng)
            timestep=torch.tensor([t],device=victim.device,dtype=torch.long)
            noisy=scheduler.add_noise(static_latent,noise,timestep)
            target=scheduler.get_velocity(static_latent,noise,timestep)
            begin=int(torch.randint(2,features.shape[1],(1,),generator=rng))
            audio=victim.project_audio(features[:,begin:begin+1])
            dropped=bool(torch.rand((),generator=rng)<0.05)
            if dropped:audio=torch.zeros_like(audio)
        ref_pixels=torch.cat([adversarial*2-1,torch.zeros_like(adversarial).repeat(2,1,1,1)])
        ref_latents=victim.vae.encode(ref_pixels).latent_dist.sample(generator=rng)*0.18215
        victim.write_reference(ref_latents,condition)
        prediction=victim.denoise(noisy,timestep,audio,condition)
        alpha=scheduler.alphas_cumprod[t].to(victim.device)
        snr=alpha/(1-alpha)+1
        weight=torch.minimum(snr,torch.tensor(5.,device=victim.device))/snr
        loss=F.mse_loss(prediction.float(),target.float())*weight
        scale=float(config['gradient_loss_scale'])
        gradient=torch.autograd.grad(loss*scale,adversarial)[0]/scale
        if not torch.isfinite(gradient).all() or not gradient.abs().max()>0:
            raise FloatingPointError(f'Silencer gradient nonfinite/zero at {step+1}')
        actual_step=float(config['image_step'])*(1-0.99*step/iterations)
        with torch.no_grad():
            adversarial=adversarial-actual_step*gradient.sign()
            adversarial=original+(adversarial-original).clamp(-epsilon,epsilon)
            adversarial=adversarial.clamp(0,1)
        victim.clear_reference()
        step+=1
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'timestep':t,
                   'loss':float(loss.detach()),'step_size':actual_step,'audio_start_frame':begin,
                   'unconditional_audio':dropped,'linf':float((adversarial-original).abs().max()),
                   'seconds':time.time()-step_started})
        if step%int(config['checkpoint_every'])==0:_save_state(path,adversarial,step,rng,config,kind)
    _save_state(path,adversarial,step,rng,config,kind)
    save_image(directory/'image.png',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'image':str(directory/'image.png'),'seconds_this_call':time.time()-started,
            'image_linf':float((adversarial-original).abs().max()),'source':'vendor/Silencer/Silencer-I/protect/protect_hallo.py'}
    atomic_json(directory/'status.json',result)
    return result
