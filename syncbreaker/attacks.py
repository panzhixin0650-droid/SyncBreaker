"""PGD implementations of paper equations (8)--(19), with resumable input states."""
from __future__ import annotations
import hashlib
import math
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from .io import atomic_json, atomic_torch_save, log_record, save_image, save_waveform


def _tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()


def _initial_state(path, original, seed, config, kind):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    orig_sha=_tensor_sha256(original)
    if path.exists():
        state=torch.load(path,map_location='cpu',weights_only=True)
        saved_sha=state.get('original_sha256')
        if state['config'] != config or state['kind'] != kind or (saved_sha and saved_sha != orig_sha):
            raise RuntimeError(f'Checkpoint configuration or input mismatch: {path}')
        rng.set_state(state['rng_state'])
        return state['value'].to(original.device),int(state['step']),rng
    return original.detach().clone(),0,rng


def _save_state(path, value, step, rng, config, kind, extra=None, original=None):
    extra_fields=dict(extra or {})
    if original is not None:
        extra_fields['original_sha256']=_tensor_sha256(original)
    atomic_torch_save(path,{'value':value.detach().cpu(),'step':step,
                           'rng_state':rng.get_state(),'config':config,'kind':kind,
                           'saved_epoch':time.time(),**extra_fields})


def _sample_interval(interval, rng):
    # Diffusion uses zero-based timesteps 0..999, so [900,1000] maps to 900..999.
    low,high=interval
    return int(torch.randint(low,min(high,1000),(1,),generator=rng))


def _audio_slice(features, frames, rng):
    start=int(torch.randint(0,max(1,features.shape[1]-frames+1),(1,),generator=rng))
    return features[:,start:start+frames],start


def _caf_full_audio_gradient(victim, adversarial, features, static_latent, timestep,
                             condition, targets, first_noise, rng, scale):
    """Eq18 averaged over all native-size audio chunks at one sampled t.

    Retaining only the common audio-feature graph permits full-clip coverage
    without retaining every denoiser graph. There is one PGD update afterwards.
    All fixed reproduction clips contain80 frames and use16-frame chunks.
    """
    frames=static_latent.shape[2]
    if features.shape[1]%frames:
        raise ValueError('Full-audio CAF requires complete native-size feature chunks')
    starts=list(range(0,features.shape[1],frames))
    gradient=torch.zeros_like(adversarial)
    losses=[];unit_values={}
    for index,start in enumerate(starts):
        noise=first_noise if index==0 else torch.randn(static_latent.shape,generator=rng,
                     dtype=torch.float32).to(victim.device)
        noisy=victim.scheduler.add_noise(static_latent,noise,timestep)
        tokens=victim.project_audio(features[:,start:start+frames])
        victim.collector.begin(targets)
        output=victim.denoise(noisy,timestep,tokens,condition)
        loss=victim.collector.loss()
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite CAF loss in audio chunk at frame{start}')
        current=torch.autograd.grad(loss*scale,adversarial,retain_graph=index+1<len(starts))[0]/scale
        gradient+=current/len(starts)
        losses.append(float(loss.detach()))
        for name,alias,value in victim.collector.details:
            unit_values.setdefault((name,alias),[]).append(value)
        victim.collector.clear()
        del current,output,loss,tokens,noisy,noise
    details=[(name,alias,sum(values)/len(values)) for (name,alias),values in unit_values.items()]
    return gradient,sum(losses)/len(losses),details,starts,losses


def run_mis(victim, image, waveform, face, output_dir, seed, stop_at, max_steps=None,
            kind='mis', intervals_override=None):
    config=dict(victim.config)
    if intervals_override is not None:
        config['image_intervals']=intervals_override
        config['image_interval_weights']=[1/len(intervals_override)]*len(intervals_override)
    directory=Path(output_dir)/kind
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=image.to(victim.device,dtype=torch.float32).reshape(1,3,512,512)
    adversarial,step,rng=_initial_state(path,original,seed,config,kind)
    iterations=int(config['iterations'])
    end_step=min(iterations,step+max_steps) if max_steps else iterations
    frames=int(config.get('image_attack_frames',config['attack_frames']))
    epsilon=float(config['image_epsilon'])
    step_size=float(config['image_step'])
    initial_fraction=float(config.get('image_random_start_fraction',0.0))
    if not 0.0 <= initial_fraction <= 1.0:
        raise ValueError('MIS random initialization must stay inside the original input budget')
    if initial_fraction and not path.exists():
        # Initialization is unspecified in the paper. Use a separate CPU RNG
        # so all100 Eq11 timestep/noise/audio-window draws stay paired with the
        # clean-start run. Save step0 immediately; resumed PGD never redraws it.
        initial_seed=int(seed)+10000019
        initial_rng=torch.Generator(device='cpu').manual_seed(initial_seed)
        initial_noise=torch.rand(original.shape,generator=initial_rng,dtype=torch.float32)
        initial_noise=(2*initial_noise-1).to(original.device)*(epsilon*initial_fraction)
        adversarial=(original+initial_noise).clamp(0,1)
        atomic_json(directory/'initialization.json',{
            'kind':'uniform_in_linf_ball_then_pixel_clamp', 'seed':initial_seed,
            'fraction_of_epsilon':initial_fraction, 'epsilon':epsilon,
            'linf':float((adversarial-original).abs().max()),
            'rmse':float((adversarial-original).square().mean().sqrt()),
            'optimization_rng_consumed':False,
            'rule':'One fixed random start per input, followed by100 original Eq13/14 PGD updates; '
                   'no restart selection, extra optimization steps or changed input budget.'})
        _save_state(path,adversarial,0,rng,config,kind)
    scale=float(config['gradient_loss_scale'])
    weight_mode=config.get('image_weight_gradient_mode','scaled_loss')
    if weight_mode not in ('scaled_loss','post_backward'):
        raise ValueError(weight_mode)
    cfg_scale=float(config.get('image_attack_cfg',1.))
    if cfg_scale<1:raise ValueError('MIS classifier-free guidance must be at least 1')
    cfg=cfg_scale>1
    victim.collector.clear()
    victim.reset_controls(cfg)
    with torch.no_grad():
        features,_=victim.audio_features(waveform)
        condition=victim.prepare_condition(face,frames,cfg)
    start_time=time.time()
    while step<end_step and time.time()<stop_at-30:
        step_started=time.time()
        adversarial=adversarial.detach().requires_grad_(True)
        latent=victim.encode_image(adversarial)
        static_latent=latent.unsqueeze(2).expand(-1,-1,frames,-1,-1)
        victim.write_reference(latent.repeat(3,1,1,1),condition,cfg=cfg)
        with torch.no_grad():
            feature_slice,audio_start=_audio_slice(features,frames,rng)
            tokens=victim.project_audio(feature_slice)
        gradient=torch.zeros_like(adversarial)
        losses=[];timesteps=[];interval_gradient_l2=[]
        intervals=config['image_intervals']
        for index,(interval,weight) in enumerate(zip(intervals,config['image_interval_weights'])):
            t=_sample_interval(interval,rng)
            timestep=torch.tensor([t],device=victim.device,dtype=torch.long)
            noise=torch.randn(static_latent.shape,generator=rng,dtype=torch.float32).to(victim.device)
            noisy=victim.scheduler.add_noise(static_latent,noise,timestep)
            output=victim.denoise_guided(noisy,timestep,tokens,condition,cfg_scale)
            if config['image_loss']=='epsilon':
                prediction=victim.noise_prediction(output,noisy,timestep)
                loss=F.mse_loss(prediction,noise)
            elif config['image_loss']=='velocity':
                target=victim.scheduler.get_velocity(static_latent,noise,timestep)
                prediction=output.float()
                loss=F.mse_loss(prediction,target.float())
            else:
                raise ValueError(config['image_loss'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'MIS loss nonfinite at step {step+1}, t={t}')
            if weight_mode=='post_backward':
                # Eq13 is linear in its fixed positive interval weights. Apply
                # unusually small weights after the scaled backward pass so
                # they do not erase a path inside the fp16 victim network.
                grad=torch.autograd.grad(loss*scale,adversarial,
                                         retain_graph=index+1<len(intervals))[0]/scale
                interval_gradient_l2.append(float(grad.detach().norm()))
                gradient+=grad*float(weight)
            else:
                grad=torch.autograd.grad(loss*float(weight)*scale,adversarial,
                                         retain_graph=index+1<len(intervals))[0]/scale
                gradient+=grad
            losses.append(float(loss.detach()));timesteps.append(t)
            del output,prediction,loss,grad
        if not torch.isfinite(gradient).all():
            raise FloatingPointError(f'MIS gradient nonfinite at step {step+1}')
        zero_gradient=not bool(gradient.abs().max()>0)
        terminal_zero_snr=all(float(victim.scheduler.alphas_cumprod[t])==0 for t in timesteps)
        if zero_gradient and not terminal_zero_snr:
            raise FloatingPointError(f'MIS gradient unexpectedly zero at step {step+1}')
        # With Hallo's zero-terminal-SNR schedule, epsilon prediction at t=999
        # is exactly the sampled noise, independent of the portrait. In a
        # single-interval ablation this is a valid zero PGD update, not an error.
        with torch.no_grad():
            actual_step=step_size*(1-0.99*step/iterations) if config.get('image_step_schedule')=='linear' else step_size
            adversarial=adversarial-actual_step*gradient.sign()
            adversarial=torch.maximum(torch.minimum(adversarial,original+epsilon),original-epsilon).clamp(0,1)
        victim.clear_reference()
        step+=1
        delta=adversarial-original
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'timesteps':timesteps,
                   'interval_losses':losses,'loss':sum(w*l for w,l in zip(config['image_interval_weights'],losses)),
                   'audio_start_frame':audio_start,'gradient_l1_mean':float(gradient.abs().mean()),
                   'linf':float(delta.abs().max()),'rmse':float(delta.square().mean().sqrt()),
                   'step_size':actual_step,
                   'classifier_free_guidance':cfg_scale,
                   'weight_gradient_mode':weight_mode,
                   'unweighted_interval_gradient_l2':interval_gradient_l2 or None,
                   'zero_gradient_at_zero_snr':bool(zero_gradient and terminal_zero_snr),
                   'seconds':time.time()-step_started,'peak_memory_gb':torch.cuda.max_memory_allocated(victim.device)/1e9})
        if step%int(config['checkpoint_every'])==0:
            _save_state(path,adversarial,step,rng,config,kind,original=original)
    _save_state(path,adversarial,step,rng,config,kind,original=original)
    save_image(directory/'image.png',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'image':str(directory/'image.png'),'seconds_this_call':time.time()-start_time,
            'image_linf':float((adversarial-original).abs().max())}
    atomic_json(directory/'status.json',result)
    return result


def run_caf(victim, image, waveform, face, output_dir, seed, stop_at, max_steps=None,
            kind='caf', intervals_override=None, targets_override=None):
    config=dict(victim.config)
    if intervals_override is not None:
        config['audio_intervals']=intervals_override
        if len(intervals_override)==1:
            # A fixed-interval paper control has no mixture probability to
            # inherit. Preserve its original randint/noise sequence exactly.
            config.pop('audio_interval_probabilities',None)
    if targets_override is not None:config['audio_targets']=targets_override
    directory=Path(output_dir)/kind
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=waveform.to(victim.device,dtype=torch.float32).reshape(-1)
    adversarial,step,rng=_initial_state(path,original,seed,config,kind)
    iterations=int(config['iterations'])
    end_step=min(iterations,step+max_steps) if max_steps else iterations
    frames=int(config['attack_frames'])
    window_mode=config.get('audio_window_mode','random')
    if window_mode not in ('random','all_chunks'):
        raise ValueError(window_mode)
    interval_probabilities=None
    if config.get('audio_interval_probabilities') is not None:
        interval_probabilities=torch.as_tensor(config['audio_interval_probabilities'],dtype=torch.float64)
        if (interval_probabilities.ndim!=1 or len(interval_probabilities)!=len(config['audio_intervals'])
                or not torch.isfinite(interval_probabilities).all() or not (interval_probabilities>0).all()
                or abs(float(interval_probabilities.sum())-1)>1e-6):
            raise ValueError('CAF interval probabilities must be positive, finite and sum to1')
    epsilon=float(original.abs().max())*10**(float(config['audio_peak_db'])/20)
    step_size=epsilon*float(config['audio_step_fraction'])
    scale=float(config['gradient_loss_scale'])
    victim.reset_controls(False)
    victim.collector.clear()
    with torch.no_grad():
        latent=victim.encode_image(image.reshape(1,3,512,512))
        static_latent=latent.unsqueeze(2).expand(-1,-1,frames,-1,-1)
        condition=victim.prepare_condition(face,frames,False)
        victim.write_reference(latent.repeat(3,1,1,1),condition)
    start_time=time.time()
    while step<end_step and time.time()<stop_at-30:
        step_started=time.time()
        adversarial=adversarial.detach().requires_grad_(True)
        if interval_probabilities is None:
            interval_index=int(torch.randint(0,len(config['audio_intervals']),(1,),generator=rng))
        else:
            interval_index=int(torch.multinomial(interval_probabilities,1,replacement=True,generator=rng))
        t=_sample_interval(config['audio_intervals'][interval_index],rng)
        timestep=torch.tensor([t],device=victim.device,dtype=torch.long)
        noise=torch.randn(static_latent.shape,generator=rng,dtype=torch.float32).to(victim.device)
        noisy=victim.scheduler.add_noise(static_latent,noise,timestep)
        features,_=victim.audio_features(adversarial)
        targets=config['audio_targets'][interval_index]
        if window_mode=='all_chunks':
            gradient,loss_value,details,audio_starts,window_losses=_caf_full_audio_gradient(
                victim,adversarial,features,static_latent,timestep,condition,targets,noise,rng,scale)
            audio_start=audio_starts[0]
        else:
            feature_slice,audio_start=_audio_slice(features,frames,rng)
            tokens=victim.project_audio(feature_slice)
            victim.collector.begin(targets)
            output=victim.denoise(noisy,timestep,tokens,condition)
            loss=victim.collector.loss()
            if not torch.isfinite(loss):raise FloatingPointError(f'CAF loss at {step+1},t={t}')
            gradient=torch.autograd.grad(loss*scale,adversarial)[0]/scale
            loss_value=float(loss.detach())
            details=list(victim.collector.details)
            audio_starts=[audio_start];window_losses=[loss_value]
        if not torch.isfinite(gradient).all() or not gradient.abs().max()>0:
            raise FloatingPointError(f'CAF gradient nonfinite/zero at step {step+1}')
        with torch.no_grad():
            adversarial=adversarial-step_size*gradient.sign()
            # Float WAV decoded from AAC can legitimately have clean peaks > 1.
            # Clamping to [-1,1] would then violate the paper's relative L-inf ball.
            # The paper constrains the perturbation, not an absolute waveform range.
            adversarial=original+(adversarial-original).clamp(-epsilon,epsilon)
        step+=1
        delta=adversarial-original
        if float(delta.abs().max())>epsilon+max(1e-7,epsilon*1e-5):
            raise AssertionError('CAF violated the relative peak perturbation budget')
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'timestep':t,'interval_index':interval_index,
                   'targets':targets,'loss':loss_value,'unit_losses':details,
                   'audio_start_frame':audio_start,'gradient_l1_mean':float(gradient.abs().mean()),
                   'audio_window_mode':window_mode,'audio_window_starts':audio_starts,
                   'interval_sampling':('uniform_over_intervals' if interval_probabilities is None
                                        else 'explicit_positive_probabilities'),
                   'interval_probabilities':config.get('audio_interval_probabilities'),
                   'window_losses':window_losses,'denoiser_calls_this_update':len(audio_starts),
                   'linf':float(delta.abs().max()),'epsilon':epsilon,
                   'peak_relative_db':20*math.log10(max(float(delta.abs().max()),1e-30)/float(original.abs().max())),
                   'snr_db':10*math.log10(float(original.square().sum())/max(float(delta.square().sum()),1e-30)),
                   'seconds':time.time()-step_started,'peak_memory_gb':torch.cuda.max_memory_allocated(victim.device)/1e9})
        victim.collector.clear()
        if window_mode=='random':
            del output,loss,feature_slice,tokens
        del features,gradient
        if step%int(config['checkpoint_every'])==0:
            _save_state(path,adversarial,step,rng,config,kind,{'epsilon':epsilon},original=original)
    victim.clear_reference()
    victim.collector.clear()
    _save_state(path,adversarial,step,rng,config,kind,{'epsilon':epsilon},original=original)
    save_waveform(directory/'audio.wav',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'audio':str(directory/'audio.wav'),'seconds_this_call':time.time()-start_time,
            'audio_linf':float((adversarial-original).abs().max()),'audio_epsilon':epsilon}
    atomic_json(directory/'status.json',result)
    return result
