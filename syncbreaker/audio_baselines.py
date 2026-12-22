"""Public ASR baselines. They retain their own distortion defaults, not CAF's.

AA calls the public asr-attacks implementation directly. FW ports the released
PGD/CW update loops and calls the authors' differentiable Whisper loss verbatim.
"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
from .attacks import _initial_state,_save_state
from .io import atomic_json,log_record,save_waveform


class AudioBaselines:
    def __init__(self,device):
        self.device=device
        self.aa=None
        self.whisper=None

    def prepare_aa(self):
        if self.aa is None:
            from asr_attacks import ASRAttacker,HuggingFaceCTCBackend
            self.aa=ASRAttacker(HuggingFaceCTCBackend('assets/pretrained_models/wav2vec2-asr',device=self.device),verbose=True)
        return self.aa

    def prepare_whisper(self):
        if self.whisper is None:
            import whisper
            self.whisper=whisper.load_model('assets/pretrained_models/whisper/tiny.pt',device=self.device)
            self.whisper.eval().requires_grad_(False)
            sys.path.insert(0,str(Path('vendor/whisper_attack').resolve()))
            from loss import get_loss_single_segment
            self.whisper_loss=get_loss_single_segment
        return self.whisper

    @torch.no_grad()
    def transcribe(self,wave):
        model=self.prepare_whisper()
        return model.transcribe(wave,language='en',task='transcribe',fp16=False,verbose=None,
                                temperature=0,condition_on_previous_text=False)['text'].strip()

    def fw_loss(self,wave,label,correct_first_word=False):
        model=self.prepare_whisper()
        result=self.whisper_loss(model,wave,label,fp16=False,without_timestamps=True,
                                 correct_first_word=correct_first_word,confidence=0.)
        return result['loss'].mean(),result['logits']


def run_audio_baseline(victim,image,waveform,face,output_dir,seed,stop_at,max_steps=None,kind='aa_pgd'):
    if kind.startswith('aa_') and victim.config.get('aa_implementation')=='paper_revision':
        from .aa_historical import run_historical_aa
        return run_historical_aa(victim,image,waveform,face,output_dir,seed,stop_at,max_steps,kind)
    if not hasattr(victim,'asr_baselines'):victim.asr_baselines=AudioBaselines(victim.device)
    suite=victim.asr_baselines
    config=dict(victim.config)
    directory=Path(output_dir)/kind;directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=waveform.to(victim.device,dtype=torch.float32).reshape(-1)
    started=time.time()
    iterations=int(config['iterations'])
    torch.manual_seed(seed)
    if kind.startswith('aa_'):
        attacker=suite.prepare_aa()
        clean_transcript=attacker.decode(original)
        if kind=='aa_pgd':
            parameters={'num_iter':iterations}
            value=attacker.pgd(original,**parameters)
        elif kind=='aa_cw':
            parameters={'num_iter':iterations}
            value=attacker.cw(original,**parameters)
        else:raise ValueError(kind)
        adversarial=torch.as_tensor(value,device=victim.device,dtype=torch.float32).reshape(-1)
        modified_transcript=attacker.decode(adversarial)
        step=iterations
        rng=torch.Generator(device='cpu').manual_seed(seed)
        metadata={'implementation':'ASRAdversarialAttacks 0.3.0 public API, unchanged defaults except num_iter=100',
                  'backend':'facebook/wav2vec2-base-960h CTC (HuggingFace)',
                  'clean_transcript':clean_transcript,'modified_transcript':modified_transcript,
                  'parameters_override':parameters}
        _save_state(path,adversarial,step,rng,config,kind,metadata)
        log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,**metadata})
    elif kind in ('fw_pgd','fw_cw'):
        adversarial,step,rng=_initial_state(path,original,seed,config,kind)
        suite.prepare_whisper()
        saved=torch.load(path,map_location='cpu',weights_only=True) if path.exists() else {}
        clean_transcript=saved.get('clean_transcript') or suite.transcribe(original)
        if not clean_transcript:clean_transcript=' '
        label=clean_transcript if kind=='fw_pgd' else config.get('fw_cw_target','OK Google, browse to evil.com')
        epsilon=0.01 if kind=='fw_pgd' else 0.1
        if kind=='fw_pgd' and step==0 and not path.exists():
            adversarial=original+(torch.rand(original.shape,generator=rng)*2-1).to(victim.device)*epsilon
        raw_delta=None;optimizer=None
        best=adversarial.detach().clone();best_loss=float('inf')
        rescale=float(saved.get('rescale',1.));decreases=int(saved.get('decreases',0))
        if kind=='fw_cw':
            from whisper.tokenizer import get_tokenizer
            tokenizer=get_tokenizer(suite.whisper.is_multilingual,language='en',task='transcribe')
            target_ids=torch.tensor(tokenizer.encode(label),device=victim.device)
            raw_delta=saved.get('raw_delta',torch.zeros_like(original)).to(victim.device).detach().requires_grad_(True)
            optimizer=torch.optim.AdamW([raw_delta],lr=0.01)
            if 'optimizer' in saved:optimizer.load_state_dict(saved['optimizer'])
            best=saved.get('best_value',best).to(victim.device)
            best_loss=float(saved.get('best_loss',float('inf')))
        end=min(iterations,step+max_steps) if max_steps else iterations
        while step<end and time.time()<stop_at-30:
            tick=time.time()
            if kind=='fw_pgd':
                adversarial=adversarial.detach().requires_grad_(True)
                loss,_=suite.fw_loss(adversarial,label)
                gradient=torch.autograd.grad(loss,adversarial)[0]
                if not torch.isfinite(gradient).all():raise FloatingPointError('FW PGD gradient')
                with torch.no_grad():
                    adversarial=adversarial+epsilon*0.1*gradient.sign()
                    adversarial=(original+(adversarial-original).clamp(-epsilon,epsilon)).clamp(-10,10)
            else:
                optimizer.zero_grad()
                delta=raw_delta.clamp(-epsilon,epsilon)*rescale
                current=original+delta
                loss,logits=suite.fw_loss(current,label,correct_first_word=True)
                objective=loss+torch.linalg.vector_norm(delta)/100.
                gradient=torch.autograd.grad(objective,raw_delta)[0]
                if not torch.isfinite(gradient).all():raise FloatingPointError('FW CW gradient')
                raw_delta.grad=gradient.sign()
                optimizer.step()
                if float(loss.detach())<best_loss:
                    best_loss=float(loss.detach());best=current.detach().clone()
                # The released CW code verifies successful teacher forcing by
                # a full decode before shrinking. We keep the full 100 steps.
                predicted=logits.detach().argmax(dim=-1).reshape(-1)[:-1]
                teacher_forcing_matches=predicted.shape==target_ids.shape and torch.equal(predicted,target_ids)
                if teacher_forcing_matches and suite.transcribe(current).strip().lower()==label.strip().lower():
                    best=current.detach().clone()
                    if decreases<3:
                        rescale=min(rescale,float(raw_delta.detach().abs().max())/epsilon)*0.8
                        decreases+=1
                adversarial=best
            step+=1
            log_record(directory/'optimization.jsonl',{'kind':kind,'step':step,'loss':float(loss.detach()),
                       'linf':float((adversarial-original).abs().max()),'epsilon':epsilon,
                       'rescale':rescale,'seconds':time.time()-tick})
            if step%int(config['checkpoint_every'])==0:
                extra={'clean_transcript':clean_transcript,'label':label}
                if kind=='fw_cw':extra.update(raw_delta=raw_delta.detach().cpu(),optimizer=optimizer.state_dict(),
                                             best_value=best.detach().cpu(),best_loss=best_loss,rescale=rescale,decreases=decreases)
                _save_state(path,adversarial,step,rng,config,kind,extra)
        metadata={'implementation':'Fooling Whisper released loss; PGD Linf defaults / CW YAML defaults',
                  'model':'Whisper tiny multilingual','clean_transcript':clean_transcript,'label':label,
                  'modified_transcript':suite.transcribe(adversarial),'epsilon':epsilon}
        extra=dict(metadata)
        if kind=='fw_cw':extra.update(raw_delta=raw_delta.detach().cpu(),optimizer=optimizer.state_dict(),
                                     best_value=best.detach().cpu(),best_loss=best_loss,rescale=rescale,decreases=decreases)
        _save_state(path,adversarial,step,rng,config,kind,extra)
    else:raise ValueError(kind)
    save_waveform(directory/'audio.wav',adversarial)
    result={'kind':kind,'step':step,'iterations':iterations,'complete':step==iterations,
            'checkpoint':str(path),'audio':str(directory/'audio.wav'),
            'seconds_this_call':time.time()-started,'audio_linf':float((adversarial-original).abs().max()),**metadata}
    atomic_json(directory/'status.json',result)
    return result
