"""Call the public 2023 ASRAdversarialAttacks source with its original backend."""
import importlib.util
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from .attacks import _save_state
from .io import atomic_json,log_record,save_waveform


class FunctionalTrace:
    def __init__(self,path,kind):self.path=path;self.kind=kind;self.steps=0
    def __getattr__(self,name):return getattr(F,name)
    def ctc_loss(self,*args,**kwargs):
        value=F.ctc_loss(*args,**kwargs)
        if not torch.isfinite(value):raise FloatingPointError(f'{self.kind}: nonfinite CTC loss')
        self.steps+=1
        log_record(self.path,{'kind':self.kind,'step':self.steps,'ctc_loss':float(value.detach())})
        return value


class HistoricalAA:
    def __init__(self,device):
        import torchaudio
        bundle=torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model=bundle.get_model().to(device).eval().requires_grad_(False)
        source=Path('vendor/ASRAdversarialAttacks-paper/AdversarialAttacks.py')
        spec=importlib.util.spec_from_file_location('aa_paper_original',source)
        self.module=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.module)
        # Replace only notebook display with an ordinary iterator. Math is unchanged.
        self.module.tqdm=lambda iterable,**kwargs:iterable
        self.attacker=self.module.ASRAttacks(self.model,device,bundle.get_labels())
        self.provenance=json.loads(Path('evidence/aa-historical-source.json').read_text())
        self.weight_path=getattr(bundle,'_path',None)


def run_historical_aa(victim,image,waveform,face,output_dir,seed,stop_at,max_steps=None,kind='aa_pgd'):
    if max_steps:raise ValueError('Original AA API is executed as one complete 100-step call')
    if not hasattr(victim,'historical_aa'):victim.historical_aa=HistoricalAA(victim.device)
    suite=victim.historical_aa
    config=dict(victim.config)
    directory=Path(output_dir)/kind;directory.mkdir(parents=True,exist_ok=True)
    path=directory/'checkpoint.pt'
    original=waveform.to(victim.device,dtype=torch.float32).reshape(1,-1)
    iterations=int(config['iterations'])
    # These calls are short relative to a request and finish before video generation.
    if time.time()>stop_at-90:
        result={'kind':kind,'step':0,'iterations':iterations,'complete':False,
                'reason':'Insufficient remaining time for the indivisible original API call'}
        atomic_json(directory/'status.json',result)
        return result
    torch.manual_seed(seed)
    started=time.time()
    with torch.no_grad():clean_transcript=suite.attacker.INFER(original)
    trace=FunctionalTrace(directory/'optimization.jsonl',kind)
    suite.module.F=trace
    # Disabling the old CW early exit is required by SyncBreaker's 100 iterations.
    overrides={'num_iter':iterations,'early_stop':False}
    if kind=='aa_pgd':value=suite.attacker.PGD_ATTACK(original,**overrides)
    elif kind=='aa_cw':value=suite.attacker.CW_ATTACK(original,**overrides)
    else:raise ValueError(kind)
    if trace.steps!=iterations:raise RuntimeError(f'Original AA ran {trace.steps}, expected {iterations}')
    adversarial=torch.as_tensor(value,device=victim.device,dtype=torch.float32).reshape(-1)
    if not torch.isfinite(adversarial).all():raise FloatingPointError('Original AA produced invalid audio')
    with torch.no_grad():modified_transcript=suite.attacker.INFER(adversarial.reshape(1,-1))
    metadata={'implementation':'Original ASRAdversarialAttacks public main branch, math unchanged',
              'commit':suite.provenance['commit'],'backend':'torchaudio WAV2VEC2_ASR_BASE_960H',
              'weight_file':suite.weight_path,'parameters_override':overrides,
              'original_defaults':({'epsilon':0.3,'alpha':0.01,'targeted':False} if kind=='aa_pgd' else
                                   {'epsilon':0.3,'c':1e-4,'learning_rate':0.01,'optimizer':'SGD','search_eps':False,'targeted':False}),
              'clean_transcript':clean_transcript,'modified_transcript':modified_transcript}
    rng=torch.Generator(device='cpu').manual_seed(seed)
    _save_state(path,adversarial,iterations,rng,config,kind,metadata)
    save_waveform(directory/'audio.wav',adversarial)
    result={'kind':kind,'step':iterations,'iterations':iterations,'complete':True,
            'checkpoint':str(path),'audio':str(directory/'audio.wav'),
            'seconds_this_call':time.time()-started,
            'audio_linf':float((adversarial-original.reshape(-1)).abs().max()),**metadata}
    atomic_json(directory/'status.json',result)
    return result
