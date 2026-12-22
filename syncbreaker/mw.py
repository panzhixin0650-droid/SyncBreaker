"""Universal Muting Whisper prefix, 100 updates, learned only on development audio."""
import argparse
import json
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from .io import atomic_json,atomic_torch_save,load_waveform,save_waveform,log_record
from .runtime import deadline_epoch


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['train','prepare'],required=True)
    p.add_argument('--max-seconds',type=int,default=800)
    args=p.parse_args()
    stop_at=min(time.time()+args.max_seconds,deadline_epoch())
    config={'iterations':100,'seed':20261016,'prefix_samples':10240,'clip_value':0.02,
            'lr':0.001,'optimizer':'AdamW','model':'Whisper tiny multilingual',
            'source':'vendor/prepend_acoustic_attack/src/attacker/audio_raw',
            'train_split':'four independent LibriSpeech development clips'}
    root=Path('outputs/mw_prefix');root.mkdir(parents=True,exist_ok=True)
    path=root/'checkpoint.pt'
    manifest=json.loads(Path('data/manifest.json').read_text())
    if args.phase=='train':
        import whisper
        from whisper.tokenizer import get_tokenizer
        torch.set_num_threads(4)
        torch.manual_seed(config['seed'])
        model=whisper.load_model('assets/pretrained_models/whisper/tiny.pt',device='cuda').eval().requires_grad_(False)
        tokenizer=get_tokenizer(model.is_multilingual,language='en',task='transcribe')
        items=[s for s in manifest if s['split']=='dev' and s['protocol']=='CelebA-HQ--LibriSpeech']
        audio=torch.stack([load_waveform(s['audio']) for s in items]).cuda()
        prefix=torch.nn.Parameter(torch.rand(config['prefix_samples'],device='cuda'))
        optimizer=torch.optim.AdamW([prefix],lr=config['lr'],eps=1e-8)
        step=0
        if path.exists():
            saved=torch.load(path,map_location='cpu',weights_only=True)
            if saved['config']!=config:raise ValueError('MW checkpoint configuration mismatch')
            with torch.no_grad():prefix.copy_(saved['prefix'].to(prefix.device))
            optimizer.load_state_dict(saved['optimizer']);step=saved['step']
        tokens=torch.tensor(tokenizer.sot_sequence_including_notimestamps,device='cuda').unsqueeze(0).expand(len(audio),-1)
        def save():
            atomic_torch_save(path,{'prefix':prefix.detach().cpu(),'optimizer':optimizer.state_dict(),
                                   'step':step,'config':config,'training_ids':[s['id'] for s in items]})
            save_waveform(root/'prefix.wav',prefix)
            atomic_json(root/'status.json',{'complete':step==100,'step':step,'config':config,
                                           'training_ids':[s['id'] for s in items]})
        while step<100 and time.time()<stop_at-30:
            tick=time.time();optimizer.zero_grad()
            attacked=torch.cat([prefix.unsqueeze(0).expand(len(audio),-1),audio],dim=1)
            mel=whisper.log_mel_spectrogram(attacked,model.dims.n_mels,padding=whisper.audio.N_SAMPLES)
            mel=whisper.pad_or_trim(mel,whisper.audio.N_FRAMES)
            logits=model(mel,tokens)[:,-1,:]
            targets=torch.full((len(audio),),tokenizer.eot,dtype=torch.long,device='cuda')
            loss=F.cross_entropy(logits,targets)
            loss.backward()
            if not torch.isfinite(prefix.grad).all():raise FloatingPointError('MW prefix gradient')
            optimizer.step()
            with torch.no_grad():prefix.clamp_(-config['clip_value'],config['clip_value'])
            step+=1
            log_record(root/'optimization.jsonl',{'step':step,'loss':float(loss.detach()),
                       'eot_first_fraction':float((logits.argmax(-1)==tokenizer.eot).float().mean()),
                       'prefix_linf':float(prefix.detach().abs().max()),'seconds':time.time()-tick})
            if step%10==0:save()
        save()
    else:
        status=json.loads((root/'status.json').read_text())
        if not status['complete']:raise ValueError('MW universal optimization incomplete')
        prefix=load_waveform(root/'prefix.wav')
        for sample in manifest:
            directory=Path('outputs/mw')/sample['id'];target=directory/'mw'
            target.mkdir(parents=True,exist_ok=True)
            atomic_json(directory/'sample.json',sample)
            if (target/'status.json').exists():continue
            original=load_waveform(sample['audio'])
            save_waveform(target/'audio.wav',torch.cat([prefix,original]))
            atomic_json(target/'status.json',{'complete':True,'step':100,'kind':'mw',
                        'universal_checkpoint':str(path),'prefix_samples':len(prefix),'original_samples':len(original),
                        'metric_note':'Prefix breaks waveform alignment: omit input SNR/PESQ. Common first 80 generated frames used for output comparison.'})


if __name__=='__main__':main()
