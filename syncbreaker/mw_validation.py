"""MW with the released validation split and default small.en model.

The README's paper settings are 10240 prefix samples and amplitude .02.
SyncBreaker's 100 updates replace the original multi-epoch stopping rule.
The previous four-clip/tiny experiment remains in outputs/mw unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import soundfile as sf
import torch
import torch.nn.functional as F

from .io import atomic_json,atomic_torch_save,load_waveform,save_waveform,log_record
from .runtime import deadline_epoch


CONFIG={'iterations':100,'seed':1,'prefix_samples':10240,'clip_value':0.02,
        'batch_size':16,'lr':0.001,'optimizer':'AdamW','optimizer_eps':1e-8,
        'model':'Whisper small.en','train_split':'LibriSpeech dev-other, full validation pool',
        'source':'vendor/prepend_acoustic_attack/src/attacker/audio_raw',
        'iteration_override':'100 optimizer updates, as specified by SyncBreaker section 4.1.1',
        'prefix_setting_source':'MW README paper-standard 0.64 seconds and amplitude .02'}
ROOT=Path('outputs/mw_validation_prefix')


def prepare():
    import fcntl
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'.prepare.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        _prepare_unlocked()


def _prepare_unlocked():
    status=json.loads((ROOT/'status.json').read_text())
    if not status['complete']:raise ValueError('MW validation prefix is not complete')
    prefix=load_waveform(ROOT/'prefix.wav')
    for sample in json.loads(Path('data/manifest.json').read_text()):
        directory=Path('outputs/mw_validation')/sample['id'];target=directory/'mw'
        target.mkdir(parents=True,exist_ok=True)
        atomic_json(directory/'sample.json',sample)
        generated=directory/'generated';generated.mkdir(exist_ok=True)
        clean=generated/'clean';origin=Path('outputs/main_v2')/sample['id']/'generated/clean'
        if not clean.exists() and (origin/'status.json').exists():clean.symlink_to(origin.resolve(),target_is_directory=True)
        if (target/'status.json').exists():continue
        original=load_waveform(sample['audio'])
        save_waveform(target/'audio.wav',torch.cat([prefix,original]))
        atomic_json(target/'status.json',{'complete':True,'step':100,'kind':'mw',
                    'universal_checkpoint':str(ROOT/'checkpoint.pt'),'config':CONFIG,
                    'prefix_samples':len(prefix),'original_samples':len(original),
                    'metric_note':'Omit input SNR/PESQ for the prefix-based method, paper section 4.1.2.'})
    # Give the corrected prefix a distinct purification input name, preserving
    # all existing tiny-prefix inputs and any videos made from them.
    for sample in json.loads(Path('data/manifest.json').read_text()):
        source=Path('outputs/mw_validation')/sample['id']/'mw'
        directory=Path('outputs/purification_inputs')/sample['id']
        directory.mkdir(parents=True,exist_ok=True)
        target=directory/'mw_validation'
        if not target.exists():target.symlink_to(source.resolve(),target_is_directory=True)


def train(stop):
    import whisper
    from whisper.tokenizer import get_tokenizer
    from .sharding import task_lock
    ROOT.mkdir(parents=True,exist_ok=True)
    with task_lock(ROOT,'.training.lock',True) as claimed:
        if not claimed:
            print('Another worker is training the same MW prefix; continue independent experiments.',flush=True)
            return
        status=ROOT/'status.json'
        if status.exists() and json.loads(status.read_text()).get('complete'):
            prepare();return
        data_path=Path('data/mw_validation/manifest.json')
        items=json.loads(data_path.read_text())
        data_sha=hashlib.sha256(data_path.read_bytes()).hexdigest()
        torch.set_num_threads(4);torch.manual_seed(CONFIG['seed'])
        torch.backends.cuda.matmul.allow_tf32=True
        model=whisper.load_model('assets/pretrained_models/whisper/small.en.pt',device='cuda').eval().requires_grad_(False)
        tokenizer=get_tokenizer(model.is_multilingual,language='en',task='transcribe')
        # The upstream loader right-pads every item to the global maximum.
        # Read only the current batch to retain that behavior without a full copy.
        padded_length=max(s['samples'] for s in items)
        prefix=torch.nn.Parameter(torch.rand(CONFIG['prefix_samples'],device='cuda'))
        optimizer=torch.optim.AdamW([prefix],lr=CONFIG['lr'],eps=CONFIG['optimizer_eps'])
        shuffle=torch.Generator(device='cpu').manual_seed(CONFIG['seed'])
        order=torch.randperm(len(items),generator=shuffle).tolist();cursor=0;step=0
        seen=set();checkpoint=ROOT/'checkpoint.pt'
        if checkpoint.exists():
            saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
            if saved['config']!=CONFIG or saved['training_manifest_sha256']!=data_sha:
                raise ValueError('MW validation checkpoint configuration/data mismatch')
            with torch.no_grad():prefix.copy_(saved['prefix'].cuda())
            optimizer.load_state_dict(saved['optimizer']);step=saved['step']
            order=saved['order'];cursor=saved['cursor'];seen=set(saved['seen_training_ids'])
            shuffle.set_state(saved['shuffle_state'])
        tokens=torch.tensor(tokenizer.sot_sequence_including_notimestamps,device='cuda').unsqueeze(0)
        def save():
            record={'complete':step==CONFIG['iterations'],'step':step,'config':CONFIG,
                    'training_pool_size':len(items),'training_manifest':str(data_path),
                    'training_manifest_sha256':data_sha,'seen_training_ids':sorted(seen),
                    'seen_training_count':len(seen),'global_audio_padding_samples':padded_length}
            atomic_torch_save(checkpoint,{'prefix':prefix.detach().cpu(),'optimizer':optimizer.state_dict(),
                              'order':order,'cursor':cursor,'shuffle_state':shuffle.get_state(),**record})
            save_waveform(ROOT/'prefix.wav',prefix)
            atomic_json(status,record)
        while step<CONFIG['iterations'] and time.time()<stop-45:
            if cursor==len(order):
                order=torch.randperm(len(items),generator=shuffle).tolist();cursor=0
            indexes=order[cursor:cursor+CONFIG['batch_size']]
            selected=[items[i] for i in indexes]
            audio=[]
            for item in selected:
                value,sr=sf.read(item['audio'],dtype='float32')
                if sr!=16000 or value.ndim!=1:raise ValueError(item['audio'])
                audio.append(F.pad(torch.from_numpy(value),(0,padded_length-len(value))))
            audio=torch.stack(audio).cuda();tick=time.time();optimizer.zero_grad(set_to_none=True)
            attacked=torch.cat([prefix.unsqueeze(0).expand(len(audio),-1),audio],dim=1)
            mel=whisper.log_mel_spectrogram(attacked,model.dims.n_mels,padding=whisper.audio.N_SAMPLES)
            mel=whisper.pad_or_trim(mel,whisper.audio.N_FRAMES)
            logits=model(mel,tokens.expand(len(audio),-1))[:,-1,:]
            targets=torch.full((len(audio),),tokenizer.eot,dtype=torch.long,device='cuda')
            loss=F.cross_entropy(logits,targets)
            loss.backward()
            if not torch.isfinite(loss) or not torch.isfinite(prefix.grad).all():
                raise FloatingPointError('MW validation loss or gradient')
            optimizer.step()
            with torch.no_grad():prefix.clamp_(-CONFIG['clip_value'],CONFIG['clip_value'])
            cursor+=len(indexes);step+=1;seen.update(s['id'] for s in selected)
            log_record(ROOT/'optimization.jsonl',{'step':step,'loss':float(loss.detach()),
                       'eot_first_fraction':float((logits.argmax(-1)==tokenizer.eot).float().mean()),
                       'prefix_linf':float(prefix.detach().abs().max()),'seconds':time.time()-tick,
                       'training_ids':[s['id'] for s in selected],'seen_training_count':len(seen)})
            if step%10==0:save()
        save()
        if step==CONFIG['iterations']:prepare()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['train','prepare'],required=True)
    parser.add_argument('--max-seconds',type=int,default=800)
    args=parser.parse_args()
    if args.phase=='train':train(min(time.time()+args.max_seconds,deadline_epoch()))
    else:prepare()
