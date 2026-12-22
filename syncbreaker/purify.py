"""Prepare the single-modality and mixed-stream settings of Tables 4--5."""
import argparse
import json
import time
from pathlib import Path
from .io import atomic_json,load_image,load_waveform,save_image,save_waveform,log_record
from .purification import Purifiers
from .runtime import deadline_epoch


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--root',default='outputs/purification')
    parser.add_argument('--split',default='test')
    parser.add_argument('--protocol',default='CelebA-HQ--LibriSpeech')
    parser.add_argument('--ids',default='')
    parser.add_argument('--image-streams',default='mis')
    parser.add_argument('--audio-streams',default='caf')
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--world-size',type=int,default=1)
    parser.add_argument('--work-stealing',action='store_true',
                        help='Claim independent input preparation samples from the shared pool')
    parser.add_argument('--max-seconds',type=int,default=1550)
    parser.add_argument('--images',default='jpeg,resize,diffpure')
    parser.add_argument('--audios',default='spectral_gating,spectral_subtraction')
    args=parser.parse_args()
    stop_at=min(time.time()+args.max_seconds,deadline_epoch())
    source=Path(args.source).resolve();root=Path(args.root)
    samples=[]
    for path in sorted(source.glob('*/sample.json')):
        sample=json.loads(path.read_text())
        if args.split!='all' and sample['split']!=args.split:continue
        if args.protocol!='all' and sample['protocol']!=args.protocol:continue
        if args.ids and sample['id'] not in args.ids.split(','):continue
        samples.append((path.parent,sample))
    manifest=json.loads(Path('data/manifest.json').read_text())
    order={s['id']:i for i,s in enumerate(manifest)}
    samples.sort(key=lambda item:order[item[1]['id']])
    purifiers=Purifiers()
    from .sharding import claimed_items
    assigned=samples if args.work_stealing else samples[args.rank::args.world_size]
    for src,sample in claimed_items(assigned,lambda item:root/item[1]['id'],'.purification_inputs.lock',args.work_stealing):
        if time.time()>stop_at-120:break
        directory=root/sample['id'];directory.mkdir(parents=True,exist_ok=True)
        (directory/'generated').mkdir(exist_ok=True)
        atomic_json(directory/'sample.json',sample)
        for part in ('mis','caf','generated/clean','generated/mis','generated/caf','generated/joint'):
            origin=src/part;target=directory/part
            if (origin/'status.json').exists() and not target.exists():target.symlink_to(origin,target_is_directory=True)
        seed=20261016+sum((i+1)*ord(c) for i,c in enumerate(sample['id']))
        jobs=[('image',args.images,s) for s in filter(None,args.image_streams.split(','))]
        jobs += [('audio',args.audios,s) for s in filter(None,args.audio_streams.split(','))]
        for modality,methods,stream in jobs:
            source_status=src/stream/'status.json'
            if not source_status.exists() or not json.loads(source_status.read_text()).get('complete'):continue
            for method in filter(None,methods.split(',')):
                if time.time()>stop_at-90:return
                target=directory/f'{stream}_{method}';target.mkdir(exist_ok=True)
                if (target/'status.json').exists():continue
                started=time.time()
                if modality=='image':
                    original=src/stream/'image.png'
                    value,details=purifiers.image(load_image(original),method,seed)
                    save_image(target/'image.png',value)
                else:
                    original=src/stream/'audio.wav'
                    value,details=purifiers.audio(load_waveform(original),method,seed)
                    save_waveform(target/'audio.wav',value)
                result={'id':sample['id'],'kind':target.name,'complete':True,'source':str(original),
                        'preset':details,'seed':seed,'seconds':time.time()-started,
                        'setting':'only one protected modality purified; other modality retained as specified by variant_inputs'}
                atomic_json(target/'status.json',result)
                log_record(root/f'purification_rank{args.rank}.jsonl',result)


if __name__=='__main__':main()
