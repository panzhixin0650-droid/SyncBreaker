import argparse
import json
import time
import traceback
from functools import partial
from pathlib import Path
import torch
from .io import atomic_json, load_image, load_waveform, log_record, save_video_outputs
from .runtime import deadline_epoch


def main():
    import sys
    if len(sys.argv) > 1 and (sys.argv[1] == 'optimize' or '--image' in sys.argv):
        argv = sys.argv[2:] if sys.argv[1] == 'optimize' else sys.argv[1:]
        sp = argparse.ArgumentParser(description='Single-sample SyncBreaker protection & evaluation')
        sp.add_argument('--config', default='configs/round5_16of16.json')
        sp.add_argument('--image', default='examples/demo_portrait.png')
        sp.add_argument('--audio', default='examples/demo_audio_16k.wav')
        sp.add_argument('--output', default='outputs/demo_single')
        sp.add_argument('--audio-mode', default='auto',
                        choices=['auto', 'round5', 'dual_8khz', 'anti_clip', 'spectral_mask', 'legacy_caf'],
                        help='Audio optimizer: Round 5 16/16, Expansion 1/2/3, or legacy 3D U-Net CAF')
        sp.add_argument('--channel-set', default='none', choices=['none', 'resample_eot', 'resample_8k'],
                        help='Audio channel objective (use resample_eot for 8 kHz dual-path EOT defense)')
        sp.add_argument('--no-render', action='store_true')
        sargs = sp.parse_args(argv)
        from .single_sample import run_single_sample
        run_single_sample(sargs.config, sargs.image, sargs.audio, sargs.output,
                          render_videos=not sargs.no_render, channel_set=sargs.channel_set,
                          audio_mode=sargs.audio_mode)
        return
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/final_midpoint_full_audio.json')
    parser.add_argument('--manifest',default='data/manifest.json')
    parser.add_argument('--phase',choices=['attack','generate','all'],default='all')
    parser.add_argument('--split',choices=['dev','test','all'],default='dev')
    parser.add_argument('--protocol',default='all')
    parser.add_argument('--ids',default='')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--world-size',type=int,default=1)
    parser.add_argument('--max-seconds',type=int,default=1600)
    parser.add_argument('--max-steps',type=int,default=0)
    parser.add_argument('--streams',default='mis,caf')
    parser.add_argument('--variants',default='clean,mis,caf,joint')
    parser.add_argument('--generation-frames',type=int,default=0)
    parser.add_argument('--available-only',action='store_true',
                        help='Generate completed inputs and record pending variants for a resumable purification batch')
    parser.add_argument('--variant-sharding',action='store_true',
                        help='Shard independent (sample, variant) generation tasks instead of whole samples')
    parser.add_argument('--work-stealing',action='store_true',
                        help='Claim unfinished generation tasks using per-video file locks')
    args=parser.parse_args()
    stop_at=min(time.time()+args.max_seconds,deadline_epoch())
    from .single_sample import load_merged_config
    config=load_merged_config(Path(args.config))
    if args.phase!='generate' and any(key in config for key in ('image_noise_schedule','audio_noise_schedule')):
        raise ValueError('Schedule development requires its dedicated attack module; '
                         'the ordinary CLI only generates these completed inputs')
    if args.phase!='generate' and any(key in config for key in ('image_optimization_dtype','image_allow_tf32')):
        raise ValueError('Arithmetic development requires syncbreaker.mis_precision; '
                         'the ordinary CLI only generates these completed inputs')
    if args.phase!='generate' and 'image_weight_rule' in config:
        raise ValueError('Per-input weight development requires syncbreaker.mis_sample_weights; '
                         'the ordinary CLI only generates these completed inputs')
    if args.phase!='generate' and 'audio_injection_selection' in config:
        raise ValueError('Injection-location development requires syncbreaker.caf_injection; '
                         'the ordinary CLI only generates these completed inputs')
    if args.phase!='generate' and 'image_condition_update' in config:
        raise ValueError('Current-condition development requires syncbreaker.mis_current_condition; '
                         'the ordinary CLI only generates these completed inputs')
    if args.phase!='generate' and (
        config.get('audio_optimizer', {}).get('algorithm') == 'balance_guard'
        or config.get('image_optimizer', {}).get('algorithm') == 'mis_aligned_temporal_decoupled'
    ):
        raise ValueError(
            'Round 5 / branch-aligned configs use syncbreaker.single_sample (`python3 -m syncbreaker.cli optimize '
            '--config configs/round5_16of16.json`) or `service/inference.py`, not the legacy batch runner.'
        )
    manifest=json.loads(Path(args.manifest).read_text())
    if args.split!='all':manifest=[s for s in manifest if s['split']==args.split]
    if args.protocol!='all':manifest=[s for s in manifest if s['protocol']==args.protocol]
    if args.ids:
        requested=set(args.ids.split(','));manifest=[s for s in manifest if s['id'] in requested]
    if args.limit:manifest=manifest[:args.limit]
    variants_by_id=None
    if args.work_stealing:
        if args.phase!='generate':
            raise ValueError('Shared generation tasks require already optimized inputs')
        variants_by_id={s['id']:args.variants.split(',') for s in manifest}
    elif args.variant_sharding:
        if args.phase!='generate':
            raise ValueError('Variant sharding is for generation of already optimized inputs')
        from .sharding import variant_assignments
        variants_by_id=variant_assignments(manifest,args.variants.split(','),args.rank,args.world_size)
        manifest=[s for s in manifest if variants_by_id[s['id']]]
    else:
        manifest=manifest[args.rank::args.world_size]
    if not manifest:
        print('NO SAMPLES FOR RANK',args.rank,flush=True);return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    from .victim import HalloVictim
    from .attacks import run_mis,run_caf
    from .image_baselines import run_silencer,run_photoguard
    from .audio_baselines import run_audio_baseline
    from .sd_baselines import run_sd_baseline
    victim=HalloVictim(config)
    root=Path('outputs')/config['name']
    root.mkdir(parents=True,exist_ok=True)
    atomic_json(root/f'config_rank{args.rank}.json',config)
    atomic_json(root/f'attention_units_rank{args.rank}.json',victim.attention_units)
    for sample_index,sample in enumerate(manifest):
        if time.time()>stop_at-90:break
        directory=root/sample['id'];directory.mkdir(parents=True,exist_ok=True)
        atomic_json(directory/'sample.json',sample)
        image=load_image(sample['image']);waveform=load_waveform(sample['audio'])
        face=torch.load(sample['face'],map_location='cpu',weights_only=True)
        log_record(root/f'worker{args.rank}.jsonl',{'event':'sample_start','id':sample['id'],'phase':args.phase,'epoch':time.time()})
        seed=config['seed']+sum((i+1)*ord(c) for i,c in enumerate(sample['id']))
        if args.phase in ('attack','all'):
            for kind in args.streams.split(','):
                path=directory/kind/'status.json'
                if path.exists() and json.loads(path.read_text())['complete']:
                    continue
                functions={'mis':run_mis,'caf':run_caf,'silencer_i':run_silencer,'photoguard':run_photoguard}
                functions.update({k:partial(run_audio_baseline,kind=k) for k in ('aa_pgd','aa_cw','fw_pgd','fw_cw')})
                functions.update({k:partial(run_sd_baseline,kind=k) for k in ('advdm','mist','sds_plus','sds_minus')})
                for ablation,spec in config.get('ablation_attacks',{}).items():
                    if spec['stream']=='mis':
                        functions[ablation]=partial(run_mis,kind=ablation,intervals_override=spec['intervals'])
                    elif spec['stream']=='caf':
                        functions[ablation]=partial(run_caf,kind=ablation,intervals_override=spec['intervals'],targets_override=spec['targets'])
                    else:raise ValueError(spec)
                function=functions[kind]
                result=function(victim,image,waveform,face,directory,seed+(0 if kind=='mis' else 1000000),
                                stop_at,args.max_steps or None)
                log_record(root/f'worker{args.rank}.jsonl',{'event':'attack_progress','id':sample['id'],**result})
                if not result['complete'] and not args.max_steps:return
        if args.phase in ('generate','all'):
            generate_variants(victim,sample,directory,args,stop_at,
                              variants_by_id[sample['id']] if variants_by_id is not None else None)
        if time.time()>stop_at-90:break


def generate_variants(victim,sample,directory,args,stop_at,variants=None):
    from .sharding import task_lock
    inputs={'clean':[None,None],'mis':['mis',None],'caf':[None,'caf'],'joint':['mis','caf']}
    inputs.update(victim.config.get('variant_inputs',{}))
    for variant in args.variants.split(',') if variants is None else variants:
        gen_dir=directory/'generated'/variant
        if (gen_dir/'status.json').exists():continue
        # Measured 80-frame inference is 58--63s. Leave at least 95s for the
        # indivisible generation/save operation, scaling for longer clips.
        # The caller additionally reserves time before the 1800s GPU limit.
        if time.time()>stop_at-max(95,(args.generation_frames or sample['frames'])+15):return
        with task_lock(gen_dir,'.generation.lock',args.work_stealing) as claimed:
            if not claimed or (gen_dir/'status.json').exists():continue
            image_kind,audio_kind=inputs[variant]
            image_path=str(directory/image_kind/'image.png') if image_kind else sample['image']
            audio_path=str(directory/audio_kind/'audio.wav') if audio_kind else sample['audio']
            incomplete=[]
            for needed in [x for x in (image_kind,audio_kind) if x]:
                path=directory/needed/'status.json'
                if not path.exists() or not json.loads(path.read_text())['complete']:
                    incomplete.append(needed)
            if incomplete:
                if args.available_only and args.phase=='generate':
                    log_record(directory/'generation.jsonl',{'event':'generation_pending',
                               'variant':variant,'incomplete_inputs':incomplete})
                    continue
                raise RuntimeError(f'Cannot generate {variant}: incomplete inputs {incomplete}')
            from hallo.utils.util import FaceLandmarkDetectionError
            try:
                face=torch.load(sample['face'],map_location='cpu',weights_only=True) if not image_kind else victim.preprocess_image(image_path,directory/image_kind/'face_cache')
            except FaceLandmarkDetectionError as exc:
                error={'event':'generation_failed','id':sample['id'],'variant':variant,
                       'source_image':image_path,'source_audio':audio_path,
                       'stage':'input_face_landmarks','error':str(exc),'epoch':time.time(),
                       'metrics_available':False}
                atomic_json(gen_dir/'error.json',error)
                log_record(directory/'generation.jsonl',error)
                continue
            image=load_image(image_path);waveform=load_waveform(audio_path)
            log_path=directory/'generation.jsonl'
            started=time.time()
            def update(chunk,frames,seconds):
                log_record(log_path,{'variant':variant,'chunk':chunk,'frames':frames,'seconds':seconds})
            frames=victim.generate(image,waveform,face,args.generation_frames or sample['frames'],update)
            result=save_video_outputs(gen_dir,frames,audio_path)
            result.update(variant=variant,source_image=image_path,source_audio=audio_path,
                          seconds=time.time()-started,generation_seed=victim.config['generation_seed'])
            if image_kind:
                fallback=directory/image_kind/'face_cache'/(Path(image_path).stem+'_landmark_fallback.json')
                if fallback.exists():result['face_preprocessing_fallback']=json.loads(fallback.read_text())
            atomic_json(gen_dir/'status.json',result)
            log_record(log_path,{'event':'generation_complete',**result})


if __name__=='__main__':
    main()
