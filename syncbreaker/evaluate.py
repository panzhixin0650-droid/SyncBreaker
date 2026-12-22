import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .io import atomic_json,load_image,load_waveform,log_record
from .runtime import deadline_epoch
from .metrics import Evaluator,video_pixel_metrics,mouth_landmark_distance,image_metrics,audio_metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',default='outputs/attack_v1')
    parser.add_argument('--split',default='dev')
    parser.add_argument('--ids',default='')
    parser.add_argument('--rank',type=int,default=0)
    parser.add_argument('--world-size',type=int,default=1)
    parser.add_argument('--max-seconds',type=int,default=1500)
    parser.add_argument('--version',default='metrics_v1')
    parser.add_argument('--variants',default='')
    parser.add_argument('--cpu-workers',type=int,default=0,
                        help='0 uses the measured-equivalent runtime recommendation, otherwise explicit worker count')
    parser.add_argument('--variant-sharding',action='store_true')
    parser.add_argument('--work-stealing',action='store_true',
                        help='Claim unfinished evaluations; share individual videos when clean caches already exist')
    args=parser.parse_args()
    torch.set_num_threads(4)
    stop_at=min(time.time()+args.max_seconds,deadline_epoch())
    root=Path(args.root)
    directories=[]
    for path in sorted(root.glob('*/sample.json')):
        sample=json.loads(path.read_text())
        if args.split!='all' and sample['split']!=args.split:continue
        if args.ids and sample['id'] not in args.ids.split(','):continue
        directories.append(path.parent)
    # Match CLI generation/purification sharding. A rank can then evaluate its
    # own completed samples while other ranks are still finishing theirs.
    manifest_path=Path('data/manifest.json')
    if manifest_path.exists():
        order={s['id']:i for i,s in enumerate(json.loads(manifest_path.read_text()))}
        directories.sort(key=lambda d:order.get(d.name,len(order)))
    variants_by_id=None
    if args.work_stealing:
        pass
    elif args.variant_sharding:
        if not args.variants or not manifest_path.exists():
            raise ValueError('Variant sharding needs the manifest and an explicit variant order')
        from .sharding import variant_assignments
        selected=[s for s in json.loads(manifest_path.read_text())
                  if (args.split=='all' or s['split']==args.split)
                  and (not args.ids or s['id'] in args.ids.split(','))]
        variants_by_id=variant_assignments(selected,args.variants.split(','),args.rank,args.world_size)
        directories=[d for d in directories if variants_by_id.get(d.name)]
    else:
        directories=directories[args.rank::args.world_size]
    if not directories:return
    # Purification comparisons can have 39 conditions for only ten portraits.
    # Once clean geometry is immutable, independent videos need no shared
    # sample writer: locking each video keeps all ranks useful at the tail.
    # Fall back to the existing sample lock if any clean cache is missing.
    clean_cache_names=['status.json','frames.npy','boxes.npy','landmarks.npy','features.npy',args.version+'.json']
    if args.version=='metrics_v2':clean_cache_names+=['dlib_rgb_512.npy','dlib_rgb_256.npy']
    shared_variants=(args.work_stealing and bool(args.variants)
                     and 'clean' not in args.variants.split(',')
                     and all((d/'generated/clean'/name).exists()
                             for d in directories for name in clean_cache_names))
    print(json.dumps({'event':'evaluation_sharding','rank':args.rank,
                      'mode':'shared_videos_cached_clean' if shared_variants else
                             ('shared_samples' if args.work_stealing else 'fixed'),
                      'clean_caches_read_only':shared_variants}),flush=True)
    evaluator=Evaluator()
    # face_alignment turns cuDNN autotuning on unconditionally (api.py
    # FaceAlignment.__init__ and detection/sfd/detect.py batch_detect), and
    # Evaluator builds a FaceAlignment, so every evaluation process had
    # autotuning enabled before SyncNet's convolutions ran. Under concurrent
    # load the timed algorithm choice differs between processes, which changed
    # the scores: measured by syncbreaker.cudnn_benchmark_probe (request
    # 8d6486f9925a4d17a2fc9a6a6ee71c9e), one fixed video scored 3x in each of 8
    # concurrent workers gave 9 distinct values spanning 1.995 -- two workers
    # returned 0.384/0.620/0.643 against the correct 2.378 -- while pinning the
    # flag off gave one bit-identical value across all 24 scorings. That is the
    # confirmed cause of the 14/120 irreproducible records found in the audit.
    # Pinned after the build, and again before each sync_score below, because
    # the face detector re-enables it on every batch_detect call.
    torch.backends.cudnn.benchmark=False
    cpu_workers=args.cpu_workers
    if cpu_workers==0:
        benchmark=Path('evidence/cpu-metric-parallelism.json')
        saved=json.loads(benchmark.read_text()) if benchmark.exists() else {}
        cpu_workers=saved.get('recommended_workers',1) if saved.get('equivalent') else 1
    if cpu_workers<1:raise ValueError('cpu-workers must be nonnegative')
    pixel_pool=ThreadPoolExecutor(max_workers=cpu_workers) if cpu_workers>1 else None
    dlib_model=None
    if args.version=='metrics_v2':
        from .landmarks import DlibLandmarks,cached_landmarks,centered_mouth_distance
        dlib_model=DlibLandmarks(workers=cpu_workers)
    from .sharding import claimed_items
    for directory in claimed_items(directories,lambda d:d,'.evaluation.lock',args.work_stealing and not shared_variants):
        sample=json.loads((directory/'sample.json').read_text())
        clean_dir=directory/'generated/clean'
        if not (clean_dir/'status.json').exists():continue
        # Reused formal clean videos already have face geometry. With the
        # validated CPU parallelism, one new video takes about 4--7 seconds;
        # keep 40 seconds at sample entry and the existing 30-second inner
        # reserve. New clean geometry retains the original 90-second reserve.
        reserve=40 if cpu_workers>1 and (clean_dir/'landmarks.npy').exists() else 90
        if time.time()>stop_at-reserve:break
        clean=np.load(clean_dir/'frames.npy',mmap_mode='r')
        clean_audio=load_waveform(sample['audio']).numpy()
        if not (clean_dir/'landmarks.npy').exists():
            boxes,points=evaluator.geometry(clean)
            np.save(clean_dir/'boxes.npy',boxes);np.save(clean_dir/'landmarks.npy',points)
        clean_points=np.load(clean_dir/'landmarks.npy')
        generated_directories=(d for d in sorted((directory/'generated').iterdir())
                               if d.is_dir() and (not args.variants or d.name in args.variants.split(',')))
        for gen_dir in claimed_items(generated_directories,lambda d:d,
                                     '.evaluation.lock',args.work_stealing):
            if time.time()>stop_at-30:return
            if not (gen_dir/'status.json').exists():continue
            result_path=gen_dir/(args.version+'.json')
            if result_path.exists():continue
            started=time.time()
            generation=json.loads((gen_dir/'status.json').read_text())
            if args.variants and generation['variant'] not in args.variants.split(','):continue
            if variants_by_id is not None and generation['variant'] not in variants_by_id[directory.name]:continue
            frames=np.load(gen_dir/'frames.npy',mmap_mode='r')
            if not (gen_dir/'features.npy').exists():np.save(gen_dir/'features.npy',evaluator.fid_features(frames))
            if not (gen_dir/'landmarks.npy').exists():
                boxes,points=evaluator.geometry(frames)
                np.save(gen_dir/'boxes.npy',boxes);np.save(gen_dir/'landmarks.npy',points)
            boxes=np.load(gen_dir/'boxes.npy');points=np.load(gen_dir/'landmarks.npy')
            result={'id':sample['id'],'protocol':sample['protocol'],'split':sample['split'],
                    'variant':generation['variant'],'source_audio':generation['source_audio'],
                    'source_image':generation['source_image'],'num_frames':len(frames),'metric_version':args.version,
                    **video_pixel_metrics(clean,frames,pool=pixel_pool),**mouth_landmark_distance(clean_points,points)}
            crops,info=evaluator.sync_crops(frames,boxes)
            result.update(info)
            if crops is not None:
                # geometry() above ran the face detector, which re-enables
                # autotuning inside batch_detect; reassert before scoring.
                torch.backends.cudnn.benchmark=False
                result['sync_clean_audio']=evaluator.sync_score(crops,clean_audio)
                driving=load_waveform(generation['source_audio']).numpy()
                result['sync_driving_audio']=evaluator.sync_score(crops,driving) if generation['source_audio']!=sample['audio'] else result['sync_clean_audio']
            else:
                result['sync_clean_audio']=None;result['sync_driving_audio']=None
            a=load_image(sample['image']).permute(1,2,0).numpy()
            b=load_image(generation['source_image']).permute(1,2,0).numpy()
            result['input_image']=image_metrics(a,b)
            audio_kind=Path(generation['source_audio']).parent.name
            image_kind=Path(generation['source_image']).parent.name
            if audio_kind=='mw' or audio_kind.startswith('mw_'):
                result['input_audio']={'snr_db':None,'pesq_wb':None,'peak_relative_db':None,'linf':None,
                                       'omitted_reason':'MW prepends a prefix and breaks waveform alignment (paper section 4.1.2).'}
            else:
                result['input_audio']=audio_metrics(clean_audio,load_waveform(generation['source_audio']).numpy())
            if args.version=='metrics_v2':
                result['m_lmd_method']='dlib68 RGB gray, native 512px; mouth20 independently centered, no scale alignment'
                for size in (512,256):
                    clean_dlib=cached_landmarks(dlib_model,clean_dir,clean,size)
                    generated_dlib=cached_landmarks(dlib_model,gen_dir,frames,size)
                    result.update(centered_mouth_distance(clean_dlib,generated_dlib,f'm_lmd_dlib_{size}'))
                result.update(centered_mouth_distance(clean_points,points,'m_lmd_fan_centered_512'))
                relative_db=result['input_audio']['peak_relative_db']
                result['audio_peak_budget_valid']=relative_db is None or relative_db<=-30+1e-3
                result['image_budget_valid']=result['input_image']['linf']<=16/255+1e-6
                result['audio_budget_applicable']=audio_kind=='caf' or (audio_kind.startswith('caf_') and audio_kind.rsplit('_',1)[-1].isdigit())
                # Applicability means "a protected IMAGE is present in this cell",
                # which is true for every mis_* variant. The earlier predicate only
                # accepted a numeric suffix (mis_3), so the NAMED arms mis_shaped,
                # mis_shaped2..7 were all marked inapplicable even though each
                # carries a protected image whose L_inf was checked and is at the
                # cap. image_budget_valid was always computed correctly; only this
                # marker was wrong, and the aggregate uses it to decide whether a
                # violation counts -- so a FALSE here could hide a real violation.
                # Historical sidecars keep the old False and are NOT rewritten;
                # the budget for those cells was verified independently instead.
                result['image_budget_applicable']=image_kind in ('mis','silencer_i','photoguard','advdm','mist','sds_plus','sds_minus') or image_kind.startswith('mis_')
            result['seconds']=time.time()-started
            result['cpu_metric_workers']=cpu_workers
            # Recorded so a later audit can tell records scored with autotuning
            # pinned off from the earlier ones that were not.
            result['cudnn_benchmark']=bool(torch.backends.cudnn.benchmark)
            atomic_json(result_path,result)
            log_record(root/f'evaluation_rank{args.rank}.jsonl',result)
        if shared_variants:
            # This preview contains only the already-complete main conditions.
            # One writer is sufficient; existing main-purification previews
            # need no redraw when additional baseline conditions are evaluated.
            if args.rank==0 and not (directory/'comparison.png').exists():make_preview(directory)
        elif variants_by_id is None or args.rank==0:
            make_preview(directory)


def make_preview(directory):
    from PIL import Image,ImageDraw
    variants=[x for x in ('clean','mis','caf','joint') if (directory/'generated'/x/'frames.npy').exists()]
    if not variants:return
    canvas=Image.new('RGB',(1104,len(variants)*256),'white')
    draw=ImageDraw.Draw(canvas)
    for row,variant in enumerate(variants):
        frames=np.load(directory/'generated'/variant/'frames.npy',mmap_mode='r')
        draw.text((8,row*256+12),variant,fill='black')
        for column,index in enumerate(np.linspace(0,len(frames)-1,4,dtype=int)):
            canvas.paste(Image.fromarray(frames[index]).resize((256,256)),(80+column*256,row*256))
    canvas.save(directory/'comparison.png')


if __name__=='__main__':main()
