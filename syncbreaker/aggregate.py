import argparse
import json
from pathlib import Path
import numpy as np
from .io import atomic_json


def fid_from_features(a,b):
    a=a.astype(np.float64);b=b.astype(np.float64)
    am=a.mean(axis=0);bm=b.mean(axis=0)
    ac=a-am;bc=b-bm
    mean_term=np.sum((am-bm)**2)
    if len(a)*len(b)<a.shape[1]**2:
        # Exact low-rank identity for small development sets; same unbiased covariance FID.
        cross=ac@bc.T/np.sqrt((len(a)-1)*(len(b)-1))
        trace=np.linalg.svd(cross,compute_uv=False).sum()
        return float(max(0,mean_term+np.sum(ac**2)/(len(a)-1)+np.sum(bc**2)/(len(b)-1)-2*trace))
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(am,np.cov(a,rowvar=False),bm,np.cov(b,rowvar=False)))


def mean_at(records,path):
    values=[]
    for record in records:
        value=record
        for key in path.split('.'):
            if value is None:break
            value=value.get(key)
        if value is not None and np.isfinite(value):values.append(float(value))
    return {'mean':float(np.mean(values)) if values else None,'count':len(values),
            'std':float(np.std(values,ddof=1)) if len(values)>1 else None}


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--split',default='test')
    p.add_argument('--ids',default='');p.add_argument('--tag',default='')
    p.add_argument('--reuse-fid',action='store_true',help='Reuse FID only for identical sample IDs and unchanged metric/feature files')
    p.add_argument('--version',default='metrics_v1');args=p.parse_args()
    root=Path(args.root);groups={}
    suffix='' if args.version=='metrics_v1' else '_'+args.version
    tag='_'+args.tag if args.tag else ''
    output_path=root/f'aggregate_{args.split}{tag}{suffix}.json'
    previous={};previous_time=0
    if args.reuse_fid and output_path.exists():
        previous_time=output_path.stat().st_mtime_ns
        previous={(r['protocol'],r['variant']):r for r in json.loads(output_path.read_text())}
    full_previous={};full_previous_time=0
    full_path=root/f'aggregate_{args.split}{suffix}.json'
    if args.reuse_fid and full_path!=output_path and full_path.exists():
        full_previous_time=full_path.stat().st_mtime_ns
        full_previous={(r['protocol'],r['variant']):r for r in json.loads(full_path.read_text())}
    for path in root.glob(f'*/generated/*/{args.version}.json'):
        record=json.loads(path.read_text())
        if args.split!='all' and record['split']!=args.split:continue
        if args.ids and record['id'] not in args.ids.split(','):continue
        groups.setdefault((record['protocol'],record['variant']),[]).append((path,record))
    rows=[]
    names=['v_psnr','v_ssim','m_lmd_512','m_lmd_256','landmark_coverage','face_detection_coverage',
           'sync_clean_audio.confidence','sync_driving_audio.confidence','input_image.psnr','input_image.ssim',
           'input_audio.snr_db','input_audio.pesq_wb','input_audio.peak_relative_db']
    if args.version=='metrics_v2':
        names+=['m_lmd_dlib_512','m_lmd_dlib_256','m_lmd_dlib_512_coverage','m_lmd_dlib_256_coverage',
                'm_lmd_fan_centered_512']
    for (protocol,variant),items in sorted(groups.items()):
        records=[r for _,r in items]
        row={'protocol':protocol,'variant':variant,'n':len(records),'ids':[r['id'] for r in records]}
        row['audio_budget_violations']=[r['id'] for r in records if r.get('audio_peak_budget_valid') is False and r.get('audio_budget_applicable',True)]
        row['image_budget_violations']=[r['id'] for r in records if r.get('image_budget_valid') is False and r.get('image_budget_applicable',True)]
        row.update({name:mean_at(records,name) for name in names})
        if variant=='clean':row['fid']=0.
        else:
            sources=[p for path,_ in items for p in
                     (path,path.parent/'features.npy',path.parent.parent/'clean/features.npy')]
            candidates=[(previous.get((protocol,variant)),previous_time,output_path),
                        (full_previous.get((protocol,variant)),full_previous_time,full_path)]
            reusable=False
            for old,cache_time,cache_path in candidates:
                reusable=(old is not None and sorted(old['ids'])==sorted(row['ids'])
                          and all(p.exists() and p.stat().st_mtime_ns<=cache_time for p in sources))
                if reusable:break
            if reusable:
                row['fid']=old['fid']
                print(json.dumps({'event':'fid_cache_reuse','protocol':protocol,'variant':variant,
                                  'n':len(records),'source':str(cache_path)}),flush=True)
            else:
                clean=np.concatenate([np.load(path.parent.parent/'clean/features.npy') for path,_ in items])
                protected=np.concatenate([np.load(path.parent/'features.npy') for path,_ in items])
                row['fid']=fid_from_features(clean,protected)
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    atomic_json(output_path,rows)
    lmd_key='m_lmd_dlib_512' if args.version=='metrics_v2' else 'm_lmd_256'
    lmd_label='M-LMD(dlib512,去平移)' if args.version=='metrics_v2' else 'M-LMD(FAN256,原坐标)'
    lines=[f'| 数据 | 方法 | n | V-PSNR | V-SSIM | FID | Sync(驱动/原音频) | {lmd_label} | I-PSNR/I-SSIM | SNR/PESQ |',
           '| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |']
    def v(row,key):
        x=row[key]['mean'];return '—' if x is None else f'{x:.3f}'
    for r in rows:
        lines.append(f"| {r['protocol']} | {r['variant']} | {r['n']} | {v(r,'v_psnr')} | {v(r,'v_ssim')} | {r['fid']:.3f} | {v(r,'sync_driving_audio.confidence')}/{v(r,'sync_clean_audio.confidence')} | {v(r,lmd_key)} | {v(r,'input_image.psnr')}/{v(r,'input_image.ssim')} | {v(r,'input_audio.snr_db')}/{v(r,'input_audio.pesq_wb')} |")
    if any(r['audio_budget_violations'] or r['image_budget_violations'] for r in rows):
        lines+=['','注意：存在输入扰动预算违规样本，此表不能作为有效主结果；详情见JSON。']
    (root/f'aggregate_{args.split}{tag}{suffix}.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':main()
