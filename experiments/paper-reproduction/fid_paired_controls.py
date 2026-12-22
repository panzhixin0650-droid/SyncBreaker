"""Cross old and public Hallo feature distributions and leave out one video pair at a time."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg


def stats(x):
    return len(x), x.sum(axis=0), x.T @ x


def subtract(full, omitted):
    return tuple(a-b for a,b in zip(full, omitted))


def moments(acc):
    n, sums, products = acc
    mean = sums / n
    cov = (products - np.outer(sums, mean)) / (n-1)
    return mean, (cov+cov.T)*0.5


def covariance_root(cov):
    vals, vecs = linalg.eigh(cov, driver="evd",check_finite=False)
    assert vals.min() > -1e-8
    return (vecs * np.sqrt(vals.clip(min=0))) @ vecs.T


def distance(a, b, root):
    am, ac = a
    bm, bc = b
    product = (root @ bc) @ root
    vals = linalg.eigvalsh((product+product.T)*0.5, driver="evd",check_finite=False)
    assert vals.min() > -1e-7
    return float(np.sum((am-bm)**2) + ac.trace() + bc.trace() - 2*np.sqrt(vals.clip(min=0)).sum())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trial",type=Path)
    cli.add_argument("prefix",choices=("celeb_","hdtf_"))
    args=cli.parse_args()
    base=args.trial.resolve()
    study=base/"paper-alignment"
    fid=json.loads((study/"native-fid.json").read_text())[args.prefix]
    names=json.loads((base/"formal/inputs/ids.json").read_text())
    ids=[s for s in names if s.startswith(args.prefix) and s not in fid["missing_ids"]]
    assert len(ids)==fid["pairs_scored"]
    sources = ("wrapper","public")
    arms = ("clean","original")
    blocks, full, moment, roots = {}, {}, {}, {}
    for src in sources:
        for arm in arms:
            def path(s):
                if src=="wrapper":
                    return base/"formal/cpu_fid"/s/(arm+".npy")
                return study/"native"/s/arm/"features.npy"
            x=np.stack([np.load(path(s)) for s in ids]).astype(np.float64)
            assert x.shape==(len(ids),80,2048) and np.isfinite(x).all()
            key=src,arm
            blocks[key]=x
            full[key]=stats(x.reshape(-1,2048))
            moment[key]=moments(full[key])
            if arm=="clean":
                roots[src]=covariance_root(moment[key][1])
    matrix={cs:{ps:distance(moment[cs,"clean"],moment[ps,"original"],roots[cs]) for ps in sources}
            for cs in sources}
    oo,on=matrix["wrapper"]["wrapper"],matrix["wrapper"]["public"]
    no,nn=matrix["public"]["wrapper"],matrix["public"]["public"]
    assert abs(oo-fid["wrapper_clean_vs_wrapper_protected_on_identical_ids"])<1e-4
    assert abs(nn-fid["native_clean_vs_native_protected"])<1e-4
    result={"n_clips":len(ids),"rows_clean_columns_protected":matrix,
            "total_public_minus_wrapper":nn-oo,
            "symmetric_endpoint_contributions":{"clean":((no-oo)+(nn-on))/2,
                "protected":((on-oo)+(nn-no))/2},
            "difference_in_differences":nn-no-on+oo}
    name=study/(args.prefix.rstrip("_")+"-paired-fid-controls.json")
    def save():
        tmp=name.with_suffix(".partial")
        tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
        tmp.replace(name)
    save()
    print("matrix",matrix,flush=True)
    removed={}
    for i,s in enumerate(ids):
        row={}
        for src in sources:
            clean,protected=[moments(subtract(full[src,arm],stats(blocks[src,arm][i]))) for arm in arms]
            row[src]=distance(clean,protected,covariance_root(clean[1]))
        row["public_minus_wrapper"]=row["public"]-row["wrapper"]
        removed[s]=row
        if (i+1)%10==0:
            print("leave-one-pair",i+1,flush=True)
    result["delete_one_paired_clip"]={"n_per_recalculation":len(ids)-1,"per_omitted_sample":removed}
    for key in ("public","wrapper","public_minus_wrapper"):
        scores=np.array([v[key] for v in removed.values()])
        result["delete_one_paired_clip"][key]={"min":float(scores.min()),"max":float(scores.max()),
            "jackknife_standard_error_local":float(np.sqrt((len(ids)-1)/len(ids)*np.sum((scores-scores.mean())**2)))}
    result["scope"]="Clip-level local sensitivity; no author sample identities or repeated author scores. Crossed distances are diagnostic."
    save()


if __name__=="__main__":
    main()
