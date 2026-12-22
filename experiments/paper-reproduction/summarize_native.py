"""Join native video scores with frozen input measurements and paper Tables 1–3."""
import json
from pathlib import Path
from statistics import mean


def read(file):
    return json.loads(file.read_text())


def run():
    folder = Path(__file__).resolve().parent
    prior = folder.parent / "syncbreaker-gpu-20261121"
    archive = read(prior / "formal-scores.json")
    original = archive["per_sample"]
    photo = read(folder / "portraits.json")["groups"]
    video = read(folder / "native-video-scores.json")
    landmark_updates = read(folder / "recovered-landmarks.json")["samples"]
    incomplete_tracks = {s for s, row in video.items()
                         if row["paired"]["m_lmd512_valid_frames"] < row["paired"]["frames_compared"]}
    assert set(landmark_updates) == incomplete_tracks
    for s, update in landmark_updates.items():
        row = video[s]
        assert all(row["paired"][k] == v for k, v in update["baseline_paired"].items())
        assert update["baseline_paired"]["m_lmd512_valid_frames"] <= update["paired"]["m_lmd512_valid_frames"] <= row["paired"]["frames_compared"]
        row["paired"].update(update["paired"])
        for arm in ("clean", "original"):
            row[arm]["mouth_motion"] = update["mouth_motion"][arm]
    recovered = read(folder / "recovered-sync.json")
    missing = {s for s, row in video.items() if row["original"]["sync"].get("confidence") is None}
    assert set(recovered) == missing
    scores = {s: (recovered[s] if s in missing else row["original"]["sync"])["confidence"]
              for s, row in video.items()}
    assert all(v is not None and v >= 0 for v in scores.values())
    fids = read(folder / "native-fid.json")
    execution = read(folder / "execution.json")
    assert len(video) == 100 and set(video) == set(original)
    assert len(execution) == 4 and all(w["rc"] == 0 and w["lease_released"] for w in execution)
    groups = {}
    for prefix, name in (("celeb_", "CelebA-HQ--LibriSpeech"), ("hdtf_", "HDTF")):
        ids = [s for s in video if s.startswith(prefix)]
        both = [s for s in ids if "paired" in video[s]]
        fid = fids[prefix]
        assert len(ids) == 50 and set(ids)-set(both) == set(fid["missing_ids"])
        assert fid["frames_per_distribution"] == 80*len(both) and fid["pairs_scored"] == len(both)
        target = archive["paper"][name]
        before = archive["groups"][name]["original"]
        metrics = {}
        def record(key, value, n, direction, directly_comparable=True):
            metrics[key] = {"paper":target[key], "previous_wrapper":before[key]["mean"], "measured":value,
                            "n":n, "direction":direction, "measured_minus_paper":value-target[key],
                            "meets_published_point_estimate": None if not directly_comparable else
                            (value>=target[key] if direction=="higher" else value<=target[key])}
        record("fid",fid["native_clean_vs_native_protected"],len(both),"higher")
        sync = [(s, scores[s]) for s in both]
        record("sync",mean(v for s,v in sync),len(sync),"lower",directly_comparable=False)
        metrics["sync"]["relaxed_tracking_samples"] = sum(s in missing for s in both)
        for key, direction in (("v_psnr","lower"),("v_ssim","lower"),("m_lmd512","higher")):
            vals = [video[s]["paired"][key] for s in both if video[s]["paired"][key] is not None]
            record(key,mean(vals),len(vals),direction,key!="m_lmd512")
        metrics["m_lmd512"].update(
            valid_frame_pairs=sum(video[s]["paired"]["m_lmd512_valid_frames"] for s in both),
            total_frame_pairs=sum(video[s]["paired"]["frames_compared"] for s in both),
        )
        for key, field in (("i_psnr","psnr"),("i_ssim","ssim")):
            record(key,photo["final_midpoint_full_audio"][prefix]["rgb"][field],len(ids),"higher")
        for key in ("snr","pesq"):
            vals = [original[s]["original"][key] for s in ids if original[s]["original"][key] is not None]
            record(key,mean(vals),len(vals),"higher")
        motion = []
        for s in both:
            a,b = [video[s][arm]["mouth_motion"]["aperture_span"] for arm in ("clean","original")]
            if a is not None and b is not None:
                motion.append((a,b))
        sync_paired = [(video[s]["clean"]["sync"].get("confidence"),v) for s,v in sync]
        sync_paired = [(a,b) for a,b in sync_paired if a is not None]
        assert len(motion) == len(ids) and all(metric["n"] == len(ids) for metric in metrics.values())
        groups[name] = {"n_inputs": len(ids), "n_paired_videos":len(both), "generation_failures":fid["missing_ids"],
            "metrics":metrics,"fid_controls":fid,
            "crossed_generation_fid":read(folder/(prefix.rstrip("_")+"-paired-fid-controls.json")),
            "paired_sync":{"n":len(sync_paired), "clean":mean(a for a,b in sync_paired),
                           "protected":mean(b for a,b in sync_paired),"lower":sum(b<a for a,b in sync_paired)},
            "mouth_aperture_10_to_90_percentile_span_normalized_by_width":{
                "n":len(motion), "clean":mean(a for a,b in motion), "protected":mean(b for a,b in motion),
                "smaller":sum(b<a for a,b in motion)},
            "same_input_native_vs_wrapper":{arm:{k:mean(video[s][arm]["same_input_native_vs_wrapper"][k]
                for s in both if video[s][arm]["same_input_native_vs_wrapper"][k] is not None)
                for k in ("v_psnr","v_ssim")} for arm in ("clean","original")},
            "input_quality_archived_gentler_full_test":photo["final_gentler_full_audio"][prefix]["rgb"],
            "input_quality_archived_halfstep_dev_only":dict(photo["refine_mis_halfstep"][prefix]["rgb"],
                                                             n=photo["refine_mis_halfstep"][prefix]["n"])}
    result = {
        "paper":"https://arxiv.org/html/2604.08405v3#S4.SS1",
        "generator":"https://github.com/fudan-generative-vision/hallo/tree/8fd7c572a3d43c2a9c1a5473219ce4fc1b6e3ed2",
        "inputs":"Frozen unscaled joint image and waveform. Dev and formal sample IDs are disjoint.",
        "generation_and_scope":{
            "protocols":"50 CelebA-HQ portraits paired with LibriSpeech and 50 original-audio HDTF first frames",
            "data":"50 distinct 1024-pixel native portraits and 50 distinct LibriSpeech test-clean files; 50 distinct HDTF clips from 50 source groups. First 3.2 seconds.",
            "fps":25,"audio_hz":16000,"pixels":[512,512],"frames_per_clip":80,
            "settings":"Public Hallo inference, default vocal separation, fp16, 40 DDIM steps, seed 42.",
            "local_differences":"Unused optional xformers import guarded, different Torch/CUDA version; audio separation ONNX uses CPU. Final RGB rounded to uint8 before video encoding.",
            "comparison_limits":"Exact authors' sample IDs, clip duration, metrics preprocessing and mouth landmark coordinate convention were not established. M-LMD is a 512-pixel measurement.",
            "primary_image_metrics":"Full-range RGB PSNR and Gaussian SSIM averaged over all 50 decoded PNG pairs per cohort."},
        "groups":groups, "archived_h264_check":read(folder/"encoded-fid.json"),
        "fid_mean_and_covariance_terms":read(folder/"fid-mean-covariance.json"),
        "secondary_fid_resize_check":read(folder/"fid-resize.json"),
        "secondary_video_metric_conventions":read(folder/"video-metric-conventions.json")["groups"],
        "descriptive_ssim_texture_check":read(folder/"ssim-by-texture.json"),
        "public_hallo_source_verification":read(folder/"upstream-verification.json"),
        "consultations":{label:{"model":read(folder/(label+"-fid-review.json"))["model"],
            "zero_tool_calls":read(folder/(label+"-fid-review.json"))["tool_calls"]==0}
            for label in ("verify_a","verify_b")},
        "workers":execution}
    (folder/"paper-results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    run()
