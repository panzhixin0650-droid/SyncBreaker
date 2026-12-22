"""Compare audio-only and joint protection at the exact same resampled waveform."""
from pathlib import Path
import time
import numpy as np
from score_export import case, old, samples, read, sha, write, file_pair

pending = [(key, sample, arm) for key,sample in samples.items() for arm in ("baseline","dual","single","lowband")]
deadline = time.monotonic() + 3600
while pending:
    for key,sample,arm in pending.copy():
        dest = case / "public" / key
        out = dest / ("compare-" + arm + ".json")
        if not out.exists():
            inputs = [dest/(s+"-"+arm+".json") for s in ("audio","joint")]
            if not all(p.is_file() for p in inputs):
                continue
            a,b = map(read, inputs)
            assert a["audioSha256"] == b["audioSha256"] and a["imageSha256"] != b["imageSha256"]
            assert a["settingsSha256"] == b["settingsSha256"]
            paths = [p/"paper-alignment/native"/sample/arm/"frames.npy" for p in (old,case)]
            assert [sha(p) for p in paths] == [a["frameSha256"],b["frameSha256"]]
            wave=old/"formal/inputs"/sample/(arm+".wav")
            assert sha(wave)==a["audioSha256"]
            video=file_pair(out.with_suffix(".mp4"),*(np.load(p,mmap_mode="r") for p in paths),wave)
            write(out, dict(**video, leftFrameSha256=a["frameSha256"], rightFrameSha256=b["frameSha256"], audioSha256=a["audioSha256"]))
            print("Compared",key,arm,flush=True)
        pending.remove((key,sample,arm))
    if pending:
        if time.monotonic()>deadline: raise TimeoutError(pending)
        time.sleep(5)
