"""Make playback for the first fully rendered pair in each frozen cohort."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trial", type=Path)
    cli.add_argument("prefix", choices=["celeb_", "hdtf_"])
    args = cli.parse_args()
    study = args.trial / "paper-alignment"
    inputs = args.trial / "formal/inputs"
    names = json.loads((inputs / "ids.json").read_text())
    for name in (s for s in names if s.startswith(args.prefix)):
        folder = study / "native" / name
        receipts = [json.loads((folder/arm/"render.json").read_text()) for arm in ("clean", "original")]
        if all(r["status"] == "rendered" for r in receipts):
            break
    else:
        raise ValueError("No complete pair")
    output = study / "previews"
    output.mkdir(exist_ok=True)
    frames = [np.load(folder/arm/"frames.npy", mmap_mode="r") for arm in ("clean", "original")]
    assert all(v.shape == (80, 512, 512, 3) for v in frames)
    target = output / (name + ".mp4")
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 19)
    banner = Image.new("RGB", (1024, 36), (23, 29, 34))
    draw = ImageDraw.Draw(banner)
    draw.text((12, 6), "Clean inputs", font=font, fill="white")
    draw.text((524, 6), "Protected inputs", font=font, fill="white")
    ffmpeg = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", "1024x548", "-r", "25", "-i", "pipe:0", "-i", str(inputs/name/"clean.wav"),
              "-i", str(inputs/name/"original.wav"), "-map", "0:v", "-map", "1:a", "-map", "2:a",
              "-metadata:s:a:0", "title=Clean reference audio", "-metadata:s:a:1", "title=Protected driving audio",
              "-disposition:a:0", "default", "-disposition:a:1", "0", "-c:v", "libx264", "-threads", "2",
              "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
              "-movflags", "+faststart", str(target)]
    sheet = Image.new("RGB", (3*256, 2*287), (23, 29, 34))
    select = (8, 40, 72)
    with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as encoder:
        for index in range(80):
            row = np.concatenate([v[index] for v in frames], axis=1)
            encoder.stdin.write(np.concatenate([np.asarray(banner), row], axis=0).tobytes())
            if index in select:
                for n, frame in enumerate(frames):
                    x, y = select.index(index)*256, n*287
                    title = ("Clean" if n==0 else "Protected") + f"    {index/25:.2f} s"
                    ImageDraw.Draw(sheet).text((x+7,y+2), title, font=font, fill="white")
                    sheet.paste(Image.fromarray(frame[index]).resize((256,256),Image.Resampling.LANCZOS), (x,y+31))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg export failed")
    sheet.save(output/(name+".jpg"),quality=92)
    print(name)


if __name__ == "__main__":
    main()
