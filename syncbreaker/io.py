import json
import os
import subprocess
import time
import uuid
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from PIL import Image


def atomic_json(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(path)


def atomic_torch_save(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    torch.save(data,temp)
    temp.replace(path)


def log_record(path, data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        f.write(json.dumps(data,ensure_ascii=False,allow_nan=False)+'\n')
        f.flush()
    print(json.dumps(data,ensure_ascii=False,allow_nan=False),flush=True)


def save_image(path, tensor):
    array=tensor.detach().float().cpu().reshape(3,512,512).permute(1,2,0).numpy()
    Image.fromarray(np.rint(array.clip(0,1)*255).astype(np.uint8)).save(path)


def load_image(path):
    return torch.from_numpy(np.array(Image.open(path).convert('RGB')).copy()).permute(2,0,1).float()/255


def save_waveform(path, tensor):
    # FLOAT avoids PCM quantization increasing a boundary perturbation above -30dB.
    sf.write(path,tensor.detach().cpu().numpy().reshape(-1),16000,subtype='FLOAT')


def load_waveform(path):
    x,sr=sf.read(path,dtype='float32',always_2d=False)
    if sr != 16000 or x.ndim != 1:
        raise ValueError((str(path),sr,x.shape))
    return torch.from_numpy(x)


def save_video_outputs(directory, frames, audio_path):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    array=np.rint(frames.detach().cpu().permute(0,2,3,1).numpy().clip(0,1)*255).astype(np.uint8)
    np.save(directory/'frames.npy',array)
    command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s','512x512','-r','25','-i','pipe:0','-i',str(audio_path),
             '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',
             '-c:a','aac','-b:a','192k','-shortest',str(directory/'video.mp4')]
    completed=subprocess.run(command,input=array.tobytes(),capture_output=True)
    if completed.returncode:
        raise RuntimeError(completed.stderr.decode(errors='replace'))
    return {'frames':str(directory/'frames.npy'),'video':str(directory/'video.mp4'),
            'num_frames':len(array),'fps':25,'raw_frames_format':'uint8 RGB'}
