"""Input fidelity, raw-frame video metrics, standard FID features and SyncNet v2."""
import sys
import math
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import python_speech_features
from scipy.signal import medfilt
from skimage.metrics import structural_similarity
from pesq import pesq
from .io import load_image,load_waveform


def image_metrics(reference,modified):
    reference=np.asarray(reference,dtype=np.float32)
    modified=np.asarray(modified,dtype=np.float32)
    if reference.max()>1:reference=reference/255
    if modified.max()>1:modified=modified/255
    mse=float(np.mean((reference-modified)**2))
    return {'psnr':-10*math.log10(mse) if mse>0 else None,
            'ssim':float(structural_similarity(reference,modified,data_range=1,channel_axis=-1,
                        gaussian_weights=True,sigma=1.5,use_sample_covariance=False)),
            'linf':float(np.max(np.abs(reference-modified)))}


def audio_metrics(reference,modified):
    reference=np.asarray(reference,dtype=np.float32);modified=np.asarray(modified,dtype=np.float32)
    if reference.shape!=modified.shape:raise ValueError('Time-aligned waveforms required')
    delta=reference-modified
    power=float(np.sum(delta.astype(np.float64)**2))
    peak=float(np.max(np.abs(delta)))
    result={'snr_db':10*math.log10(float(np.sum(reference.astype(np.float64)**2))/power) if power>0 else None,
            'peak_relative_db':20*math.log10(peak/float(np.max(np.abs(reference)))) if peak>0 else None,
            'linf':peak}
    try:result['pesq_wb']=float(pesq(16000,reference,modified,'wb'))
    except Exception as e:result['pesq_wb']=None;result['pesq_error']=repr(e)
    return result


def _paired_image_metrics(pair):
    return image_metrics(*pair)


def video_pixel_metrics(clean,protected,pool=None):
    if clean.shape!=protected.shape:raise ValueError((clean.shape,protected.shape))
    values=list(pool.map(_paired_image_metrics,zip(clean,protected))) if pool else [image_metrics(a,b) for a,b in zip(clean,protected)]
    psnr=[v['psnr'] for v in values if v['psnr'] is not None]
    return {'v_psnr':float(np.mean(psnr)) if psnr else None,
            'v_ssim':float(np.mean([v['ssim'] for v in values])),'frames_compared':len(clean)}


class Evaluator:
    def __init__(self,device='cuda'):
        from .gpu_pool import verify_mask
        verify_mask()
        import face_alignment
        self.root=Path(__file__).resolve().parents[1]
        self.device=torch.device(device)
        self._inception=None
        hub_dir=self.root/'.cache/torch/hub'
        if (hub_dir/'checkpoints').is_dir():
            torch.hub.set_dir(str(hub_dir))
        s3fd_path=None
        for rel in ('.cache/torch/hub/checkpoints/s3fd-619a316812.pth',
                    'public_cache/torch/hub/checkpoints/s3fd-619a316812.pth'):
            cand=self.root/rel
            if cand.is_file() and cand.stat().st_size>0:
                s3fd_path=str(cand)
                break
        det_kwargs={'path_to_detector':s3fd_path} if s3fd_path else {}
        self.face=None
        self._sfd_only=None
        try:
            import inspect
            fa_kwargs={'device':str(self.device),'flip_input':False,'face_detector_kwargs':det_kwargs}
            if 'compile' in inspect.signature(face_alignment.FaceAlignment.__init__).parameters:
                fa_kwargs['compile']=False
            self.face=face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D,**fa_kwargs)
        except Exception as exc:
            print(f'[WARN] FaceAlignment init failed ({exc!r}); falling back to SFD-only face detector (M-LMD disabled).',file=sys.stderr)
            from face_alignment.detection.sfd import FaceDetector as SFDDetector
            self._sfd_only=SFDDetector(str(self.device),**det_kwargs)
        sys.path.insert(0,str(self.root/'vendor/syncnet_python'))
        from SyncNetModel import S
        self.sync=S(num_layers_in_fc_layers=1024).to(self.device).eval()
        weights=torch.load(str(self.root/'assets/metrics/syncnet_v2.model'),map_location='cpu',weights_only=True)
        self.sync.load_state_dict(weights,strict=True)

    @property
    def inception(self):
        if self._inception is None:
            from pytorch_fid.inception import InceptionV3
            self._inception=InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(self.device).eval()
        return self._inception

    @torch.no_grad()
    def fid_features(self,frames,batch_size=32):
        values=[]
        for start in range(0,len(frames),batch_size):
            x=torch.from_numpy(np.array(frames[start:start+batch_size])).permute(0,3,1,2).to(self.device,dtype=torch.float32)/255
            features=self.inception(x)[0].flatten(1)
            values.append(features.cpu().numpy())
        return np.concatenate(values)

    @torch.no_grad()
    def geometry(self,frames,batch_size=16):
        boxes=[];landmarks=[]
        detector=self.face.face_detector if self.face is not None else self._sfd_only
        for start in range(0,len(frames),batch_size):
            array=np.array(frames[start:start+batch_size])
            x=torch.from_numpy(array).permute(0,3,1,2).to(self.device,dtype=torch.float32)
            detected=detector.detect_from_batch(x)
            selected=[]
            for candidates in detected:
                candidates=sorted(candidates,key=lambda b:float((b[2]-b[0])*(b[3]-b[1])),reverse=True)
                selected.append(candidates[:1])
            points=(self.face.get_landmarks_from_batch(x,detected_faces=selected)
                    if self.face is not None else [[] for _ in selected])
            for candidates,p in zip(selected,points):
                boxes.append(np.asarray(candidates[0][:4],dtype=np.float32) if len(candidates) else np.full(4,np.nan,dtype=np.float32))
                landmarks.append(np.asarray(p,dtype=np.float32).reshape(-1,2)[:68] if len(p) else np.full((68,2),np.nan,dtype=np.float32))
        return np.stack(boxes),np.stack(landmarks)

    @staticmethod
    def sync_crops(frames,boxes):
        good=np.isfinite(boxes).all(axis=1)
        if good.sum()<25 or good.mean()<0.75:
            return None,{'face_detection_coverage':float(good.mean()),'sync_error':'Insufficient face detections'}
        interpolated=boxes.copy()
        for i in range(4):
            interpolated[:,i]=np.interp(np.arange(len(boxes)),np.flatnonzero(good),boxes[good,i])
        sizes=np.maximum(interpolated[:,2]-interpolated[:,0],interpolated[:,3]-interpolated[:,1])/2
        xs=(interpolated[:,0]+interpolated[:,2])/2
        ys=(interpolated[:,1]+interpolated[:,3])/2
        sizes,xs,ys=[medfilt(z,kernel_size=13) for z in (sizes,xs,ys)]
        crops=[]
        for rgb,bs,x,y in zip(frames,sizes,xs,ys):
            cs=0.40;bsi=int(bs*(1+2*cs))
            padded=np.pad(rgb[:,:,::-1],((bsi,bsi),(bsi,bsi),(0,0)),constant_values=110)
            my=y+bsi;mx=x+bsi
            cropped=padded[int(my-bs):int(my+bs*(1+2*cs)),int(mx-bs*(1+cs)):int(mx+bs*(1+cs))]
            crops.append(cv2.resize(cropped,(224,224)))
        return np.stack(crops),{'face_detection_coverage':float(good.mean()),'sync_crop_scale':0.40}

    @torch.no_grad()
    def sync_score(self,crops,waveform,batch_size=20,vshift=15):
        # Match SyncNet's PCM16 MFCC input and unnormalized BGR pixels.
        audio=np.rint(np.clip(waveform,-1,1)*32767).astype(np.int16)
        mfcc=python_speech_features.mfcc(audio,16000).T
        cct=torch.from_numpy(mfcc.copy()).float().unsqueeze(0).unsqueeze(0)
        imtv=torch.from_numpy(crops.copy()).permute(3,0,1,2).float().unsqueeze(0)
        lastframe=min(len(crops),len(audio)//640)-5
        lip=[];aud=[]
        for start in range(0,lastframe,batch_size):
            idx=range(start,min(lastframe,start+batch_size))
            im=torch.cat([imtv[:,:,i:i+5] for i in idx]).to(self.device)
            cc=torch.cat([cct[:,:,:,i*4:i*4+20] for i in idx]).to(self.device)
            lip.append(self.sync.forward_lip(im).cpu())
            aud.append(self.sync.forward_aud(cc).cpu())
        lip=torch.cat(lip);aud=torch.cat(aud)
        padded=F.pad(aud,(0,0,vshift,vshift))
        distances=torch.stack([F.pairwise_distance(lip[i:i+1].expand(vshift*2+1,-1),padded[i:i+2*vshift+1]) for i in range(len(lip))])
        means=distances.mean(dim=0)
        value,index=means.min(dim=0)
        return {'confidence':float(means.median()-value),'distance':float(value),
                'offset_frames':int(vshift-index),'windows':int(lastframe)}


def mouth_landmark_distance(clean,modified):
    valid=np.isfinite(clean).all(axis=(1,2)) & np.isfinite(modified).all(axis=(1,2))
    if not valid.any():return {'m_lmd_512':None,'m_lmd_256':None,'landmark_valid_frames':0}
    distance=np.linalg.norm(clean[valid,48:68]-modified[valid,48:68],axis=-1).mean()
    return {'m_lmd_512':float(distance),'m_lmd_256':float(distance/2),
            'landmark_valid_frames':int(valid.sum()),'landmark_coverage':float(valid.mean())}
