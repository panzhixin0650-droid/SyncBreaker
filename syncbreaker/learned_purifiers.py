"""Released learned purifiers with explicit weight paths and random seeds."""
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch


class DiffShortcut:
    def __init__(self,device):
        # The source checkout generates this build metadata during setup.
        version_file=Path('vendor/CodeFormer/basicsr/version.py')
        if not version_file.exists():
            version=Path('vendor/CodeFormer/basicsr/VERSION').read_text().strip()
            version_file.write_text(f"__version__ = {version!r}\n__gitsha__ = 'b33cc7d'\nversion_info = {tuple(map(int,version.split('.')))!r}\n")
        sys.path.insert(0,str(Path('vendor/CodeFormer').resolve()))
        from basicsr.archs.codeformer_arch import CodeFormer
        from facelib.utils.face_restoration_helper import FaceRestoreHelper
        from diffusers import StableDiffusionUpscalePipeline
        self.device=device
        self.restorer=CodeFormer(dim_embd=512,codebook_size=1024,n_head=8,n_layers=9,
                                connect_list=['32','64','128','256']).to(device).eval()
        saved=torch.load('weights/CodeFormer/codeformer.pth',map_location='cpu',weights_only=True)
        self.restorer.load_state_dict(saved['params_ema'],strict=True)
        self.face_helper=FaceRestoreHelper(2,face_size=512,crop_ratio=(1,1),
                         det_model='retinaface_resnet50',save_ext='png',use_parse=True,device=device)
        self.upscaler=StableDiffusionUpscalePipeline.from_pretrained(
            'assets/purifiers/stable-diffusion-x4-upscaler',torch_dtype=torch.float16,
            local_files_only=True).to(device)
        self.upscaler.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def __call__(self,pixels,seed,*,fidelity=0.5,noise_level=20):
        from basicsr.utils import img2tensor,tensor2img
        helper=self.face_helper;helper.clean_all()
        rgb=np.rint(pixels.permute(1,2,0).cpu().numpy().clip(0,1)*255).astype(np.uint8)
        helper.read_image(rgb[:,:,::-1].copy())
        count=helper.get_face_landmarks_5(only_center_face=False,resize=640,eye_dist_threshold=5)
        helper.align_warp_face()
        for crop in helper.cropped_faces:
            tensor=img2tensor(crop/255.,bgr2rgb=True,float32=True).unsqueeze(0).to(self.device)*2-1
            prediction=self.restorer(tensor,w=float(fidelity),adain=True)[0]
            restored=tensor2img(prediction,rgb2bgr=True,min_max=(-1,1)).astype(np.uint8)
            helper.add_restored_face(restored,crop)
        helper.get_inverse_affine(None)
        restored=helper.paste_faces_to_input_image(upsample_img=None,draw_box=False)
        # This is the official sr.py input resize and default diffusion settings.
        small=Image.fromarray(restored[:,:,::-1]).resize((128,128))
        output=self.upscaler(image=small,prompt='A photo of a person',
                            num_inference_steps=75,guidance_scale=9.0,noise_level=int(noise_level),
                            generator=torch.Generator(device=self.device).manual_seed(seed)).images[0]
        array=np.asarray(output.convert('RGB')).copy()
        if array.shape!=(512,512,3):raise ValueError(('DiffShortcut output shape',array.shape))
        return torch.from_numpy(array).permute(2,0,1).float()/255,{'detected_faces':int(count)}


class DiffWave:
    def __init__(self,device):
        # Import only the published WaveNet, avoiding unrelated classifier code.
        sys.path.insert(0,str(Path('vendor/AudioPure').resolve()))
        from diffusion_models.DiffWave_Unconditional.WaveNet import WaveNet_Speech_Commands
        self.device=device
        config=json.loads(Path('vendor/AudioPure/diffusion_models/DiffWave_Unconditional/config.json').read_text())
        self.model=WaveNet_Speech_Commands(**config['wavenet_config']).to(device).eval()
        saved=torch.load('assets/purifiers/diffwave-unconditional-sc09.pkl',map_location='cpu',weights_only=False)
        self.model.load_state_dict(saved['model_state_dict'],strict=True)
        diffusion=config['diffusion_config']
        self.beta=torch.linspace(diffusion['beta_0'],diffusion['beta_T'],diffusion['T'],device=device)
        self.alpha=1-self.beta;self.alpha_bar=self.alpha.cumprod(0)
        previous=torch.cat([torch.ones(1,device=device),self.alpha_bar[:-1]])
        self.sigma=(self.beta*(1-previous)/(1-self.alpha_bar)).sqrt()

    @torch.no_grad()
    def __call__(self,waveform,seed,steps=3):
        generator=torch.Generator(device=self.device).manual_seed(seed)
        value=waveform.reshape(1,1,-1).to(self.device)
        noise=torch.randn(value.shape,device=self.device,generator=generator)
        value=self.alpha_bar[steps-1].sqrt()*value+(1-self.alpha_bar[steps-1]).sqrt()*noise
        for t in range(steps-1,-1,-1):
            timestep=torch.full((value.shape[0],1),t,device=self.device,dtype=torch.float32)
            prediction=self.model((value,timestep))
            value=(value-self.beta[t]/(1-self.alpha_bar[t]).sqrt()*prediction)/self.alpha[t].sqrt()
            if t>0:value=value+self.sigma[t]*torch.randn(value.shape,device=self.device,generator=generator)
        if not torch.isfinite(value).all():raise FloatingPointError('DiffWave output')
        return value.reshape(-1).cpu()
