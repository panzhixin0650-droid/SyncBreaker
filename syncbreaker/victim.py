from __future__ import annotations
import gc
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from accelerate import init_empty_weights
from hallo.models.audio_proj import AudioProjModel
from hallo.models.image_proj import ImageProjModel
from hallo.models.face_locator import FaceLocator
from hallo.models.unet_2d_condition import UNet2DConditionModel
from hallo.models.unet_3d import UNet3DConditionModel
from hallo.models.wav2vec import Wav2VecModel
from hallo.models.mutual_self_attention import ReferenceAttentionControl
from .attention import AttentionCollector, install_caf_processors


class HalloNet(nn.Module):
    def __init__(self, base_config, extra_config):
        super().__init__()
        self.reference_unet = UNet2DConditionModel.from_config(base_config)
        config = dict(base_config)
        config.update(_class_name='UNet3DConditionModel',
                      down_block_types=['CrossAttnDownBlock3D']*3+['DownBlock3D'],
                      up_block_types=['UpBlock3D']+['CrossAttnUpBlock3D']*3,
                      mid_block_type='UNetMidBlock3DCrossAttn')
        self.denoising_unet = UNet3DConditionModel.from_config(config, **extra_config)
        self.face_locator = FaceLocator(conditioning_embedding_channels=320)
        self.imageproj = ImageProjModel(cross_attention_dim=768, clip_embeddings_dim=512,
                                        clip_extra_context_tokens=4)
        self.audioproj = AudioProjModel(seq_len=5, blocks=12, channels=768,
                                        intermediate_dim=512, output_dim=768, context_tokens=32)


class HalloVictim:
    def __init__(self, config, device='cuda:0'):
        from .gpu_pool import verify_mask
        verify_mask()
        self.config = config
        self.device = torch.device(device)
        self.dtype = {'fp16':torch.float16,'bf16':torch.bfloat16,'fp32':torch.float32}[config['weight_dtype']]
        self.root = Path(__file__).resolve().parents[1]
        models = self.root/'assets/pretrained_models'
        official = OmegaConf.to_container(OmegaConf.load(self.root/'vendor/hallo/configs/inference/default.yaml'))
        self.scheduler = DDIMScheduler(**official['noise_scheduler_kwargs'])
        base_config = json.loads((models/'stable-diffusion-v1-5/unet/config.json').read_text())
        started = time.time()
        with init_empty_weights():
            self.net = HalloNet(base_config, official['unet_additional_kwargs'])
        state = torch.load(str(models/'hallo/net.pth'), map_location='cpu', weights_only=True, mmap=True)
        self.net.load_state_dict(state, strict=True, assign=True)
        del state
        self.net.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        self.vae = AutoencoderKL.from_pretrained(models/'sd-vae-ft-mse', local_files_only=True,
                                                torch_dtype=torch.float32).to(self.device).eval().requires_grad_(False)
        self.audio_encoder = Wav2VecModel.from_pretrained(models/'wav2vec/wav2vec2-base-960h',
                             local_files_only=True, attn_implementation='eager').to(self.device).eval().requires_grad_(False)
        self.collector = AttentionCollector(config.get('caf_response','probabilities'))
        self.attention_units = install_caf_processors(self.net.denoising_unet, self.collector)
        low_vram_env = os.environ.get('SYNCBREAKER_LOW_VRAM', '').strip().lower()
        auto_low_vram = (
            self.device.type == 'cuda'
            and torch.cuda.is_available()
            and torch.cuda.get_device_properties(self.device).total_memory <= 36 * 1024**3
        )
        if low_vram_env in ('1', 'true', 'yes') or (low_vram_env == '' and auto_low_vram):
            from .huawei_memory import install_pure_block_checkpoints
            self.huawei_memory_blocks = install_pure_block_checkpoints(self.net.denoising_unet)
            print(json.dumps({'event': 'activation_checkpointing', 'blocks': self.huawei_memory_blocks}), flush=True)
        self.reset_controls(False)
        self._image_processor = None
        torch.cuda.synchronize(self.device)
        print(json.dumps({'event':'model_loaded','seconds':time.time()-started,
                          'device':str(self.device),'attention_units':len(self.attention_units),
                          'parameters':sum(p.numel() for p in self.net.parameters()),
                          'memory_gb':torch.cuda.memory_allocated(self.device)/1e9}),flush=True)

    def reset_controls(self, cfg=False):
        self.cfg = cfg
        self.writer = ReferenceAttentionControl(self.net.reference_unet, mode='write',
                       do_classifier_free_guidance=cfg,batch_size=1,fusion_blocks='full')
        self.reader = ReferenceAttentionControl(self.net.denoising_unet, mode='read',
                       do_classifier_free_guidance=cfg,batch_size=1,fusion_blocks='full')

    def clear_reference(self):
        self.writer.clear()
        self.reader.clear()

    def encode_image(self, image):
        """Input in [0,1]; deterministic VAE posterior mean as in Hallo inference."""
        return self.vae.encode(image.to(self.device,dtype=torch.float32)*2-1).latent_dist.mean * 0.18215

    def audio_features(self, waveform, pad_to=16):
        """Differentiable version of official Wav2Vec2FeatureExtractor + AudioProcessor.

        Normalization is done before padding, as in the public inference script.
        Vocal separation is disabled for these speech recordings (public optional path).
        """
        waveform = waveform.to(self.device,dtype=torch.float32).reshape(1,-1)
        normalized = (waveform-waveform.mean(dim=-1,keepdim=True))/torch.sqrt(waveform.var(dim=-1,unbiased=False,keepdim=True)+1e-7)
        frames = math.ceil(normalized.shape[-1]/640)
        padded_frames = math.ceil(frames/pad_to)*pad_to if pad_to else frames
        if padded_frames > frames:
            normalized = F.pad(normalized,(0,(padded_frames-frames)*640))
        result = self.audio_encoder(normalized,seq_len=padded_frames,output_hidden_states=True,
                                    output_attentions=False,return_dict=True)
        # 1, frames, layers, channels
        features = torch.stack(result.hidden_states[1:],dim=2)
        indices = torch.arange(padded_frames,device=self.device)[:,None]+torch.arange(-2,3,device=self.device)[None,:]
        indices = indices.clamp(0,padded_frames-1)
        return features[:,indices],frames

    def project_audio(self, features):
        return self.net.audioproj(features.to(dtype=self.dtype))

    def prepare_condition(self, face, frames, cfg=False):
        emb = face['face_emb'].to(self.device,dtype=self.dtype).reshape(1,-1)
        emb = self.net.imageproj(emb)
        region = face['face_region'].to(self.device,dtype=self.dtype).unsqueeze(0).unsqueeze(2)
        region = region.expand(-1,-1,frames,-1,-1)
        region_features = self.net.face_locator(region)
        masks = {}
        for name in ('full_mask','face_mask','lip_mask'):
            masks[name] = [x.to(self.device,dtype=self.dtype).reshape(1,-1).repeat(frames,1) for x in face[name]]
        if cfg:
            uncond = self.net.imageproj(torch.zeros_like(face['face_emb'].to(self.device,dtype=self.dtype).reshape(1,-1)))
            emb = torch.cat([uncond,emb])
            region_features = torch.cat([torch.zeros_like(region_features),region_features])
            masks = {k:[torch.cat([m,m]) for m in v] for k,v in masks.items()}
        return dict(encoder_hidden_states=emb,mask_cond_fea=region_features,**masks)

    def write_reference(self, ref_latents, condition, cfg=False):
        self.clear_reference()
        if cfg:
            ref_latents = ref_latents.repeat(2,1,1,1)
        self.net.reference_unet(ref_latents.to(dtype=self.dtype),
             torch.zeros(ref_latents.shape[0],device=self.device,dtype=torch.long),
             encoder_hidden_states=condition['encoder_hidden_states'],return_dict=False)
        self.reader.update(self.writer,dtype=self.dtype)

    def denoise(self, latent, timestep, audio_tokens, condition):
        return self.net.denoising_unet(latent.to(self.dtype),timestep,
               audio_embedding=audio_tokens.to(self.dtype),motion_scale=[1.,1.,1.],
               return_dict=False,**condition)[0]

    def denoise_guided(self, latent, timestep, audio_tokens, condition, scale=1.):
        """Optional MIS predictor using the same CFG combination as inference.

        The caller prepares reference controls/conditions with CFG enabled when
        scale>1. The historical scale=1 path is exactly the conditional denoiser.
        """
        if scale <= 1:
            return self.denoise(latent, timestep, audio_tokens, condition)
        tokens = torch.cat([torch.zeros_like(audio_tokens), audio_tokens])
        prediction = self.denoise(torch.cat([latent, latent]), timestep, tokens, condition)
        unconditional, conditional = prediction.chunk(2)
        return unconditional + float(scale) * (conditional - unconditional)

    def noise_prediction(self, model_output, latent, timestep):
        if self.scheduler.config.prediction_type == 'epsilon':
            return model_output.float()
        if self.scheduler.config.prediction_type != 'v_prediction':
            raise ValueError(self.scheduler.config.prediction_type)
        alpha = self.scheduler.alphas_cumprod.to(self.device)[timestep].float()
        while alpha.ndim < latent.ndim:
            alpha = alpha.unsqueeze(-1)
        return alpha.sqrt()*model_output.float() + (1-alpha).sqrt()*latent.float()

    def preprocess_image(self, path, cache_dir):
        import fcntl
        from hallo.datasets.image_processor import ImageProcessor
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True,exist_ok=True)
        if self._image_processor is None:
            self._image_processor = ImageProcessor((512,512),str(self.root/'assets/pretrained_models/face_analysis'))
        # Single-stream and joint generation may use the same protected image
        # on different GPUs. Serialize only the tiny shared preprocessing cache.
        with (cache_dir/'.preprocess.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            pixels,region,emb,full,face,lip = self._image_processor.preprocess(str(path),str(cache_dir),1.2)
        return {'image':(pixels+1)/2,'face_region':region,'face_emb':torch.tensor(np.array(emb),dtype=torch.float32),
                'full_mask':full,'face_mask':face,'lip_mask':lip}

    @torch.no_grad()
    def generate(self, image, waveform, face, frames=None, callback=None):
        """Official Hallo DDIM inference with float32 VAE and identical paired seeds."""
        self.collector.clear()
        cfg_scale = float(self.config['generation_cfg'])
        cfg = cfg_scale > 1
        self.reset_controls(cfg)
        chunk = int(self.config['generation_chunk_frames'])
        audio_features, available_frames = self.audio_features(waveform,pad_to=chunk)
        frames = min(frames or self.config['generation_frames'],available_frames)
        condition = self.prepare_condition(face,chunk,cfg)
        generator = torch.Generator(device='cpu').manual_seed(int(self.config['generation_seed']))
        self.scheduler.set_timesteps(int(self.config['generation_steps']),device=self.device)
        original = image.to(self.device,dtype=torch.float32).reshape(1,3,512,512)
        outputs=[]
        started=time.time()
        for chunk_index,start in enumerate(range(0,frames,chunk)):
            if not outputs:
                reference = original.repeat(3,1,1,1)
            else:
                motion = outputs[-1][-2:].to(self.device)
                reference = torch.cat([original,motion],dim=0)
            ref_latents = self.encode_image(reference)
            self.write_reference(ref_latents,condition,cfg)
            tokens = self.project_audio(audio_features[:,start:start+chunk])
            if tokens.shape[1] != chunk:
                raise ValueError(f'Expected padded audio with {chunk} frames, got {tokens.shape}')
            if cfg:
                tokens = torch.cat([torch.zeros_like(tokens),tokens])
            latent = torch.randn((1,4,chunk,64,64),generator=generator,
                                  dtype=self.dtype,device='cpu').to(self.device)*self.scheduler.init_noise_sigma
            for timestep in self.scheduler.timesteps:
                model_input = torch.cat([latent,latent]) if cfg else latent
                prediction = self.denoise(self.scheduler.scale_model_input(model_input,timestep),timestep,tokens,condition)
                if cfg:
                    uncond,cond = prediction.chunk(2)
                    prediction = uncond+cfg_scale*(cond-uncond)
                latent = self.scheduler.step(prediction,timestep,latent,eta=0,return_dict=False)[0]
            self.clear_reference()
            latent = latent[0].permute(1,0,2,3).float()/0.18215
            decoded=[]
            for i in range(0,chunk,4):
                decoded.append((self.vae.decode(latent[i:i+4]).sample/2+0.5).clamp(0,1).cpu())
            outputs.append(torch.cat(decoded,dim=0))
            if callback:
                callback(chunk_index,len(outputs)*chunk,time.time()-started)
        self.clear_reference()
        self.reset_controls(False)
        return torch.cat(outputs,dim=0)[:frames]
