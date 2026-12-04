#!/usr/bin/env python3
"""Make Hunyuan3D-2 paint (turbo) load on a 12 GB RAM Colab.

Its custom UNet (hunyuan3d-paint-v2-0-turbo/unet/modules.py) builds the model in fp32 and torch.loads the 7.3 GB
fp32 diffusion_pytorch_model.bin next to it (~15 GB peak): the process is OOM-killed (-9) with no error.
This patch builds the model in the target dtype and memory-maps the .bin (torch.load mmap=True). The fp16
.safetensors next to it is a different variant (IP-adapter keys) and does not load. Patches every copy of modules.py under ~/.cache/huggingface
(the snapshot file is a symlink to a blob, so it is replaced by a real file). Safe to run twice.
"""
import glob, os

OLD = """        unet = UNet2DConditionModel(**config)
        unet = UNet2p5DConditionModel(unet)
        unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True)
        unet.load_state_dict(unet_ckpt, strict=True)
        unet = unet.to(torch_dtype)
        return unet"""
NEW = """        _prev = torch.get_default_dtype()
        torch.set_default_dtype(torch_dtype)  # patched: build in fp16, not fp32 (12 GB RAM Colab)
        try:
            unet = UNet2DConditionModel(**config)
            unet = UNet2p5DConditionModel(unet)
        finally:
            torch.set_default_dtype(_prev)
        # patched: memory-map the fp32 .bin instead of reading it whole (the fp16 .safetensors next to it is
        # another variant with IP-adapter weights, so it does not fit this model)
        unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True, mmap=True)
        unet.load_state_dict(unet_ckpt, strict=True)
        del unet_ckpt
        unet = unet.to(torch_dtype)
        return unet"""

PREV = """        _prev = torch.get_default_dtype()
        torch.set_default_dtype(torch_dtype)  # patched: build in fp16, not fp32 (12 GB RAM Colab)
        try:
            unet = UNet2DConditionModel(**config)
            unet = UNet2p5DConditionModel(unet)
        finally:
            torch.set_default_dtype(_prev)
        _st = os.path.join(pretrained_model_name_or_path, 'diffusion_pytorch_model.safetensors')
        if os.path.exists(_st):
            from safetensors.torch import load_file
            unet_ckpt = load_file(_st)
        else:
            unet_ckpt = torch.load(unet_ckpt_path, map_location='cpu', weights_only=True, mmap=True)
        unet.load_state_dict(unet_ckpt, strict=True)
        del unet_ckpt
        unet = unet.to(torch_dtype)
        return unet"""

roots = [os.path.expanduser('~/.cache/huggingface')]
n = 0
for root in roots:
    for p in glob.glob(os.path.join(root, '**', 'modules.py'), recursive=True):
        src = open(p).read()
        if 'UNet2p5DConditionModel' not in src:
            continue
        if NEW in src:
            print('already patched', p); n += 1; continue
        if OLD not in src and PREV not in src:
            print('UNEXPECTED code, not patched:', p); continue
        src = src.replace(OLD, NEW).replace(PREV, NEW)
        if os.path.islink(p):
            os.remove(p)
        open(p, 'w').write(src)
        print('patched', p); n += 1
for off in glob.glob(os.path.join(roots[0], 'hub', '**', 'diffusion_pytorch_model.bin.off'), recursive=True):
    os.rename(off, off[:-4]); print('restored', off[:-4])
print('files patched:', n)
