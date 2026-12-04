#!/usr/bin/env python3
"""Views -> textured 3D with Hunyuan3D-2mv + paint turbo. Runs headless; safe to launch with nohup.

Usage: python hy3d_run.py [--views /content/views] [--out /content/out] [--octree 380] [--steps 50]
                          [--faces 60000] [--seed 12345] [--no-texture]
Writes OUT/views_nobg/*.png, OUT/shape.glb, OUT/textured.glb, OUT/done (or OUT/failed) and prints progress.
"""
import argparse, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument('--views', default='/content/views')
ap.add_argument('--out', default='/content/out')
ap.add_argument('--octree', type=int, default=380)
ap.add_argument('--steps', type=int, default=50)
ap.add_argument('--faces', type=int, default=60000)
ap.add_argument('--seed', type=int, default=12345)
ap.add_argument('--no-texture', action='store_true')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for f in ('done', 'failed'):
    if os.path.exists(os.path.join(a.out, f)):
        os.remove(os.path.join(a.out, f))


def log(*m):
    print(time.strftime('%H:%M:%S'), *m, flush=True)


try:
    import torch
    from PIL import Image
    from hy3dgen.rembg import BackgroundRemover
    order = ['front', 'left', 'back', 'right']
    rembg = None
    images = {}
    os.makedirs(os.path.join(a.out, 'views_nobg'), exist_ok=True)
    for v in order:
        p = os.path.join(a.views, f'{v}.png')
        if os.path.exists(p):
            im = Image.open(p)
            # Already cut out (cut_bg.py)? Use it as is: rembg on Colab was SIGKILLed on 2026-12-04.
            if im.mode == 'RGBA' and im.getchannel('A').getextrema()[0] < 128:
                images[v] = im
            else:
                rembg = rembg or BackgroundRemover()
                images[v] = rembg(im.convert('RGB'))
            images[v].save(os.path.join(a.out, 'views_nobg', f'{v}.png'))
    assert 'front' in images, 'front.png is required'
    log('views', list(images))

    from hy3dgen.shapegen import (Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover,
                                  DegenerateFaceRemover, FaceReducer)
    log('loading shape model')
    shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        'tencent/Hunyuan3D-2mv', subfolder='hunyuan3d-dit-v2-mv', variant='fp16')
    t = time.time()
    mesh = shape(image=images, num_inference_steps=a.steps, octree_resolution=a.octree, num_chunks=20000,
                 generator=torch.manual_seed(a.seed), output_type='trimesh')[0]
    mesh = FloaterRemover()(mesh)
    mesh = DegenerateFaceRemover()(mesh)
    mesh = FaceReducer()(mesh, max_facenum=a.faces)
    mesh.export(os.path.join(a.out, 'shape.glb'))
    log(f'shape: {len(mesh.vertices)} verts, {len(mesh.faces)} faces, {time.time() - t:.0f}s')
    del shape
    torch.cuda.empty_cache()

    if not a.no_texture:
        from hy3dgen.texgen import Hunyuan3DPaintPipeline
        log('loading paint model')
        paint = Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2',
                                                       subfolder='hunyuan3d-paint-v2-0-turbo')
        if torch.cuda.get_device_properties(0).total_memory < 20e9:
            paint.enable_model_cpu_offload()
        t = time.time()
        textured = paint(mesh, image=[images[v] for v in order if v in images])
        textured.export(os.path.join(a.out, 'textured.glb'))
        log(f'texture done in {time.time() - t:.0f}s')
    open(os.path.join(a.out, 'done'), 'w').write('ok')
    log('DONE')
except Exception:
    traceback.print_exc()
    open(os.path.join(a.out, 'failed'), 'w').write(traceback.format_exc())
    log('FAILED')
    sys.exit(1)
