//! Rig the sample dragon and write `dragon_rigged.glb` plus posed preview PNGs.
//!
//! `cargo run --release -p forma-rig --example export_dragon -- [out_dir] [voxel] [png_size]`

use forma_core::render::render_quad_png_bytes;
use forma_rig::*;
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let out: PathBuf = args.next().map(PathBuf::from).unwrap_or_else(|| PathBuf::from("forma-out"));
    let voxel: f64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(0.008);
    let png_size: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(1024);
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;

    let mesh = sample::dragon_mesh(voxel)?;
    let skel = Skeleton::preset("dragon", &mesh, &Landmarks::default())?;
    let weights = compute_weights(&mesh, &skel)?;
    let clips = Clip::presets(&skel, &AnimOptions::default());
    println!("mesh: {} verts, {} faces; skeleton: {} bones; clips: {}", mesh.verts.len(), mesh.faces.len(), skel.len(), clips.len());
    for b in &skel.bones {
        println!("  {:12} parent {:?} head {:.3?} tail {:.3?}", b.name, b.parent.map(|p| &skel.bones[p].name), b.head.to_array(), b.tail.to_array());
    }

    let glb = write_skinned_glb(&mesh, &skel, &weights, &clips, true)?;
    let path = out.join("dragon_rigged.glb");
    std::fs::write(&path, &glb).map_err(|e| e.to_string())?;
    println!("wrote {} ({} bytes)", path.display(), glb.len());

    let shots = [("idle", 0.5), ("walk", 0.25), ("wing_flap", 0.25), ("jump", 0.4)];
    for (name, phase) in shots {
        let clip = clips.iter().find(|c| c.name == name).ok_or_else(|| format!("no clip {name}"))?;
        let posed = pose_mesh(&mesh, &skel, &weights, clip, clip.duration * phase);
        let png = render_quad_png_bytes(&posed, png_size)?;
        let p = out.join(format!("dragon_rigged_{name}.png"));
        std::fs::write(&p, png).map_err(|e| e.to_string())?;
        println!("wrote {}", p.display());
    }
    let bind = render_quad_png_bytes(&mesh, png_size)?;
    std::fs::write(out.join("dragon_rigged_bind.png"), bind).map_err(|e| e.to_string())?;
    Ok(())
}
