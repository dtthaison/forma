//! Rigging and animation glue between Forma-Pipe (`| rig(..) | anim(..)`) and `forma-rig`.
//!
//! A rig lives next to its part in the [`Scene`] as an opaque per-part extra ([`RigData`]); any later
//! change of the part's mesh drops it (see `Scene::set_part`). Everything here is additive: with the
//! `rig` cargo feature off the public functions fall back to the plain static exporters and `rig` /
//! `anim` / `bone` are rejected with a clear error.

use forma_core::{PolyMesh, Scene};
use std::path::Path;

/// Names accepted by `anim(..)`.
pub const ANIM_KINDS: &[&str] = &["idle", "walk", "wing_flap", "tail_sway", "look_around", "jump", "ear_wiggle", "all"];
/// Names accepted by `rig(..)`.
pub const RIG_KINDS: &[&str] = &["dragon", "biped", "quadruped", "custom"];

#[cfg(feature = "rig")]
mod imp {
    use super::*;
    use forma_rig::{compute_weights_with, pose_mesh, SkinOptions, AnimOptions, Clip, Landmarks, Skeleton, SkinWeights};
    use std::sync::Arc;

    /// One `anim(..)` call.
    #[derive(Debug, Clone)]
    pub struct AnimReq {
        pub kind: String,
        pub amplitude: f64,
        pub name: Option<String>,
        pub line: usize,
    }

    /// A rig being assembled inside one pipeline (`rig` .. `anim` .. `bone`), before the part exists.
    #[derive(Debug, Clone)]
    pub struct PendingRig {
        pub kind: String,
        pub skeleton: Skeleton,
        pub anims: Vec<AnimReq>,
        pub line: usize,
    }

    /// The finished rig stored with a part: skeleton, skin weights and the animation clips.
    #[derive(Debug)]
    pub struct RigData {
        pub kind: String,
        pub skeleton: Skeleton,
        pub weights: SkinWeights,
        pub clips: Vec<Clip>,
    }

    impl PendingRig {
        pub fn new(kind: &str, mesh: &PolyMesh, lm: &Landmarks, line: usize) -> Result<Self, String> {
            let skeleton = if kind == "custom" {
                Skeleton::new()
            } else {
                Skeleton::preset(kind, mesh, lm)?
            };
            Ok(Self { kind: kind.to_string(), skeleton, anims: Vec::new(), line })
        }

        /// Turn the pending rig into stored data for `mesh` (computes skin weights and clips).
        pub fn finalize(self, mesh: &PolyMesh) -> Result<RigData, String> {
            if self.skeleton.is_empty() {
                return Err(format!("line {}: rig(\"custom\") needs at least one `| bone(name, head, tail)`", self.line));
            }
            self.skeleton.validate().map_err(|e| format!("line {}: rig: {e}", self.line))?;
            let mut clips: Vec<Clip> = Vec::new();
            for a in &self.anims {
                let opt = AnimOptions { amplitude: a.amplitude, ..AnimOptions::default() };
                let made: Vec<Clip> = match a.kind.as_str() {
                    "all" => Clip::presets(&self.skeleton, &opt),
                    "idle" => vec![Clip::idle(&self.skeleton, &opt)],
                    "walk" => vec![Clip::walk(&self.skeleton, &opt)],
                    "wing_flap" => vec![Clip::wing_flap(&self.skeleton, &opt)],
                    "tail_sway" => vec![Clip::tail_sway(&self.skeleton, &opt)],
                    "look_around" => vec![Clip::look_around(&self.skeleton, &opt)],
                    "jump" => vec![Clip::jump(&self.skeleton, &opt)],
                    "ear_wiggle" => vec![Clip::ear_wiggle(&self.skeleton, &opt)],
                    other => return Err(format!("line {}: unknown anim '{other}'", a.line)),
                };
                let mut made: Vec<Clip> = made.into_iter().filter(|c| !c.tracks.is_empty()).collect();
                if made.is_empty() {
                    return Err(format!(
                        "line {}: anim(\"{}\") has nothing to animate on this {} skeleton (bones: {})",
                        a.line,
                        a.kind,
                        self.kind,
                        self.skeleton.bones.iter().map(|b| b.name.as_str()).collect::<Vec<_>>().join(", ")
                    ));
                }
                if let Some(n) = &a.name {
                    made[0].name = n.clone();
                }
                for c in made {
                    if clips.iter().any(|x| x.name == c.name) {
                        return Err(format!(
                            "line {}: clip '{}' is defined twice; give one of them a different name=",
                            a.line, c.name
                        ));
                    }
                    clips.push(c);
                }
            }
            // Wider weight smoothing and a softer falloff than the preset defaults keep thin wing membranes
            // and the belly seam from tearing on chunky, hand-modelled characters.
            let weights = compute_weights_with(
                mesh,
                &self.skeleton,
                &SkinOptions { smooth_radius: 0.12, power: 2.0, ..SkinOptions::default() },
            )
            .map_err(|e| format!("line {}: rig: {e}", self.line))?;
            Ok(RigData { kind: self.kind, skeleton: self.skeleton, weights, clips })
        }
    }

    impl RigData {
        pub fn clip(&self, name: &str) -> Result<&Clip, String> {
            self.clips.iter().find(|c| c.name == name).ok_or_else(|| {
                let have: Vec<&str> = self.clips.iter().map(|c| c.name.as_str()).collect();
                if have.is_empty() {
                    format!("no animation '{name}': this rig has no clips (add `| anim(\"all\")`)")
                } else {
                    format!("no animation '{name}' (available: {})", have.join(", "))
                }
            })
        }
    }

    pub fn attach(scene: &mut Scene, part: &str, data: RigData) -> Result<(), String> {
        scene.set_part_extra(part, Arc::new(data)).map_err(|e| e.to_string())
    }

    pub fn rig_of<'a>(scene: &'a Scene, part: &str) -> Option<&'a RigData> {
        scene.part_extra(part).and_then(|a| a.downcast_ref::<RigData>())
    }

    fn resolve_part(scene: &Scene, part: Option<&str>) -> Option<String> {
        part.map(str::to_string).or_else(|| scene.last_part_name().map(str::to_string))
    }

    fn skinned_glb(scene: &Scene, part: &str, yup: bool) -> Result<Option<Vec<u8>>, String> {
        let Some(rig) = rig_of(scene, part) else { return Ok(None) };
        let mesh = scene.get_part(part).map_err(|e| e.to_string())?;
        forma_rig::write_skinned_glb_named(mesh, &rig.skeleton, &rig.weights, &rig.clips, yup, part).map(Some)
    }

    pub fn export_bytes(scene: &Scene, ext: &str, part: Option<&str>) -> Result<Vec<u8>, String> {
        let ext = ext.trim_start_matches('.').to_lowercase();
        if ext == "glb" {
            if let Some(p) = resolve_part(scene, part) {
                if let Some(b) = skinned_glb(scene, &p, true)? {
                    return Ok(b);
                }
            }
        }
        let mesh = scene.merged_mesh(part).map_err(|e| e.to_string())?;
        forma_core::export::export_mesh_bytes(&mesh, &ext)
    }

    /// Every part of the scene as one glTF: rigged parts keep their skeleton, skin and animations, the
    /// others are written as static meshes next to them.
    pub fn export_scene_glb(scene: &Scene, yup: bool) -> Result<Vec<u8>, String> {
        let names = scene.part_names();
        if !names.iter().any(|n| rig_of(scene, n).is_some()) {
            return scene.export_scene_glb_bytes(yup).map_err(|e| e.to_string());
        }
        let mut parts: Vec<forma_rig::ScenePart> = Vec::with_capacity(names.len());
        for n in &names {
            let mesh = scene.get_part(n).map_err(|e| e.to_string())?;
            let rig = rig_of(scene, n).map(|r| forma_rig::RigRef { skel: &r.skeleton, weights: &r.weights, clips: &r.clips });
            parts.push(forma_rig::ScenePart { name: n, mesh, rig });
        }
        forma_rig::write_scene_skinned_glb(&parts, yup)
    }

    /// `"walk@0.25"` (seconds), `"walk@50%"` (fraction of the clip), `"walk"` (t = 0), `"rest"`.
    pub fn parse_pose_spec(spec: &str) -> Result<(String, Option<(f64, bool)>), String> {
        let spec = spec.trim();
        let (name, t) = match spec.split_once('@') {
            Some((n, t)) => (n.trim(), Some(t.trim())),
            None => (spec, None),
        };
        if name.is_empty() {
            return Err("pose needs a clip name, e.g. walk@0.25".into());
        }
        let t = match t {
            None => None,
            Some(t) => {
                let (num, frac) = match t.strip_suffix('%') {
                    Some(n) => (n, true),
                    None => (t, false),
                };
                let v: f64 = num.trim().parse().map_err(|_| format!("bad pose time '{t}' (use seconds like 0.25 or a percentage like 50%)"))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!("bad pose time '{t}'"));
                }
                Some((if frac { v / 100.0 } else { v }, frac))
            }
        };
        Ok((name.to_string(), t))
    }

    /// The part's mesh posed by `clip@t` (see [`parse_pose_spec`]), keeping its materials.
    pub fn pose_part(scene: &Scene, part: Option<&str>, spec: &str) -> Result<PolyMesh, String> {
        let part = resolve_part(scene, part).ok_or("scene has no parts")?;
        let mesh = scene.get_part(&part).map_err(|e| e.to_string())?;
        let rig = rig_of(scene, &part).ok_or_else(|| format!("part '{part}' has no rig (add `| rig(\"dragon\") | anim(\"all\")`)"))?;
        let (name, t) = parse_pose_spec(spec)?;
        if name == "rest" || name == "bind" {
            return Ok((**mesh).clone());
        }
        let clip = rig.clip(&name)?;
        let secs = match t {
            None => 0.0,
            Some((v, true)) => v * clip.duration,
            Some((v, false)) => v,
        };
        Ok(pose_mesh(mesh, &rig.skeleton, &rig.weights, clip, secs))
    }

    /// `n` evenly spaced frames of clip `name` over one cycle (t = 0, d/n, ...), posed.
    pub fn pose_frames(scene: &Scene, part: Option<&str>, name: &str, n: usize) -> Result<Vec<PolyMesh>, String> {
        let part = resolve_part(scene, part).ok_or("scene has no parts")?;
        let mesh = scene.get_part(&part).map_err(|e| e.to_string())?;
        let rig = rig_of(scene, &part).ok_or_else(|| format!("part '{part}' has no rig (add `| rig(\"dragon\") | anim(\"all\")`)"))?;
        let clip = rig.clip(name)?;
        Ok((0..n.max(1))
            .map(|i| pose_mesh(mesh, &rig.skeleton, &rig.weights, clip, clip.duration * i as f64 / n.max(1) as f64))
            .collect())
    }

    pub fn has_rig(scene: &Scene, part: Option<&str>) -> bool {
        resolve_part(scene, part).is_some_and(|p| rig_of(scene, &p).is_some())
    }
}

#[cfg(feature = "rig")]
pub use imp::*;

/// Export a part (or the latest one) by extension. `.glb` of a rigged part is the skinned,
/// animated file; every other format (and unrigged parts) export the static mesh as before.
#[cfg(not(feature = "rig"))]
pub fn export_bytes(scene: &Scene, ext: &str, part: Option<&str>) -> Result<Vec<u8>, String> {
    let mesh = scene.merged_mesh(part).map_err(|e| e.to_string())?;
    forma_core::export::export_mesh_bytes(&mesh, ext)
}

/// Multi-part glTF scene export.
#[cfg(not(feature = "rig"))]
pub fn export_scene_glb(scene: &Scene, yup: bool) -> Result<Vec<u8>, String> {
    scene.export_scene_glb_bytes(yup).map_err(|e| e.to_string())
}

#[cfg(not(feature = "rig"))]
pub fn pose_part(_scene: &Scene, _part: Option<&str>, _spec: &str) -> Result<PolyMesh, String> {
    Err("posing needs forma-lang's `rig` feature".into())
}

#[cfg(not(feature = "rig"))]
pub fn pose_frames(_scene: &Scene, _part: Option<&str>, _name: &str, _n: usize) -> Result<Vec<PolyMesh>, String> {
    Err("posing needs forma-lang's `rig` feature".into())
}

#[cfg(not(feature = "rig"))]
pub fn has_rig(_scene: &Scene, _part: Option<&str>) -> bool {
    false
}

/// Write a part (or the latest one) to `path`, choosing the format by extension (see [`export_bytes`]).
pub fn export_file(scene: &Scene, path: &Path, part: Option<&str>) -> Result<(), String> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("").to_lowercase();
    if ext == "glb" && has_rig(scene, part) {
        let bytes = export_bytes(scene, "glb", part)?;
        return std::fs::write(path, bytes).map_err(|e| format!("write {}: {e}", path.display()));
    }
    scene.export(path, part).map(|_| ()).map_err(|e| e.to_string())
}
