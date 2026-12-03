//! `rig(..)`, `bone(..)` and `anim(..)`: the character rigging ops of Forma-Pipe.
//!
//! ```text
//! dragon | decimate(faces=6000) | rig("dragon", tail_tip=(0.4, 0.3, 0.3)) | anim("all") | anim("walk", amplitude=1.5, name="walk_big")
//! ```
//! The pending rig travels beside the value through the pipeline and is attached to the part when the
//! statement is assigned. Any other op after `rig` drops it with a warning (rig must come last).

use super::*;

pub(super) const RIG_OPS: &[&str] = &["rig", "anim", "bone"];

#[cfg(feature = "rig")]
const LANDMARK_KEYS: &[(&str, &str)] = &[
    ("tail_tip", "tail_tip"),
    ("head", "head"),
    ("hips", "hips"),
    ("wing_tip_l", "wing_tip_l"),
    ("wing_tip_r", "wing_tip_r"),
    ("hand_l", "hand_l"),
    ("hand_r", "hand_r"),
    ("foot_l", "foot_l"),
    ("foot_r", "foot_r"),
];

impl Parser<'_> {
    #[cfg(feature = "rig")]
    pub(super) fn apply_rig_op(
        &mut self,
        base: Val,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        use crate::rigging::{AnimReq, PendingRig, ANIM_KINDS, RIG_KINDS};
        use forma_rig::Landmarks;
        let ctx = format!("line {line}: | {op_name}()");
        match op_name {
            "rig" => {
                let mut allowed = vec!["kind"];
                allowed.extend(LANDMARK_KEYS.iter().map(|(k, _)| *k));
                check_allowed_kwargs(&kw, &allowed, &ctx)?;
                let kind = kw
                    .get("kind")
                    .or_else(|| pos.first())
                    .ok_or_else(|| format!("{ctx}: missing rig kind ({})", RIG_KINDS.join("|")))?
                    .as_str(&ctx)?
                    .to_lowercase();
                if !RIG_KINDS.contains(&kind.as_str()) {
                    return Err(format!("{ctx}: unknown rig '{kind}' (valid: {})", RIG_KINDS.join(", ")));
                }
                if pos.len() > 1 {
                    return Err(format!("{ctx}: only the rig kind is positional; pass landmarks as keywords (tail_tip=(x,y,z), ...)"));
                }
                if self.pending_rig.is_some() {
                    return Err(format!("{ctx}: this pipeline already has a rig (one rig per part)"));
                }
                let mesh = base.as_mesh(&ctx)?;
                let mut lm = Landmarks::default();
                for (key, _) in LANDMARK_KEYS {
                    if let Some(v) = kw.get(*key) {
                        let p = v.as_vec3(&format!("{ctx} {key}"))?;
                        for c in [p.x, p.y, p.z] {
                            check_finite(c, &format!("{ctx} {key}"))?;
                        }
                        match *key {
                            "tail_tip" => lm.tail_tip = Some(p),
                            "head" => lm.head_center = Some(p),
                            "hips" => lm.hips = Some(p),
                            "wing_tip_l" => lm.wing_tip_l = Some(p),
                            "wing_tip_r" => lm.wing_tip_r = Some(p),
                            "hand_l" => lm.hand_l = Some(p),
                            "hand_r" => lm.hand_r = Some(p),
                            "foot_l" => lm.foot_l = Some(p),
                            _ => lm.foot_r = Some(p),
                        }
                    }
                }
                self.pending_rig = Some(PendingRig::new(&kind, &mesh, &lm, line).map_err(|e| format!("{ctx}: {e}"))?);
                Ok(Val::Mesh(mesh))
            }
            "bone" => {
                check_allowed_kwargs(&kw, &["name", "head", "tail", "parent"], &ctx)?;
                let name = kw.get("name").or_else(|| pos.first()).ok_or_else(|| format!("{ctx}: missing bone name"))?.as_str(&ctx)?.to_string();
                let head = kw.get("head").or_else(|| pos.get(1)).ok_or_else(|| format!("{ctx}: missing head (x,y,z)"))?.as_vec3(&ctx)?;
                let tail = kw.get("tail").or_else(|| pos.get(2)).ok_or_else(|| format!("{ctx}: missing tail (x,y,z)"))?.as_vec3(&ctx)?;
                let parent = kw.get("parent").or_else(|| pos.get(3)).map(|v| v.as_str(&ctx).map(str::to_string)).transpose()?;
                let Some(p) = self.pending_rig.as_mut() else {
                    return Err(format!("{ctx}: bone() needs `| rig(\"custom\")` before it in the same pipeline"));
                };
                if p.kind != "custom" {
                    return Err(format!("{ctx}: bone() only extends rig(\"custom\"), this is rig(\"{}\")", p.kind));
                }
                let pi = match &parent {
                    Some(n) => Some(p.skeleton.index_of(n).ok_or_else(|| format!("{ctx}: unknown parent bone '{n}' (add parents first)"))?),
                    None => None,
                };
                p.skeleton.add_bone(&name, head, tail, pi).map_err(|e| format!("{ctx}: {e}"))?;
                Ok(base)
            }
            _ => {
                check_allowed_kwargs(&kw, &["kind", "amplitude", "name"], &ctx)?;
                let Some(p) = self.pending_rig.as_mut() else {
                    return Err(format!("{ctx}: anim() needs a rig: put `| rig(\"dragon\")` (or biped, quadruped) before it, after the last mesh op"));
                };
                let kind = kw
                    .get("kind")
                    .or_else(|| pos.first())
                    .ok_or_else(|| format!("{ctx}: missing animation ({})", ANIM_KINDS.join("|")))?
                    .as_str(&ctx)?
                    .to_lowercase();
                if !ANIM_KINDS.contains(&kind.as_str()) {
                    return Err(format!("{ctx}: unknown animation '{kind}' (valid: {})", ANIM_KINDS.join(", ")));
                }
                let amplitude = kw.get("amplitude").or_else(|| pos.get(1)).map(|v| v.as_num(&ctx)).transpose()?.unwrap_or(1.0);
                if !amplitude.is_finite() || !(0.0..=3.0).contains(&amplitude) {
                    return Err(format!("{ctx}: amplitude must be between 0 and 3 (got {amplitude})"));
                }
                let name = kw.get("name").map(|v| v.as_str(&ctx).map(str::to_string)).transpose()?;
                if let Some(n) = &name {
                    if kind == "all" {
                        return Err(format!("{ctx}: name= renames a single clip, not \"all\""));
                    }
                    if n.is_empty() {
                        return Err(format!("{ctx}: name= must not be empty"));
                    }
                }
                p.anims.push(AnimReq { kind, amplitude, name, line });
                Ok(base)
            }
        }
    }

    #[cfg(not(feature = "rig"))]
    pub(super) fn apply_rig_op(
        &mut self,
        _base: Val,
        op_name: &str,
        _pos: Vec<Val>,
        _kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        Err(format!("line {line}: | {op_name}() needs forma-lang built with the `rig` feature"))
    }

    /// Called when a statement's value has been stored as part `name`: compute and attach the rig.
    #[cfg(feature = "rig")]
    pub(super) fn attach_pending_rig(&mut self, name: &str, mesh: &PolyMesh) -> Result<(), String> {
        let Some(p) = self.pending_rig.take() else { return Ok(()) };
        let data = p.finalize(mesh)?;
        self.scene.push_note(format!(
            "rig '{name}': {} ({} bones, clips: {})",
            data.kind,
            data.skeleton.len(),
            if data.clips.is_empty() { "none".to_string() } else { data.clips.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(" ") }
        ));
        crate::rigging::attach(self.scene, name, data)
    }

    #[cfg(not(feature = "rig"))]
    pub(super) fn attach_pending_rig(&mut self, _name: &str, _mesh: &PolyMesh) -> Result<(), String> {
        Ok(())
    }

    /// Any non-rig op applied while a rig is pending: the rig no longer fits the mesh, drop it.
    pub(super) fn drop_rig_for(&mut self, op_name: &str, line: usize) {
        #[cfg(feature = "rig")]
        if self.pending_rig.take().is_some() {
            self.scene.push_warning(format!(
                "line {line}: `{op_name}` after rig() changes the mesh, so the rig was dropped; put rig() and anim() after the last mesh op"
            ));
        }
        #[cfg(not(feature = "rig"))]
        let _ = (op_name, line);
    }
}
