//! Animation clips, procedural presets, forward kinematics and linear blend skinning.
//!
//! Every bone's bind rotation is the identity, so a track's quaternion is a rotation about the bone's
//! head expressed in world-aligned axes (Z-up, the character faces -Y):
//! rotation about +X pitches the top of the body towards -Y (forward), about +Y rolls (the +X side
//! goes down), about +Z yaws towards +X (the character's left).

use crate::quat::Quat;
use crate::skeleton::Skeleton;
use crate::skin::SkinWeights;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    /// Name of the animated bone (looked up in the skeleton; missing bones are ignored).
    pub bone: String,
    /// `(time in seconds, local rotation)`, strictly increasing times.
    pub keys: Vec<(f64, Quat)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub name: String,
    pub duration: f64,
    pub fps: f64,
    pub tracks: Vec<Track>,
    /// Optional translation offset of the root bone (`bones[0]`), meters, Z-up, added to its bind
    /// position. `(time, offset)`.
    pub root_translation: Option<Vec<(f64, Vec3)>>,
}

/// Parameters shared by the procedural presets.
#[derive(Debug, Clone, Copy)]
pub struct AnimOptions {
    /// Scales every angle and displacement (1.0 = default; 0.0 = no motion).
    pub amplitude: f64,
    /// Key rate; keys are placed at `i / fps`.
    pub fps: f64,
}

impl Default for AnimOptions {
    fn default() -> Self {
        Self { amplitude: 1.0, fps: 30.0 }
    }
}

/// A sampled pose: one local rotation per bone and an offset of the root bone.
#[derive(Debug, Clone, PartialEq)]
pub struct Pose {
    pub rotations: Vec<Quat>,
    pub root_offset: Vec3,
}

impl Pose {
    pub fn rest(skel: &Skeleton) -> Self {
        Self { rotations: vec![Quat::IDENTITY; skel.bones.len()], root_offset: Vec3::ZERO }
    }
}

impl Clip {
    pub fn new(name: &str, duration: f64, fps: f64) -> Self {
        Self { name: name.to_string(), duration, fps, tracks: Vec::new(), root_translation: None }
    }

    /// True when every track (and the root translation) ends on the key it starts with.
    pub fn is_loopable(&self) -> bool {
        let rot_ok = self.tracks.iter().all(|t| match (t.keys.first(), t.keys.last()) {
            (Some(a), Some(b)) => a.1 == b.1 && (b.0 - self.duration).abs() < 1e-9 && a.0.abs() < 1e-12,
            _ => false,
        });
        let root_ok = match &self.root_translation {
            Some(k) => match (k.first(), k.last()) {
                (Some(a), Some(b)) => a.1 == b.1 && (b.0 - self.duration).abs() < 1e-9,
                _ => false,
            },
            None => true,
        };
        rot_ok && root_ok
    }

    /// Sample every track at time `t` (clamped to `0..=duration`).
    pub fn sample(&self, skel: &Skeleton, t: f64) -> Pose {
        let mut pose = Pose::rest(skel);
        let t = t.clamp(0.0, self.duration.max(0.0));
        for tr in &self.tracks {
            if let Some(i) = skel.index_of(&tr.bone) {
                pose.rotations[i] = sample_rot(&tr.keys, t);
            }
        }
        if let Some(rt) = &self.root_translation {
            pose.root_offset = sample_vec(rt, t);
        }
        pose
    }

    /// Procedural presets: idle, tail_sway, wing_flap, walk, look_around, jump, ear_wiggle. Clips that would have
    /// no tracks for this skeleton (e.g. wing_flap on a biped) are left out.
    pub fn presets(skel: &Skeleton, opt: &AnimOptions) -> Vec<Clip> {
        [
            Self::idle(skel, opt),
            Self::tail_sway(skel, opt),
            Self::wing_flap(skel, opt),
            Self::walk(skel, opt),
            Self::look_around(skel, opt),
            Self::jump(skel, opt),
            Self::ear_wiggle(skel, opt),
        ]
        .into_iter()
        .filter(|c| !c.tracks.is_empty())
        .collect()
    }
}

fn sample_rot(keys: &[(f64, Quat)], t: f64) -> Quat {
    match keys.len() {
        0 => return Quat::IDENTITY,
        1 => return keys[0].1,
        _ => {}
    }
    if t <= keys[0].0 {
        return keys[0].1;
    }
    if t >= keys[keys.len() - 1].0 {
        return keys[keys.len() - 1].1;
    }
    let i = keys.partition_point(|k| k.0 <= t).max(1) - 1;
    let (a, b) = (keys[i], keys[i + 1]);
    let u = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
    a.1.slerp(b.1, u)
}

fn sample_vec(keys: &[(f64, Vec3)], t: f64) -> Vec3 {
    match keys.len() {
        0 => return Vec3::ZERO,
        1 => return keys[0].1,
        _ => {}
    }
    if t <= keys[0].0 {
        return keys[0].1;
    }
    if t >= keys[keys.len() - 1].0 {
        return keys[keys.len() - 1].1;
    }
    let i = keys.partition_point(|k| k.0 <= t).max(1) - 1;
    let (a, b) = (keys[i], keys[i + 1]);
    let u = if b.0 > a.0 { (t - a.0) / (b.0 - a.0) } else { 0.0 };
    a.1.lerp(b.1, u)
}

// ---------------------------------------------------------------------------------------------
// forward kinematics and linear blend skinning
// ---------------------------------------------------------------------------------------------

/// World transform of every joint: `(rotation, pivot position)`.
pub fn world_transforms(skel: &Skeleton, pose: &Pose) -> Vec<(Quat, Vec3)> {
    let mut out: Vec<(Quat, Vec3)> = Vec::with_capacity(skel.bones.len());
    for (i, b) in skel.bones.iter().enumerate() {
        let q = pose.rotations.get(i).copied().unwrap_or(Quat::IDENTITY);
        let (rw, tw) = match b.parent {
            Some(p) => {
                let (pr, pt) = out[p];
                let off = b.head - skel.bones[p].head;
                (pr * q, pt + pr.rotate(off))
            }
            None => (q, b.head + if i == 0 { pose.root_offset } else { Vec3::ZERO }),
        };
        out.push((rw, tw));
    }
    out
}

/// Linear blend skinning of `mesh` with `clip` sampled at time `t`.
pub fn pose_mesh(mesh: &PolyMesh, skel: &Skeleton, weights: &SkinWeights, clip: &Clip, t: f64) -> PolyMesh {
    pose_mesh_with(mesh, skel, weights, &clip.sample(skel, t))
}

pub fn pose_mesh_with(mesh: &PolyMesh, skel: &Skeleton, weights: &SkinWeights, pose: &Pose) -> PolyMesh {
    let xf = world_transforms(skel, pose);
    let mut out = mesh.clone();
    for (vi, v) in mesh.verts.iter().enumerate() {
        let (Some(js), Some(ws)) = (weights.joints.get(vi), weights.weights.get(vi)) else {
            continue;
        };
        let mut acc = Vec3::ZERO;
        let mut total = 0.0;
        for k in 0..4 {
            let w = ws[k] as f64;
            if w <= 0.0 {
                continue;
            }
            let j = js[k] as usize;
            let (r, tw) = xf[j];
            acc += (r.rotate(*v - skel.bones[j].head) + tw) * w;
            total += w;
        }
        if total > 0.0 {
            out.verts[vi] = acc / total;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// preset generation
// ---------------------------------------------------------------------------------------------

struct Gen<'a> {
    skel: &'a Skeleton,
    clip: Clip,
    n: usize,
    /// Rough character height, used to scale root displacements.
    hs: f64,
    amp: f64,
}

impl<'a> Gen<'a> {
    fn new(skel: &'a Skeleton, name: &str, duration: f64, opt: &AnimOptions) -> Self {
        let fps = opt.fps.max(1.0);
        let n = ((duration * fps).round() as usize).max(4);
        let hs = skel.extent().size().z.max(1e-6);
        Gen { skel, clip: Clip::new(name, duration, fps), n, hs, amp: opt.amplitude }
    }

    fn keys<T: Copy>(&self, f: impl Fn(f64) -> T) -> Vec<(f64, T)> {
        let first = f(0.0);
        (0..=self.n)
            .map(|i| {
                let ph = i as f64 / self.n as f64;
                (self.clip.duration * ph, if i == self.n { first } else { f(ph) })
            })
            .collect()
    }

    /// Add a rotation track for `name` if the bone exists. `f` maps loop phase 0..1 to a rotation.
    fn bone(&mut self, name: &str, f: impl Fn(f64) -> Quat) {
        if self.skel.index_of(name).is_none() {
            return;
        }
        let mut keys = self.keys(|p| f(p).normalized());
        for i in 1..keys.len() {
            if keys[i - 1].1.dot(keys[i].1) < 0.0 {
                keys[i].1 = keys[i].1.negated();
            }
        }
        // keep exact loopability even after sign fixing
        let first = keys[0].1;
        let last = keys.len() - 1;
        if keys[last].1 != first {
            keys[last].1 = first;
        }
        if keys.iter().all(|k| k.1.is_identity(1e-12)) {
            return;
        }
        self.clip.tracks.push(Track { bone: name.to_string(), keys });
    }

    /// Add a track for an ear/fin bone. `f` maps loop phase to `(lift, forward, twist)` in degrees:
    /// positive `lift` raises the fin tip, positive `forward` swings it towards the face (-Y), and
    /// `twist` rolls it about its own length. The axes come from the bone's rest direction, so the
    /// same numbers mean the same thing on both sides. Missing bones are skipped.
    fn ear(&mut self, name: &str, f: impl Fn(f64) -> (f64, f64, f64)) {
        let Some(i) = self.skel.index_of(name) else {
            return;
        };
        let b = &self.skel.bones[i];
        let d = (b.tail - b.head).normalized();
        let up_axis = d.cross(Vec3::Z).normalized();
        let fwd_axis = d.cross(-Vec3::Y).normalized();
        if up_axis.len_sq() < 0.5 {
            return;
        }
        self.bone(name, move |p| {
            let (lift, fwd, twist) = f(p);
            Quat::from_axis_angle(up_axis, lift.to_radians())
                * Quat::from_axis_angle(fwd_axis, fwd.to_radians())
                * Quat::from_axis_angle(d, twist.to_radians())
        });
    }

    fn root(&mut self, f: impl Fn(f64) -> Vec3) {
        if self.skel.is_empty() {
            return;
        }
        self.clip.root_translation = Some(self.keys(f));
    }

    fn finish(self) -> Clip {
        self.clip
    }

    fn tail_names(&self) -> Vec<String> {
        let mut v = Vec::new();
        let mut i = 1;
        while self.skel.index_of(&format!("tail_{i}")).is_some() {
            v.push(format!("tail_{i}"));
            i += 1;
        }
        v
    }
}

fn pitch(deg: f64) -> Quat {
    Quat::from_euler_deg(deg, 0.0, 0.0)
}
fn roll(deg: f64) -> Quat {
    Quat::from_euler_deg(0.0, deg, 0.0)
}
fn yaw(deg: f64) -> Quat {
    Quat::from_euler_deg(0.0, 0.0, deg)
}
/// True for a four-legged rig: both `hand.L` and `thigh.L` exist and the hand's tail (the front paw
/// tip) is on the ground, within 15% of the skeleton height above its lowest point. Biped and dragon
/// presets carry their hands in the air, so they stay false.
pub fn is_quadruped(skel: &Skeleton) -> bool {
    let (Some(h), Some(_)) = (skel.index_of("hand.L"), skel.index_of("thigh.L")) else {
        return false;
    };
    let bb = skel.extent();
    let height = bb.size().z;
    height > 1e-9 && skel.bones[h].tail.z <= bb.min.z + 0.15 * height
}

fn sn(ph: f64, mult: f64, lag: f64) -> f64 {
    (TAU * mult * ph - lag).sin()
}

fn smooth(t: f64) -> f64 {
    t * t * (3.0 - 2.0 * t)
}

/// Piecewise smoothstep through `(phase, value)` keys (phases ascending, 0..=1).
fn keyed(table: &[(f64, f64)], ph: f64) -> f64 {
    if table.is_empty() {
        return 0.0;
    }
    if ph <= table[0].0 {
        return table[0].1;
    }
    for w in table.windows(2) {
        if ph <= w[1].0 {
            let u = (ph - w[0].0) / (w[1].0 - w[0].0).max(1e-9);
            return w[0].1 + (w[1].1 - w[0].1) * smooth(u);
        }
    }
    table[table.len() - 1].1
}

impl Clip {
    /// Breathing through the spine and chest, a slight head bob, a lazy tail sway, 3 s loop.
    pub fn idle(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "idle", 3.0, opt);
        let a = g.amp;
        // standing front legs of a quadruped should not wobble
        let arm_k = if is_quadruped(skel) { 0.5 } else { 1.0 };
        g.bone("spine_1", |p| pitch(-0.8 * a * sn(p, 1.0, 0.0)));
        g.bone("spine_2", |p| pitch(-1.2 * a * sn(p, 1.0, 0.3)));
        g.bone("chest", |p| pitch(-1.8 * a * sn(p, 1.0, 0.6)));
        g.bone("neck", |p| pitch(1.2 * a * sn(p, 1.0, 1.0)));
        g.bone("head", |p| pitch(2.0 * a * sn(p, 1.0, 1.5)) * yaw(1.5 * a * sn(p, 2.0, 0.4)));
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| yaw(a * (3.0 + 1.0 * k) * sn(p, 1.0, 0.7 * k)) * pitch(a * 1.2 * sn(p, 1.0, 0.7 * k - 1.0)));
        }
        for (sf, s) in [(".L", 1.0), (".R", -1.0)] {
            g.bone(&format!("wing_root{sf}"), move |p| roll(-s * 2.0 * a * sn(p, 1.0, 0.5)));
            g.bone(&format!("wing_1{sf}"), move |p| roll(-s * 2.5 * a * sn(p, 1.0, 0.9)));
            g.bone(&format!("upper_arm{sf}"), move |p| pitch(arm_k * 1.5 * a * sn(p, 1.0, 0.8)) * roll(-s * arm_k * a * sn(p, 1.0, 0.2)));
        }
        // ear fins: a soft flutter, the outer fin lagging the inner one, the right side a little behind
        for (sf, off) in [(".L", 0.0), (".R", 0.45)] {
            g.ear(&format!("ear_1{sf}"), move |p| (3.0 * a * sn(p, 1.0, off) + 0.8 * a * sn(p, 2.0, 0.5 + off), 1.5 * a * sn(p, 1.0, 0.4 + off), 0.0));
            g.ear(&format!("ear_2{sf}"), move |p| (5.0 * a * sn(p, 1.0, 1.0 + off) + 1.5 * a * sn(p, 2.0, 1.4 + off), 2.5 * a * sn(p, 1.0, 1.4 + off), 2.0 * a * sn(p, 1.0, 0.6 + off)));
        }
        let z = 0.004 * g.hs * a;
        g.root(move |p| Vec3::new(0.0, 0.0, z * sn(p, 1.0, 0.0)));
        g.finish()
    }

    /// Travelling wave down the tail, growing towards the tip, 2 s loop.
    pub fn tail_sway(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "tail_sway", 2.0, opt);
        if g.tail_names().is_empty() {
            return g.finish();
        }
        let a = g.amp;
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| {
                yaw(a * (7.0 + 2.5 * k) * sn(p, 1.0, 0.6 * k)) * pitch(a * 2.5 * sn(p, 2.0, 0.6 * k))
            });
        }
        g.bone("hips", |p| yaw(-1.5 * a * sn(p, 1.0, 0.0)));
        g.finish()
    }

    /// Flap both wings once per 0.8 s with a lag down the wing, body bobbing against the downstroke.
    pub fn wing_flap(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "wing_flap", 0.8, opt);
        if skel.index_of("wing_root.L").is_none() && skel.index_of("wing_root.R").is_none() {
            return g.finish();
        }
        let a = g.amp;
        for (sf, s) in [(".L", 1.0), (".R", -1.0)] {
            // positive = tip up; +X wing goes up with a negative rotation about Y.
            g.bone(&format!("wing_root{sf}"), move |p| roll(-s * a * 35.0 * sn(p, 1.0, 0.0)));
            g.bone(&format!("wing_1{sf}"), move |p| roll(-s * a * 25.0 * sn(p, 1.0, 0.7)));
            g.bone(&format!("wing_2{sf}"), move |p| roll(-s * a * 20.0 * sn(p, 1.0, 1.4)));
        }
        g.bone("chest", |p| pitch(-2.0 * a * sn(p, 1.0, 0.3)));
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| pitch(-3.0 * a * sn(p, 1.0, 0.4 * k - 0.3)));
        }
        let z = 0.015 * g.hs * a;
        g.root(move |p| Vec3::new(0.0, 0.0, -z * sn(p, 1.0, 0.0)));
        g.finish()
    }

    /// A lively double flick of both ear fins, the outer fin lagging the inner one, 1.2 s loop.
    /// Empty (and left out of the presets) for skeletons without `ear_1.*` bones.
    pub fn ear_wiggle(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "ear_wiggle", 1.2, opt);
        let a = g.amp;
        for (sf, off) in [(".L", 0.0), (".R", 0.3)] {
            g.ear(&format!("ear_1{sf}"), move |p| {
                (12.0 * a * sn(p, 2.0, off) + 4.0 * a * sn(p, 4.0, 0.5 + off), 7.0 * a * sn(p, 2.0, 0.9 + off), 5.0 * a * sn(p, 2.0, 0.3 + off))
            });
            g.ear(&format!("ear_2{sf}"), move |p| {
                (20.0 * a * sn(p, 2.0, 1.2 + off) + 6.0 * a * sn(p, 4.0, 1.7 + off), 10.0 * a * sn(p, 2.0, 2.0 + off), 8.0 * a * sn(p, 2.0, 0.9 + off))
            });
        }
        g.finish()
    }

    /// Walk cycle, 1 s: leg swing with knee flex, counter-swinging arms, hip/chest twist, root bob.
    pub fn walk(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "walk", 1.0, opt);
        let a = g.amp;
        if is_quadruped(skel) {
            // diagonal gait: the front legs move like the hind legs, front .L with hind .R
            let (swing, flex) = (22.0, 35.0);
            for (sf, off) in [(".L", 0.0), (".R", 0.5)] {
                let thigh = move |p: f64| -swing * a * sn(p + off, 1.0, 0.0);
                let shin = move |p: f64| flex * a * (TAU * (p + off)).cos().max(0.0).powi(2);
                g.bone(&format!("thigh{sf}"), move |p| pitch(thigh(p)));
                g.bone(&format!("shin{sf}"), move |p| pitch(shin(p)));
                g.bone(&format!("foot{sf}"), move |p| pitch(-0.7 * (thigh(p) + shin(p))));
                let fo = off + 0.5;
                let f_thigh = move |p: f64| -swing * a * sn(p + fo, 1.0, 0.0);
                let f_shin = move |p: f64| flex * a * (TAU * (p + fo)).cos().max(0.0).powi(2);
                g.bone(&format!("upper_arm{sf}"), move |p| pitch(f_thigh(p)));
                g.bone(&format!("forearm{sf}"), move |p| pitch(f_shin(p)));
                g.bone(&format!("hand{sf}"), move |p| pitch(-0.7 * (f_thigh(p) + f_shin(p))));
            }
        } else {
            let (swing, flex, arm, elbow) = (28.0, 50.0, 20.0, 25.0);
            for (sf, off) in [(".L", 0.0), (".R", 0.5)] {
                let thigh = move |p: f64| -swing * a * sn(p + off, 1.0, 0.0);
                let shin = move |p: f64| flex * a * (TAU * (p + off)).cos().max(0.0).powi(2);
                g.bone(&format!("thigh{sf}"), move |p| pitch(thigh(p)));
                g.bone(&format!("shin{sf}"), move |p| pitch(shin(p)));
                g.bone(&format!("foot{sf}"), move |p| pitch(-0.7 * (thigh(p) + shin(p))));
                g.bone(&format!("upper_arm{sf}"), move |p| pitch(arm * a * sn(p + off, 1.0, 0.0)));
                g.bone(&format!("forearm{sf}"), move |p| pitch(-elbow * a * (0.5 - 0.5 * sn(p + off, 1.0, 0.0))));
            }
        }
        g.bone("hips", |p| yaw(-5.0 * a * sn(p, 1.0, 0.0)) * roll(2.0 * a * sn(p, 1.0, 0.0)));
        g.bone("spine_2", |p| yaw(3.0 * a * sn(p, 1.0, 0.0)));
        g.bone("chest", |p| yaw(3.0 * a * sn(p, 1.0, 0.0)));
        g.bone("head", |p| yaw(-1.5 * a * sn(p, 1.0, 0.0)) * pitch(-2.0 * a * (2.0 * TAU * p).cos()));
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| yaw(a * (3.0 + k) * sn(p, 1.0, 0.5 * k)));
        }
        // ear fins bounce a beat behind the body bob, twice per cycle (once per step)
        for sf in [".L", ".R"] {
            g.ear(&format!("ear_1{sf}"), move |p| (4.0 * a * sn(p, 2.0, 0.9), 2.0 * a * sn(p, 2.0, 1.3), 0.0));
            g.ear(&format!("ear_2{sf}"), move |p| (7.0 * a * sn(p, 2.0, 1.7), 3.5 * a * sn(p, 2.0, 2.1), 0.0));
        }
        let quad = is_quadruped(skel);
        let (bob, sway) = ((if quad { 0.008 } else { 0.012 }) * g.hs * a, 0.008 * g.hs * a);
        g.root(move |p| Vec3::new(sway * sn(p, 1.0, 0.0), 0.0, bob * (2.0 * TAU * p).cos()));
        g.finish()
    }

    /// Head (and neck/chest) turn left and right with a gentle nod, 4 s loop.
    pub fn look_around(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "look_around", 4.0, opt);
        let a = g.amp;
        let yaw_curve = move |p: f64| 40.0 * a * (0.8 * sn(p, 1.0, 0.0) + 0.2 * sn(p, 3.0, 0.0));
        g.bone("head", move |p| yaw(0.55 * yaw_curve(p)) * pitch(7.0 * a * sn(p, 2.0, 0.6)) * roll(3.0 * a * sn(p, 1.0, 0.0)));
        g.bone("neck", move |p| yaw(0.30 * yaw_curve(p)) * pitch(3.0 * a * sn(p, 2.0, 0.6)));
        g.bone("chest", move |p| yaw(0.15 * yaw_curve(p)));
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| yaw(-a * (1.5 + 0.5 * k) * sn(p, 1.0, 0.5 * k + 0.5)));
        }
        // ears perk while the head is swinging (turn speed, squared) and relax when it pauses at the
        // ends of the sweep; the outer fin follows a little later
        let perk = |p: f64| {
            let q = p.rem_euclid(1.0);
            let v = (0.8 * (TAU * q).cos() + 0.6 * (3.0 * TAU * q).cos()) / 1.4;
            v * v
        };
        for sf in [".L", ".R"] {
            g.ear(&format!("ear_1{sf}"), move |p| (14.0 * a * perk(p), 9.0 * a * perk(p), 0.0));
            g.ear(&format!("ear_2{sf}"), move |p| (20.0 * a * perk(p - 0.03), 12.0 * a * perk(p - 0.03), 0.0));
        }
        g.finish()
    }

    /// One hop in 1 s: crouch, launch, tuck, land, settle.
    pub fn jump(skel: &Skeleton, opt: &AnimOptions) -> Clip {
        let mut g = Gen::new(skel, "jump", 1.0, opt);
        let a = g.amp;
        const THIGH: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -40.0), (0.35, 5.0), (0.55, -25.0), (0.75, -15.0), (0.85, -35.0), (1.0, 0.0)];
        const SHIN: [(f64, f64); 7] = [(0.0, 0.0), (0.2, 70.0), (0.35, 5.0), (0.55, 35.0), (0.75, 20.0), (0.85, 55.0), (1.0, 0.0)];
        const ARM: [(f64, f64); 7] = [(0.0, 0.0), (0.2, 20.0), (0.35, -60.0), (0.55, -45.0), (0.75, -20.0), (0.85, 10.0), (1.0, 0.0)];
        const FORE: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -10.0), (0.35, -30.0), (0.55, -20.0), (0.75, -10.0), (0.85, -5.0), (1.0, 0.0)];
        const SPINE: [(f64, f64); 7] = [(0.0, 0.0), (0.2, 12.0), (0.35, -6.0), (0.55, 3.0), (0.75, 5.0), (0.85, 10.0), (1.0, 0.0)];
        const HEAD: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -8.0), (0.35, -10.0), (0.55, 0.0), (0.75, 2.0), (0.85, -5.0), (1.0, 0.0)];
        const TAIL: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -5.0), (0.35, 15.0), (0.55, 10.0), (0.75, 5.0), (0.85, -5.0), (1.0, 0.0)];
        const WING: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -10.0), (0.35, 40.0), (0.55, -30.0), (0.75, 20.0), (0.85, 0.0), (1.0, 0.0)];
        // ears: fold back and down on take-off, hang through the air, spring up on landing with overshoot
        const EAR_LIFT: [(f64, f64); 8] = [(0.0, 0.0), (0.2, -5.0), (0.35, -35.0), (0.55, -30.0), (0.72, -22.0), (0.82, 22.0), (0.92, -5.0), (1.0, 0.0)];
        const EAR_FWD: [(f64, f64); 8] = [(0.0, 0.0), (0.2, 0.0), (0.35, -15.0), (0.55, -12.0), (0.72, -8.0), (0.82, 10.0), (0.92, -2.0), (1.0, 0.0)];
        const RISE: [(f64, f64); 7] = [(0.0, 0.0), (0.2, -0.07), (0.35, 0.0), (0.55, 0.25), (0.75, 0.0), (0.85, -0.05), (1.0, 0.0)];

        let quad = is_quadruped(skel);
        // front legs of a quadruped follow the hind-leg curves, a little later (0.03 of the cycle
        // in mid-air, none at the loop ends so the clip still closes)
        let lag = |p: f64| (p - 0.03 * (std::f64::consts::PI * p).sin()).max(0.0);
        for sf in [".L", ".R"] {
            g.bone(&format!("thigh{sf}"), |p| pitch(a * keyed(&THIGH, p)));
            g.bone(&format!("shin{sf}"), |p| pitch(a * keyed(&SHIN, p)));
            g.bone(&format!("foot{sf}"), |p| pitch(-0.7 * a * (keyed(&THIGH, p) + keyed(&SHIN, p))));
            if quad {
                g.bone(&format!("upper_arm{sf}"), |p| pitch(a * keyed(&THIGH, lag(p))));
                g.bone(&format!("forearm{sf}"), |p| pitch(a * keyed(&SHIN, lag(p))));
                g.bone(&format!("hand{sf}"), |p| pitch(-0.7 * a * (keyed(&THIGH, lag(p)) + keyed(&SHIN, lag(p)))));
            } else {
                g.bone(&format!("upper_arm{sf}"), |p| pitch(a * keyed(&ARM, p)));
                g.bone(&format!("forearm{sf}"), |p| pitch(a * keyed(&FORE, p)));
            }
        }
        for (sf, s) in [(".L", 1.0), (".R", -1.0)] {
            g.bone(&format!("wing_root{sf}"), move |p| roll(-s * a * keyed(&WING, p)));
            g.bone(&format!("wing_1{sf}"), move |p| roll(-s * a * 0.7 * keyed(&WING, (p - 0.03).max(0.0))));
            g.bone(&format!("wing_2{sf}"), move |p| roll(-s * a * 0.5 * keyed(&WING, (p - 0.06).max(0.0))));
        }
        let ear_lag = |p: f64| p - 0.04 * (std::f64::consts::PI * p).sin();
        for sf in [".L", ".R"] {
            g.ear(&format!("ear_1{sf}"), |p| (a * keyed(&EAR_LIFT, p), a * keyed(&EAR_FWD, p), 0.0));
            g.ear(&format!("ear_2{sf}"), |p| (1.3 * a * keyed(&EAR_LIFT, ear_lag(p)), 1.3 * a * keyed(&EAR_FWD, ear_lag(p)), 0.0));
        }
        g.bone("hips", |p| pitch(-0.5 * a * keyed(&SPINE, p)));
        g.bone("spine_1", |p| pitch(0.6 * a * keyed(&SPINE, p)));
        g.bone("spine_2", |p| pitch(0.5 * a * keyed(&SPINE, p)));
        g.bone("chest", |p| pitch(0.3 * a * keyed(&SPINE, p)));
        g.bone("head", |p| pitch(a * keyed(&HEAD, p)));
        for (i, name) in g.tail_names().into_iter().enumerate() {
            let k = i as f64 + 1.0;
            g.bone(&name, move |p| pitch(a * (0.5 + 0.12 * k) * keyed(&TAIL, p)));
        }
        let hs = g.hs;
        g.root(move |p| Vec3::new(0.0, 0.0, a * hs * keyed(&RISE, p)));
        g.finish()
    }
}
