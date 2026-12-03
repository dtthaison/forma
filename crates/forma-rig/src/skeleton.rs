//! Bones, skeletons, landmarks and body-plan presets fitted to a mesh.
//!
//! Conventions: Z-up, meters, the character faces -Y. `.L` is the character's left side, which is +X
//! (facing -Y with Z up, left is +X); `.R` is -X. Every bone's bind pose has an identity rotation, so
//! bone-local axes are the world axes and animation rotations are expressed in world-aligned axes.

use forma_core::math::{Aabb, Vec3};
use forma_core::mesh::PolyMesh;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    /// Joint position (the rotation pivot).
    pub head: Vec3,
    pub tail: Vec3,
    /// Index of the parent bone; must be smaller than this bone's own index.
    pub parent: Option<usize>,
}

impl Bone {
    pub fn new(name: &str, head: Vec3, tail: Vec3, parent: Option<usize>) -> Self {
        Self { name: name.to_string(), head, tail, parent }
    }

    pub fn length(&self) -> f64 {
        (self.tail - self.head).len()
    }

    /// `+1` for `.L` bones (character's left, +X), `-1` for `.R` bones, `0` for central bones.
    pub fn side(&self) -> i8 {
        if self.name.ends_with(".L") {
            1
        } else if self.name.ends_with(".R") {
            -1
        } else {
            0
        }
    }
}

/// Optional caller-pinned points. Anything left `None` is estimated from the mesh.
/// `_l` points are on the +X side, `_r` on the -X side.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Landmarks {
    /// Hip joint (root bone head).
    pub hips: Option<Vec3>,
    /// Center of the head.
    pub head_center: Option<Vec3>,
    /// Tip of the tail (dragon / quadruped).
    pub tail_tip: Option<Vec3>,
    pub wing_tip_l: Option<Vec3>,
    pub wing_tip_r: Option<Vec3>,
    /// Wrist (end of the forearm).
    pub hand_l: Option<Vec3>,
    pub hand_r: Option<Vec3>,
    /// Toe tip (end of the foot bone).
    pub foot_l: Option<Vec3>,
    pub foot_r: Option<Vec3>,
}

/// Most bones a skeleton may have. Skinning cost grows with bones x vertices, and glTF viewers
/// handle skins of this size comfortably.
pub const MAX_BONES: usize = 128;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub bones: Vec<Bone>,
}

impl Skeleton {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a bone. The parent must already exist (parents come before children), the name must be
    /// unique and non-empty, and the coordinates finite. Returns the new bone's index.
    pub fn add_bone(&mut self, name: &str, head: Vec3, tail: Vec3, parent: Option<usize>) -> Result<usize, String> {
        let idx = self.bones.len();
        self.bones.push(Bone::new(name, head, tail, parent));
        if let Err(e) = self.validate() {
            self.bones.pop();
            return Err(e);
        }
        Ok(idx)
    }

    /// Unique non-empty names, finite coordinates, parent index smaller than the bone's own index
    /// (which also rules out cycles).
    pub fn validate(&self) -> Result<(), String> {
        if self.bones.len() > MAX_BONES {
            return Err(format!("too many bones: {} (the limit is {MAX_BONES})", self.bones.len()));
        }
        let mut seen = HashSet::new();
        for (i, b) in self.bones.iter().enumerate() {
            if b.name.is_empty() {
                return Err(format!("bone {i} has an empty name"));
            }
            if !seen.insert(b.name.as_str()) {
                return Err(format!("duplicate bone name '{}'", b.name));
            }
            if !b.head.is_finite() || !b.tail.is_finite() {
                return Err(format!("bone '{}' has non-finite coordinates", b.name));
            }
            if let Some(p) = b.parent {
                if p >= i {
                    return Err(format!(
                        "bone '{}' (index {i}) has parent index {p}: parents must come before children",
                        b.name
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.bones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bones.is_empty()
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    pub fn children(&self, i: usize) -> Vec<usize> {
        (0..self.bones.len()).filter(|&c| self.bones[c].parent == Some(i)).collect()
    }

    pub fn roots(&self) -> Vec<usize> {
        (0..self.bones.len()).filter(|&c| self.bones[c].parent.is_none()).collect()
    }

    /// Bounding box of all bone heads and tails.
    pub fn extent(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for b in &self.bones {
            bb.include(b.head);
            bb.include(b.tail);
        }
        bb
    }

    /// Build a preset fitted to `mesh`'s bounding box (`"biped"`, `"quadruped"` or `"dragon"`).
    pub fn preset(kind: &str, mesh: &PolyMesh, lm: &Landmarks) -> Result<Skeleton, String> {
        if mesh.verts.is_empty() {
            return Err("cannot fit a skeleton to an empty mesh".into());
        }
        let sk = match kind {
            "biped" => build_biped(mesh, lm),
            "quadruped" => build_quadruped(mesh, lm),
            "dragon" => build_dragon(mesh, lm),
            other => return Err(format!("unknown skeleton preset '{other}' (expected biped, quadruped or dragon)")),
        }?;
        sk.validate()?;
        Ok(sk)
    }
}

// ---------------------------------------------------------------------------------------------
// preset helpers
// ---------------------------------------------------------------------------------------------

/// Mesh measurements shared by the presets.
struct Fit {
    xc: f64,
    /// Mean y of the torso band.
    yb: f64,
    /// Mean y of the head band.
    yh: f64,
    minz: f64,
    h: f64,
}

impl Fit {
    fn new(mesh: &PolyMesh, torso_band: (f64, f64), head_band: (f64, f64)) -> Fit {
        let bb = mesh.aabb();
        let size = bb.size();
        let h = size.z.max(1e-6);
        let xc = bb.center().x;
        let minz = bb.min.z;
        // Mean y of the central vertices in a height band: the surface of a roughly round body part
        // is symmetric about its axis, so the mean lands on the axis (a median would sit on one face).
        let band_mean = |(lo, hi): (f64, f64)| -> Option<f64> {
            let ys: Vec<f64> = mesh
                .verts
                .iter()
                .filter(|p| {
                    let f = (p.z - minz) / h;
                    f >= lo && f <= hi && (p.x - xc).abs() < 0.10 * h
                })
                .map(|p| p.y)
                .collect();
            if ys.is_empty() { None } else { Some(ys.iter().sum::<f64>() / ys.len() as f64) }
        };
        let yb = band_mean(torso_band).unwrap_or(bb.center().y);
        let yh = band_mean(head_band).unwrap_or(yb);
        Fit { xc, yb, yh, minz, h }
    }

    /// Point at (dx, dy, z) in units of the mesh height, relative to the body axis.
    fn p(&self, dx: f64, dy: f64, z: f64) -> Vec3 {
        Vec3::new(self.xc + dx * self.h, self.yb + dy * self.h, self.minz + z * self.h)
    }
}

fn add(sk: &mut Skeleton, name: &str, head: Vec3, tail: Vec3, parent: Option<usize>) -> Result<usize, String> {
    sk.add_bone(name, head, tail, parent)
}

/// hips -> spine_1 -> spine_2 -> chest -> neck -> head. Returns (hips, chest, head) indices.
fn add_spine(
    sk: &mut Skeleton,
    hips: Vec3,
    head_base: Vec3,
    head_tail: Vec3,
) -> Result<(usize, usize, usize), String> {
    const S: [f64; 6] = [0.0, 0.22, 0.44, 0.64, 0.83, 1.0];
    let pt = |i: usize| hips.lerp(head_base, S[i]);
    let h = add(sk, "hips", pt(0), pt(1), None)?;
    let s1 = add(sk, "spine_1", pt(1), pt(2), Some(h))?;
    let s2 = add(sk, "spine_2", pt(2), pt(3), Some(s1))?;
    let c = add(sk, "chest", pt(3), pt(4), Some(s2))?;
    let n = add(sk, "neck", pt(4), pt(5), Some(c))?;
    let hd = add(sk, "head", pt(5), head_tail, Some(n))?;
    Ok((h, c, hd))
}

fn sfx(side: i8) -> &'static str {
    if side > 0 {
        ".L"
    } else {
        ".R"
    }
}

/// Resample a polyline into `n` equal-length segments; returns n + 1 points.
fn resample(pts: &[Vec3], n: usize) -> Vec<Vec3> {
    let mut cum = vec![0.0];
    for i in 1..pts.len() {
        cum.push(cum[i - 1] + (pts[i] - pts[i - 1]).len());
    }
    let total = *cum.last().unwrap_or(&0.0);
    (0..=n)
        .map(|k| {
            let target = total * k as f64 / n as f64;
            let mut i = 1;
            while i < pts.len() - 1 && cum[i] < target {
                i += 1;
            }
            let seg = (cum[i] - cum[i - 1]).max(1e-12);
            pts[i - 1].lerp(pts[i], ((target - cum[i - 1]) / seg).clamp(0.0, 1.0))
        })
        .collect()
}

fn add_chain(
    sk: &mut Skeleton,
    prefix: &str,
    pts: &[Vec3],
    parent: usize,
) -> Result<usize, String> {
    let mut par = parent;
    for i in 0..pts.len() - 1 {
        par = add(sk, &format!("{prefix}_{}", i + 1), pts[i], pts[i + 1], Some(par))?;
    }
    Ok(par)
}

/// Centerline of a tail that may curl: geodesic (hop-by-hop through nearby candidate vertices)
/// distance from `root`, the farthest vertex is the tip, and the centerline is the centroid of the
/// candidates in consecutive distance slices. Falls back to the ball march for degenerate input.
fn trace_tail(cands: &[Vec3], root: Vec3, h: f64, fallback_dir: Vec3) -> Vec<Vec3> {
    const MAX_NODES: usize = 3000;
    let stride = cands.len().div_ceil(MAX_NODES).max(1);
    let nodes: Vec<Vec3> = cands.iter().copied().step_by(stride).collect();
    let n = nodes.len();
    if n < 20 {
        return trace_tail_march(cands, root, h, fallback_dir);
    }
    // Hop radius: a few times the typical vertex spacing, so a thin gap (tail tip under a wing) is not bridged.
    let mut nn: Vec<f64> = (0..n)
        .step_by((n / 200).max(1))
        .map(|i| {
            (0..n).filter(|&j| j != i).map(|j| (nodes[j] - nodes[i]).len()).fold(f64::INFINITY, f64::min)
        })
        .collect();
    nn.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let link = (2.4 * nn[nn.len() / 2]).clamp(0.02 * h, 0.07 * h);
    let seed_r = 0.2 * h;
    let mut dist = vec![f64::INFINITY; n];
    for (i, p) in nodes.iter().enumerate() {
        let d = (*p - root).len();
        if d < seed_r {
            dist[i] = d;
        }
    }
    let mut done = vec![false; n];
    loop {
        let mut u = usize::MAX;
        let mut best = f64::INFINITY;
        for i in 0..n {
            if !done[i] && dist[i] < best {
                best = dist[i];
                u = i;
            }
        }
        if u == usize::MAX {
            break;
        }
        done[u] = true;
        for v in 0..n {
            if !done[v] {
                let d = (nodes[v] - nodes[u]).len();
                if d < link && best + d < dist[v] {
                    dist[v] = best + d;
                }
            }
        }
    }
    let lmax = dist.iter().copied().filter(|d| d.is_finite()).fold(0.0_f64, f64::max);
    if lmax < 0.15 * h {
        return trace_tail_march(cands, root, h, fallback_dir);
    }
    let slices = 24usize;
    let width = lmax / slices as f64;
    let mut acc = vec![(Vec3::ZERO, 0usize); slices];
    for i in 0..n {
        if dist[i].is_finite() {
            let k = ((dist[i] / width) as usize).min(slices - 1);
            acc[k].0 += nodes[i];
            acc[k].1 += 1;
        }
    }
    let mut pts = vec![root];
    for (sum, c) in acc {
        if c > 0 {
            pts.push(sum / c as f64);
        }
    }
    if pts.len() < 3 {
        return trace_tail_march(cands, root, h, fallback_dir);
    }
    pts
}

/// Follow the tail's centerline by marching a ball through `cands`, starting at `root`.
/// Returns the polyline root..tip (at least two points).
fn trace_tail_march(cands: &[Vec3], root: Vec3, h: f64, fallback_dir: Vec3) -> Vec<Vec3> {
    let step = 0.05 * h;
    let radius = 0.14 * h;
    let mut dir = fallback_dir.normalized();
    let mut pts = vec![root];
    let mut p = root;
    for _ in 0..60 {
        let guess = p + dir * step;
        let hits: Vec<Vec3> = cands.iter().copied().filter(|c| (*c - guess).len() < radius).collect();
        if hits.len() < 3 {
            break;
        }
        let mut cen = Vec3::ZERO;
        for q in &hits {
            cen += *q;
        }
        cen = cen / hits.len() as f64;
        let off = cen - guess;
        let perp = off - dir * off.dot(dir);
        let next = guess + perp;
        let nd = (next - p).normalized();
        if nd.dot(dir) < 0.0 {
            break;
        }
        dir = (dir * 0.5 + nd * 0.5).normalized();
        p = next;
        pts.push(p);
    }
    if pts.len() < 2 || (pts[pts.len() - 1] - root).len() < 0.05 * h {
        return vec![root, root + fallback_dir.normalized() * 0.4 * h];
    }
    // The ball keeps finding vertices for up to one radius past the real end, so cut the polyline at
    // the arc position of the last vertex that lies inside the tube around it.
    let mut cum = vec![0.0];
    for i in 1..pts.len() {
        cum.push(cum[i - 1] + (pts[i] - pts[i - 1]).len());
    }
    let mut s_max = 0.0_f64;
    for c in cands {
        let mut best = (f64::INFINITY, 0.0);
        for i in 0..pts.len() - 1 {
            let ab = pts[i + 1] - pts[i];
            let l2 = ab.len_sq().max(1e-18);
            let t = ((*c - pts[i]).dot(ab) / l2).clamp(0.0, 1.0);
            let d = (*c - (pts[i] + ab * t)).len();
            if d < best.0 {
                best = (d, cum[i] + t * l2.sqrt());
            }
        }
        if best.0 < radius {
            s_max = s_max.max(best.1);
        }
    }
    let mut cut: Vec<Vec3> = Vec::new();
    for i in 0..pts.len() {
        if cum[i] < s_max {
            cut.push(pts[i]);
        } else {
            let seg = (cum[i] - cum[i - 1]).max(1e-12);
            cut.push(pts[i - 1].lerp(pts[i], ((s_max - cum[i - 1]) / seg).clamp(0.0, 1.0)));
            break;
        }
    }
    if cut.len() < 2 || (cut[cut.len() - 1] - root).len() < 0.05 * h {
        return pts;
    }
    cut
}

// ---------------------------------------------------------------------------------------------
// dragon
// ---------------------------------------------------------------------------------------------

fn build_dragon(mesh: &PolyMesh, lm: &Landmarks) -> Result<Skeleton, String> {
    let f = Fit::new(mesh, (0.30, 0.42), (0.58, 0.78));
    let h = f.h;
    let mut sk = Skeleton::new();

    let hips = lm.hips.unwrap_or_else(|| f.p(0.0, 0.0, 0.21));
    let (head_base, head_tail) = match lm.head_center {
        Some(hc) => (hc - Vec3::new(0.0, 0.0, 0.095 * h), hc + Vec3::new(0.0, 0.0, 0.095 * h)),
        None => {
            let hb = Vec3::new(f.xc, 0.5 * (f.yb + f.yh), f.minz + 0.552 * h);
            (hb, hb + Vec3::new(0.0, 0.0, 0.31 * h))
        }
    };
    let (hips_i, chest_i, _head_i) = add_spine(&mut sk, hips, head_base, head_tail)?;

    // Tail: trace the mesh behind (+y) and below the body, or go straight to the landmark.
    let tail_root = hips + Vec3::new(0.0, 0.12 * h, -0.02 * h);
    let tail_pts = match lm.tail_tip {
        Some(tip) => vec![tail_root, tip],
        None => {
            let cands: Vec<Vec3> = mesh
                .verts
                .iter()
                .copied()
                .filter(|p| p.y > f.yb + 0.20 * h && (p.z - f.minz) < 0.42 * h)
                .collect();
            trace_tail(&cands, tail_root, h, Vec3::new(0.0, 1.0, 0.0))
        }
    };
    add_chain(&mut sk, "tail", &resample(&tail_pts, 5), hips_i)?;

    for side in [1i8, -1] {
        let s = side as f64;
        let sf = sfx(side);
        // arms
        let shoulder = f.p(s * 0.18, -0.055, 0.42);
        let wrist = lm.hand_for(side).unwrap_or_else(|| f.p(s * 0.238, -0.18, 0.324));
        let elbow = shoulder.lerp(wrist, 0.5);
        let ua = add(&mut sk, &format!("upper_arm{sf}"), shoulder, elbow, Some(chest_i))?;
        add(&mut sk, &format!("forearm{sf}"), elbow, wrist, Some(ua))?;
        // legs
        let thigh_h = f.p(s * 0.12, 0.0, 0.22);
        let knee = f.p(s * 0.128, -0.02, 0.143);
        let ankle = f.p(s * 0.133, -0.057, 0.067);
        let toe = lm.foot_for(side).unwrap_or_else(|| f.p(s * 0.133, -0.19, 0.038));
        let th = add(&mut sk, &format!("thigh{sf}"), thigh_h, knee, Some(hips_i))?;
        let sh = add(&mut sk, &format!("shin{sf}"), knee, ankle, Some(th))?;
        add(&mut sk, &format!("foot{sf}"), ankle, toe, Some(sh))?;
        // wings
        let root = f.p(s * 0.05, 0.10, 0.60);
        let tip = match lm.wing_tip_for(side) {
            Some(t) => t,
            None => {
                let mut best: Option<(f64, Vec3)> = None;
                for p in &mesh.verts {
                    if s * (p.x - f.xc) > 0.08 * h && p.y > f.yb + 0.05 * h && (p.z - f.minz) > 0.45 * h {
                        let d = (*p - root).len();
                        if best.is_none_or(|(bd, _)| d > bd) {
                            best = Some((d, *p));
                        }
                    }
                }
                best.map(|b| b.1).unwrap_or_else(|| f.p(s * 0.5, 0.25, 0.9))
            }
        };
        let w0 = root.lerp(tip, 0.28);
        let w1 = root.lerp(tip, 0.62);
        let wr = add(&mut sk, &format!("wing_root{sf}"), root, w0, Some(chest_i))?;
        let wa = add(&mut sk, &format!("wing_1{sf}"), w0, w1, Some(wr))?;
        add(&mut sk, &format!("wing_2{sf}"), w1, tip, Some(wa))?;
    }
    Ok(sk)
}

impl Landmarks {
    fn hand_for(&self, side: i8) -> Option<Vec3> {
        if side > 0 { self.hand_l } else { self.hand_r }
    }
    fn foot_for(&self, side: i8) -> Option<Vec3> {
        if side > 0 { self.foot_l } else { self.foot_r }
    }
    fn wing_tip_for(&self, side: i8) -> Option<Vec3> {
        if side > 0 { self.wing_tip_l } else { self.wing_tip_r }
    }
}

// ---------------------------------------------------------------------------------------------
// biped
// ---------------------------------------------------------------------------------------------

fn build_biped(mesh: &PolyMesh, lm: &Landmarks) -> Result<Skeleton, String> {
    let f = Fit::new(mesh, (0.3, 0.8), (0.85, 1.0));
    let h = f.h;
    let mut sk = Skeleton::new();
    let hips = lm.hips.unwrap_or_else(|| Vec3::new(f.xc, f.yb, f.minz + 0.53 * h));
    let (head_base, head_tail) = match lm.head_center {
        Some(hc) => (hc - Vec3::new(0.0, 0.0, 0.065 * h), hc + Vec3::new(0.0, 0.0, 0.065 * h)),
        None => {
            let hb = Vec3::new(f.xc, f.yh, f.minz + 0.88 * h);
            (hb, Vec3::new(f.xc, f.yh, f.minz + h))
        }
    };
    let (hips_i, chest_i, _) = add_spine(&mut sk, hips, head_base, head_tail)?;
    for side in [1i8, -1] {
        let s = side as f64;
        let sf = sfx(side);
        let shoulder = f.p(s * 0.14, 0.0, 0.79);
        let wrist = lm.hand_for(side).unwrap_or_else(|| f.p(s * 0.215, 0.0, 0.45));
        let elbow = shoulder.lerp(wrist, 0.5);
        let ua = add(&mut sk, &format!("upper_arm{sf}"), shoulder, elbow, Some(chest_i))?;
        let fa = add(&mut sk, &format!("forearm{sf}"), elbow, wrist, Some(ua))?;
        let hand_end = wrist + (wrist - elbow).normalized() * 0.07 * h;
        add(&mut sk, &format!("hand{sf}"), wrist, hand_end, Some(fa))?;

        let thigh_h = Vec3::new(f.xc + s * 0.07 * h, f.yb, hips.z - 0.03 * h);
        let knee = f.p(s * 0.075, 0.0, 0.27);
        let ankle = f.p(s * 0.08, 0.0, 0.05);
        let toe = lm.foot_for(side).unwrap_or_else(|| f.p(s * 0.08, -0.10, 0.02));
        let th = add(&mut sk, &format!("thigh{sf}"), thigh_h, knee, Some(hips_i))?;
        let sh = add(&mut sk, &format!("shin{sf}"), knee, ankle, Some(th))?;
        add(&mut sk, &format!("foot{sf}"), ankle, toe, Some(sh))?;
    }
    Ok(sk)
}

// ---------------------------------------------------------------------------------------------
// quadruped
// ---------------------------------------------------------------------------------------------

fn build_quadruped(mesh: &PolyMesh, lm: &Landmarks) -> Result<Skeleton, String> {
    let bb = mesh.aabb();
    let size = bb.size();
    let (l, h, w) = (size.y.max(1e-6), size.z.max(1e-6), size.x.max(1e-6));
    let xc = bb.center().x;
    let q = |fy: f64, fz: f64| Vec3::new(xc, bb.min.y + fy * l, bb.min.z + fz * h);
    let mut sk = Skeleton::new();

    let hips = lm.hips.unwrap_or_else(|| q(0.72, 0.62));
    // Spine runs along -y from the hips to the chest, then the neck rises to the head.
    let chest_head = q(0.34, 0.65);
    let s1 = hips.lerp(chest_head, 1.0 / 3.0);
    let s2 = hips.lerp(chest_head, 2.0 / 3.0);
    let neck_end = match lm.head_center {
        Some(hc) => hc + (q(0.22, 0.80) - q(0.10, 0.82)) ,
        None => q(0.22, 0.80),
    };
    let head_end = match lm.head_center {
        Some(hc) => hc + (q(0.03, 0.76) - q(0.10, 0.82)),
        None => q(0.03, 0.76),
    };
    let hips_i = add(&mut sk, "hips", hips, s1, None)?;
    let sp1 = add(&mut sk, "spine_1", s1, s2, Some(hips_i))?;
    let sp2 = add(&mut sk, "spine_2", s2, chest_head, Some(sp1))?;
    let chest_i = add(&mut sk, "chest", chest_head, neck_end, Some(sp2))?;
    let neck_i = add(&mut sk, "neck", neck_end, neck_end.lerp(head_end, 0.35), Some(chest_i))?;
    add(&mut sk, "head", neck_end.lerp(head_end, 0.35), head_end, Some(neck_i))?;

    // Tail towards the farthest y, or the landmark.
    let tail_root = hips + Vec3::new(0.0, 0.03 * l, 0.0);
    let tip = lm.tail_tip.unwrap_or_else(|| {
        let top: Vec<Vec3> = mesh.verts.iter().copied().filter(|p| p.y > bb.max.y - 0.04 * l).collect();
        let mut c = Vec3::ZERO;
        for p in &top {
            c += *p;
        }
        if top.is_empty() { q(1.0, 0.65) } else { c / top.len() as f64 }
    });
    let tail_pts = resample(&[tail_root, tip], 4);
    add_chain(&mut sk, "tail", &tail_pts, hips_i)?;

    for side in [1i8, -1] {
        let s = side as f64;
        let sf = sfx(side);
        let x = xc + s * 0.30 * w;
        // front legs (named like arms)
        let shoulder = Vec3::new(x, chest_head.y, bb.min.z + 0.55 * h);
        let wrist = lm.hand_for(side).map(|p| Vec3::new(p.x, p.y, p.z + 0.0)).unwrap_or(Vec3::new(x, chest_head.y, bb.min.z + 0.08 * h));
        let elbow = Vec3::new(x, chest_head.y + 0.01 * l, bb.min.z + 0.30 * h);
        let ua = add(&mut sk, &format!("upper_arm{sf}"), shoulder, elbow, Some(chest_i))?;
        let fa = add(&mut sk, &format!("forearm{sf}"), elbow, wrist, Some(ua))?;
        add(&mut sk, &format!("hand{sf}"), wrist, Vec3::new(wrist.x, wrist.y - 0.03 * l, bb.min.z + 0.02 * h), Some(fa))?;
        // hind legs
        let thigh_h = Vec3::new(x, hips.y, bb.min.z + 0.58 * h);
        let knee = Vec3::new(x, hips.y + 0.03 * l, bb.min.z + 0.30 * h);
        let ankle = Vec3::new(x, hips.y, bb.min.z + 0.08 * h);
        let toe = lm.foot_for(side).unwrap_or(Vec3::new(x, hips.y - 0.03 * l, bb.min.z + 0.02 * h));
        let th = add(&mut sk, &format!("thigh{sf}"), thigh_h, knee, Some(hips_i))?;
        let sh = add(&mut sk, &format!("shin{sf}"), knee, ankle, Some(th))?;
        add(&mut sk, &format!("foot{sf}"), ankle, toe, Some(sh))?;
    }
    Ok(sk)
}
