//! Automatic skin weights: per-vertex inverse-distance weights to bone "capsules" (the bone segment
//! thickened by its estimated radius) with a left/right side mask, Laplacian smoothing over mesh
//! adjacency, at most four influences (glTF limit).
//!
//! Distance is measured along the mesh surface (multi-source Dijkstra over the mesh edges, seeded by
//! the vertices inside each bone's capsule), plus a small Euclidean term. That is the visibility
//! heuristic: a horn is far from the wing along the surface even though it is close in space, so
//! it follows the head. Fully deterministic (no hashing order or threads involved).

use crate::skeleton::{Skeleton, MAX_BONES};
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;

/// Per-vertex joint indices and weights (glTF `JOINTS_0` / `WEIGHTS_0` layout).
#[derive(Debug, Clone, PartialEq)]
pub struct SkinWeights {
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Debug, Clone)]
pub struct SkinOptions {
    /// Weight falls off as `1 / d^power`. Higher is more local.
    pub power: f64,
    /// Laplacian smoothing passes over the mesh edges. `None` picks the count from `smooth_radius`
    /// and the mesh's average edge length, so results do not depend on mesh resolution.
    pub smooth_iterations: Option<usize>,
    /// Target blur distance of the automatic smoothing, as a fraction of the mesh's largest extent.
    pub smooth_radius: f64,
    /// Blend towards the neighbour average per pass (0..1).
    pub smooth_lambda: f64,
    /// Width of the left/right transition zone around the midline, as a fraction of the mesh's
    /// largest extent. A `.L` bone has no influence further than this onto the -X side (and vice versa).
    pub side_margin: f64,
    /// Influences lighter than this are dropped.
    pub min_weight: f64,
    /// Fraction of a bone's estimated thickness (median distance of the vertices nearest to it) that
    /// forms its capsule. Thick bones (hips, spine) then win over thin limb bones for vertices on
    /// the torso instead of splitting them with the legs.
    pub radius_discount: f64,
    /// Weight of the plain Euclidean distance to the bone line, added to the surface distance
    /// (keeps weights graded inside a capsule).
    pub euclid_blend: f64,
}

impl Default for SkinOptions {
    fn default() -> Self {
        Self { power: 4.0, smooth_iterations: None, smooth_radius: 0.06, smooth_lambda: 0.5, side_margin: 0.04, min_weight: 0.005, radius_discount: 0.9, euclid_blend: 0.25 }
    }
}

/// Most bone candidates kept per vertex while building the weights (only the best four survive into
/// the output; the extra headroom costs nothing and keeps the selection obviously order-independent).
const KEEP_PER_VERTEX: usize = 8;

/// Upper bound on `vertices x bones`: skinning runs one surface-distance search per bone over the whole
/// mesh, so the work grows with this product. About a minute of CPU at the limit.
pub const MAX_SKIN_WORK: usize = 50_000_000;

/// Skin weights with the default options. Fails (instead of running for ages or panicking) on an empty
/// or non-finite mesh, more than [`MAX_BONES`] bones, or too much `vertices x bones` work.
pub fn compute_weights(mesh: &PolyMesh, skel: &Skeleton) -> Result<SkinWeights, String> {
    compute_weights_with(mesh, skel, &SkinOptions::default())
}

/// Insert `item` into `list` kept sorted by weight (heavier first, ties by lower joint index) and
/// capped at `cap` entries.
fn push_top(list: &mut Vec<(u16, f64)>, item: (u16, f64), cap: usize) {
    let better = |a: &(u16, f64), b: &(u16, f64)| match b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal) {
        std::cmp::Ordering::Equal => a.0 < b.0,
        o => o == std::cmp::Ordering::Less,
    };
    let pos = list.iter().position(|e| better(&item, e)).unwrap_or(list.len());
    if pos >= cap {
        return;
    }
    list.insert(pos, item);
    list.truncate(cap);
}

fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Distance from `p` to the segment `a..b`, plus a penalty for lying beyond the segment's ends.
fn segment_distance(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let ab = b - a;
    let len2 = ab.len_sq();
    if len2 < 1e-18 {
        return (p - a).len();
    }
    let raw = (p - a).dot(ab) / len2;
    let t = raw.clamp(0.0, 1.0);
    let d = (p - (a + ab * t)).len();
    let overshoot = (raw - t).abs() * len2.sqrt();
    d + 0.5 * overshoot
}

pub fn compute_weights_with(mesh: &PolyMesh, skel: &Skeleton, opt: &SkinOptions) -> Result<SkinWeights, String> {
    let nv = mesh.verts.len();
    let nb = skel.bones.len();
    if nb == 0 {
        return Ok(SkinWeights { joints: vec![[0; 4]; nv], weights: vec![[1.0, 0.0, 0.0, 0.0]; nv] });
    }
    if nb > MAX_BONES {
        return Err(format!("skeleton has {nb} bones; skinning supports at most {MAX_BONES}"));
    }
    if nv == 0 {
        return Err("cannot compute skin weights for a mesh with no vertices".into());
    }
    if mesh.verts.iter().any(|v| !v.is_finite()) {
        return Err("cannot compute skin weights: the mesh has non-finite vertex positions".into());
    }
    if nv.saturating_mul(nb) > MAX_SKIN_WORK {
        return Err(format!(
            "mesh has {nv} vertices and the skeleton {nb} bones ({} vertex-bone pairs, limit {MAX_SKIN_WORK}); \
             reduce the mesh first, e.g. `| decimate(faces=...)`, or use fewer bones",
            nv.saturating_mul(nb)
        ));
    }
    let bb = mesh.aabb();
    let size = bb.size();
    let ext = size.x.max(size.y).max(size.z).max(1e-9);
    let eps = 0.01 * ext;
    let margin = (opt.side_margin * ext).max(1e-9);

    // Midline: mean x of the central (unsided) bones, else the mesh center.
    let (mut sx, mut sn) = (0.0, 0usize);
    for b in skel.bones.iter().filter(|b| b.side() == 0) {
        sx += b.head.x + b.tail.x;
        sn += 2;
    }
    let mid_x = if sn > 0 { sx / sn as f64 } else { bb.center().x };
    let sides: Vec<i8> = skel.bones.iter().map(|b| b.side()).collect();
    let side_factor = |x: f64, side: i8| -> f64 {
        if side == 0 {
            1.0
        } else {
            smoothstep(-margin, margin, side as f64 * (x - mid_x))
        }
    };

    // --- bone thickness: median distance of the vertices whose nearest bone is that bone ---
    let nearest = |v: &Vec3| -> (usize, f64) {
        let mut best = (0usize, f64::INFINITY);
        for (i, b) in skel.bones.iter().enumerate() {
            if side_factor(v.x, sides[i]) < 0.5 {
                continue;
            }
            let d = segment_distance(*v, b.head, b.tail);
            if d < best.1 {
                best = (i, d);
            }
        }
        best
    };
    let mut near_d: Vec<Vec<f64>> = vec![Vec::new(); nb];
    for v in &mesh.verts {
        let (i, d) = nearest(v);
        if d.is_finite() {
            near_d[i].push(d);
        }
    }
    let radius: Vec<f64> = near_d
        .into_iter()
        .map(|mut d| {
            if d.is_empty() {
                return 0.0;
            }
            d.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            d[d.len() / 2] * opt.radius_discount
        })
        .collect();

    // --- adjacency ---
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for f in &mesh.faces {
        let n = f.verts.len();
        for k in 0..n {
            let (a, b) = (f.verts[k], f.verts[(k + 1) % n]);
            if a != b && a < nv && b < nv {
                adj[a].push(b);
                adj[b].push(a);
            }
        }
    }
    for a in adj.iter_mut() {
        a.sort_unstable();
        a.dedup();
    }

    // --- initial weights, one bone at a time ---
    let is_thigh: Vec<bool> = skel.bones.iter().map(|b| b.name.starts_with("thigh")).collect();
    // Streaming: each vertex keeps only its best KEEP_PER_VERTEX candidates, never a bones x vertices matrix.
    let mut cur: Vec<Vec<(u16, f64)>> = vec![Vec::with_capacity(KEEP_PER_VERTEX + 1); nv];
    for (i, b) in skel.bones.iter().enumerate() {
        let seg: Vec<f64> = mesh.verts.iter().map(|v| segment_distance(*v, b.head, b.tail)).collect();
        let mut seeds: Vec<(usize, f64)> = (0..nv).filter(|&vi| seg[vi] <= radius[i]).map(|vi| (vi, 0.0)).collect();
        if seeds.is_empty() {
            // A bone thinner than any vertex distance: seed from the closest vertex.
            let mut best: Option<(usize, f64)> = None;
            for (vi, &d) in seg.iter().enumerate() {
                if best.is_none_or(|b| d < b.1) {
                    best = Some((vi, d));
                }
            }
            if let Some((vi, _)) = best {
                seeds.push((vi, 0.0));
            }
        }
        let geo = surface_distance(&mesh.verts, &adj, &seeds);
        for vi in 0..nv {
            let mut f = side_factor(mesh.verts[vi].x, sides[i]);
            if is_thigh[i] {
                // Leg roots do not drive the belly above the hip joint: opposite swings of the two thighs
                // would otherwise crease the midline of the torso.
                f *= 1.0 - smoothstep(b.head.z, b.head.z + 0.12 * ext, mesh.verts[vi].z);
            }
            if f <= 0.0 {
                continue;
            }
            let g = if geo[vi].is_finite() { geo[vi] } else { seg[vi] };
            let d = g + opt.euclid_blend * seg[vi];
            push_top(&mut cur[vi], (i as u16, f / (d * d + eps * eps).powf(opt.power * 0.5)), KEEP_PER_VERTEX);
        }
    }
    let cur_in = std::mem::take(&mut cur);
    for (vi, cand) in cur_in.into_iter().enumerate() {
        let cand = if cand.is_empty() { vec![(nearest(&mesh.verts[vi]).0 as u16, 1.0)] } else { cand };
        cur.push(finish(cand, opt.min_weight));
    }

    // --- smoothing ---
    let lam = opt.smooth_lambda.clamp(0.0, 1.0);
    let iterations = opt.smooth_iterations.unwrap_or_else(|| {
        let (mut sum, mut cnt) = (0.0, 0usize);
        for (a, list) in adj.iter().enumerate() {
            for &b in list {
                if b > a {
                    sum += (mesh.verts[a] - mesh.verts[b]).len();
                    cnt += 1;
                }
            }
        }
        if cnt == 0 {
            return 0;
        }
        let e = sum / cnt as f64;
        // Diffusion with step lambda spreads about sqrt(lambda * n) edge lengths in n passes.
        let r = opt.smooth_radius * ext / e.max(1e-12);
        ((r * r / lam.max(0.05)).ceil() as usize).clamp(2, 60)
    });
    for _ in 0..iterations {
        let mut next: Vec<Vec<(u16, f64)>> = Vec::with_capacity(nv);
        for v in 0..nv {
            if adj[v].is_empty() {
                next.push(cur[v].clone());
                continue;
            }
            let mut acc: Vec<(u16, f64)> = Vec::with_capacity(12);
            for &(j, w) in &cur[v] {
                accumulate(&mut acc, j, w * (1.0 - lam));
            }
            let share = lam / adj[v].len() as f64;
            for &n in &adj[v] {
                for &(j, w) in &cur[n] {
                    accumulate(&mut acc, j, w * share);
                }
            }
            let x = mesh.verts[v].x;
            for e in acc.iter_mut() {
                e.1 *= side_factor(x, sides[e.0 as usize]);
            }
            acc.retain(|e| e.1 > 0.0);
            if acc.is_empty() {
                acc = cur[v].clone();
            }
            next.push(finish(acc, opt.min_weight));
        }
        cur = next;
    }

    // --- pack ---
    let mut joints = Vec::with_capacity(nv);
    let mut weights = Vec::with_capacity(nv);
    for list in &cur {
        let mut j = [0u16; 4];
        let mut w = [0f64; 4];
        for (k, &(ji, wi)) in list.iter().take(4).enumerate() {
            j[k] = ji;
            w[k] = wi;
        }
        let mut wf = [0f32; 4];
        for k in 0..4 {
            wf[k] = w[k] as f32;
        }
        // Make the f32 weights sum to 1 as exactly as the format allows.
        for _ in 0..3 {
            let s: f64 = wf.iter().map(|&x| x as f64).sum();
            let err = 1.0 - s;
            if err.abs() < 1e-9 {
                break;
            }
            wf[0] = (wf[0] as f64 + err) as f32;
        }
        joints.push(j);
        weights.push(wf);
    }
    Ok(SkinWeights { joints, weights })
}

/// Multi-source Dijkstra over the mesh edges. Unreached vertices stay at infinity.
fn surface_distance(verts: &[Vec3], adj: &[Vec<usize>], seeds: &[(usize, f64)]) -> Vec<f64> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut dist = vec![f64::INFINITY; verts.len()];
    let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
    for &(v, d) in seeds {
        if d < dist[v] {
            dist[v] = d;
            heap.push(Reverse((d.to_bits(), v)));
        }
    }
    while let Some(Reverse((bits, u))) = heap.pop() {
        let d = f64::from_bits(bits);
        if d > dist[u] {
            continue;
        }
        for &n in &adj[u] {
            let nd = d + (verts[n] - verts[u]).len();
            if nd < dist[n] {
                dist[n] = nd;
                heap.push(Reverse((nd.to_bits(), n)));
            }
        }
    }
    dist
}

fn accumulate(acc: &mut Vec<(u16, f64)>, j: u16, w: f64) {
    if let Some(e) = acc.iter_mut().find(|e| e.0 == j) {
        e.1 += w;
    } else {
        acc.push((j, w));
    }
}

/// Sort by weight (ties by joint index), keep four, drop light ones, normalize to 1.
fn finish(mut c: Vec<(u16, f64)>, min_weight: f64) -> Vec<(u16, f64)> {
    c.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0)));
    c.truncate(4);
    let total: f64 = c.iter().map(|e| e.1).sum();
    if total <= 0.0 {
        return vec![(c.first().map(|e| e.0).unwrap_or(0), 1.0)];
    }
    for e in c.iter_mut() {
        e.1 /= total;
    }
    let kept: Vec<(u16, f64)> = c.iter().copied().filter(|e| e.1 >= min_weight).collect();
    let mut c = if kept.is_empty() { vec![c[0]] } else { kept };
    let total: f64 = c.iter().map(|e| e.1).sum();
    for e in c.iter_mut() {
        e.1 /= total;
    }
    c
}
