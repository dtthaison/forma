//! Signed distance fields (SDF) for organic shapes: smooth-blended primitives meshed to a
//! watertight, manifold [`PolyMesh`] with a deterministic Surface Nets mesher.
//!
//! Convention: field < 0 inside, > 0 outside. Everything is pure, allocation-light and
//! deterministic (no hash iteration, no randomness, no I/O).

use crate::math::{Aabb, Vec3};
use crate::mesh::{Material, PolyMesh};
use smallvec::smallvec;

type Mat3 = [[f64; 3]; 3];

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A node of an SDF expression tree.
#[derive(Clone, Debug)]
pub enum SdfNode {
    Ball { c: Vec3, r: f64 },
    Ellipsoid { c: Vec3, radii: Vec3 },
    Capsule { a: Vec3, b: Vec3, r: f64 },
    RoundCone { a: Vec3, b: Vec3, ra: f64, rb: f64 },
    /// `half` is the half-size of the final (rounded) box.
    RoundBox { c: Vec3, half: Vec3, round: f64 },
    /// Polyline whose radius tapers linearly by arc length from `r0` to `r1`.
    /// `t[i]` is the normalized arc-length parameter (0..1) of `pts[i]`.
    Limb { pts: Vec<Vec3>, t: Vec<f64>, r0: f64, r1: f64 },
    /// Polygon in the local XY plane (any winding), extruded symmetrically along local Z
    /// (`half` = half the thickness) with the edges rounded by `round` (`round <= half`).
    Slab { pts: Vec<(f64, f64)>, half: f64, round: f64 },
    /// Assigns `mat` to every leaf beneath `child` (overrides inner paints). Does not change the
    /// distance field. `slot` is the material index, filled in by `mesh_sdf`.
    Paint { child: Box<SdfNode>, mat: Material, slot: u16 },
    Union { a: Box<SdfNode>, b: Box<SdfNode>, k: f64 },
    Subtract { a: Box<SdfNode>, b: Box<SdfNode>, k: f64 },
    Intersect { a: Box<SdfNode>, b: Box<SdfNode>, k: f64 },
    /// Evaluates the child at `p` with coordinate `axis` replaced by its absolute value.
    Mirror { axis: usize, child: Box<SdfNode> },
    /// Forward transform `x' = scale * rot * x + t` (distance is multiplied by `scale`).
    Transform { child: Box<SdfNode>, rot: Mat3, t: Vec3, scale: f64 },
}

#[inline]
fn sgn(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// Polynomial smooth minimum (`k <= 0` is a hard minimum).
#[inline]
pub fn smin(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        a.min(b)
    } else {
        let h = (k - (a - b).abs()).max(0.0) / k;
        a.min(b) - h * h * k * 0.25
    }
}

/// Polynomial smooth maximum (`k <= 0` is a hard maximum).
#[inline]
pub fn smax(a: f64, b: f64, k: f64) -> f64 {
    if k <= 0.0 {
        a.max(b)
    } else {
        -smin(-a, -b, k)
    }
}

/// Exact distance to a round cone (capsule with different end radii).
pub fn round_cone_dist(p: Vec3, a: Vec3, b: Vec3, r1: f64, r2: f64) -> f64 {
    let ba = b - a;
    let l2 = ba.len_sq();
    if l2 < 1e-18 {
        return (p - a).len() - r1.max(r2);
    }
    let rr = r1 - r2;
    let a2 = l2 - rr * rr;
    if a2 <= 1e-18 {
        // One end sphere swallows the other.
        return if r1 >= r2 { (p - a).len() - r1 } else { (p - b).len() - r2 };
    }
    let il2 = 1.0 / l2;
    let pa = p - a;
    let y = pa.dot(ba);
    let z = y - l2;
    let x2 = (pa * l2 - ba * y).len_sq();
    let y2 = y * y * l2;
    let z2 = z * z * l2;
    let k = sgn(rr) * rr * rr * x2;
    if sgn(z) * a2 * z2 > k {
        return (x2 + z2).sqrt() * il2 - r2;
    }
    if sgn(y) * a2 * y2 < k {
        return (x2 + y2).sqrt() * il2 - r1;
    }
    ((x2 * a2 * il2).sqrt() + y * rr) * il2 - r1
}

fn rot_matrix(rx: f64, ry: f64, rz: f64) -> Mat3 {
    // Columns are the rotated basis vectors, matching `Vec3::rotate_euler_xyz_deg` (X, then Y, then Z).
    let c0 = Vec3::X.rotate_euler_xyz_deg(rx, ry, rz);
    let c1 = Vec3::Y.rotate_euler_xyz_deg(rx, ry, rz);
    let c2 = Vec3::Z.rotate_euler_xyz_deg(rx, ry, rz);
    [[c0.x, c1.x, c2.x], [c0.y, c1.y, c2.y], [c0.z, c1.z, c2.z]]
}

fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    m
}

#[inline]
fn mat_vec(m: &Mat3, v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

/// Multiply by the transpose (= inverse for a rotation).
#[inline]
fn mat_t_vec(m: &Mat3, v: Vec3) -> Vec3 {
    Vec3::new(
        m[0][0] * v.x + m[1][0] * v.y + m[2][0] * v.z,
        m[0][1] * v.x + m[1][1] * v.y + m[2][1] * v.z,
        m[0][2] * v.x + m[1][2] * v.y + m[2][2] * v.z,
    )
}

fn axis_get(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn axis_set(v: Vec3, axis: usize, val: f64) -> Vec3 {
    match axis {
        0 => Vec3::new(val, v.y, v.z),
        1 => Vec3::new(v.x, val, v.z),
        _ => Vec3::new(v.x, v.y, val),
    }
}

fn pad_box(bb: Aabb, pad: f64) -> Aabb {
    Aabb { min: bb.min - Vec3::splat(pad), max: bb.max + Vec3::splat(pad) }
}

impl SdfNode {
    // ---------- constructors ----------

    pub fn ball(c: Vec3, r: f64) -> Self {
        SdfNode::Ball { c, r }
    }

    pub fn ellipsoid(c: Vec3, radii: Vec3) -> Self {
        SdfNode::Ellipsoid { c, radii }
    }

    pub fn capsule(a: Vec3, b: Vec3, r: f64) -> Self {
        SdfNode::Capsule { a, b, r }
    }

    pub fn round_cone(a: Vec3, b: Vec3, ra: f64, rb: f64) -> Self {
        SdfNode::RoundCone { a, b, ra, rb }
    }

    /// `half` is the half-size of the final box; `round` is clamped so the box stays valid.
    pub fn round_box(c: Vec3, half: Vec3, round: f64) -> Self {
        let round = round.max(0.0).min(half.x.min(half.y).min(half.z));
        SdfNode::RoundBox { c, half, round }
    }

    pub fn limb(pts: Vec<Vec3>, r0: f64, r1: f64) -> Self {
        let mut cum = Vec::with_capacity(pts.len());
        let mut acc = 0.0;
        for (i, p) in pts.iter().enumerate() {
            if i > 0 {
                acc += (*p - pts[i - 1]).len();
            }
            cum.push(acc);
        }
        let total = acc;
        let t = if total > 1e-12 {
            cum.iter().map(|c| c / total).collect()
        } else {
            vec![0.0; pts.len()]
        };
        SdfNode::Limb { pts, t, r0, r1 }
    }

    /// Polygon extruded along local Z. `thickness` is the full thickness; `round` is clamped to
    /// half of it. Needs at least 3 points.
    pub fn slab(pts: Vec<(f64, f64)>, thickness: f64, round: f64) -> Self {
        let half = (thickness * 0.5).max(1e-9);
        SdfNode::Slab { pts, half, round: round.max(0.0).min(half) }
    }

    /// Give every leaf of this shape the material `mat` (replaces materials set deeper down).
    pub fn paint(self, mat: Material) -> Self {
        SdfNode::Paint { child: Box::new(self), mat, slot: 0 }
    }

    // ---------- combinators ----------

    pub fn union(self, other: SdfNode, k: f64) -> Self {
        SdfNode::Union { a: Box::new(self), b: Box::new(other), k }
    }

    pub fn subtract(self, other: SdfNode, k: f64) -> Self {
        SdfNode::Subtract { a: Box::new(self), b: Box::new(other), k }
    }

    pub fn intersect(self, other: SdfNode, k: f64) -> Self {
        SdfNode::Intersect { a: Box::new(self), b: Box::new(other), k }
    }

    pub fn mirror(self, axis: usize) -> Self {
        SdfNode::Mirror { axis: axis.min(2), child: Box::new(self) }
    }

    fn transformed(self, rot: Mat3, t: Vec3, scale: f64) -> Self {
        // Compose with an existing Transform to keep the tree shallow:
        // x'' = s2 R2 (s1 R1 x + T1) + T2.
        if let SdfNode::Transform { child, rot: r1, t: t1, scale: s1 } = self {
            let rot_c = mat_mul(&rot, &r1);
            let t_c = mat_vec(&rot, t1) * scale + t;
            SdfNode::Transform { child, rot: rot_c, t: t_c, scale: scale * s1 }
        } else {
            SdfNode::Transform { child: Box::new(self), rot, t, scale }
        }
    }

    pub fn translate(self, d: Vec3) -> Self {
        self.transformed(IDENTITY, d, 1.0)
    }

    /// Rotation about the origin, same convention as `PolyMesh::rotate_deg` (X, then Y, then Z).
    pub fn rotate_deg(self, rx: f64, ry: f64, rz: f64) -> Self {
        self.transformed(rot_matrix(rx, ry, rz), Vec3::ZERO, 1.0)
    }

    /// Uniform scale about the origin (`s > 0`).
    pub fn scale(self, s: f64) -> Self {
        self.transformed(IDENTITY, Vec3::ZERO, s)
    }

    // ---------- evaluation ----------

    /// Signed distance (approximate for ellipsoids and smooth blends; exact sign everywhere).
    pub fn eval(&self, p: Vec3) -> f64 {
        match self {
            SdfNode::Ball { c, r } => (p - *c).len() - r,
            SdfNode::Ellipsoid { c, radii } => {
                let q = p - *c;
                let rx = radii.x.max(1e-9);
                let ry = radii.y.max(1e-9);
                let rz = radii.z.max(1e-9);
                let k0 = Vec3::new(q.x / rx, q.y / ry, q.z / rz).len();
                let k1 = Vec3::new(q.x / (rx * rx), q.y / (ry * ry), q.z / (rz * rz)).len();
                if k1 < 1e-12 {
                    -rx.min(ry).min(rz)
                } else {
                    k0 * (k0 - 1.0) / k1
                }
            }
            SdfNode::Capsule { a, b, r } => round_cone_dist(p, *a, *b, *r, *r),
            SdfNode::RoundCone { a, b, ra, rb } => round_cone_dist(p, *a, *b, *ra, *rb),
            SdfNode::RoundBox { c, half, round } => {
                let q = p - *c;
                let b = Vec3::new(
                    (half.x - round).max(0.0),
                    (half.y - round).max(0.0),
                    (half.z - round).max(0.0),
                );
                let d = Vec3::new(q.x.abs() - b.x, q.y.abs() - b.y, q.z.abs() - b.z);
                let outside = Vec3::new(d.x.max(0.0), d.y.max(0.0), d.z.max(0.0)).len();
                let inside = d.x.max(d.y.max(d.z)).min(0.0);
                outside + inside - round
            }
            SdfNode::Limb { pts, t, r0, r1 } => {
                match pts.len() {
                    0 => return 1e9,
                    1 => return (p - pts[0]).len() - r0,
                    _ => {}
                }
                let mut best = f64::INFINITY;
                for i in 0..pts.len() - 1 {
                    let ra = r0 + (r1 - r0) * t[i];
                    let rb = r0 + (r1 - r0) * t[i + 1];
                    let d = round_cone_dist(p, pts[i], pts[i + 1], ra, rb);
                    if d < best {
                        best = d;
                    }
                }
                best
            }
            SdfNode::Slab { pts, half, round } => {
                let d2 = polygon_dist(pts, p.x, p.y);
                let wx = d2 + round;
                let wz = p.z.abs() - (half - round);
                wx.max(wz).min(0.0) + wx.max(0.0).hypot(wz.max(0.0)) - round
            }
            SdfNode::Paint { child, .. } => child.eval(p),
            SdfNode::Union { a, b, k } => smin(a.eval(p), b.eval(p), *k),
            SdfNode::Subtract { a, b, k } => smax(a.eval(p), -b.eval(p), *k),
            SdfNode::Intersect { a, b, k } => smax(a.eval(p), b.eval(p), *k),
            SdfNode::Mirror { axis, child } => {
                let v = axis_get(p, *axis).abs();
                child.eval(axis_set(p, *axis, v))
            }
            SdfNode::Transform { child, rot, t, scale } => {
                let q = mat_t_vec(rot, (p - *t) / *scale);
                child.eval(q) * *scale
            }
        }
    }

    /// Conservative axis-aligned bounds of the region where the field can be <= 0.
    pub fn bounds(&self) -> Aabb {
        match self {
            SdfNode::Ball { c, r } => Aabb { min: *c - Vec3::splat(*r), max: *c + Vec3::splat(*r) },
            SdfNode::Ellipsoid { c, radii } => Aabb { min: *c - *radii, max: *c + *radii },
            SdfNode::Capsule { a, b, r } => pad_box(Aabb { min: a.min(*b), max: a.max(*b) }, *r),
            SdfNode::RoundCone { a, b, ra, rb } => {
                pad_box(Aabb { min: a.min(*b), max: a.max(*b) }, ra.max(*rb))
            }
            SdfNode::RoundBox { c, half, .. } => Aabb { min: *c - *half, max: *c + *half },
            SdfNode::Limb { pts, r0, r1, .. } => {
                let mut bb = Aabb::empty();
                for p in pts {
                    bb.include(*p);
                }
                if !bb.is_valid() {
                    return Aabb { min: Vec3::ZERO, max: Vec3::ZERO };
                }
                pad_box(bb, r0.max(*r1))
            }
            SdfNode::Slab { pts, half, .. } => {
                let mut bb = Aabb::empty();
                for &(u, v) in pts {
                    bb.include(Vec3::new(u, v, -*half));
                    bb.include(Vec3::new(u, v, *half));
                }
                if !bb.is_valid() {
                    return Aabb { min: Vec3::ZERO, max: Vec3::ZERO };
                }
                bb
            }
            SdfNode::Paint { child, .. } => child.bounds(),
            SdfNode::Union { a, b, k } => {
                let ba = a.bounds();
                let bb = b.bounds();
                pad_box(Aabb { min: ba.min.min(bb.min), max: ba.max.max(bb.max) }, k.max(0.0))
            }
            SdfNode::Subtract { a, .. } | SdfNode::Intersect { a, .. } => a.bounds(),
            SdfNode::Mirror { axis, child } => {
                let bb = child.bounds();
                let m = axis_get(bb.min, *axis).abs().max(axis_get(bb.max, *axis).abs());
                Aabb { min: axis_set(bb.min, *axis, -m), max: axis_set(bb.max, *axis, m) }
            }
            SdfNode::Transform { child, rot, t, scale } => {
                let bb = child.bounds();
                let mut out = Aabb::empty();
                for i in 0..8 {
                    let corner = Vec3::new(
                        if i & 1 == 0 { bb.min.x } else { bb.max.x },
                        if i & 2 == 0 { bb.min.y } else { bb.max.y },
                        if i & 4 == 0 { bb.min.z } else { bb.max.z },
                    );
                    out.include(mat_vec(rot, corner) * *scale + *t);
                }
                out
            }
        }
    }

    // ---------- materials ----------

    /// Register every reachable `Paint` material in `table` (deduplicated) and store its slot.
    fn collect_materials(&mut self, table: &mut Vec<Material>) {
        match self {
            SdfNode::Paint { mat, slot, .. } => {
                let idx = match table.iter().position(|m| m == mat) {
                    Some(i) => i,
                    None => {
                        table.push(mat.clone());
                        table.len() - 1
                    }
                };
                *slot = idx as u16;
            }
            SdfNode::Union { a, b, .. } | SdfNode::Subtract { a, b, .. } | SdfNode::Intersect { a, b, .. } => {
                a.collect_materials(table);
                b.collect_materials(table);
            }
            SdfNode::Mirror { child, .. } | SdfNode::Transform { child, .. } => child.collect_materials(table),
            _ => {}
        }
    }

    /// Material slot of the leaf that defines the surface at `p` (call with a point on the surface):
    /// union/blend -> the operand with the smaller distance; intersect -> the larger distance;
    /// carve -> the carving shape's material if it has one and it is the one cutting here, else the base's.
    /// `None` when the winning leaf is unpainted. Only valid after `collect_materials`.
    fn slot_at(&self, p: Vec3) -> Option<u16> {
        match self {
            SdfNode::Paint { slot, .. } => Some(*slot),
            SdfNode::Union { a, b, .. } => {
                if a.eval(p) <= b.eval(p) {
                    a.slot_at(p)
                } else {
                    b.slot_at(p)
                }
            }
            SdfNode::Intersect { a, b, .. } => {
                if a.eval(p) >= b.eval(p) {
                    a.slot_at(p)
                } else {
                    b.slot_at(p)
                }
            }
            SdfNode::Subtract { a, b, .. } => {
                if -b.eval(p) > a.eval(p) {
                    b.slot_at(p).or_else(|| a.slot_at(p))
                } else {
                    a.slot_at(p)
                }
            }
            SdfNode::Mirror { axis, child } => {
                let v = axis_get(p, *axis).abs();
                child.slot_at(axis_set(p, *axis, v))
            }
            SdfNode::Transform { child, rot, t, scale } => child.slot_at(mat_t_vec(rot, (p - *t) / *scale)),
            _ => None,
        }
    }
}

/// Signed distance to a 2D polygon (negative inside, even-odd rule, any winding).
pub fn polygon_dist(pts: &[(f64, f64)], px: f64, py: f64) -> f64 {
    let n = pts.len();
    if n == 0 {
        return 1e9;
    }
    let mut d = (px - pts[0].0).powi(2) + (py - pts[0].1).powi(2);
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = pts[i];
        let (xj, yj) = pts[j];
        let (ex, ey) = (xj - xi, yj - yi);
        let (wx, wy) = (px - xi, py - yi);
        let l2 = ex * ex + ey * ey;
        let t = if l2 > 1e-18 { ((wx * ex + wy * ey) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let (bx, by) = (wx - ex * t, wy - ey * t);
        d = d.min(bx * bx + by * by);
        if (py >= yi) != (py >= yj) && (px < xi + ex * (py - yi) / ey) {
            inside = !inside;
        }
        j = i;
    }
    if inside {
        -d.sqrt()
    } else {
        d.sqrt()
    }
}

// ---------------------------------------------------------------------------------------------
// Surface Nets mesher
// ---------------------------------------------------------------------------------------------

const MAX_CELLS: f64 = 150.0;
const CUBE_EDGES: [(usize, usize); 12] = [
    (0, 1), (2, 3), (4, 5), (6, 7),
    (0, 2), (1, 3), (4, 6), (5, 7),
    (0, 4), (1, 5), (2, 6), (3, 7),
];

/// Mesh an SDF into a watertight, manifold, outward-wound `PolyMesh` tagged "organic".
///
/// `voxel_size <= 0` selects `max_axis / 64`. The size is clamped so the grid has between 8 and
/// ~150 cells along its longest axis.
pub fn mesh_sdf(node: &SdfNode, voxel_size: f64, op_id: u32) -> Result<PolyMesh, String> {
    let mut painted = node.clone();
    let mut table: Vec<Material> = Vec::new();
    painted.collect_materials(&mut table);
    let node = &painted;
    let bb = node.bounds();
    if !bb.is_valid() || !bb.min.is_finite() || !bb.max.is_finite() {
        return Err("sdf: shape has invalid bounds".into());
    }
    let ext = bb.size();
    let max_axis = ext.x.max(ext.y).max(ext.z);
    if max_axis < 1e-9 {
        return Err("sdf: shape has no surface".into());
    }
    let mut h = if voxel_size > 1e-9 { voxel_size } else { max_axis / 64.0 };
    h = h.clamp(max_axis / MAX_CELLS, max_axis / 8.0);

    let origin = bb.min - Vec3::splat(2.0 * h);
    let ncell = |e: f64| -> usize { (e / h).ceil() as usize + 4 };
    let (nx, ny, nz) = (ncell(ext.x), ncell(ext.y), ncell(ext.z));
    let (cx, cy, cz) = (nx + 1, ny + 1, nz + 1);
    let cidx = |x: usize, y: usize, z: usize| -> usize { (z * cy + y) * cx + x };
    let is_boundary =
        |x: usize, y: usize, z: usize| -> bool { x == 0 || y == 0 || z == 0 || x == nx || y == ny || z == nz };

    // Sample the field once per grid corner. The outermost layer is forced outside so the
    // surface can never be cut open by a too-tight bound.
    let tiny = 1e-4 * h;
    let mut field = vec![0.0f64; cx * cy * cz];
    for z in 0..cz {
        let pz = origin.z + z as f64 * h;
        for y in 0..cy {
            let py = origin.y + y as f64 * h;
            for x in 0..cx {
                let p = Vec3::new(origin.x + x as f64 * h, py, pz);
                let mut f = node.eval(p);
                if f.is_nan() {
                    f = h;
                }
                f = f.clamp(-1e9, 1e9);
                if is_boundary(x, y, z) && f < tiny {
                    f = tiny;
                }
                field[cidx(x, y, z)] = f;
            }
        }
    }

    // Remove non-manifold sign configurations (grow-only where possible, deterministic order):
    //  * 2x2 face checkerboards (would give 4 quads on one dual edge),
    //  * cells whose inside set is exactly two body-opposite corners (pinched vertex),
    //  * cells whose outside set is exactly two body-opposite corners.
    const CELL_FACES: [[usize; 4]; 6] = [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5], [2, 3, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7],
    ];
    for _pass in 0..128 {
        let mut changed = false;
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let ci = |k: usize| -> usize { cidx(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1)) };
                    let bx = |k: usize| -> bool {
                        is_boundary(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1))
                    };
                    let mut mask = 0u8;
                    for k in 0..8 {
                        if field[ci(k)] < 0.0 {
                            mask |= 1 << k;
                        }
                    }
                    if mask == 0 || mask == 255 {
                        continue;
                    }
                    let bit = |k: usize| -> bool { (mask >> k) & 1 == 1 };
                    // Face checkerboards (a-d and b-c diagonals).
                    let mut fixed = false;
                    for f in CELL_FACES.iter() {
                        let (a, b, c, d) = (f[0], f[1], f[2], f[3]);
                        if bit(a) == bit(d) && bit(b) == bit(c) && bit(a) != bit(b) {
                            let (outs, ins) = if bit(a) { ([b, c], [a, d]) } else { ([a, d], [b, c]) };
                            if bx(outs[0]) || bx(outs[1]) {
                                for &o in &ins {
                                    field[ci(o)] = tiny;
                                }
                            } else {
                                for &o in &outs {
                                    field[ci(o)] = -tiny;
                                }
                            }
                            fixed = true;
                            break;
                        }
                    }
                    if fixed {
                        changed = true;
                        continue;
                    }
                    // Body-diagonal pinches.
                    if is_opposite_pair(mask) {
                        // Inside set = {p, p^7}: connect with the path p -> p^1 -> p^3 -> p^7.
                        let p = mask.trailing_zeros() as usize;
                        if bx(p ^ 1) || bx(p ^ 3) {
                            field[ci(p)] = tiny;
                            field[ci(p ^ 7)] = tiny;
                        } else {
                            field[ci(p ^ 1)] = -tiny;
                            field[ci(p ^ 3)] = -tiny;
                        }
                        changed = true;
                    } else if is_opposite_pair(!mask) {
                        let p = (!mask).trailing_zeros() as usize;
                        let q = p ^ 7;
                        if bx(p) || bx(q) {
                            for k in 0..8 {
                                if k != p && k != q {
                                    field[ci(k)] = field[ci(k)].max(tiny);
                                }
                            }
                        } else {
                            field[ci(p)] = -tiny;
                            field[ci(q)] = -tiny;
                        }
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // One vertex per sign-changing cell, at the mean of the edge zero crossings.
    let cell_idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };
    let mut cell_vert = vec![u32::MAX; nx * ny * nz];
    let mut out = PolyMesh::new();
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let corner_i = |k: usize| -> usize {
                    cidx(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1))
                };
                let mut mask = 0u8;
                for k in 0..8 {
                    if field[corner_i(k)] < 0.0 {
                        mask |= 1 << k;
                    }
                }
                if mask == 0 || mask == 255 {
                    continue;
                }
                let mut sum = Vec3::ZERO;
                let mut cnt = 0usize;
                for &(ka, kb) in &CUBE_EDGES {
                    let (fa, fb) = (field[corner_i(ka)], field[corner_i(kb)]);
                    if (fa < 0.0) != (fb < 0.0) {
                        let t = (fa / (fa - fb)).clamp(0.0, 1.0);
                        let pa = Vec3::new(
                            origin.x + (x + (ka & 1)) as f64 * h,
                            origin.y + (y + ((ka >> 1) & 1)) as f64 * h,
                            origin.z + (z + ((ka >> 2) & 1)) as f64 * h,
                        );
                        let pb = Vec3::new(
                            origin.x + (x + (kb & 1)) as f64 * h,
                            origin.y + (y + ((kb >> 1) & 1)) as f64 * h,
                            origin.z + (z + ((kb >> 2) & 1)) as f64 * h,
                        );
                        sum += pa.lerp(pb, t);
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    let vi = out.add_vert(sum / cnt as f64);
                    cell_vert[cell_idx(x, y, z)] = vi as u32;
                }
            }
        }
    }

    // One quad per sign-changing grid edge.
    let emit = |vs: [u32; 4], inside_first: bool, out: &mut PolyMesh| {
        if vs.contains(&u32::MAX) {
            return;
        }
        let q = if inside_first {
            smallvec![vs[0] as usize, vs[1] as usize, vs[2] as usize, vs[3] as usize]
        } else {
            smallvec![vs[0] as usize, vs[3] as usize, vs[2] as usize, vs[1] as usize]
        };
        out.add_face(q, op_id, Some("organic"));
    };
    for z in 0..cz {
        for y in 0..cy {
            for x in 0..cx {
                let s0 = field[cidx(x, y, z)] < 0.0;
                // Edge along +x: cells (x, y-1..y, z-1..z).
                if x < nx && y >= 1 && z >= 1 && y < ny && z < nz && s0 != (field[cidx(x + 1, y, z)] < 0.0) {
                    emit(
                        [
                            cell_vert[cell_idx(x, y - 1, z - 1)],
                            cell_vert[cell_idx(x, y, z - 1)],
                            cell_vert[cell_idx(x, y, z)],
                            cell_vert[cell_idx(x, y - 1, z)],
                        ],
                        s0,
                        &mut out,
                    );
                }
                // Edge along +y: cells (x-1..x, y, z-1..z).
                if y < ny && x >= 1 && z >= 1 && x < nx && z < nz && s0 != (field[cidx(x, y + 1, z)] < 0.0) {
                    emit(
                        [
                            cell_vert[cell_idx(x - 1, y, z - 1)],
                            cell_vert[cell_idx(x - 1, y, z)],
                            cell_vert[cell_idx(x, y, z)],
                            cell_vert[cell_idx(x, y, z - 1)],
                        ],
                        s0,
                        &mut out,
                    );
                }
                // Edge along +z: cells (x-1..x, y-1..y, z).
                if z < nz && x >= 1 && y >= 1 && x < nx && y < ny && s0 != (field[cidx(x, y, z + 1)] < 0.0) {
                    emit(
                        [
                            cell_vert[cell_idx(x - 1, y - 1, z)],
                            cell_vert[cell_idx(x, y - 1, z)],
                            cell_vert[cell_idx(x, y, z)],
                            cell_vert[cell_idx(x - 1, y, z)],
                        ],
                        s0,
                        &mut out,
                    );
                }
            }
        }
    }

    if out.faces.is_empty() {
        return Err("sdf: shape has no surface".into());
    }
    out.ensure_outward_winding();
    if !table.is_empty() {
        // Each face takes the material of the leaf that wins at its centroid; unpainted leaves use the default.
        let slots: Vec<Option<u16>> = out
            .faces
            .iter()
            .map(|f| {
                let mut c = Vec3::ZERO;
                for &v in f.verts.iter() {
                    c += out.verts[v];
                }
                node.slot_at(c / f.verts.len() as f64)
            })
            .collect();
        if slots.iter().any(|s| s.is_none()) {
            table.push(Material::default());
        }
        let default_slot = (table.len() - 1) as u16;
        for (f, s) in out.faces.iter_mut().zip(slots) {
            f.mat_id = s.unwrap_or(default_slot);
        }
        out.materials = table;
    }
    Ok(out)
}

/// True when exactly two bits are set and they are body-opposite corners (k and k^7).
fn is_opposite_pair(mask: u8) -> bool {
    mask.count_ones() == 2 && {
        let p = mask.trailing_zeros();
        mask == (1u8 << p) | (1u8 << (p ^ 7))
    }
}
