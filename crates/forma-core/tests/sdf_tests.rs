use forma_core::invariants::MeshInvariants;
use forma_core::math::Vec3;
use forma_core::sdf::{mesh_sdf, SdfNode};
use forma_core::PolyMesh;
use std::f64::consts::PI;

fn check_closed(m: &PolyMesh, what: &str) -> MeshInvariants {
    let inv = MeshInvariants::compute(m);
    assert!(inv.watertight, "{what}: not watertight ({inv:?})");
    assert_eq!(inv.non_manifold_edges, 0, "{what}: non-manifold edges");
    assert_eq!(inv.boundary_edges, 0, "{what}: boundary edges");
    assert!(inv.signed_volume > 0.0, "{what}: normals point inward");
    inv
}

#[test]
fn ball_volume_and_topology() {
    let m = mesh_sdf(&SdfNode::ball(Vec3::ZERO, 1.0), 0.04, 1).unwrap();
    let inv = check_closed(&m, "ball");
    let exact = 4.0 / 3.0 * PI;
    let err = (inv.volume - exact).abs() / exact;
    assert!(err < 0.03, "ball volume {} vs {exact} (err {err})", inv.volume);
    assert_eq!(inv.components, 1);
    assert!(m.faces.iter().all(|f| f.has_tag("organic")));
}

#[test]
fn primitives_are_watertight() {
    let cap = SdfNode::capsule(Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.2, 0.3), 0.2);
    check_closed(&mesh_sdf(&cap, 0.03, 1).unwrap(), "capsule");

    let rb = SdfNode::round_box(Vec3::ZERO, Vec3::new(0.5, 0.3, 0.2), 0.08);
    check_closed(&mesh_sdf(&rb, 0.03, 1).unwrap(), "rbox");

    let rc = SdfNode::round_cone(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0), 0.3, 0.05);
    check_closed(&mesh_sdf(&rc, 0.03, 1).unwrap(), "rcone");

    let el = SdfNode::ellipsoid(Vec3::ZERO, Vec3::new(0.6, 0.3, 0.2));
    check_closed(&mesh_sdf(&el, 0.03, 1).unwrap(), "ellipsoid");

    let limb = SdfNode::limb(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.3, 0.1, 0.2),
            Vec3::new(0.6, 0.0, 0.5),
            Vec3::new(0.9, -0.2, 0.6),
        ],
        0.15,
        0.02,
    );
    check_closed(&mesh_sdf(&limb, 0.02, 1).unwrap(), "limb");
}

#[test]
fn smooth_union_adds_volume() {
    let a = SdfNode::ball(Vec3::new(-0.45, 0.0, 0.0), 0.5);
    let b = SdfNode::ball(Vec3::new(0.45, 0.0, 0.0), 0.5);
    let hard = a.clone().union(b.clone(), 0.0);
    let soft = a.union(b, 0.2);
    let ih = check_closed(&mesh_sdf(&hard, 0.025, 1).unwrap(), "hard union");
    let is = check_closed(&mesh_sdf(&soft, 0.025, 1).unwrap(), "smooth union");
    assert!(is.volume > ih.volume, "blended {} <= hard {}", is.volume, ih.volume);
}

#[test]
fn subtract_and_intersect_are_closed() {
    let body = SdfNode::ball(Vec3::ZERO, 0.6);
    let hole = SdfNode::ball(Vec3::new(0.0, 0.5, 0.0), 0.25);
    let carved = body.clone().subtract(hole, 0.05);
    let ic = check_closed(&mesh_sdf(&carved, 0.02, 1).unwrap(), "carve");
    let ib = check_closed(&mesh_sdf(&body, 0.02, 1).unwrap(), "body");
    assert!(ic.volume < ib.volume);
    let lens = SdfNode::ball(Vec3::new(-0.2, 0.0, 0.0), 0.5).intersect(SdfNode::ball(Vec3::new(0.2, 0.0, 0.0), 0.5), 0.0);
    check_closed(&mesh_sdf(&lens, 0.02, 1).unwrap(), "intersect");
}

#[test]
fn mirror_makes_two_symmetric_components() {
    let node = SdfNode::ball(Vec3::new(2.0, 0.0, 0.0), 0.5).mirror(0);
    let m = mesh_sdf(&node, 0.05, 1).unwrap();
    let inv = check_closed(&m, "mirror");
    assert_eq!(inv.components, 2, "expected two separate balls");
    let bb = m.aabb();
    assert!((bb.min.x + bb.max.x).abs() < 0.06, "bounds not symmetric: {:?}", bb);
    assert!(bb.max.x > 2.4 && bb.max.x < 2.6);
}

#[test]
fn transforms_match_mesh_conventions() {
    // A capsule along +x rotated by rz=90 must lie along +y; translated afterwards.
    let n = SdfNode::capsule(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0), 0.1)
        .rotate_deg(0.0, 0.0, 90.0)
        .translate(Vec3::new(0.0, 0.0, 2.0));
    let m = mesh_sdf(&n, 0.02, 1).unwrap();
    let bb = m.aabb();
    assert!(bb.max.y > 1.05 && bb.min.x > -0.15 && bb.max.x < 0.15, "bounds {:?}", bb);
    assert!(bb.min.z > 1.85 && bb.max.z < 2.15);
    // Uniform scale doubles the radius.
    let s = SdfNode::ball(Vec3::ZERO, 0.5).scale(2.0);
    let ms = mesh_sdf(&s, 0.04, 1).unwrap();
    assert!((ms.aabb().max.x - 1.0).abs() < 0.06);
    // Eval agrees with the bounds-based meshing.
    assert!(s.eval(Vec3::new(0.9, 0.0, 0.0)) < 0.0 && s.eval(Vec3::new(1.1, 0.0, 0.0)) > 0.0);
}

#[test]
fn meshing_is_deterministic() {
    let node = SdfNode::ball(Vec3::ZERO, 0.5)
        .union(SdfNode::capsule(Vec3::new(0.3, 0.0, 0.0), Vec3::new(0.9, 0.2, 0.1), 0.15), 0.1)
        .mirror(1);
    let a = mesh_sdf(&node, 0.03, 1).unwrap();
    let b = mesh_sdf(&node, 0.03, 1).unwrap();
    assert_eq!(a.verts.len(), b.verts.len());
    assert!(a.verts.iter().zip(b.verts.iter()).all(|(p, q)| p == q));
    assert_eq!(a.faces.len(), b.faces.len());
    assert!(a.faces.iter().zip(b.faces.iter()).all(|(f, g)| f.verts == g.verts));
}

#[test]
fn empty_shape_errors() {
    let n = SdfNode::ball(Vec3::ZERO, 0.5).subtract(SdfNode::ball(Vec3::ZERO, 2.0), 0.0);
    assert!(mesh_sdf(&n, 0.05, 1).is_err());
}

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
    fn vec(&mut self, s: f64) -> Vec3 {
        Vec3::new(self.range(-s, s), self.range(-s, s), self.range(-s, s))
    }
}

#[test]
fn stress_random_blends_are_watertight() {
    let mut rng = Lcg(0x5eed_1234_abcd_ef01);
    // `SDF_STRESS_N=1000 cargo test ...` runs a longer soak.
    let n: usize = std::env::var("SDF_STRESS_N").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
    for case in 0..n {
        let mut node: Option<SdfNode> = None;
        let parts = 2 + (rng.next() * 3.0) as usize;
        for _ in 0..parts {
            let leaf = match (rng.next() * 3.0) as usize {
                0 => SdfNode::ball(rng.vec(0.4), rng.range(0.1, 0.35)),
                1 => SdfNode::capsule(rng.vec(0.5), rng.vec(0.5), rng.range(0.05, 0.2)),
                _ => SdfNode::ellipsoid(rng.vec(0.4), Vec3::new(rng.range(0.08, 0.4), rng.range(0.08, 0.4), rng.range(0.08, 0.4))),
            };
            node = Some(match node.take() {
                None => leaf,
                Some(n) => {
                    let k = rng.range(0.0, 0.25);
                    if rng.next() < 0.2 {
                        n.subtract(leaf, k)
                    } else {
                        n.union(leaf, k)
                    }
                }
            });
        }
        let node = node.unwrap();
        let vox = rng.range(0.015, 0.06);
        match mesh_sdf(&node, vox, 1) {
            Ok(m) => {
                let inv = MeshInvariants::compute(&m);
                assert!(inv.watertight, "case {case}: not watertight {inv:?}");
                assert_eq!(inv.non_manifold_edges, 0, "case {case}: NM edges");
                assert_eq!(inv.boundary_edges, 0, "case {case}: boundary edges");
            }
            Err(e) => assert!(e.contains("no surface"), "case {case}: {e}"),
        }
    }
}

// ---------- materials (paint) ----------

fn mat(name: &str, rgb: [f32; 3]) -> forma_core::Material {
    forma_core::Material { name: name.into(), color: [rgb[0], rgb[1], rgb[2], 1.0], metallic: 0.0, roughness: 0.6, texture: None }
}

fn face_centroid(m: &PolyMesh, fi: usize) -> Vec3 {
    let f = &m.faces[fi];
    let mut c = Vec3::ZERO;
    for &v in f.verts.iter() {
        c += m.verts[v];
    }
    c / f.verts.len() as f64
}

#[test]
fn blended_balls_split_materials_at_the_midplane() {
    let a = SdfNode::ball(Vec3::new(-0.3, 0.0, 0.0), 0.3).paint(mat("red", [0.9, 0.1, 0.1]));
    let b = SdfNode::ball(Vec3::new(0.3, 0.0, 0.0), 0.3).paint(mat("blue", [0.1, 0.2, 0.9]));
    let m = mesh_sdf(&a.union(b, 0.1), 0.02, 1).unwrap();
    check_closed(&m, "two painted balls");
    assert_eq!(m.materials.len(), 2, "{:?}", m.materials.iter().map(|x| &x.name).collect::<Vec<_>>());
    let red = m.materials.iter().position(|x| x.name == "red").unwrap() as u16;
    let blue = m.materials.iter().position(|x| x.name == "blue").unwrap() as u16;
    let (mut nr, mut nb) = (0, 0);
    for fi in 0..m.faces.len() {
        let x = face_centroid(&m, fi).x;
        let id = m.faces[fi].mat_id;
        if x < -0.03 {
            assert_eq!(id, red, "face at x={x} should be red");
            nr += 1;
        } else if x > 0.03 {
            assert_eq!(id, blue, "face at x={x} should be blue");
            nb += 1;
        }
    }
    assert!(nr > 100 && nb > 100, "red={nr} blue={nb}");
}

#[test]
fn unpainted_shape_has_no_materials_and_partial_paint_gets_default() {
    let plain = mesh_sdf(&SdfNode::ball(Vec3::ZERO, 0.4), 0.05, 1).unwrap();
    assert!(plain.materials.is_empty());
    let a = SdfNode::ball(Vec3::new(-0.3, 0.0, 0.0), 0.3).paint(mat("red", [0.9, 0.1, 0.1]));
    let b = SdfNode::ball(Vec3::new(0.3, 0.0, 0.0), 0.3);
    let m = mesh_sdf(&a.union(b, 0.0), 0.03, 1).unwrap();
    assert_eq!(m.materials.len(), 2);
    assert_eq!(m.materials[1], forma_core::Material::default());
    assert!(m.faces.iter().any(|f| f.mat_id == 1) && m.faces.iter().any(|f| f.mat_id == 0));
}

#[test]
fn outer_paint_overrides_inner_paint() {
    let a = SdfNode::ball(Vec3::new(-0.3, 0.0, 0.0), 0.3).paint(mat("red", [0.9, 0.1, 0.1]));
    let b = SdfNode::ball(Vec3::new(0.3, 0.0, 0.0), 0.3).paint(mat("blue", [0.1, 0.2, 0.9]));
    let m = mesh_sdf(&a.union(b, 0.1).paint(mat("green", [0.1, 0.8, 0.2])), 0.03, 1).unwrap();
    assert_eq!(m.materials.len(), 1);
    assert_eq!(m.materials[0].name, "green");
}

#[test]
fn carve_surface_takes_the_cutter_material_when_it_has_one() {
    let base = SdfNode::ball(Vec3::ZERO, 0.5).paint(mat("red", [0.9, 0.1, 0.1]));
    let cutter = SdfNode::ball(Vec3::new(0.5, 0.0, 0.0), 0.25);
    // Unpainted cutter: everything stays the base colour.
    let m0 = mesh_sdf(&base.clone().subtract(cutter.clone(), 0.0), 0.02, 1).unwrap();
    check_closed(&m0, "carve unpainted");
    assert!(m0.faces.iter().all(|f| f.mat_id == 0));
    assert_eq!(m0.materials.len(), 1);
    // Painted cutter: the dent is blue, the outside stays red.
    let m1 = mesh_sdf(&base.subtract(cutter.paint(mat("blue", [0.1, 0.2, 0.9])), 0.0), 0.02, 1).unwrap();
    check_closed(&m1, "carve painted");
    let blue = m1.materials.iter().position(|x| x.name == "blue").unwrap() as u16;
    let mut dent = 0;
    for fi in 0..m1.faces.len() {
        let c = face_centroid(&m1, fi);
        let in_cutter = (c - Vec3::new(0.5, 0.0, 0.0)).len() < 0.25 + 0.02;
        if in_cutter && c.len() < 0.47 {
            assert_eq!(m1.faces[fi].mat_id, blue, "dent face at {c:?}");
            dent += 1;
        } else if c.x < 0.0 {
            assert_ne!(m1.faces[fi].mat_id, blue, "far face at {c:?}");
        }
    }
    assert!(dent > 20, "dent faces: {dent}");
}

// ---------- slab ----------

#[test]
fn slab_distance_inside_outside() {
    let sq = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 0.5), (0.0, 0.5)];
    let s = SdfNode::slab(sq.clone(), 0.2, 0.0);
    assert!(s.eval(Vec3::new(0.5, 0.25, 0.0)) < 0.0);
    // Centre of a 0.2 thick slab is 0.1 from both faces (and 0.25 from the nearest side edge).
    assert!((s.eval(Vec3::new(0.5, 0.25, 0.0)) + 0.1).abs() < 1e-9);
    assert!((s.eval(Vec3::new(0.5, 0.25, 0.3)) - 0.2).abs() < 1e-9);
    assert!((s.eval(Vec3::new(1.4, 0.25, 0.0)) - 0.4).abs() < 1e-9);
    assert!((s.eval(Vec3::new(0.5, -0.3, 0.0)) - 0.3).abs() < 1e-9);
    // Diagonal outside a corner: distance to the corner point.
    let d = s.eval(Vec3::new(1.3, 0.9, 0.0));
    assert!((d - (0.3f64 * 0.3 + 0.4 * 0.4).sqrt()).abs() < 1e-9, "{d}");
    // Winding does not matter.
    let rev: Vec<_> = sq.iter().rev().cloned().collect();
    let sr = SdfNode::slab(rev, 0.2, 0.0);
    assert!(sr.eval(Vec3::new(0.5, 0.25, 0.0)) < 0.0 && sr.eval(Vec3::new(2.0, 0.0, 0.0)) > 0.0);
    // Concave polygon (L shape): the notch is outside.
    let l = SdfNode::slab(vec![(0.0, 0.0), (1.0, 0.0), (1.0, 0.4), (0.4, 0.4), (0.4, 1.0), (0.0, 1.0)], 0.1, 0.0);
    assert!(l.eval(Vec3::new(0.2, 0.8, 0.0)) < 0.0);
    assert!(l.eval(Vec3::new(0.8, 0.8, 0.0)) > 0.0);
    // Bounds cover the polygon and the thickness.
    let bb = s.bounds();
    assert!(bb.min.x <= 0.0 && bb.max.x >= 1.0 && bb.min.z <= -0.1 && bb.max.z >= 0.1);
}

#[test]
fn slab_rounding_shrinks_the_corners_not_the_outline() {
    let sq = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
    let sharp = SdfNode::slab(sq.clone(), 0.2, 0.0);
    let round = SdfNode::slab(sq, 0.2, 0.08);
    // On the mid-plane of a flat side both reach the same outline.
    assert!((sharp.eval(Vec3::new(1.2, 0.5, 0.0)) - round.eval(Vec3::new(1.2, 0.5, 0.0))).abs() < 1e-9);
    // At the top rim corner the rounded slab is further away.
    let p = Vec3::new(1.0, 0.5, 0.1);
    assert!(round.eval(p) > sharp.eval(p) + 0.01);
}

#[test]
fn slab_meshes_watertight_with_thin_walls() {
    let tri = vec![(0.0, 0.0), (0.8, 0.1), (0.3, 0.7)];
    let s = SdfNode::slab(tri, 0.06, 0.02);
    let m = mesh_sdf(&s, 0.015, 1).unwrap();
    let inv = check_closed(&m, "slab");
    assert_eq!(inv.components, 1);
    assert_eq!(inv.genus, 0);
    // Volume ~ area * thickness (area of the triangle = 0.5 * |(0.8,0.1) x (0.3,0.7)| = 0.265).
    let exact = 0.265 * 0.06;
    assert!((inv.volume - exact).abs() / exact < 0.2, "{} vs {exact}", inv.volume);
    // Transforms compose with paint.
    let moved = SdfNode::slab(vec![(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], 0.05, 0.0)
        .paint(mat("s", [1.0, 0.0, 0.0]))
        .rotate_deg(90.0, 0.0, 0.0)
        .translate(Vec3::new(1.0, 0.0, 0.0));
    check_closed(&mesh_sdf(&moved, 0.012, 1).unwrap(), "painted rotated slab");
}

#[test]
fn decimate_keeps_watertight_and_material_seam() {
    let a = SdfNode::ball(Vec3::new(-0.3, 0.0, 0.0), 0.3).paint(mat("red", [0.9, 0.1, 0.1]));
    let b = SdfNode::ball(Vec3::new(0.3, 0.0, 0.0), 0.3).paint(mat("blue", [0.1, 0.2, 0.9]));
    let m = mesh_sdf(&a.union(b, 0.1), 0.02, 1).unwrap();
    let before = m.faces.len() * 2; // quads -> triangles
    let d = forma_core::ops::decimate_mesh(&m, 0.2, None, 2).unwrap();
    let inv = check_closed(&d, "decimated painted balls");
    assert!(d.faces.len() < before / 4, "{} -> {}", before, d.faces.len());
    assert_eq!(inv.genus, 0);
    assert_eq!(d.materials.len(), 2);
    let red = d.materials.iter().position(|x| x.name == "red").unwrap() as u16;
    let blue = d.materials.iter().position(|x| x.name == "blue").unwrap() as u16;
    // The seam stays near the midplane: no red face on the blue side or vice versa (beyond 0.06).
    for fi in 0..d.faces.len() {
        let x = face_centroid(&d, fi).x;
        if x < -0.06 {
            assert_eq!(d.faces[fi].mat_id, red, "x={x}");
        }
        if x > 0.06 {
            assert_eq!(d.faces[fi].mat_id, blue, "x={x}");
        }
    }
}
