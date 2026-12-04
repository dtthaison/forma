//! Ready-made sample figures (SDF meshes) used by the tests and the example exporter: a chibi
//! dragon (a Rust transcription of `examples/characters/dragon.forma`) and two simple capsule figures.

use forma_core::math::Vec3;
use forma_core::mesh::{Material, PolyMesh};
use forma_core::sdf::{mesh_sdf, SdfNode};

fn v(x: f64, y: f64, z: f64) -> Vec3 {
    Vec3::new(x, y, z)
}

/// Cubic bezier sampled at `n` segments (control points `c`).
fn bezier(c: [Vec3; 4], n: usize) -> Vec<Vec3> {
    (0..=n)
        .map(|i| {
            let t = i as f64 / n as f64;
            let u = 1.0 - t;
            c[0] * (u * u * u) + c[1] * (3.0 * u * u * t) + c[2] * (3.0 * u * t * t) + c[3] * (t * t * t)
        })
        .collect()
}

/// The chibi dragon of `dragon.forma` as an SDF (Z-up, ~1 m tall, faces -Y, not yet on the ground).
pub fn dragon_sdf() -> SdfNode {
    let body = SdfNode::round_cone(v(0.0, 0.02, 0.24), v(0.0, -0.02, 0.46), 0.22, 0.18);
    let belly = SdfNode::ellipsoid(v(0.0, -0.07, 0.27), v(0.19, 0.17, 0.20));
    let head = SdfNode::ellipsoid(v(0.0, -0.05, 0.68), v(0.29, 0.26, 0.24));
    let snout = SdfNode::ellipsoid(v(0.0, -0.3, 0.62), v(0.14, 0.15, 0.09));
    let cheeks = SdfNode::ball(v(0.18, -0.2, 0.62), 0.06).mirror(0);
    let horns = SdfNode::limb(vec![v(0.12, 0.0, 0.85), v(0.17, 0.04, 0.97), v(0.2, 0.13, 1.05)], 0.055, 0.008).mirror(0);
    let frills = SdfNode::round_cone(v(0.22, 0.0, 0.74), v(0.36, 0.05, 0.8), 0.035, 0.01).mirror(0);
    let spikes = SdfNode::round_cone(v(0.0, 0.2, 0.47), v(0.0, 0.3, 0.57), 0.04, 0.005);
    let arms = SdfNode::capsule(v(0.2, -0.06, 0.43), v(0.25, -0.19, 0.34), 0.045).mirror(0);
    let legs = SdfNode::round_cone(v(0.13, 0.0, 0.22), v(0.14, -0.06, 0.08), 0.085, 0.07).mirror(0);
    let feet = SdfNode::ellipsoid(v(0.14, -0.1, 0.045), v(0.075, 0.115, 0.045)).mirror(0);
    let wings = SdfNode::ellipsoid(Vec3::ZERO, v(0.3, 0.025, 0.15))
        .rotate_deg(0.0, -50.0, 25.0)
        .translate(v(0.26, 0.2, 0.62))
        .mirror(0);
    let tail = SdfNode::limb(
        bezier([v(0.0, 0.16, 0.2), v(0.0, 0.45, 0.12), v(0.3, 0.55, 0.12), v(0.38, 0.38, 0.27)], 24),
        0.12,
        0.02,
    );
    let eyes = SdfNode::ball(v(0.115, -0.25, 0.72), 0.06).mirror(0);
    let pupils = SdfNode::ball(v(0.115, -0.235, 0.72), 0.045).mirror(0);
    let nostril = SdfNode::ball(v(0.045, -0.43, 0.645), 0.018).mirror(0);
    let smile = SdfNode::limb(vec![v(-0.09, -0.42, 0.6), v(0.0, -0.44, 0.575), v(0.09, -0.42, 0.6)], 0.012, 0.012);

    body.union(belly, 0.08)
        .union(head, 0.12)
        .union(snout, 0.08)
        .union(cheeks, 0.05)
        .union(horns, 0.03)
        .union(frills, 0.03)
        .union(spikes, 0.04)
        .union(arms, 0.05)
        .union(legs, 0.08)
        .union(feet, 0.05)
        .union(wings, 0.05)
        .union(tail, 0.1)
        .subtract(eyes, 0.02)
        .union(pupils, 0.0)
        .subtract(nostril, 0.01)
        .subtract(smile, 0.008)
}

/// Mesh the dragon at `voxel` (0.008 matches the .forma example), sitting on z = 0, with five
/// flat-colored materials (scales, belly, horns, wings, eyes) assigned by region.
pub fn dragon_mesh(voxel: f64) -> Result<PolyMesh, String> {
    let mut m = mesh_sdf(&dragon_sdf(), voxel, 1)?;
    let minz = m.aabb().min.z;
    m.translate(Vec3::new(0.0, 0.0, -minz));
    let mats = [
        ("scales", [0.30, 0.68, 0.42, 1.0]),
        ("belly", [0.95, 0.88, 0.62, 1.0]),
        ("horns", [0.95, 0.60, 0.18, 1.0]),
        ("wings", [0.55, 0.36, 0.78, 1.0]),
        ("eyes", [0.05, 0.05, 0.08, 1.0]),
    ];
    m.materials.clear();
    for (name, color) in mats {
        m.add_material(Material { name: name.into(), color, metallic: 0.0, roughness: 0.6, texture: None });
    }
    for fi in 0..m.faces.len() {
        let c = m.face_centroid(fi);
        let eye = ((c.x.abs() - 0.115).powi(2) + (c.y + 0.245).powi(2) + (c.z - 0.72).powi(2)).sqrt() < 0.07;
        let id = if eye {
            4
        } else if c.z > 0.86 || (c.y > 0.22 && c.x.abs() < 0.06 && c.z > 0.45 && c.z < 0.62) {
            2
        } else if c.x.abs() > 0.2 && c.y > 0.1 && c.z > 0.45 {
            3
        } else if c.y < -0.1 && c.z > 0.12 && c.z < 0.42 && c.x.abs() < 0.17 {
            1
        } else {
            0
        };
        m.faces[fi].mat_id = id;
    }
    Ok(m)
}

fn finish(node: SdfNode, voxel: f64) -> Result<PolyMesh, String> {
    let mut m = mesh_sdf(&node, voxel, 1)?;
    let minz = m.aabb().min.z;
    m.translate(Vec3::new(0.0, 0.0, -minz));
    Ok(m)
}

/// A 1 m capsule person: legs, torso, head, arms hanging slightly outwards. Faces -Y.
pub fn biped_mesh(voxel: f64) -> Result<PolyMesh, String> {
    let mut n = SdfNode::capsule(v(0.0, 0.0, 0.55), v(0.0, 0.0, 0.78), 0.11);
    n = n.union(SdfNode::ball(v(0.0, 0.0, 0.93), 0.07), 0.03);
    for s in [1.0, -1.0] {
        n = n.union(SdfNode::capsule(v(s * 0.07, 0.0, 0.07), v(s * 0.075, 0.0, 0.5), 0.05), 0.04);
        n = n.union(SdfNode::ellipsoid(v(s * 0.08, -0.04, 0.03), v(0.05, 0.1, 0.03)), 0.03);
        n = n.union(SdfNode::capsule(v(s * 0.15, 0.0, 0.76), v(s * 0.215, 0.0, 0.42), 0.035), 0.03);
    }
    finish(n, voxel)
}

/// A capsule four-legged animal: body along Y, nose at -Y, tail at +Y.
pub fn quadruped_mesh(voxel: f64) -> Result<PolyMesh, String> {
    let mut n = SdfNode::capsule(v(0.0, 0.30, 0.6), v(0.0, 0.72, 0.6), 0.13);
    n = n.union(SdfNode::capsule(v(0.0, 0.30, 0.62), v(0.0, 0.15, 0.78), 0.06), 0.04);
    n = n.union(SdfNode::ball(v(0.0, 0.12, 0.78), 0.09), 0.03);
    n = n.union(SdfNode::capsule(v(0.0, 0.74, 0.62), v(0.0, 1.0, 0.7), 0.03), 0.04);
    for s in [1.0, -1.0] {
        for y in [0.32, 0.70] {
            n = n.union(SdfNode::capsule(v(s * 0.1, y, 0.05), v(s * 0.1, y, 0.58), 0.035), 0.04);
        }
    }
    finish(n, voxel)
}
