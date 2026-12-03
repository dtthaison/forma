use forma_core::{MeshInvariants, Scene};
use forma_lang::{eval_script, spec_topic, Dialect};

fn eval(src: &str) -> Result<Scene, String> {
    let mut s = Scene::new();
    eval_script(&mut s, Dialect::Pipe, src)?;
    Ok(s)
}

fn last_inv(s: &Scene) -> MeshInvariants {
    let name = s.last_part_name().expect("a part").to_string();
    MeshInvariants::compute(s.get_part(&name).unwrap())
}

#[test]
fn dragon_example_is_watertight_and_detailed() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/characters/dragon.forma");
    let src = std::fs::read_to_string(path).expect("dragon.forma");
    let s = eval(&src).unwrap();
    assert_eq!(s.part_names().len(), 1, "intermediate SDF variables must not become parts");
    let inv = last_inv(&s);
    assert!(inv.watertight, "{inv:?}");
    assert_eq!(inv.non_manifold_edges, 0);
    assert!(inv.faces > 1000, "faces={}", inv.faces);
    assert!(inv.bbox_min[2].abs() < 1e-6, "must sit on z=0, min z = {}", inv.bbox_min[2]);
    assert!(inv.size[2] > 0.9 && inv.size[2] < 1.2, "height {}", inv.size[2]);
    // Left/right symmetry of the bounds (mirror(x)).
    assert!((inv.bbox_min[0] + inv.bbox_max[0]).abs() < 0.03, "{inv:?}");
}

#[test]
fn sdf_variable_becomes_part_implicitly() {
    let s = eval("blob = ball(0.5) | blend(ball(0.4, at=(0.5, 0, 0)), k=0.2)").unwrap();
    let inv = last_inv(&s);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    assert_eq!(s.part_names(), vec!["blob".to_string()]);
}

#[test]
fn function_form_and_mesh_alias() {
    let s = eval("m = blend(ball(0.5), capsule((0.3, 0, 0), (0.9, 0, 0.2), 0.15), k=0.1) | voxelize(voxel=0.03)").unwrap();
    assert!(last_inv(&s).watertight);
}

#[test]
fn sdf_feeds_mesh_ops_implicitly() {
    let s = eval(
        "m = ellipsoid(0.5, 0.3, 0.3) | decimate(0.5) | mat('skin', color=(0.2, 0.7, 0.3)) | align_z0()",
    )
    .unwrap();
    let inv = last_inv(&s);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    assert!(inv.bbox_min[2].abs() < 1e-9);
    // Boolean between a primitive mesh and an SDF operand.
    let s2 = eval("b = box(1, 1, 1) | cut(ball(0.4))").unwrap();
    assert!(last_inv(&s2).watertight);
}

#[test]
fn limb_accepts_bezier_curves_and_lists() {
    let s = eval(
        "t = limb(bezier([(0, 0, 0), (0.5, 0.5, 0), (1, 0, 0.5)]), 0.1, 0.01) | mesh(voxel=0.02)\n\
         u = limb([(0, 0, 0), (0, 0, 1)], 0.2, 0.05) | mesh()",
    )
    .unwrap();
    assert_eq!(s.part_names().len(), 2);
}

#[test]
fn transforms_and_mirror_on_sdf() {
    let s = eval("p = ball(0.3) | move(1, 0, 0) | mirror(x) | scale(1.0) | rot(0, 0, 45) | mesh(voxel=0.03)").unwrap();
    let inv = last_inv(&s);
    assert_eq!(inv.components, 2);
}

#[test]
fn errors_are_helpful() {
    let e = eval("a = ball(0.3) | scale(1, 2, 1)").unwrap_err();
    assert!(e.contains("uniform"), "{e}");
    let e = eval("a = ball(0.3, foo=1)").unwrap_err();
    assert!(e.contains("unknown keyword argument 'foo'"), "{e}");
    let e = eval("a = box(1,1,1) | blend(ball(0.3))").unwrap_err();
    assert!(e.contains("SDF"), "{e}");
    let e = eval("a = ball(0.3) | blend(box(1,1,1))").unwrap_err();
    assert!(e.contains("SDF"), "{e}");
    let e = eval("a = ball(-1)").unwrap_err();
    assert!(e.contains("positive"), "{e}");
    let e = eval("a = ball(0.3) | blend(ball(0.2), kk=0.1)").unwrap_err();
    assert!(e.contains("did you mean 'k'"), "{e}");
}

#[test]
fn organic_topic_exists() {
    assert!(spec_topic("organic").unwrap().contains("blend"));
}
