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

fn glb_json(bytes: &[u8]) -> String {
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    String::from_utf8_lossy(&bytes[20..20 + n]).to_string()
}

fn dragon_scene(file: &str) -> Scene {
    let path = format!("{}/../../examples/characters/{file}", env!("CARGO_MANIFEST_DIR"));
    eval(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn dragon_is_painted_with_many_materials_and_exports_them() {
    let s = dragon_scene("dragon.forma");
    let name = s.last_part_name().unwrap().to_string();
    let mesh = s.get_part(&name).unwrap();
    assert!(mesh.materials.len() >= 8, "materials: {}", mesh.materials.len());
    // Every material is actually used by some face.
    for i in 0..mesh.materials.len() {
        assert!(mesh.faces.iter().any(|f| f.mat_id as usize == i), "material {i} unused");
    }
    let inv = last_inv(&s);
    assert!(inv.watertight && inv.non_manifold_edges == 0);
    assert_eq!(inv.genus, 0, "{inv:?}");
    assert_eq!(inv.components, 1, "{inv:?}");
    let glb = s.export_scene_glb_bytes(true).unwrap();
    let json = glb_json(&glb);
    assert!(json.matches("\"pbrMetallicRoughness\"").count() >= 4, "{json}");
    assert!(json.contains("\"name\":\"dragon\""), "part name must be the glb node name");
}

#[test]
fn lowpoly_dragon_is_game_ready_and_keeps_colours() {
    let full = dragon_scene("dragon.forma");
    let s = dragon_scene("dragon_lowpoly.forma");
    let inv = last_inv(&s);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.boundary_edges == 0, "{inv:?}");
    assert_eq!(inv.genus, 0);
    assert!(inv.faces >= 3000 && inv.faces <= 5000, "faces={}", inv.faces);
    let mesh = s.get_part(s.last_part_name().unwrap()).unwrap();
    let fmesh = full.get_part(full.last_part_name().unwrap()).unwrap();
    assert!(mesh.materials.len() >= fmesh.materials.len() - 1, "{} vs {}", mesh.materials.len(), fmesh.materials.len());
    assert!(mesh.smooth_angle_deg.is_some(), "lowpoly example turns on smooth shading");
    let json = glb_json(&s.export_scene_glb_bytes(true).unwrap());
    assert!(json.matches("\"pbrMetallicRoughness\"").count() >= 4);
}

#[test]
fn paint_and_color_syntax() {
    let s = eval(
        "a = ball(0.3, color=(1, 0, 0))\n\
         b = ball(0.3, at=(0.4, 0, 0)) | paint('blue', color=(0, 0, 1), metallic=0.5, roughness=0.2)\n\
         c = a | blend(b, 0.1) | paint((0.1, 0.9, 0.1)) | mesh(voxel=0.03)\n\
         d = ball(0.2, color='#ff8000') | blend(ball(0.2, at=(0.2, 0, 0)), 0.05) | mesh(voxel=0.03)\n\
         e = ball(0.2) | mesh(voxel=0.04) | paint((0.5, 0.5, 0.5))",
    )
    .unwrap();
    let c = s.get_part("c").unwrap();
    assert_eq!(c.materials.len(), 1, "outer paint overrides inner paints");
    assert!((c.materials[0].color[1] - 0.9).abs() < 1e-6);
    let d = s.get_part("d").unwrap();
    assert_eq!(d.materials.len(), 2, "painted + default for the unpainted operand");
    assert!(d.materials.iter().any(|m| m.name == "c_ff8000"));
    let e = s.get_part("e").unwrap();
    assert_eq!(e.materials.len(), 1);
}

#[test]
fn paint_and_slab_errors_are_helpful() {
    let e = eval("a = ball(0.3) | paint()").unwrap_err();
    assert!(e.contains("colour"), "{e}");
    let e = eval("a = ball(0.3, metallic=0.5)").unwrap_err();
    assert!(e.contains("color"), "{e}");
    let e = eval("a = ball(0.3, color='red')").unwrap_err();
    assert!(e.contains("#rrggbb"), "{e}");
    let e = eval("a = slab([(0, 0), (1, 0)], 0.1)").unwrap_err();
    assert!(e.contains("at least 3"), "{e}");
    let e = eval("a = slab([(0, 0), (1, 0), (0, 1)], 0)").unwrap_err();
    assert!(e.contains("positive"), "{e}");
    let e = eval("a = slab([(0, 0), (1, 0), (0, 1)], 0.1, rond=0.1)").unwrap_err();
    assert!(e.contains("did you mean 'round'"), "{e}");
}

#[test]
fn slab_in_the_language() {
    let s = eval(
        "w = slab([(0, 0), (0.5, 0), (0.6, 0.3), (0.2, 0.5)], 0.04, round=0.01) | rot(90, 0, 0) | translate(0, 0, 0.3) | mesh(voxel=0.015)",
    )
    .unwrap();
    let inv = last_inv(&s);
    assert!(inv.watertight && inv.non_manifold_edges == 0 && inv.genus == 0);
    assert!(inv.size[1] < 0.07, "thin along y: {:?}", inv.size);
}

#[test]
fn render_of_organic_mesh_is_not_blank_and_hard_surface_render_unchanged_api() {
    let s = dragon_scene("dragon.forma");
    let m = s.get_part(s.last_part_name().unwrap()).unwrap();
    let dir = std::env::temp_dir().join("forma_render_organic_test.png");
    forma_core::render::render_quad_png(m, &dir, 256).unwrap();
    assert!(std::fs::metadata(&dir).unwrap().len() > 2000);
    let _ = std::fs::remove_file(&dir);
}
