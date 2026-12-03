#![cfg(feature = "rig")]
use forma_core::Scene;
use forma_lang::{eval_script, rigging, spec_topic, Dialect};

const BIPED: &str = "
body = ball(0.30, at=(0,0,0.95), color=\"#cc3333\")
  | blend(ball(0.2, at=(0,0,1.40), color=\"#ddaa88\"), k=0.1)
  | blend(capsule((0.35,0,1.2),(0.55,0,0.7),0.08, color=\"#ddaa88\"), k=0.08)
  | blend(capsule((-0.35,0,1.2),(-0.55,0,0.7),0.08, color=\"#ddaa88\"), k=0.08)
  | blend(capsule((0.14,0,0.8),(0.14,0,0.08),0.1, color=\"#335599\"), k=0.08)
  | blend(capsule((-0.14,0,0.8),(-0.14,0,0.08),0.1, color=\"#335599\"), k=0.08)
  | mesh(voxel=0.02) | decimate(faces=1500) | smooth(40)
";

fn run(src: &str) -> Result<(Scene, Vec<String>), String> {
    let mut s = Scene::new();
    let obs = eval_script(&mut s, Dialect::Pipe, src)?;
    Ok((s, obs.warnings))
}

fn biped(tail: &str) -> String {
    format!("{BIPED}{tail}")
}

#[test]
fn rig_and_anim_export_skinned_glb_with_all_clips() {
    let (s, warns) = run(&biped("  | rig(\"biped\") | anim(\"walk\") | anim(\"idle\", amplitude=0.5, name=\"idle_soft\") | anim(\"jump\")")).unwrap();
    assert!(warns.is_empty(), "{warns:?}");
    assert!(rigging::has_rig(&s, None));
    let bytes = rigging::export_bytes(&s, "glb", None).unwrap();
    let g = gltf::Gltf::from_slice(&bytes).unwrap();
    let names: Vec<_> = g.animations().map(|a| a.name().unwrap_or("").to_string()).collect();
    assert_eq!(names, vec!["walk", "idle_soft", "jump"]);
    assert_eq!(g.skins().count(), 1);
    assert!(g.skins().next().unwrap().joints().count() >= 15);
    assert_eq!(g.nodes().find(|n| n.mesh().is_some()).and_then(|n| n.name().map(str::to_string)).as_deref(), Some("body"));
    // No unused UV attribute; every primitive is skinned.
    for p in g.meshes().flat_map(|m| m.primitives().collect::<Vec<_>>()) {
        assert!(p.get(&gltf::Semantic::TexCoords(0)).is_none());
        assert!(p.get(&gltf::Semantic::Joints(0)).is_some() && p.get(&gltf::Semantic::Weights(0)).is_some());
    }
    assert!(g.materials().count() >= 2, "materials survive");
}

#[test]
fn static_formats_ignore_the_rig() {
    let (s, _) = run(&biped("  | rig(\"biped\") | anim(\"all\")")).unwrap();
    let stl = rigging::export_bytes(&s, "stl", None).unwrap();
    assert!(stl.len() > 1000);
    let plain = run(BIPED).unwrap().0;
    // Same static exporter as an unrigged part: binary STL with the same triangle count.
    let plain_stl = rigging::export_bytes(&plain, "stl", None).unwrap();
    assert_eq!(stl[80..84], plain_stl[80..84]);
    assert_eq!(stl.len(), plain_stl.len());
}

#[test]
fn unrigged_glb_is_unchanged_static() {
    let (s, _) = run(BIPED).unwrap();
    let g = gltf::Gltf::from_slice(&rigging::export_bytes(&s, "glb", None).unwrap()).unwrap();
    assert_eq!(g.skins().count(), 0);
    assert_eq!(g.animations().count(), 0);
}

#[test]
fn anim_without_rig_is_an_error() {
    let e = run(&biped("  | anim(\"walk\")")).unwrap_err();
    assert!(e.contains("anim() needs a rig"), "{e}");
}

#[test]
fn bad_arguments_are_clear_errors() {
    let e = run(&biped("  | rig(\"spider\")")).unwrap_err();
    assert!(e.contains("unknown rig 'spider'") && e.contains("dragon"), "{e}");
    let e = run(&biped("  | rig(\"biped\") | anim(\"moonwalk\")")).unwrap_err();
    assert!(e.contains("unknown animation 'moonwalk'"), "{e}");
    let e = run(&biped("  | rig(\"biped\") | anim(\"walk\", amplitude=9)")).unwrap_err();
    assert!(e.contains("amplitude"), "{e}");
    let e = run(&biped("  | rig(\"biped\") | anim(\"all\", name=\"x\")")).unwrap_err();
    assert!(e.contains("name="), "{e}");
    let e = run(&biped("  | rig(\"biped\", tail_tip=(1,2))")).unwrap_err();
    assert!(!e.is_empty());
    let e = run(&biped("  | rig(\"biped\") | rig(\"biped\")")).unwrap_err();
    assert!(e.contains("already has a rig"), "{e}");
    let e = run(&biped("  | rig(\"biped\") | bone(\"x\", (0,0,0), (0,0,1))")).unwrap_err();
    assert!(e.contains("custom"), "{e}");
}

#[test]
fn mesh_op_after_rig_drops_it_with_a_warning() {
    let (s, warns) = run(&biped("  | rig(\"biped\") | anim(\"walk\") | move(1, 0, 0)")).unwrap();
    assert!(!rigging::has_rig(&s, None), "rig must be dropped");
    assert!(warns.iter().any(|w| w.contains("after rig()") && w.contains("move")), "{warns:?}");
    let g = gltf::Gltf::from_slice(&rigging::export_bytes(&s, "glb", None).unwrap()).unwrap();
    assert_eq!(g.skins().count(), 0);
}

#[test]
fn editing_a_part_later_clears_its_rig() {
    let (mut s, _) = run(&biped("  | rig(\"biped\") | anim(\"walk\")")).unwrap();
    assert!(rigging::has_rig(&s, None));
    eval_script(&mut s, Dialect::Pipe, "body = body | move(0, 0, 0.1)").unwrap();
    assert!(!rigging::has_rig(&s, None));
}

#[test]
fn custom_rig_with_bones() {
    let r = run(&format!(
        "{BIPED}  | rig(\"custom\") | bone(\"root\", (0,0,0.9), (0,0,1.3)) | bone(\"arm\", (0.3,0,1.2), (0.6,0,0.8), parent=\"root\") | anim(\"idle\")"
    ));
    // `idle` needs preset bones; a custom rig either animates or reports a clear error.
    match r {
        Ok((s, _)) => assert!(rigging::has_rig(&s, None)),
        Err(e) => assert!(e.contains("idle") || e.contains("bone") || e.contains("clip"), "{e}"),
    }
    let (s, _) = run(&format!("{BIPED}  | rig(\"custom\") | bone(\"root\", (0,0,0.9), (0,0,1.3)) | bone(\"arm\", (0.3,0,1.2), (0.6,0,0.8), parent=\"root\")")).unwrap();
    assert!(rigging::has_rig(&s, None));
    let e = run(&format!("{BIPED}  | rig(\"custom\") | bone(\"a\", (0,0,0), (0,0,1), parent=\"nope\")")).unwrap_err();
    assert!(e.contains("unknown parent"), "{e}");
}

#[test]
fn pose_part_and_frames() {
    let (s, _) = run(&biped("  | rig(\"biped\") | anim(\"walk\")")).unwrap();
    let posed = rigging::pose_part(&s, None, "walk@25%").unwrap();
    let rest = s.get_part("body").unwrap();
    assert_eq!(posed.verts.len(), rest.verts.len());
    assert!(posed.verts.iter().zip(&rest.verts).any(|(a, b)| (*a - *b).len() > 1e-3));
    assert_eq!(rigging::pose_frames(&s, None, "walk", 4).unwrap().len(), 4);
    assert!(rigging::pose_part(&s, None, "nope@0").is_err());
}

#[test]
fn dragon_example_exports_every_clip_and_validates_structurally() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/characters/dragon_animated.forma");
    let src = std::fs::read_to_string(path).unwrap();
    let (s, warns) = run(&src).unwrap();
    assert!(warns.is_empty(), "{warns:?}");
    let g = gltf::Gltf::from_slice(&rigging::export_bytes(&s, "glb", None).unwrap()).unwrap();
    let mut names: Vec<_> = g.animations().map(|a| a.name().unwrap_or("").to_string()).collect();
    names.sort();
    for want in ["idle", "jump", "look_around", "tail_sway", "walk", "wing_flap"] {
        assert!(names.iter().any(|n| n == want), "missing clip {want} in {names:?}");
    }
    assert_eq!(g.skins().next().unwrap().joints().count(), 27);
    assert!(g.materials().count() >= 4);
}

#[test]
fn rig_spec_topic_and_orientation_docs() {
    let t = spec_topic("rig").unwrap();
    assert!(t.contains("rig(") && t.contains("anim(") && t.contains("+Z"));
    assert!(forma_lang::SPEC_PIPE.contains("rig("));
}

const PROP: &str = "\nprop = ball(0.15, at=(1.5,0,0.15), color=\"#33cc33\")\n";

#[test]
fn scene_glb_keeps_the_rig_next_to_a_static_prop() {
    let (mut s, _) = run(&biped("  | rig(\"biped\") | anim(\"walk\") | anim(\"idle\")")).unwrap();
    eval_script(&mut s, Dialect::Pipe, PROP).unwrap();
    assert_eq!(s.part_names().len(), 2);
    let bytes = rigging::export_scene_glb(&s, true).unwrap();
    let g = gltf::Gltf::from_slice(&bytes).unwrap();
    assert_eq!(g.skins().count(), 1, "the character stays skinned");
    let names: Vec<_> = g.animations().map(|a| a.name().unwrap_or("").to_string()).collect();
    assert_eq!(names, vec!["walk", "idle"]);
    let mesh_nodes: Vec<_> = g.nodes().filter(|n| n.mesh().is_some()).collect();
    assert_eq!(mesh_nodes.len(), 2);
    let skinned: Vec<_> = mesh_nodes.iter().filter(|n| n.skin().is_some()).map(|n| n.name().unwrap().to_string()).collect();
    assert_eq!(skinned, vec!["body"]);
    let prop = mesh_nodes.iter().find(|n| n.name() == Some("prop")).expect("prop node");
    for p in prop.mesh().unwrap().primitives() {
        assert!(p.get(&gltf::Semantic::Joints(0)).is_none());
    }
    // Materials of both parts resolve (no index out of range).
    let nmat = g.materials().count();
    for p in g.meshes().flat_map(|m| m.primitives().collect::<Vec<_>>()) {
        if let Some(i) = p.material().index() {
            assert!(i < nmat);
        }
    }
}

#[test]
fn scene_glb_with_two_rigged_parts_has_two_skins() {
    let (mut s, _) = run(&biped("  | rig(\"biped\") | anim(\"walk\")")).unwrap();
    let second = BIPED.replace("body =", "other =") + "  | rig(\"biped\") | anim(\"walk\")";
    eval_script(&mut s, Dialect::Pipe, &second).unwrap();
    let g = gltf::Gltf::from_slice(&rigging::export_scene_glb(&s, true).unwrap()).unwrap();
    assert_eq!(g.skins().count(), 2);
    let names: Vec<_> = g.animations().map(|a| a.name().unwrap_or("").to_string()).collect();
    assert_eq!(names, vec!["body/walk", "other/walk"]);
    // Each skin's joints are distinct nodes.
    let sets: Vec<Vec<usize>> = g.skins().map(|sk| sk.joints().map(|j| j.index()).collect()).collect();
    assert!(sets[0].iter().all(|j| !sets[1].contains(j)));
}

#[test]
fn rollback_and_undo_restore_the_last_part() {
    let (mut s, _) = run(&biped("  | rig(\"biped\") | anim(\"walk\")")).unwrap();
    s.checkpoint("a");
    eval_script(&mut s, Dialect::Pipe, PROP).unwrap();
    assert_eq!(s.last_part_name(), Some("prop"));
    s.rollback("a").unwrap();
    assert_eq!(s.last_part_name(), Some("body"), "rollback restores the last-modified part");
    assert!(rigging::has_rig(&s, None));
    let g = gltf::Gltf::from_slice(&rigging::export_bytes(&s, "glb", None).unwrap()).unwrap();
    assert_eq!(g.skins().count(), 1, "default glb export is still the skinned one");
    // Undo the rollback: back to the prop being last.
    s.undo().unwrap();
    assert_eq!(s.last_part_name(), Some("prop"));
}

#[test]
fn bone_op_stops_at_the_bone_limit_with_a_clear_error() {
    let bones: String = (0..130).map(|i| format!(" | bone(\"b{i}\", (0,0,{:.3}), (0,0,{:.3}))", 0.5 + i as f64 * 0.005, 0.51 + i as f64 * 0.005)).collect();
    let e = run(&format!("{BIPED}  | rig(\"custom\"){bones}")).unwrap_err();
    assert!(e.contains("too many bones") && e.contains("128"), "{e}");
}
