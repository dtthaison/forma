//! End-to-end smoke test: eval a rigged script, export a skinned glb, render posed previews.
use std::path::PathBuf;
use std::process::Command;

const SCRIPT: &str = "body = ball(0.3, at=(0,0,0.95), color=\"#cc3333\")
  | blend(ball(0.2, at=(0,0,1.4), color=\"#ddaa88\"), k=0.1)
  | blend(capsule((0.35,0,1.2),(0.55,0,0.7),0.08), k=0.08)
  | blend(capsule((-0.35,0,1.2),(-0.55,0,0.7),0.08), k=0.08)
  | blend(capsule((0.14,0,0.8),(0.14,0,0.08),0.1), k=0.08)
  | blend(capsule((-0.14,0,0.8),(-0.14,0,0.08),0.1), k=0.08)
  | mesh(voxel=0.025) | decimate(faces=1200) | smooth(40)
  | rig(\"biped\") | anim(\"all\")
";

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("forma-rig-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

fn forma(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_forma")).args(args).output().expect("run forma")
}

#[test]
fn rigged_glb_and_posed_renders() {
    let src = tmp("c.forma");
    std::fs::write(&src, SCRIPT).unwrap();
    let src = src.to_str().unwrap();

    let glb = tmp("c.glb");
    let out = forma(&["eval", "--out", glb.to_str().unwrap(), src]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let bytes = std::fs::read(&glb).unwrap();
    assert_eq!(&bytes[..4], b"glTF");
    let json = String::from_utf8_lossy(&bytes);
    for key in ["\"skins\"", "\"animations\"", "\"JOINTS_0\"", "\"walk\""] {
        assert!(json.contains(key), "glb lacks {key}");
    }
    assert!(!json.contains("TEXCOORD_0"));

    let stl = tmp("c.stl");
    assert!(forma(&["eval", "--out", stl.to_str().unwrap(), src]).status.success());
    assert!(!String::from_utf8_lossy(&std::fs::read(&stl).unwrap()).contains("skins"));

    let png = tmp("pose.png");
    let out = forma(&["render", "--size", "200", "--pose", "walk@25%", "--out", png.to_str().unwrap(), src]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(&std::fs::read(&png).unwrap()[1..4], b"PNG");

    let sheet = tmp("sheet.png");
    let out = forma(&["render", "--size", "120", "--anim-sheet", "jump", "--out", sheet.to_str().unwrap(), src]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(&std::fs::read(&sheet).unwrap()[1..4], b"PNG");

    let bad = forma(&["render", "--pose", "nope@0", "--out", png.to_str().unwrap(), src]);
    assert!(!bad.status.success());
}
