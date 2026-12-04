use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use forma_rig::*;
use std::sync::OnceLock;

struct Rigged {
    mesh: PolyMesh,
    skel: Skeleton,
    weights: SkinWeights,
}

fn rig(mesh: PolyMesh, kind: &str) -> Rigged {
    let skel = Skeleton::preset(kind, &mesh, &Landmarks::default()).expect("preset");
    let weights = compute_weights(&mesh, &skel).expect("weights");
    Rigged { mesh, skel, weights }
}

fn dragon() -> &'static Rigged {
    static D: OnceLock<Rigged> = OnceLock::new();
    D.get_or_init(|| rig(sample::dragon_mesh(0.02).expect("dragon mesh"), "dragon"))
}

fn biped() -> &'static Rigged {
    static D: OnceLock<Rigged> = OnceLock::new();
    D.get_or_init(|| rig(sample::biped_mesh(0.02).expect("biped mesh"), "biped"))
}

fn quadruped() -> &'static Rigged {
    static D: OnceLock<Rigged> = OnceLock::new();
    D.get_or_init(|| rig(sample::quadruped_mesh(0.02).expect("quadruped mesh"), "quadruped"))
}

// ------------------------------------------------------------------ skeleton

#[test]
fn skeleton_validation_rejects_bad_input() {
    let mut s = Skeleton::new();
    let root = s.add_bone("root", Vec3::ZERO, Vec3::Z, None).unwrap();
    s.add_bone("a", Vec3::Z, Vec3::Z * 2.0, Some(root)).unwrap();
    // duplicate name
    assert!(s.add_bone("a", Vec3::Z, Vec3::Z * 2.0, Some(root)).is_err());
    // parent index out of order / self parent / unknown
    assert!(s.add_bone("b", Vec3::Z, Vec3::Z * 2.0, Some(2)).is_err());
    assert!(s.add_bone("b", Vec3::Z, Vec3::Z * 2.0, Some(99)).is_err());
    // non-finite
    assert!(s.add_bone("c", Vec3::new(f64::NAN, 0.0, 0.0), Vec3::Z, None).is_err());
    assert!(s.add_bone("", Vec3::Z, Vec3::Z, None).is_err());
    assert_eq!(s.len(), 2, "failed adds must not leave bones behind");

    // A cycle can only be built by editing the public field; validate catches it.
    let mut c = s.clone();
    c.bones[0].parent = Some(1);
    assert!(c.validate().is_err());
    let mut d = s.clone();
    d.bones[1].name = "root".into();
    assert!(d.validate().is_err());
    assert!(s.validate().is_ok());
}

#[test]
fn preset_unknown_name_and_empty_mesh_are_errors() {
    let m = biped().mesh.clone();
    assert!(Skeleton::preset("octopus", &m, &Landmarks::default()).is_err());
    assert!(Skeleton::preset("biped", &PolyMesh::new(), &Landmarks::default()).is_err());
}

#[test]
fn dragon_preset_has_expected_bones() {
    let r = dragon();
    let s = &r.skel;
    s.validate().unwrap();
    for name in ["hips", "spine_1", "spine_2", "chest", "neck", "head"] {
        assert!(s.index_of(name).is_some(), "missing {name}");
    }
    for side in [".L", ".R"] {
        for base in ["upper_arm", "forearm", "thigh", "shin", "foot", "wing_root", "wing_1", "wing_2"] {
            assert!(s.index_of(&format!("{base}{side}")).is_some(), "missing {base}{side}");
        }
    }
    let tails = s.bones.iter().filter(|b| b.name.starts_with("tail_")).count();
    assert!((4..=6).contains(&tails), "tail bones: {tails}");
    assert_eq!(s.bones[0].name, "hips");
    // .L is +X, .R is -X
    for b in &s.bones {
        match b.side() {
            1 => assert!(b.head.x > 0.0 && b.tail.x > 0.0, "{} should be on +x", b.name),
            -1 => assert!(b.head.x < 0.0 && b.tail.x < 0.0, "{} should be on -x", b.name),
            _ => {}
        }
    }
    // The tail follows the mesh: it goes behind (+y) the hips and its tip is inside the mesh bbox.
    let hips = s.bones[0].head;
    let last = s.bones.iter().rfind(|b| b.name.starts_with("tail_")).unwrap();
    assert!(last.tail.y > hips.y + 0.15, "tail tip y {} hips y {}", last.tail.y, hips.y);
    let bb = r.mesh.aabb();
    assert!(last.tail.x < bb.max.x && last.tail.y < bb.max.y + 0.02 && last.tail.z > 0.0);
    // The head bone sits above the chest.
    assert!(s.bones[s.index_of("head").unwrap()].head.z > s.bones[s.index_of("chest").unwrap()].head.z);
}

#[test]
fn landmarks_override_estimates() {
    let r = dragon();
    let lm = Landmarks {
        tail_tip: Some(Vec3::new(0.0, 0.7, 0.3)),
        wing_tip_l: Some(Vec3::new(0.6, 0.3, 0.9)),
        wing_tip_r: Some(Vec3::new(-0.6, 0.3, 0.9)),
        head_center: Some(Vec3::new(0.0, -0.05, 0.7)),
        hips: Some(Vec3::new(0.0, 0.0, 0.25)),
        ..Default::default()
    };
    let s = Skeleton::preset("dragon", &r.mesh, &lm).unwrap();
    let close = |a: Vec3, b: Vec3| (a - b).len() < 1e-9;
    assert!(close(s.bones[s.index_of("wing_2.L").unwrap()].tail, lm.wing_tip_l.unwrap()));
    assert!(close(s.bones[s.index_of("wing_2.R").unwrap()].tail, lm.wing_tip_r.unwrap()));
    assert!(close(s.bones.iter().rfind(|b| b.name.starts_with("tail_")).unwrap().tail, lm.tail_tip.unwrap()));
    assert!(close(s.bones[0].head, lm.hips.unwrap()));
    let head = &s.bones[s.index_of("head").unwrap()];
    assert!(close((head.head + head.tail) * 0.5, lm.head_center.unwrap()));
}

// ------------------------------------------------------------------ weights

fn check_weights(r: &Rigged) {
    let nb = r.skel.len();
    assert_eq!(r.weights.joints.len(), r.mesh.verts.len());
    assert_eq!(r.weights.weights.len(), r.mesh.verts.len());
    for (vi, (j, w)) in r.weights.joints.iter().zip(&r.weights.weights).enumerate() {
        let sum: f64 = w.iter().map(|&x| x as f64).sum();
        assert!((sum - 1.0).abs() < 1e-4, "vertex {vi}: weights sum to {sum}");
        for k in 0..4 {
            assert!((j[k] as usize) < nb, "vertex {vi}: joint {} >= {nb}", j[k]);
            assert!(w[k] >= 0.0 && w[k].is_finite());
        }
        // at most 4 influences by construction; descending order, distinct joints for non-zero weights
        for k in 1..4 {
            assert!(w[k] <= w[k - 1] + 1e-7, "vertex {vi}: weights not sorted");
            if w[k] > 0.0 {
                assert!(j[..k].iter().all(|&x| x != j[k]), "vertex {vi}: repeated joint");
            }
        }
    }
}

#[test]
fn dragon_weights_are_valid() {
    check_weights(dragon());
}

#[test]
fn dragon_weights_respect_sides() {
    let r = dragon();
    let side_weight = |vi: usize, side: i8| -> f32 {
        (0..4)
            .filter(|&k| r.skel.bones[r.weights.joints[vi][k] as usize].side() == side)
            .map(|k| r.weights.weights[vi][k])
            .sum()
    };
    let (mut n_l, mut n_r) = (0, 0);
    for (vi, v) in r.mesh.verts.iter().enumerate() {
        if v.x > 0.15 {
            n_l += 1;
            assert!(side_weight(vi, -1) < 1e-3, "left vertex {vi} (x={}) has .R weight {}", v.x, side_weight(vi, -1));
        }
        if v.x < -0.15 {
            n_r += 1;
            assert!(side_weight(vi, 1) < 1e-3, "right vertex {vi} (x={}) has .L weight {}", v.x, side_weight(vi, 1));
        }
    }
    assert!(n_l > 100 && n_r > 100, "test mesh should have vertices on both sides ({n_l}, {n_r})");
}

#[test]
fn dragon_weights_follow_anatomy() {
    let r = dragon();
    let top = |vi: usize| r.skel.bones[r.weights.joints[vi][0] as usize].name.clone();
    // Horn tips follow the head, not the wings that are close by in space.
    let horn = (0..r.mesh.verts.len()).filter(|&i| r.mesh.verts[i].z > 0.95).collect::<Vec<_>>();
    assert!(!horn.is_empty());
    for &vi in &horn {
        assert!(["head", "neck"].contains(&top(vi).as_str()), "horn vertex {vi} follows {}", top(vi));
    }
    // Wing tip membrane follows the wing chain.
    let tip = (0..r.mesh.verts.len()).max_by(|&a, &b| r.mesh.verts[a].x.partial_cmp(&r.mesh.verts[b].x).unwrap()).unwrap();
    assert!(top(tip).starts_with("wing_"), "outermost +x vertex follows {}", top(tip));
    // Toes follow the feet.
    let toe = (0..r.mesh.verts.len())
        .filter(|&i| r.mesh.verts[i].x > 0.08 && r.mesh.verts[i].z < 0.03)
        .min_by(|&a, &b| r.mesh.verts[a].y.partial_cmp(&r.mesh.verts[b].y).unwrap())
        .unwrap();
    assert!(top(toe).ends_with(".L") && (top(toe).starts_with("foot") || top(toe).starts_with("shin")), "toe follows {}", top(toe));
    // Tail tip follows the last tail bones.
    let tail_tip = (0..r.mesh.verts.len()).filter(|&i| r.mesh.verts[i].z < 0.5).max_by(|&a, &b| r.mesh.verts[a].y.partial_cmp(&r.mesh.verts[b].y).unwrap()).unwrap();
    assert!(top(tail_tip).starts_with("tail_"), "tail vertex follows {}", top(tail_tip));
}

#[test]
fn weights_are_deterministic() {
    let r = dragon();
    let again = compute_weights(&r.mesh, &r.skel).unwrap();
    assert_eq!(again, r.weights);
}

#[test]
fn biped_and_quadruped_presets_smoke() {
    for (r, names) in [
        (biped(), vec!["hips", "head", "upper_arm.L", "hand.R", "thigh.L", "foot.R"]),
        (quadruped(), vec!["hips", "head", "tail_1", "upper_arm.L", "thigh.R", "foot.L"]),
    ] {
        r.skel.validate().unwrap();
        for n in names {
            assert!(r.skel.index_of(n).is_some(), "missing {n}");
        }
        check_weights(r);
        // every bone is used by at least one vertex
        let mut used = vec![false; r.skel.len()];
        for (j, w) in r.weights.joints.iter().zip(&r.weights.weights) {
            for k in 0..4 {
                if w[k] > 0.0 {
                    used[j[k] as usize] = true;
                }
            }
        }
        let unused: Vec<&str> = (0..used.len()).filter(|&i| !used[i]).map(|i| r.skel.bones[i].name.as_str()).collect();
        assert!(unused.is_empty(), "bones with no influence: {unused:?}");
        // bones lie inside (or near) the mesh bounding box
        let bb = r.mesh.aabb();
        let pad = Vec3::splat(0.05);
        for b in &r.skel.bones {
            for p in [b.head, b.tail] {
                assert!(p.x > bb.min.x - pad.x && p.x < bb.max.x + pad.x, "{} x out of bbox", b.name);
                assert!(p.y > bb.min.y - pad.y && p.y < bb.max.y + pad.y, "{} y out of bbox", b.name);
                assert!(p.z > bb.min.z - pad.z && p.z < bb.max.z + pad.z, "{} z out of bbox", b.name);
            }
        }
        // clips: loopable and posable
        for clip in Clip::presets(&r.skel, &AnimOptions::default()) {
            assert!(clip.is_loopable(), "{} not loopable", clip.name);
            let _ = pose_mesh(&r.mesh, &r.skel, &r.weights, &clip, clip.duration * 0.3);
        }
    }
    // A biped has no tail or wings: those presets drop out, walk stays.
    let names: Vec<String> = Clip::presets(&biped().skel, &AnimOptions::default()).into_iter().map(|c| c.name).collect();
    assert!(names.contains(&"walk".to_string()) && !names.contains(&"wing_flap".to_string()) && !names.contains(&"tail_sway".to_string()), "{names:?}");
}

// ------------------------------------------------------------------ animation

fn rest_clip(skel: &Skeleton) -> Clip {
    let mut c = Clip::new("rest", 1.0, 30.0);
    for b in &skel.bones {
        c.tracks.push(Track { bone: b.name.clone(), keys: vec![(0.0, Quat::IDENTITY), (1.0, Quat::IDENTITY)] });
    }
    c
}

#[test]
fn bind_pose_reproduces_input_positions() {
    for r in [dragon(), biped(), quadruped()] {
        for clip in [rest_clip(&r.skel), Clip::new("empty", 1.0, 30.0)] {
            let posed = pose_mesh(&r.mesh, &r.skel, &r.weights, &clip, 0.5);
            for (a, b) in r.mesh.verts.iter().zip(&posed.verts) {
                assert!((*a - *b).len() < 1e-6, "bind pose moved a vertex by {}", (*a - *b).len());
            }
        }
    }
}

#[test]
fn quaternion_basics() {
    let q = Quat::from_axis_angle(Vec3::Z, std::f64::consts::FRAC_PI_2);
    let v = q.rotate(Vec3::X);
    assert!((v - Vec3::Y).len() < 1e-12);
    let qq = q * q.conj();
    assert!(qq.is_identity(1e-12));
    let a = Quat::from_euler_deg(10.0, 20.0, 30.0);
    let b = Quat::from_euler_deg(-40.0, 5.0, 80.0);
    assert!(a.slerp(b, 0.0).dot(a) > 1.0 - 1e-12);
    assert!(a.slerp(b, 1.0).dot(b).abs() > 1.0 - 1e-12);
    let mid = a.slerp(b, 0.5);
    assert!((mid.dot(mid) - 1.0).abs() < 1e-12);
    // composition order: (a*b) rotates b first
    let p = Vec3::new(0.3, -0.2, 0.9);
    assert!(((a * b).rotate(p) - a.rotate(b.rotate(p))).len() < 1e-12);
    // pitch about +X moves +Z towards -Y (character forward)
    let fwd = Quat::from_euler_deg(30.0, 0.0, 0.0).rotate(Vec3::Z);
    assert!(fwd.y < -0.4 && fwd.z > 0.8);
}

#[test]
fn preset_clips_are_loopable_and_nonempty() {
    let r = dragon();
    let clips = Clip::presets(&r.skel, &AnimOptions::default());
    let names: Vec<&str> = clips.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["idle", "tail_sway", "wing_flap", "walk", "look_around", "jump"]);
    for c in &clips {
        assert!(c.is_loopable(), "{} is not loopable", c.name);
        assert!(!c.tracks.is_empty() && c.duration > 0.0);
        for t in &c.tracks {
            assert!(r.skel.index_of(&t.bone).is_some());
            assert_eq!(t.keys.first().unwrap().1, t.keys.last().unwrap().1);
            assert!(t.keys.windows(2).all(|w| w[1].0 > w[0].0));
            assert!(t.keys.iter().all(|k| (k.1.dot(k.1) - 1.0).abs() < 1e-9));
        }
        // the pose at t = 0 and t = duration is identical
        let a = pose_mesh(&r.mesh, &r.skel, &r.weights, c, 0.0);
        let b = pose_mesh(&r.mesh, &r.skel, &r.weights, c, c.duration);
        for (p, q) in a.verts.iter().zip(&b.verts) {
            assert!((*p - *q).len() < 1e-12);
        }
    }
}

#[test]
fn amplitude_scales_motion_and_zero_means_rest() {
    let r = dragon();
    let big = Clip::walk(&r.skel, &AnimOptions { amplitude: 2.0, fps: 30.0 });
    let small = Clip::walk(&r.skel, &AnimOptions { amplitude: 0.5, fps: 30.0 });
    let zero = Clip::walk(&r.skel, &AnimOptions { amplitude: 0.0, fps: 30.0 });
    let disp = |c: &Clip| -> f64 {
        let p = pose_mesh(&r.mesh, &r.skel, &r.weights, c, 0.25);
        r.mesh.verts.iter().zip(&p.verts).map(|(a, b)| (*a - *b).len()).fold(0.0, f64::max)
    };
    assert!(disp(&big) > disp(&small) * 2.0);
    assert!(disp(&zero) < 1e-9);
}

#[test]
fn posed_meshes_stay_sane() {
    let r = dragon();
    let bb = r.mesh.aabb();
    let diag = bb.size().len();
    for clip in Clip::presets(&r.skel, &AnimOptions::default()) {
        for k in 0..=8 {
            let t = clip.duration * k as f64 / 8.0;
            let p = pose_mesh(&r.mesh, &r.skel, &r.weights, &clip, t);
            let pb = p.aabb();
            assert!(p.verts.iter().all(|v| v.is_finite()));
            assert!(pb.size().len() < diag * 1.5, "{} at {t}: bbox exploded", clip.name);
            // no vertex travels further than a fraction of the character size
            let max_move = r.mesh.verts.iter().zip(&p.verts).map(|(a, b)| (*a - *b).len()).fold(0.0, f64::max);
            assert!(max_move < 0.45 * diag, "{} at {t}: a vertex moved {max_move}", clip.name);
        }
    }
}

#[test]
fn animations_move_the_right_parts() {
    let r = dragon();
    let clips = Clip::presets(&r.skel, &AnimOptions::default());
    let get = |n: &str| clips.iter().find(|c| c.name == n).unwrap();
    // wings go up in wing_flap at a quarter cycle: the +x wing tip rises, -x wing tip rises too
    let flap = get("wing_flap");
    let up = pose_mesh(&r.mesh, &r.skel, &r.weights, flap, flap.duration * 0.25);
    let tip_l = (0..r.mesh.verts.len()).max_by(|&a, &b| r.mesh.verts[a].x.partial_cmp(&r.mesh.verts[b].x).unwrap()).unwrap();
    let tip_r = (0..r.mesh.verts.len()).min_by(|&a, &b| r.mesh.verts[a].x.partial_cmp(&r.mesh.verts[b].x).unwrap()).unwrap();
    assert!(up.verts[tip_l].z > r.mesh.verts[tip_l].z + 0.05, "left wing tip did not rise");
    assert!(up.verts[tip_r].z > r.mesh.verts[tip_r].z + 0.05, "right wing tip did not rise");
    // walk: the two feet are at different y at a quarter cycle (one forward, one back)
    let walk = get("walk");
    let p = pose_mesh(&r.mesh, &r.skel, &r.weights, walk, walk.duration * 0.25);
    let foot = |side: f64| -> f64 {
        let idx: Vec<usize> = (0..r.mesh.verts.len()).filter(|&i| r.mesh.verts[i].z < 0.04 && r.mesh.verts[i].x * side > 0.08).collect();
        idx.iter().map(|&i| p.verts[i].y).sum::<f64>() / idx.len() as f64
    };
    assert!((foot(1.0) - foot(-1.0)).abs() > 0.03, "feet do not step: {} vs {}", foot(1.0), foot(-1.0));
    // jump: the character leaves the ground at the apex
    let jump = get("jump");
    let apex = pose_mesh(&r.mesh, &r.skel, &r.weights, jump, jump.duration * 0.55);
    assert!(apex.aabb().min.z > 0.1, "jump apex min z {}", apex.aabb().min.z);
    // look_around: the head turns (a snout vertex changes x)
    let look = get("look_around");
    let p = pose_mesh(&r.mesh, &r.skel, &r.weights, look, look.duration * 0.25);
    let snout = (0..r.mesh.verts.len()).min_by(|&a, &b| r.mesh.verts[a].y.partial_cmp(&r.mesh.verts[b].y).unwrap()).unwrap();
    assert!((p.verts[snout].x - r.mesh.verts[snout].x).abs() > 0.05, "head did not turn");
}

// ------------------------------------------------------------------ ear fins

/// The biped preset plus ear fins: ear_1 on the head, ear_2 on ear_1, fins pointing out, back and up.
fn eared() -> Skeleton {
    let mut sk = biped().skel.clone();
    let head = sk.index_of("head").unwrap();
    let h = sk.bones[head].head;
    for (sf, s) in [(".L", 1.0), (".R", -1.0)] {
        let a = h + Vec3::new(0.05 * s, 0.0, 0.05);
        let b = a + Vec3::new(0.10 * s, 0.07, 0.07);
        let c = b + Vec3::new(0.10 * s, 0.07, 0.07);
        let e1 = sk.add_bone(&format!("ear_1{sf}"), a, b, Some(head)).unwrap();
        sk.add_bone(&format!("ear_2{sf}"), b, c, Some(e1)).unwrap();
    }
    sk
}

/// Height of an ear bone's tip, posed by that clip's ear tracks alone.
fn ear_tip_z(sk: &Skeleton, clip: &Clip, t: f64, bone: &str) -> f64 {
    // only the ear rotations: body motion and the root bob are left out
    let mut pose = clip.sample(sk, t);
    pose.root_offset = Vec3::ZERO;
    for (k, b) in sk.bones.iter().enumerate() {
        if !b.name.starts_with("ear_") {
            pose.rotations[k] = Quat::IDENTITY;
        }
    }
    let xf = world_transforms(sk, &pose);
    let i = sk.index_of(bone).unwrap();
    let b = &sk.bones[i];
    let (r, pivot) = xf[i];
    (pivot + r.rotate(b.tail - b.head)).z
}

fn mirror(q: Quat) -> Quat {
    Quat::new(q.x, -q.y, -q.z, q.w)
}

#[test]
fn ear_clips_exist_only_with_ear_bones() {
    let opt = AnimOptions::default();
    for sk in [&biped().skel, &dragon().skel, &quadruped().skel] {
        let names: Vec<String> = Clip::presets(sk, &opt).into_iter().map(|c| c.name).collect();
        assert!(!names.contains(&"ear_wiggle".to_string()), "{names:?}");
        assert!(Clip::ear_wiggle(sk, &opt).tracks.is_empty());
        for c in Clip::presets(sk, &opt) {
            assert!(c.tracks.iter().all(|t| !t.bone.starts_with("ear_")), "{} animates ears on a skeleton without them", c.name);
        }
    }
    let sk = eared();
    let clips = Clip::presets(&sk, &opt);
    let names: Vec<&str> = clips.iter().map(|c| c.name.as_str()).collect();
    assert!(names.contains(&"ear_wiggle"), "{names:?}");
    for want in ["idle", "walk", "look_around", "jump", "ear_wiggle"] {
        let c = clips.iter().find(|c| c.name == want).unwrap();
        for b in ["ear_1.L", "ear_2.L", "ear_1.R", "ear_2.R"] {
            assert!(c.tracks.iter().any(|t| t.bone == b), "{want} has no track for {b}");
        }
        assert!(c.is_loopable(), "{want} is not loopable with ears");
    }
    assert!((clips.iter().find(|c| c.name == "ear_wiggle").unwrap().duration - 1.2).abs() < 1e-9);
    // zero amplitude means no ear motion at all
    let still = Clip::ear_wiggle(&sk, &AnimOptions { amplitude: 0.0, ..opt });
    assert!(still.tracks.is_empty());
}

#[test]
fn ear_clips_leave_other_tracks_unchanged() {
    // adding ear bones must not change any track of a clip for the bones that were there before
    let opt = AnimOptions::default();
    let plain = Clip::presets(&biped().skel, &opt);
    let with = Clip::presets(&eared(), &opt);
    for c in &plain {
        let d = with.iter().find(|x| x.name == c.name).unwrap();
        for t in &c.tracks {
            assert_eq!(d.tracks.iter().find(|u| u.bone == t.bone), Some(t), "{}: {} changed", c.name, t.bone);
        }
    }
}

#[test]
fn ear_tracks_mirror_between_sides() {
    let sk = eared();
    let opt = AnimOptions::default();
    // clips without a left/right phase offset: the right track is the mirror image of the left one
    for c in [Clip::walk(&sk, &opt), Clip::look_around(&sk, &opt), Clip::jump(&sk, &opt)] {
        for n in ["ear_1", "ear_2"] {
            let l = c.tracks.iter().find(|t| t.bone == format!("{n}.L")).unwrap();
            let r = c.tracks.iter().find(|t| t.bone == format!("{n}.R")).unwrap();
            assert_eq!(l.keys.len(), r.keys.len());
            for (a, b) in l.keys.iter().zip(&r.keys) {
                let m = mirror(a.1);
                assert!(m.dot(b.1).abs() > 1.0 - 1e-9, "{} {n}: right is not the mirror of left at t={}", c.name, a.0);
            }
        }
    }
    // clips with an offset: both fin tips still rise and fall by similar amounts
    for c in [Clip::idle(&sk, &opt), Clip::ear_wiggle(&sk, &opt)] {
        for n in ["ear_1", "ear_2"] {
            let range = |sf: &str| {
                let name = format!("{n}{sf}");
                let zs: Vec<f64> = (0..=24).map(|i| ear_tip_z(&sk, &c, c.duration * i as f64 / 24.0, &name)).collect();
                let rest = ear_tip_z(&sk, &Clip::new("rest", 1.0, 30.0), 0.0, &name);
                (zs.iter().cloned().fold(f64::MIN, f64::max) - rest, rest - zs.iter().cloned().fold(f64::MAX, f64::min))
            };
            let (lu, ld) = range(".L");
            let (ru, rd) = range(".R");
            assert!(lu > 0.002 && ld > 0.002 && ru > 0.002 && rd > 0.002, "{} {n}: fins hardly move ({lu} {ld} {ru} {rd})", c.name);
            assert!((lu - ru).abs() < 0.2 * lu.max(ru) && (ld - rd).abs() < 0.2 * ld.max(rd), "{} {n}: sides differ ({lu} {ru} / {ld} {rd})", c.name);
        }
    }
}

#[test]
fn ear_motion_matches_the_story() {
    let sk = eared();
    let opt = AnimOptions::default();
    let jump = Clip::jump(&sk, &opt);
    for sf in [".L", ".R"] {
        let n = format!("ear_1{sf}");
        let rest = ear_tip_z(&sk, &Clip::new("rest", 1.0, 30.0), 0.0, &n);
        let air = ear_tip_z(&sk, &jump, 0.45, &n);
        let spring = ear_tip_z(&sk, &jump, 0.82, &n);
        let settled = ear_tip_z(&sk, &jump, 0.99, &n);
        assert!(air < rest - 0.01, "{n}: ear does not fold down on take-off ({air} vs rest {rest})");
        assert!(spring > rest + 0.01, "{n}: ear does not spring up on landing ({spring} vs rest {rest})");
        assert!(spring > settled && (settled - rest).abs() < 0.01, "{n}: no overshoot / not settled");
    }
    // look_around: ears perk at the sweep (head turning fast, phase 0) and relax at the turn ends (0.25)
    let look = Clip::look_around(&sk, &opt);
    let n = "ear_1.L";
    // bring the head's own motion out of it by reading the ear's local rotation angle
    let ang = |t: f64| {
        let q = look.sample(&sk, t).rotations[sk.index_of(n).unwrap()];
        2.0 * q.w.clamp(-1.0, 1.0).acos()
    };
    assert!(ang(0.0) > ang(1.0) + 0.05 && ang(1.0) < 0.02, "ears do not relax at the ends of the head sweep: {} vs {}", ang(0.0), ang(1.0));
    // idle flutter is a few degrees only
    let idle = Clip::idle(&sk, &opt);
    for t in idle.tracks.iter().filter(|t| t.bone.starts_with("ear_")) {
        for k in &t.keys {
            let deg: f64 = (2.0 * k.1.w.clamp(-1.0, 1.0).acos()).to_degrees();
            assert!(deg < 12.0, "{}: idle flutter of {deg} degrees is too big", t.bone);
        }
    }
}

// ------------------------------------------------------------------ glTF

fn export(r: &Rigged, yup: bool) -> Vec<u8> {
    let clips = Clip::presets(&r.skel, &AnimOptions::default());
    write_skinned_glb(&r.mesh, &r.skel, &r.weights, &clips, yup).expect("export")
}

#[test]
fn skinned_glb_parses_and_is_consistent() {
    let r = dragon();
    let glb = export(r, true);
    let (doc, buffers, _) = gltf::import_slice(&glb).expect("gltf crate parses the export");
    let nb = r.skel.len();

    // nodes: one per bone plus the mesh node
    assert_eq!(doc.nodes().count(), nb + 1);
    for (i, bone) in r.skel.bones.iter().enumerate() {
        let node = doc.nodes().nth(i).unwrap();
        assert_eq!(node.name(), Some(bone.name.as_str()));
        let children: Vec<usize> = node.children().map(|c| c.index()).collect();
        assert_eq!(children, r.skel.children(i));
    }
    // root joint local translation is the head, converted to Y-up
    let root = doc.nodes().next().unwrap();
    let (t, rot, s) = root.transform().decomposed();
    let h = r.skel.bones[0].head;
    assert!((t[0] as f64 - h.x).abs() < 1e-6 && (t[1] as f64 - h.z).abs() < 1e-6 && (t[2] as f64 + h.y).abs() < 1e-6);
    assert_eq!(rot, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(s, [1.0, 1.0, 1.0]);

    // skin
    assert_eq!(doc.skins().count(), 1);
    let skin = doc.skins().next().unwrap();
    assert_eq!(skin.joints().count(), nb);
    let ibm: Vec<[[f32; 4]; 4]> = skin.reader(|b| Some(&buffers[b.index()])).read_inverse_bind_matrices().expect("ibm").collect();
    assert_eq!(ibm.len(), nb);
    for (i, m) in ibm.iter().enumerate() {
        // translation by -head (Y-up): last column
        let hd = r.skel.bones[i].head;
        assert!((m[3][0] as f64 + hd.x).abs() < 1e-6 && (m[3][1] as f64 + hd.z).abs() < 1e-6 && (m[3][2] as f64 - hd.y).abs() < 1e-6);
        assert_eq!(m[3][3], 1.0);
    }
    // joints are the bones in order
    for (k, j) in skin.joints().enumerate() {
        assert_eq!(j.index(), k);
    }

    // the skinned mesh node: untransformed, references the skin, sits at scene root beside the root joint
    let mesh_node = doc.nodes().find(|n| n.mesh().is_some()).unwrap();
    assert!(mesh_node.skin().is_some());
    let (t, rot, s) = mesh_node.transform().decomposed();
    assert_eq!((t, rot, s), ([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
    let scene = doc.default_scene().unwrap();
    let scene_nodes: Vec<usize> = scene.nodes().map(|n| n.index()).collect();
    assert!(scene_nodes.contains(&mesh_node.index()) && scene_nodes.contains(&0));
    assert!(doc.nodes().all(|n| n.children().all(|c| c.index() != mesh_node.index())), "mesh node must not be a child");

    // primitives: attribute counts agree, one primitive per used material
    let mesh = doc.meshes().next().unwrap();
    let mut prim_count = 0;
    for prim in mesh.primitives() {
        prim_count += 1;
        let reader = prim.reader(|b| Some(&buffers[b.index()]));
        let n = reader.read_positions().unwrap().count();
        assert!(n >= r.mesh.verts.len());
        assert_eq!(reader.read_normals().unwrap().count(), n);
        let joints: Vec<[u16; 4]> = reader.read_joints(0).unwrap().into_u16().collect();
        let weights: Vec<[f32; 4]> = reader.read_weights(0).unwrap().into_f32().collect();
        assert_eq!(joints.len(), n);
        assert_eq!(weights.len(), n);
        for (j, w) in joints.iter().zip(&weights) {
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 2e-6, "exported weights sum {sum}");
            assert!(j.iter().all(|&x| (x as usize) < nb));
        }
        let pos = prim.get(&gltf::Semantic::Positions).unwrap();
        assert!(pos.min().is_some() && pos.max().is_some());
        assert!(prim.material().index().is_some());
    }
    assert_eq!(prim_count, r.mesh.materials.len());
    assert_eq!(doc.materials().count(), r.mesh.materials.len());

    // animations
    let clips = Clip::presets(&r.skel, &AnimOptions::default());
    assert_eq!(doc.animations().count(), clips.len());
    for (anim, clip) in doc.animations().zip(&clips) {
        assert_eq!(anim.name(), Some(clip.name.as_str()));
        assert!(anim.channels().count() >= clip.tracks.len());
        for ch in anim.channels() {
            let node = ch.target().node();
            assert!(node.index() < nb, "animation targets a non-joint node");
            let reader = ch.reader(|b| Some(&buffers[b.index()]));
            let times: Vec<f32> = reader.read_inputs().unwrap().collect();
            assert!(times.windows(2).all(|w| w[1] > w[0]));
            assert!((times.last().unwrap() - clip.duration as f32).abs() < 1e-5);
            match reader.read_outputs().unwrap() {
                gltf::animation::util::ReadOutputs::Rotations(rots) => {
                    let q: Vec<[f32; 4]> = rots.into_f32().collect();
                    assert_eq!(q.len(), times.len());
                    assert_eq!(q.first(), q.last(), "{} not loopable in the file", clip.name);
                    for k in &q {
                        let l: f32 = k.iter().map(|x| x * x).sum();
                        assert!((l - 1.0).abs() < 1e-4);
                    }
                    assert_eq!(ch.target().property(), gltf::animation::Property::Rotation);
                }
                gltf::animation::util::ReadOutputs::Translations(tr) => {
                    assert_eq!(node.index(), 0);
                    assert_eq!(tr.count(), times.len());
                    assert_eq!(ch.target().property(), gltf::animation::Property::Translation);
                }
                _ => panic!("unexpected channel output"),
            }
        }
    }
}

#[test]
fn zup_export_keeps_coordinates() {
    let r = biped();
    let glb = export(r, false);
    let (doc, buffers, _) = gltf::import_slice(&glb).expect("parse");
    let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = prim.reader(|b| Some(&buffers[b.index()]));
    let bb = r.mesh.aabb();
    let (mut mn, mut mx) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in reader.read_positions().unwrap() {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    assert!((mn[2] as f64 - bb.min.z).abs() < 1e-5 && (mx[2] as f64 - bb.max.z).abs() < 1e-5);
    assert!((mn[1] as f64 - bb.min.y).abs() < 1e-5 && (mx[1] as f64 - bb.max.y).abs() < 1e-5);
    let root = doc.nodes().next().unwrap();
    let (t, _, _) = root.transform().decomposed();
    let h = r.skel.bones[0].head;
    assert!((t[2] as f64 - h.z).abs() < 1e-6);
    // no materials on the capsule figure: primitive has none
    assert!(doc.materials().count() == 0);
}

#[test]
fn export_is_deterministic() {
    // Whole pipeline twice from scratch.
    let build = || {
        let r = rig(sample::dragon_mesh(0.03).unwrap(), "dragon");
        let clips = Clip::presets(&r.skel, &AnimOptions::default());
        write_skinned_glb(&r.mesh, &r.skel, &r.weights, &clips, true).unwrap()
    };
    let a = build();
    let b = build();
    assert_eq!(a, b, "two runs produced different bytes");
    // and re-exporting the same rig is also identical
    let r = dragon();
    assert_eq!(export(r, true), export(r, true));
}

#[test]
fn export_rejects_bad_input() {
    let r = dragon();
    let clips: Vec<Clip> = vec![];
    // weights for the wrong vertex count
    let mut w = r.weights.clone();
    w.joints.pop();
    w.weights.pop();
    assert!(write_skinned_glb(&r.mesh, &r.skel, &w, &clips, true).is_err());
    // joint out of range
    let mut w = r.weights.clone();
    w.joints[0][0] = 999;
    assert!(write_skinned_glb(&r.mesh, &r.skel, &w, &clips, true).is_err());
    // weights not normalized
    let mut w = r.weights.clone();
    w.weights[0] = [0.5, 0.0, 0.0, 0.0];
    assert!(write_skinned_glb(&r.mesh, &r.skel, &w, &clips, true).is_err());
    // empty skeleton
    assert!(write_skinned_glb(&r.mesh, &Skeleton::new(), &r.weights, &clips, true).is_err());
    // non-increasing key times
    let mut bad = Clip::new("bad", 1.0, 30.0);
    bad.tracks.push(Track { bone: "hips".into(), keys: vec![(0.0, Quat::IDENTITY), (0.0, Quat::IDENTITY)] });
    assert!(write_skinned_glb(&r.mesh, &r.skel, &r.weights, &[bad], true).is_err());
    // no clips is fine and yields no animations
    let glb = write_skinned_glb(&r.mesh, &r.skel, &r.weights, &[], true).unwrap();
    let (doc, _, _) = gltf::import_slice(&glb).unwrap();
    assert_eq!(doc.animations().count(), 0);
}

// ------------------------------------------------------------------ limits and degenerate input

fn chain(n: usize) -> Skeleton {
    let mut s = Skeleton::new();
    let mut parent = None;
    for i in 0..n {
        let h = Vec3::new(0.0, 0.0, i as f64 * 0.01);
        parent = Some(s.add_bone(&format!("b{i}"), h, h + Vec3::Z * 0.01, parent).unwrap());
    }
    s
}

#[test]
fn bone_count_is_capped() {
    let mut s = chain(MAX_BONES);
    assert_eq!(s.len(), MAX_BONES);
    let e = s.add_bone("one_more", Vec3::ZERO, Vec3::Z, None).unwrap_err();
    assert!(e.contains("too many bones") && e.contains("128"), "{e}");
    assert_eq!(s.len(), MAX_BONES, "the rejected bone is not kept");
    // A skeleton edited past the cap through the public field is rejected by the skinner too.
    let mut big = chain(MAX_BONES);
    big.bones.push(Bone::new("extra", Vec3::ZERO, Vec3::Z, None));
    let mesh = sample::biped_mesh(0.05).unwrap();
    let e = compute_weights(&mesh, &big).unwrap_err();
    assert!(e.contains("at most 128"), "{e}");
    assert!(write_skinned_glb(&mesh, &big, &SkinWeights { joints: vec![], weights: vec![] }, &[], true).is_err());
}

#[test]
fn skinning_work_is_guarded() {
    let skel = chain(MAX_BONES);
    let mut mesh = PolyMesh::new();
    // Far more vertices than the budget allows for 128 bones; the guard fires before any work happens.
    mesh.verts = vec![Vec3::ZERO; MAX_SKIN_WORK / MAX_BONES + 1];
    let started = std::time::Instant::now();
    let e = compute_weights(&mesh, &skel).unwrap_err();
    assert!(e.contains("decimate"), "{e}");
    assert!(started.elapsed().as_secs() < 5);
}

#[test]
fn empty_or_broken_meshes_are_errors_not_panics() {
    let skel = chain(3);
    let e = compute_weights(&PolyMesh::new(), &skel).unwrap_err();
    assert!(e.contains("no vertices"), "{e}");
    let mut nan = PolyMesh::new();
    nan.verts = vec![Vec3::new(f64::NAN, 0.0, 0.0), Vec3::ZERO];
    assert!(compute_weights(&nan, &skel).unwrap_err().contains("non-finite"));
    // The mesh checks also apply with an empty skeleton.
    assert!(compute_weights(&PolyMesh::new(), &Skeleton::new()).unwrap_err().contains("no vertices"));
    assert!(compute_weights(&nan, &Skeleton::new()).unwrap_err().contains("non-finite"));
    // Nothing to bind to: an empty skeleton still gives well-formed (all root) weights, which the glTF
    // writer then refuses.
    let ok = compute_weights(&sample::biped_mesh(0.05).unwrap(), &Skeleton::new()).unwrap();
    assert!(!ok.joints.is_empty());
    // A mismatched weights count is rejected by the exporter.
    let mesh = sample::biped_mesh(0.05).unwrap();
    let skel = Skeleton::preset("biped", &mesh, &Landmarks::default()).unwrap();
    let empty = SkinWeights { joints: vec![], weights: vec![] };
    assert!(write_skinned_glb(&mesh, &skel, &empty, &[], true).is_err());
}

#[test]
fn many_bones_keep_valid_four_influence_weights() {
    // 100 bones along a biped: the streaming top-candidates selection still gives normalized weights
    // over at most four existing joints, deterministically.
    let mesh = sample::biped_mesh(0.04).unwrap();
    let bb = mesh.aabb();
    let mut s = Skeleton::new();
    let mut parent = None;
    for i in 0..100 {
        let z0 = bb.min.z + (bb.max.z - bb.min.z) * i as f64 / 100.0;
        let h = Vec3::new(0.0, 0.0, z0);
        parent = Some(s.add_bone(&format!("s{i}"), h, h + Vec3::Z * 0.01, parent).unwrap());
    }
    let w = compute_weights(&mesh, &s).unwrap();
    assert_eq!(w.joints.len(), mesh.verts.len());
    for (j, ww) in w.joints.iter().zip(&w.weights) {
        assert!(j.iter().all(|&x| (x as usize) < 100));
        assert!((ww.iter().map(|&x| x as f64).sum::<f64>() - 1.0).abs() < 1e-4);
    }
    assert_eq!(w, compute_weights(&mesh, &s).unwrap());
}

// ------------------------------------------------------------------ quadruped clips

/// World position of the tail of bone `name` in `pose`.
fn bone_tail_world(skel: &Skeleton, pose: &Pose, name: &str) -> Vec3 {
    let i = skel.index_of(name).expect("bone");
    let (q, pivot) = world_transforms(skel, pose)[i];
    let b = &skel.bones[i];
    pivot + q.rotate(b.tail - b.head)
}

#[test]
fn is_quadruped_only_for_four_legged_rigs() {
    assert!(is_quadruped(&quadruped().skel));
    assert!(!is_quadruped(&biped().skel));
    assert!(!is_quadruped(&dragon().skel));
}

#[test]
fn quadruped_walk_keeps_front_paws_down_and_diagonal() {
    let r = quadruped();
    let h = r.skel.extent().size().z;
    let rest = Pose::rest(&r.skel);
    let rest_paw = bone_tail_world(&r.skel, &rest, "hand.L");
    let walk = Clip::walk(&r.skel, &AnimOptions::default());
    let (mut best_t, mut best_y) = (0.0, f64::INFINITY);
    for i in 0..=40 {
        let t = walk.duration * i as f64 / 40.0;
        let pose = walk.sample(&r.skel, t);
        let paw = bone_tail_world(&r.skel, &pose, "hand.L");
        assert!(paw.z >= rest_paw.z - 0.02 * h, "front paw dips below the ground at t={t}: {} vs {}", paw.z, rest_paw.z);
        let hind = bone_tail_world(&r.skel, &pose, "foot.R");
        if hind.y < best_y {
            best_y = hind.y;
            best_t = t;
        }
    }
    // hind R paw is furthest forward (-y): the diagonal front L paw is forward of its rest too
    let pose = walk.sample(&r.skel, best_t);
    let paw = bone_tail_world(&r.skel, &pose, "hand.L");
    assert!(paw.y < rest_paw.y, "front L paw not forward when hind R is: {} vs rest {}", paw.y, rest_paw.y);
}

#[test]
fn quadruped_jump_does_not_stick_front_legs_forward() {
    let r = quadruped();
    let h = r.skel.extent().size().z;
    let rest = Pose::rest(&r.skel);
    let jump = Clip::jump(&r.skel, &AnimOptions::default());
    let pose = jump.sample(&r.skel, 0.55);
    for name in ["hand.L", "hand.R"] {
        let rest_paw = bone_tail_world(&r.skel, &rest, name);
        let paw = bone_tail_world(&r.skel, &pose, name);
        assert!(rest_paw.y - paw.y < 0.10 * h, "{name} stuck out forward: {} vs rest {}", paw.y, rest_paw.y);
    }
}
