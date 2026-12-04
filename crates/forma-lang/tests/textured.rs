//! Textured imports (image-to-3D glb: one mesh, TEXCOORD_0, embedded baseColorTexture) survive
//! `load -> rig -> anim -> export glb`, and topology-rebuilding ops drop the texture instead of mis-mapping it.
#![cfg(feature = "rig")]
use forma_core::Scene;
use forma_lang::{eval_script, rigging, Dialect};
use serde_json::json;

/// 4x4 RGB PNG.
const PNG_HEX: &str = "89504e470d0a1a0a0000000d4948445200000004000000040802000000269309290000002949444154789c0dc7310100000cc23084551867452170cb9724121b1713048be353a9adeb67323b370fa7631341361d493f0000000049454e44ae426082";

fn png() -> Vec<u8> {
    (0..PNG_HEX.len() / 2).map(|i| u8::from_str_radix(&PNG_HEX[2 * i..2 * i + 2], 16).unwrap()).collect()
}

/// Standing box (glTF Y-up, 0.5 x 1.8 x 0.3 m) with 24 vertices: 4 per face, each face using the whole
/// [0,1]^2 texture, the way an image-to-3D export has seams at every texture island border.
fn textured_box_glb(image: &[u8], mime: &str, as_data_uri: bool) -> (Vec<u8>, Vec<[f32; 2]>) {
    let (hx, hy, hz) = (0.25f32, 0.9f32, 0.15f32);
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0., 0., 1.], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0., 0., -1.], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
        ([1., 0., 0.], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1., 0., 0.], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0., 1., 0.], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0., -1., 0.], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
    ];
    let quad_uv = [[0.0f32, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let (mut pos, mut nrm, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::<u16>::new());
    for (fi, (n, quad)) in faces.iter().enumerate() {
        let base = (fi * 4) as u16;
        for (k, p) in quad.iter().enumerate() {
            pos.extend_from_slice(p);
            nrm.extend_from_slice(n);
            // Distinct per-face UV so a mix-up between faces would show.
            uv.push([quad_uv[k][0] * 0.5 + 0.25 * (fi % 2) as f32, quad_uv[k][1] * 0.5 + 0.25 * (fi / 2 % 2) as f32]);
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut put = |bytes: &[u8], target: Option<u32>| {
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        bin.extend_from_slice(bytes);
        views.push(v);
        views.len() - 1
    };
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let uv_flat: Vec<f32> = uv.iter().flatten().copied().collect();
    put(&f32b(&pos), Some(34962));
    put(&f32b(&nrm), Some(34962));
    put(&f32b(&uv_flat), Some(34962));
    put(&idx.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>(), Some(34963));
    let image_json = if as_data_uri {
        let b64 = {
            const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            let mut s = String::new();
            for c in image.chunks(3) {
                let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
                for k in 0..4 {
                    if k <= c.len() {
                        s.push(T[(n >> (18 - 6 * k) & 63) as usize] as char);
                    } else {
                        s.push('=');
                    }
                }
            }
            s
        };
        json!({"uri": format!("data:{mime};base64,{b64}"), "mimeType": mime})
    } else {
        let v = put(image, None);
        json!({"bufferView": v, "mimeType": mime})
    };
    while !bin.len().is_multiple_of(4) {
        bin.push(0);
    }
    let doc = json!({
        "asset": {"version": "2.0", "generator": "hunyuan-like"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"name": "tex", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0}}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987}],
        "images": [image_json],
        "buffers": [{"byteLength": bin.len()}],
        "bufferViews": views,
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 24, "type": "VEC3", "min": [-hx, -hy, -hz], "max": [hx, hy, hz]},
            {"bufferView": 1, "componentType": 5126, "count": 24, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 24, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 36, "type": "SCALAR"}
        ]
    });
    let mut json_bytes = doc.to_string().into_bytes();
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::new();
    out.extend_from_slice(&0x46546C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    (out, uv)
}

fn run_with(glb: Vec<u8>, src: &str) -> Result<(Scene, Vec<String>), String> {
    let mut s = Scene::new();
    s.insert_asset("char.glb", glb);
    let obs = eval_script(&mut s, Dialect::Pipe, src)?;
    Ok((s, obs.warnings))
}

/// The texture image of material 0 of the first primitive, plus the TEXCOORD_0 count and POSITION count.
fn read_back(bytes: &[u8]) -> (Vec<u8>, String, usize, usize, Vec<[f32; 2]>) {
    let (doc, buffers, images) = gltf::import_slice(bytes).expect("exported glb parses");
    let _ = images;
    let mat = doc.materials().next().expect("material");
    let info = mat.pbr_metallic_roughness().base_color_texture().expect("baseColorTexture survives");
    assert_eq!(info.tex_coord(), 0);
    let src = info.texture().source();
    let (data, mime) = match src.source() {
        gltf::image::Source::View { view, mime_type } => {
            let b = &buffers[view.buffer().index()];
            (b[view.offset()..view.offset() + view.length()].to_vec(), mime_type.to_string())
        }
        gltf::image::Source::Uri { .. } => panic!("image must be embedded"),
    };
    let prim = doc.meshes().next().unwrap().primitives().next().unwrap();
    let reader = prim.reader(|b| Some(&buffers[b.index()]));
    let uvs: Vec<[f32; 2]> = reader.read_tex_coords(0).expect("TEXCOORD_0").into_f32().collect();
    let pos = reader.read_positions().unwrap().count();
    (data, mime, uvs.len(), pos, uvs)
}

#[test]
fn import_keeps_uvs_per_corner_and_the_image() {
    let img = png();
    let (glb, src_uvs) = textured_box_glb(&img, "image/png", false);
    let m = forma_core::import::read_glb_bytes(&glb).unwrap();
    assert_eq!(m.faces.len(), 12);
    assert!(m.faces.iter().all(|f| f.uvs.len() == 3), "every face corner has a UV");
    // Welded to 8 positions, yet seams keep their own UVs.
    assert_eq!(m.verts.len(), 8);
    let mut got: Vec<[f32; 2]> = m.faces.iter().flat_map(|f| f.uvs.iter().copied()).collect();
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    got.dedup();
    let mut want = src_uvs.clone();
    want.sort_by(|a, b| a.partial_cmp(b).unwrap());
    want.dedup();
    assert_eq!(got, want);
    let tex = m.materials[0].texture.as_ref().expect("texture kept on the material");
    assert_eq!(tex.mime, "image/png");
    assert_eq!(tex.data.as_slice(), img.as_slice());
}

#[test]
fn data_uri_images_import_too() {
    let img = png();
    let (glb, _) = textured_box_glb(&img, "image/png", true);
    let m = forma_core::import::read_glb_bytes(&glb).unwrap();
    assert_eq!(m.materials[0].texture.as_ref().unwrap().data.as_slice(), img.as_slice());
}

#[test]
fn textured_import_survives_rig_anim_and_skinned_export() {
    let img = png();
    let (glb, _) = textured_box_glb(&img, "image/png", false);
    let (s, warns) = run_with(glb, "body = load(\"char.glb\") | rig(\"biped\") | anim(\"walk\")").unwrap();
    assert!(warns.is_empty(), "{warns:?}");
    assert!(rigging::has_rig(&s, None));
    let out = rigging::export_bytes(&s, "glb", None).unwrap();
    let g = gltf::Gltf::from_slice(&out).unwrap();
    assert_eq!(g.skins().count(), 1);
    assert_eq!(g.animations().count(), 1);
    let (data, mime, n_uv, n_pos, _) = read_back(&out);
    assert_eq!(data, img, "same image bytes");
    assert_eq!(mime, "image/png");
    assert!(n_uv > 0 && n_uv == n_pos, "uv {n_uv} pos {n_pos}");
    // Skinned primitive still carries joints and weights next to the UVs.
    let p = g.meshes().next().unwrap().primitives().next().unwrap();
    assert!(p.get(&gltf::Semantic::Joints(0)).is_some() && p.get(&gltf::Semantic::Weights(0)).is_some());
    assert_eq!(g.textures().count(), 1);
    assert_eq!(g.images().count(), 1);
    if let Ok(dir) = std::env::var("FORMA_TEXTURED_OUT") {
        std::fs::write(format!("{dir}/textured_skinned.glb"), &out).unwrap();
    }
}

#[test]
fn textured_import_exports_as_static_and_scene_glb() {
    let img = png();
    let (glb, _) = textured_box_glb(&img, "image/jpeg-ish", false);
    // Wrong mimeType in the file: the bytes win (PNG).
    let (s, _) = run_with(glb, "body = load(\"char.glb\") | move(0,0,1)").unwrap();
    let stat = rigging::export_bytes(&s, "glb", None).unwrap();
    let (data, mime, n_uv, n_pos, _) = read_back(&stat);
    assert_eq!((data, mime.as_str(), n_uv), (img.clone(), "image/png", n_pos));
    let scene = rigging::export_scene_glb(&s, true).unwrap();
    assert_eq!(read_back(&scene).0, img);
    let scene_core = s.export_scene_glb_bytes(true).unwrap();
    assert_eq!(read_back(&scene_core).0, img);
    if let Ok(dir) = std::env::var("FORMA_TEXTURED_OUT") {
        std::fs::write(format!("{dir}/textured_static.glb"), &stat).unwrap();
        std::fs::write(format!("{dir}/textured_scene.glb"), &scene_core).unwrap();
    }
}

#[test]
fn uv_flip_keeps_corners_attached_with_negative_scale() {
    let (glb, _) = textured_box_glb(&png(), "image/png", false);
    let m0 = forma_core::import::read_glb_bytes(&glb).unwrap();
    let mut m = m0.clone();
    m.flip_winding();
    for (a, b) in m0.faces.iter().zip(&m.faces) {
        for (k, &v) in a.verts.iter().enumerate() {
            let k2 = b.verts.iter().position(|&x| x == v).unwrap();
            assert_eq!(a.uvs[k], b.uvs[k2], "corner UV follows its vertex");
        }
    }
}

#[test]
fn transforms_keep_the_texture_topology_ops_drop_it_with_a_warning() {
    let (glb, _) = textured_box_glb(&png(), "image/png", false);
    for op in ["move(1,0,0)", "rot(0,0,30)", "scale(2)", "smooth(40)", "flat()"] {
        let (s, warns) = run_with(glb.clone(), &format!("body = load(\"char.glb\") | {op}")).unwrap();
        assert!(warns.is_empty(), "{op}: {warns:?}");
        assert!(s.get_part("body").unwrap().has_textures(), "{op} must keep the texture");
    }
    for op in ["decimate(faces=8)", "subsurf(1)", "remesh(0.1)", "bevel(\"all\", 0.01)", "mirror(\"x\")", "unwrap()", "shell(0.01)"] {
        let r = run_with(glb.clone(), &format!("body = load(\"char.glb\") | {op}"));
        let Ok((s, warns)) = r else { continue }; // an op that errors on this input is not a mapping risk
        let m = s.get_part("body").unwrap();
        // Ops that rebuild the mesh from scratch lose its materials altogether (no texture left to mis-map);
        // those that keep materials must have dropped the texture with a warning.
        if !m.has_textures() && !m.materials.is_empty() {
            assert!(warns.iter().any(|w| w.contains("texture")), "{op}: {warns:?}");
        }
        for f in &m.faces {
            assert!(
                f.uvs.is_empty() || f.uvs.len() == f.verts.len(),
                "{op}: face has {} uvs for {} corners",
                f.uvs.len(),
                f.verts.len()
            );
        }
    }
    let (s, warns) = run_with(glb.clone(), "body = load(\"char.glb\") | decimate(faces=8)").unwrap();
    assert!(!s.get_part("body").unwrap().has_textures());
    assert!(warns.iter().any(|w| w.contains("decimate") && w.contains("dropped 1 texture")), "{warns:?}");
    // Re-coloring replaces the material, so the texture is gone without a warning.
    let (s, _) = run_with(glb, "body = load(\"char.glb\") | color(1,0,0)").unwrap();
    let out = rigging::export_bytes(&s, "glb", None).unwrap();
    let g = gltf::Gltf::from_slice(&out).unwrap();
    assert_eq!(g.textures().count(), 0, "unused texture is not written");
}

#[test]
fn untextured_glb_has_no_texture_parts() {
    let (s, _) = run_with(textured_box_glb(&png(), "image/png", false).0, "body = load(\"char.glb\") | color(0.2,0.4,0.6)").unwrap();
    let out = rigging::export_bytes(&s, "glb", None).unwrap();
    let json = String::from_utf8_lossy(&out[20..]);
    assert!(!json.contains("\"images\"") && !json.contains("baseColorTexture"));
}
