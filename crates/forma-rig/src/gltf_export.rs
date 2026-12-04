//! Skinned glTF 2.0 (.glb) export: joint hierarchy, skin with inverse bind matrices, JOINTS_0 /
//! WEIGHTS_0 attributes, one primitive per material (as `forma_core::export` does) and one animation
//! per clip (rotation channels plus an optional root translation channel).
//!
//! Layout: nodes `0..bones` are the joints (node index == bone index, children nested by the bone
//! hierarchy, local translation = head minus parent head, identity rotation); node `bones` is the
//! skinned mesh, untransformed, a sibling of the root joint at the scene root.

use crate::anim::Clip;
use crate::quat::Quat;
use crate::skeleton::Skeleton;
use crate::skin::SkinWeights;
use forma_core::export::material_writes_texture;
use forma_core::math::Vec3;
use forma_core::mesh::PolyMesh;
use serde_json::{json, Value};
use std::collections::HashMap;

const ARRAY_BUFFER: u32 = 34962;
const ELEMENT_ARRAY_BUFFER: u32 = 34963;
const F32: u32 = 5126;
const U16: u32 = 5123;
const U32: u32 = 5125;

fn triplanar_uv(p: Vec3, n: Vec3) -> [f32; 2] {
    let (ax, ay, az) = (n.x.abs(), n.y.abs(), n.z.abs());
    if az >= ax && az >= ay {
        [p.x as f32, p.y as f32]
    } else if ax >= ay {
        [p.y as f32, p.z as f32]
    } else {
        [p.x as f32, p.z as f32]
    }
}

struct Buf {
    bin: Vec<u8>,
    views: Vec<Value>,
    accs: Vec<Value>,
}

impl Buf {
    fn view(&mut self, bytes: &[u8], target: Option<u32>) -> usize {
        while !self.bin.len().is_multiple_of(4) {
            self.bin.push(0);
        }
        let mut v = json!({"buffer": 0, "byteOffset": self.bin.len(), "byteLength": bytes.len()});
        if let Some(t) = target {
            v["target"] = json!(t);
        }
        self.bin.extend_from_slice(bytes);
        self.views.push(v);
        self.views.len() - 1
    }

    fn acc(&mut self, view: usize, comp: u32, count: usize, ty: &str, minmax: Option<(Vec<f64>, Vec<f64>)>) -> usize {
        let mut a = json!({"bufferView": view, "componentType": comp, "count": count, "type": ty});
        if let Some((mn, mx)) = minmax {
            a["min"] = json!(mn);
            a["max"] = json!(mx);
        }
        self.accs.push(a);
        self.accs.len() - 1
    }
}

fn f32_bytes(vals: impl Iterator<Item = f32>) -> Vec<u8> {
    let mut out = Vec::new();
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Component-wise min/max of an f32 stream with `n` components per element.
fn min_max(data: &[f32], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut mn = vec![f64::INFINITY; n];
    let mut mx = vec![f64::NEG_INFINITY; n];
    for chunk in data.chunks(n) {
        for (k, &v) in chunk.iter().enumerate() {
            mn[k] = mn[k].min(v as f64);
            mx[k] = mx[k].max(v as f64);
        }
    }
    (mn, mx)
}

/// A skeleton with its skin weights and animation clips, borrowed for export.
#[derive(Clone, Copy)]
pub struct RigRef<'a> {
    pub skel: &'a Skeleton,
    pub weights: &'a SkinWeights,
    pub clips: &'a [Clip],
}

/// One named mesh of a scene export: static (`rig: None`) or skinned.
#[derive(Clone, Copy)]
pub struct ScenePart<'a> {
    pub name: &'a str,
    pub mesh: &'a PolyMesh,
    pub rig: Option<RigRef<'a>>,
}

/// Serialize `mesh` skinned to `skel` with `weights`, plus `clips`, as binary glTF.
/// `yup` converts Z-up to glTF's Y-up exactly like `forma_core::export::write_glb_bytes`
/// (`(x, y, z) -> (x, z, -y)`). Output is deterministic.
pub fn write_skinned_glb(
    mesh: &PolyMesh,
    skel: &Skeleton,
    weights: &SkinWeights,
    clips: &[Clip],
    yup: bool,
) -> Result<Vec<u8>, String> {
    write_skinned_glb_named(mesh, skel, weights, clips, yup, "forma_mesh")
}

/// Like [`write_skinned_glb`], naming the mesh node and mesh `name` (the Forma part name). `TEXCOORD_0`
/// is written only when the mesh carries UVs (after `unwrap()`); otherwise it would be unused data.
pub fn write_skinned_glb_named(
    mesh: &PolyMesh,
    skel: &Skeleton,
    weights: &SkinWeights,
    clips: &[Clip],
    yup: bool,
    name: &str,
) -> Result<Vec<u8>, String> {
    let name = if name.is_empty() { "forma_mesh" } else { name };
    write_scene_skinned_glb(&[ScenePart { name, mesh, rig: Some(RigRef { skel, weights, clips }) }], yup)
}

fn validate_rig(mesh: &PolyMesh, rig: &RigRef) -> Result<(), String> {
    rig.skel.validate()?;
    let nb = rig.skel.bones.len();
    if nb == 0 {
        return Err("cannot export a skin with an empty skeleton".into());
    }
    if nb > u16::MAX as usize {
        return Err("too many bones for 16-bit joint indices".into());
    }
    let nv = mesh.verts.len();
    if rig.weights.joints.len() != nv || rig.weights.weights.len() != nv {
        return Err(format!(
            "skin weights cover {} vertices but the mesh has {nv}",
            rig.weights.joints.len()
        ));
    }
    for (vi, (j, w)) in rig.weights.joints.iter().zip(&rig.weights.weights).enumerate() {
        if j.iter().any(|&x| x as usize >= nb) {
            return Err(format!("vertex {vi} references a joint outside the skeleton"));
        }
        let s: f64 = w.iter().map(|&x| x as f64).sum();
        if (s - 1.0).abs() > 1e-4 {
            return Err(format!("vertex {vi} weights sum to {s}, expected 1"));
        }
    }
    Ok(())
}

/// Export several meshes into one glTF scene: each part with a `rig` gets its own joint hierarchy,
/// skin and animations; parts without one are written as plain static meshes. Static parts with no
/// geometry are skipped, a rigged part with none is an error. With a single rigged part the output
/// is the same as [`write_skinned_glb_named`]. When more than one part is rigged, clip names are
/// prefixed with the part name (`dragon/walk`) so they stay distinguishable.
pub fn write_scene_skinned_glb(parts: &[ScenePart], yup: bool) -> Result<Vec<u8>, String> {
    if parts.is_empty() {
        return Err("cannot export empty scene to GLB".into());
    }
    let multi = parts.len() > 1;
    let multi_rig = parts.iter().filter(|p| p.rig.is_some()).count() > 1;
    for p in parts {
        if let Some(rig) = &p.rig {
            validate_rig(p.mesh, rig).map_err(|e| if multi { format!("part '{}': {e}", p.name) } else { e })?;
        }
    }

    let conv = |p: Vec3| -> [f32; 3] {
        if yup {
            [p.x as f32, p.z as f32, (-p.y) as f32]
        } else {
            p.to_f32_array()
        }
    };
    let conv_v = |p: Vec3| -> Vec3 {
        if yup {
            Vec3::new(p.x, p.z, -p.y)
        } else {
            p
        }
    };
    let conv_q = |q: Quat| -> [f32; 4] {
        let v = conv_v(Vec3::new(q.x, q.y, q.z));
        Quat::new(v.x, v.y, v.z, q.w).normalized().to_f32_array()
    };

    let mut b = Buf { bin: Vec::new(), views: Vec::new(), accs: Vec::new() };
    let mut nodes: Vec<Value> = Vec::new();
    let mut gl_meshes: Vec<Value> = Vec::new();
    let mut skins: Vec<Value> = Vec::new();
    let mut materials: Vec<Value> = Vec::new();
    let mut images: Vec<Value> = Vec::new();
    let mut textures: Vec<Value> = Vec::new();
    let mut image_map: HashMap<usize, usize> = HashMap::new(); // Arc<image bytes> ptr -> texture index
    let mut scene_nodes: Vec<usize> = Vec::new();
    // (index into `parts`, index of the part's first joint node) for every rigged part.
    let mut rigged: Vec<(usize, usize)> = Vec::new();

    for (pi, part) in parts.iter().enumerate() {
        let mesh = part.mesh;
        let name = if part.name.is_empty() { "forma_mesh" } else { part.name };
        let weights = part.rig.as_ref().map(|r| r.weights);

        // ---- vertices (one output vertex per distinct (source vertex, normal, uv)) ----
        let has_mats = !mesh.materials.is_empty();
        let has_uvs = mesh.faces.iter().any(|f| f.uvs.len() == f.verts.len());
        let num_groups = if has_mats { mesh.materials.len() } else { 1 };
        let corner_normals = mesh.compute_corner_normals();
        let mut positions: Vec<f32> = Vec::new();
        let mut normals: Vec<f32> = Vec::new();
        let mut uvs: Vec<f32> = Vec::new();
        let mut joints: Vec<u16> = Vec::new();
        let mut wts: Vec<f32> = Vec::new();
        let mut count = 0u32;
        let mut cache: HashMap<(usize, [i32; 3], [i32; 2]), u32> = HashMap::new();
        let mut groups: Vec<Vec<u32>> = vec![Vec::new(); num_groups];
        let mut group_has_uv: Vec<bool> = vec![false; num_groups];

        for (fi, f) in mesh.faces.iter().enumerate() {
            let raw_n = mesh.face_normal(fi);
            let gid = if has_mats { (f.mat_id as usize).min(num_groups - 1) } else { 0 };
            let has_face_uvs = f.uvs.len() == f.verts.len();
            group_has_uv[gid] |= has_face_uvs;
            let cn = &corner_normals[fi];
            for tri in mesh.triangulate_face_corners(fi) {
                for ci in tri {
                    let vi = f.verts[ci];
                    let v = mesh.verts[vi];
                    let n = conv(cn[ci]);
                    let uv = if has_face_uvs {
                        f.uvs[ci]
                    } else if has_uvs {
                        triplanar_uv(v, raw_n)
                    } else {
                        [0.0, 0.0]
                    };
                    let key = (
                        vi,
                        [(n[0] * 1e4).round() as i32, (n[1] * 1e4).round() as i32, (n[2] * 1e4).round() as i32],
                        [(uv[0] * 1e5).round() as i32, (uv[1] * 1e5).round() as i32],
                    );
                    let idx = *cache.entry(key).or_insert_with(|| {
                        positions.extend_from_slice(&conv(v));
                        normals.extend_from_slice(&n);
                        if has_uvs {
                            uvs.extend_from_slice(&uv);
                        }
                        if let Some(w) = weights {
                            joints.extend_from_slice(&w.joints[vi]);
                            wts.extend_from_slice(&w.weights[vi]);
                        }
                        count += 1;
                        count - 1
                    });
                    groups[gid].push(idx);
                }
            }
        }
        if count == 0 {
            if part.rig.is_some() {
                return Err(if multi {
                    format!("part '{}': cannot export empty mesh to GLB", part.name)
                } else {
                    "cannot export empty mesh to GLB".into()
                });
            }
            continue;
        }

        let pos_view = b.view(&f32_bytes(positions.iter().copied()), Some(ARRAY_BUFFER));
        let pos_acc = b.acc(pos_view, F32, count as usize, "VEC3", Some(min_max(&positions, 3)));
        let nrm_view = b.view(&f32_bytes(normals.iter().copied()), Some(ARRAY_BUFFER));
        let nrm_acc = b.acc(nrm_view, F32, count as usize, "VEC3", None);
        let uv_acc = if has_uvs {
            let uv_view = b.view(&f32_bytes(uvs.iter().copied()), Some(ARRAY_BUFFER));
            Some(b.acc(uv_view, F32, count as usize, "VEC2", None))
        } else {
            None
        };
        let skin_attrs = if weights.is_some() {
            let mut jb = Vec::with_capacity(joints.len() * 2);
            for j in &joints {
                jb.extend_from_slice(&j.to_le_bytes());
            }
            let j_view = b.view(&jb, Some(ARRAY_BUFFER));
            let j_acc = b.acc(j_view, U16, count as usize, "VEC4", None);
            let w_view = b.view(&f32_bytes(wts.iter().copied()), Some(ARRAY_BUFFER));
            let w_acc = b.acc(w_view, F32, count as usize, "VEC4", None);
            Some((j_acc, w_acc))
        } else {
            None
        };

        let mat_base = materials.len();
        if has_mats {
            for (gid, m) in mesh.materials.iter().enumerate() {
                let mut mj = json!({
                    "name": m.name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": m.color,
                        "metallicFactor": m.metallic,
                        "roughnessFactor": m.roughness
                    }
                });
                // Embedded base-color image, only for a material that has triangles and UVs.
                if let Some(tex) = &m.texture {
                    let used = groups.get(gid).is_some_and(|g| !g.is_empty());
                    if used && material_writes_texture(m, group_has_uv[gid]) {
                        let ptr = std::sync::Arc::as_ptr(&tex.data) as usize;
                        let ti = *image_map.entry(ptr).or_insert_with(|| {
                            let view = b.view(&tex.data, None);
                            images.push(json!({"bufferView": view, "mimeType": tex.mime}));
                            textures.push(json!({"sampler": 0, "source": images.len() - 1}));
                            textures.len() - 1
                        });
                        mj["pbrMetallicRoughness"]["baseColorTexture"] = json!({"index": ti});
                    }
                }
                materials.push(mj);
            }
        }

        let mut prims = Vec::new();
        for (gid, idxs) in groups.iter().enumerate() {
            if idxs.is_empty() {
                continue;
            }
            let mut ib = Vec::with_capacity(idxs.len() * 4);
            for i in idxs {
                ib.extend_from_slice(&i.to_le_bytes());
            }
            let v = b.view(&ib, Some(ELEMENT_ARRAY_BUFFER));
            let a = b.acc(v, U32, idxs.len(), "SCALAR", None);
            let mut p = json!({
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc},
                "indices": a,
                "mode": 4
            });
            if let Some((j_acc, w_acc)) = skin_attrs {
                p["attributes"]["JOINTS_0"] = json!(j_acc);
                p["attributes"]["WEIGHTS_0"] = json!(w_acc);
            }
            if let Some(uv) = uv_acc {
                p["attributes"]["TEXCOORD_0"] = json!(uv);
            }
            if has_mats {
                p["material"] = json!(mat_base + gid);
            }
            prims.push(p);
        }
        gl_meshes.push(json!({"name": name, "primitives": prims}));
        let mesh_idx = gl_meshes.len() - 1;

        let Some(rig) = &part.rig else {
            scene_nodes.push(nodes.len());
            nodes.push(json!({"name": name, "mesh": mesh_idx}));
            continue;
        };

        // ---- joints, skin ----
        let skel = rig.skel;
        let nb = skel.bones.len();
        let base = nodes.len();
        for (i, bone) in skel.bones.iter().enumerate() {
            let local = match bone.parent {
                Some(p) => bone.head - skel.bones[p].head,
                None => bone.head,
            };
            let t = conv(local);
            let tail_local = conv_v(bone.tail - bone.head);
            let mut node = json!({
                "name": bone.name,
                "translation": [t[0], t[1], t[2]],
                "extras": {"tail": [tail_local.x as f32, tail_local.y as f32, tail_local.z as f32]},
            });
            let kids: Vec<usize> = skel.children(i).iter().map(|&k| base + k).collect();
            if !kids.is_empty() {
                node["children"] = json!(kids);
            }
            nodes.push(node);
        }
        scene_nodes.push(nodes.len());
        nodes.push(json!({"name": name, "mesh": mesh_idx, "skin": skins.len()}));

        let mut ibm = Vec::with_capacity(nb * 16);
        for bone in &skel.bones {
            let h = conv(bone.head);
            let m: [f32; 16] = [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -h[0], -h[1], -h[2], 1.0,
            ];
            ibm.extend_from_slice(&m);
        }
        let ibm_view = b.view(&f32_bytes(ibm.iter().copied()), None);
        let ibm_acc = b.acc(ibm_view, F32, nb, "MAT4", None);
        let roots = skel.roots();
        let mut skin = json!({"name": "skeleton", "joints": (base..base + nb).collect::<Vec<_>>(), "inverseBindMatrices": ibm_acc});
        if roots.len() == 1 {
            skin["skeleton"] = json!(base + roots[0]);
        }
        scene_nodes.extend(roots.iter().map(|&r| base + r));
        skins.push(skin);
        rigged.push((pi, base));
    }
    if nodes.is_empty() {
        return Err("scene had no non-empty meshes to export".into());
    }

    // ---- animations ----
    let mut animations: Vec<Value> = Vec::new();
    for &(pi, base) in &rigged {
        let part = &parts[pi];
        let rig = part.rig.as_ref().expect("rigged part");
        let skel = rig.skel;
        for clip in rig.clips {
            let mut samplers: Vec<Value> = Vec::new();
            let mut channels: Vec<Value> = Vec::new();
            let mut time_cache: HashMap<Vec<u32>, usize> = HashMap::new();
            let mut time_acc = |b: &mut Buf, times: &[f32]| -> usize {
                let key: Vec<u32> = times.iter().map(|t| t.to_bits()).collect();
                if let Some(&a) = time_cache.get(&key) {
                    return a;
                }
                let v = b.view(&f32_bytes(times.iter().copied()), None);
                let a = b.acc(v, F32, times.len(), "SCALAR", Some(min_max(times, 1)));
                time_cache.insert(key, a);
                a
            };
            for tr in &clip.tracks {
                let Some(node) = skel.index_of(&tr.bone) else { continue };
                if tr.keys.is_empty() {
                    continue;
                }
                if tr.keys.windows(2).any(|w| w[1].0 <= w[0].0) {
                    return Err(format!("clip '{}' track '{}': key times must strictly increase", clip.name, tr.bone));
                }
                let times: Vec<f32> = tr.keys.iter().map(|k| k.0 as f32).collect();
                let input = time_acc(&mut b, &times);
                let mut vals = Vec::with_capacity(tr.keys.len() * 4);
                for k in &tr.keys {
                    vals.extend_from_slice(&conv_q(k.1));
                }
                let ov = b.view(&f32_bytes(vals.iter().copied()), None);
                let output = b.acc(ov, F32, tr.keys.len(), "VEC4", None);
                samplers.push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
                channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": base + node, "path": "rotation"}}));
            }
            if let Some(rt) = &clip.root_translation {
                if !rt.is_empty() && rt.windows(2).all(|w| w[1].0 > w[0].0) {
                    let head0 = skel.bones[0].head;
                    let times: Vec<f32> = rt.iter().map(|k| k.0 as f32).collect();
                    let input = time_acc(&mut b, &times);
                    let mut vals = Vec::with_capacity(rt.len() * 3);
                    for k in rt {
                        vals.extend_from_slice(&conv(head0 + k.1));
                    }
                    let ov = b.view(&f32_bytes(vals.iter().copied()), None);
                    let output = b.acc(ov, F32, rt.len(), "VEC3", None);
                    samplers.push(json!({"input": input, "output": output, "interpolation": "LINEAR"}));
                    channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": base, "path": "translation"}}));
                } else if !rt.is_empty() {
                    return Err(format!("clip '{}': root translation key times must strictly increase", clip.name));
                }
            }
            if channels.is_empty() {
                continue;
            }
            let anim_name = if multi_rig { format!("{}/{}", part.name, clip.name) } else { clip.name.clone() };
            animations.push(json!({"name": anim_name, "samplers": samplers, "channels": channels}));
        }
    }

    while !b.bin.len().is_multiple_of(4) {
        b.bin.push(0);
    }

    let mut root = json!({
        "asset": {"version": "2.0", "generator": "forma-rig 0.4", "extras": {"forma_yup": yup}},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": gl_meshes,
        "buffers": [{"byteLength": b.bin.len()}],
        "bufferViews": b.views,
        "accessors": b.accs,
    });
    if !skins.is_empty() {
        root["skins"] = json!(skins);
    }
    if !images.is_empty() {
        root["images"] = json!(images);
        root["samplers"] = json!([{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]);
        root["textures"] = json!(textures);
    }
    if !materials.is_empty() {
        root["materials"] = json!(materials);
    }
    if !animations.is_empty() {
        root["animations"] = json!(animations);
    }

    let mut json_bytes = serde_json::to_vec(&root).map_err(|e| e.to_string())?;
    while !json_bytes.len().is_multiple_of(4) {
        json_bytes.push(b' ');
    }
    let total = 12 + 8 + json_bytes.len() + 8 + b.bin.len();
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&0x4654_6C67u32.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(b.bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&b.bin);
    Ok(out)
}
