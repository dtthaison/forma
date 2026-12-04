//! forma-lang: Dual notation parsers/evaluators for empirical LLM ablation.
//!
//! - Candidate A (`pipeline` / Forma-Pipe): In-distribution declarative/pipeline dialect
//!   (`name = prim(...) | op(...)`) with named keyword arguments and semantic selectors.
//! - Candidate B (`compact` / Forma-DSL): Compact EBNF-specified positional line-oriented DSL
//!   (`box f 4 2 .4` / `sub f cyl .5 1 @ ...`).

pub mod compact;
pub mod pipeline;
pub mod rigging;

use forma_core::{Observation, Scene};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    Pipe,
    Compact,
}

impl Dialect {
    pub fn parse_name(s: &str) -> Result<Self, String> {
        match s.to_lowercase().as_str() {
            "pipe" | "forma-pipe" | "a" | "default" => Ok(Self::Pipe),
            "compact" | "dsl" | "forma-dsl" | "b" => Ok(Self::Compact),
            _ => Err(format!("unknown dialect '{s}' (use 'pipe' or 'compact')")),
        }
    }
}

/// Evaluate a script in the chosen dialect against a Scene, returning a compact Observation.
/// On any error, the Scene is automatically rolled back to its pre-eval state (transactional!).
pub fn eval_script(scene: &mut Scene, dialect: Dialect, src: &str) -> Result<Observation, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let t0 = Instant::now();
    let prev = {
        let mut map = BTreeMap::new();
        for name in scene.part_names() {
            if let Ok(m) = scene.get_part(&name) {
                map.insert(name, forma_core::MeshInvariants::compute(m));
            }
        }
        map
    };
    scene.take_notes();
    scene.take_warnings();
    scene.push_undo();
    let res = match dialect {
        Dialect::Pipe => pipeline::eval_pipe(scene, src),
        Dialect::Compact => compact::eval_compact(scene, src),
    };
    match res {
        Ok(()) => {
            #[cfg(not(target_arch = "wasm32"))]
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let ms = 0.0;
            Ok(scene.observe(ms, Some(&prev)))
        }
        Err(err) => {
            let _ = scene.undo();
            Err(err)
        }
    }
}

/// Formal GBNF grammar for zero-syntax-error constrained decoding (llama.cpp / XGrammar / vLLM).
pub const SPEC_PIPE_GBNF: &str = include_str!("../../../grammar/forma_pipe.gbnf");

/// Concise system prompt spec for Candidate A (Forma-Pipe), ~355 o200k tokens.
/// Keeps core MCP schema strictly <800 tokens; advanced Tier-1 domains load on-demand via `spec_topic`.
pub const SPEC_PIPE: &str = r#"Forma-Pipe (Z-up meters, watertight 3D):
`name = expr | op | op` (multi-line `|`, math `+ - * / sqrt sin cos pi`, last assigned part exports).
Primitives (`at=(x,y,z)` or `[(x,y,z),...]`; `z0=Z` sets bottom):
- `box(sx,sy,sz, at=, z0=)` | `cyl(r,h, segs=32, axis=z, at=, z0=)` 
- `cone(r0,r1,h)` | `sphere(r)` | `torus(R,r)` | `revolve([(r,z),...], segs=32)` 
- `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | `tube([(x,y,z),...], r=0.08)`
- `extrude2d([(x,y),...], z0, z1, holes=)` | `pipe(ro,ri,h)` | `loft([(z,[(x,y),...]),...])` | `thread(r0,r1,pitch,turns)`
Ops (`|` or `op(m,...)`; `add`/`cut` take `at=(x,y,z)` or `[...]`):
- `add(b, at=)` | `cut(b, at=)` | `intersect(b)` | `mirror(x|y|z)` | `array(n,step)` | `radial(n,r=,axis=z)` | `shell(t, open_top=true)` | `subsurf(levels=1, crease=false)`
- `bevel(edges, w, segs=1)` (vertical|top_rim|bottom_rim|outer_rim|sharp|all) | `extrude(faces, d)` | `inset(faces, amt, depth=0)`
- `move(x,y,z)` | `rot(rx,ry,rz)` | `scale(sx,sy,sz)` | `align(x|y|z, min|center|max, val)` | `on(base)` | `align_z0(z)`
- `mat(name, color=(r,g,b), metallic=0.1, roughness=0.5)` | `color(r,g,b)` | `clearance(a,b)` | `section(p,z)`
Organic (SDF, smooth watertight creatures): `ball(r)` `ellipsoid(rx,ry,rz)` `capsule(a,b,r)` `rcone(a,b,ra,rb)` `rbox(w,d,h,round)` `limb(pts|bezier,r0,r1)` `slab(pts2d,thickness,round)` (+`at=` `rot=` `color=(r,g,b)`) | paint: `| paint((r,g,b))`
- `blend(o,k=0.1)` | `carve(o,k=0.05)` | `overlap(o,k)` | `mirror(x)` | `move`/`rot`/`scale` (uniform) | `mesh(voxel=0)`
Rig (last): `| rig("dragon"|"biped"|"quadruped") | anim("all")` -> skinned .glb.
More: `inspect(topic="deform|curves|uv|remesh|scene|organic|rig")`"#;

/// Progressive on-demand Tier-1 domain specs (paid 0 tokens unless requested!).
pub fn spec_topic(topic: &str) -> Result<&'static str, String> {
    match topic.trim().to_lowercase().as_str() {
        "deform" => Ok(
            "Forma-Pipe // Deform & Solidify:\n\
             - `solidify(t, offset=-1.0, open_top=false)` — true vertex-normal offset shell (safe on concave/curved shapes)\n\
             - `deform(\"bend\"|\"twist\"|\"taper\", axis=x|y|z, angle=45, factor=0.5, subdivs=0)` — auto-subdivides & deforms\n\
             - `deform(\"curve\", path=[(x,y,z),...], axis=x|y|z)` — parallel-transport curve warp (accepts `bezier()`/`nurbs()`)\n\
             - `deform(\"lattice\", corners=[8 Vec3 points])` — trilinear 3D FFD cage"
        ),
        "curves" => Ok(
            "Forma-Pipe // Curves & Sketch Holes:\n\
             - `bezier([(x,y,z),...], segs=24)` -> returns 3D path list for `tube()`, `sweep()`, `deform(\"curve\")`\n\
             - `nurbs([(x,y,z),...], degree=3, segs=32, weights=)` -> clamped Cox-de Boor NURBS 3D path\n\
             - `extrude2d(outer, z0, z1, holes=[[(x,y),...], ...])` -> watertight extrusion with inner holes (no booleans)\n\
             - `sweep(profile2d, path3d, scale_end=1.0, twist=0.0, closed=false)` -> tapered/twisted 3D rail sweep"
        ),
        "uv" | "normals" => Ok(
            "Forma-Pipe // Smooth Normals & LSCM UVs:\n\
             - `smooth(angle=35, weighted=true)` / `flat()` — auto-smooth & area/angle-weighted normals in GLB\n\
             - `unwrap(angle=45, margin=0.01)` — pure-Rust LSCM conformal UV unwrap + MaxRects atlas pack into [0,1]^2\n\
             - `decimate(ratio=0.5, faces=)` — Link-Condition QEM LOD reduction keeping WT=ok NM=0"
        ),
        "remesh" => Ok(
            "Forma-Pipe // Remesh, Bisect & Import:\n\
             - `remesh(voxel_size=0.08)` — pure-Rust Surface Nets voxel remesh (heals dirty/multi-shell meshes to watertight)\n\
             - `bisect(normal=(0,0,1), offset=0.0, clear_inner=false)` — exact watertight half-space plane cut + planar cap\n\
             - `load(\"path.glb|obj|stl\")` — import external 3D asset (or uploaded key in forma-server)"
        ),
        "scene" => Ok(
            "Forma-Pipe // Multi-Object glTF Scene Graph:\n\
             - Pass `scene: true` to MCP `export` or `--scene` to `forma eval --out scene.glb` to export all named parts as separate glTF 2.0 nodes with shared Arc<PolyMesh> instancing."
        ),
        "rig" | "rigging" | "anim" | "animation" => Ok(
            "Forma-Pipe // Rigging & animation (skinned, animated .glb):\n\
             - `part | rig(\"dragon\"|\"biped\"|\"quadruped\", tail_tip=(x,y,z), head=, hips=, wing_tip_l=, wing_tip_r=, hand_l=, hand_r=, foot_l=, foot_r=)` fits a skeleton preset to the mesh and computes skin weights (landmarks are optional: omit them and they are detected; give `tail_tip` for a curled tail). An SDF is meshed first. `rig(\"custom\")` + `| bone(name, head=(x,y,z), tail=(x,y,z), parent=\"name\")` builds your own skeleton (parents first)\n\
             - `| anim(\"idle\"|\"walk\"|\"wing_flap\"|\"tail_sway\"|\"look_around\"|\"jump\"|\"ear_wiggle\"|\"all\", amplitude=1.0, name=\"..\")` adds procedural clips (repeatable; needs `rig` before it; `name=` renames a single clip). `\"all\"` adds every clip the preset supports (about 6 for a dragon; `ear_wiggle` and the ear motion in the other clips need optional bones `ear_1.L`/`ear_2.L`/`ear_1.R`/`ear_2.R`, `ear_2` a child of `ear_1`, `ear_1` a child of `head`).\n\
             - Order: rig/anim go LAST. Any other mesh op after `rig` (decimate, smooth, move, mat, ...) drops the rig with a warning, and re-assigning the part clears it. Use `| decimate(faces=6000) | smooth(40)` first for a light mesh\n\
             - Export: `.glb` of a rigged part (`forma eval --out x.glb`, MCP `export`) is skinned+animated with materials; `.stl/.obj/.3mf` stay static. A multi-part `--scene` export is static unless the scene is just the one rigged part\n\
             - Preview: CLI `forma render --pose walk@25% --out p.png` (or `--anim-sheet walk` for a 4-frame strip; no pose in MCP). Convention: Z-up, character faces -Y, `.L` bones on +X; the glb is Y-up and the character faces +Z (glTF front)"
        ),
        "organic" | "sdf" | "character" => Ok(
            "Forma-Pipe // Organic shapes (SDF) for characters & creatures:\n\
             - Shapes (Z-up m, optional `at=(x,y,z)`, `rot=(rx,ry,rz)`): `ball(r)` | `ellipsoid(rx,ry,rz)` | `capsule((x,y,z),(x,y,z),r)` | `rcone(a,b,ra,rb)` (tapered capsule) | `rbox(w,d,h,round)` | `limb(points_or_bezier, r0, r1)` (radius tapers along the polyline) | `slab([(u,v),...], thickness, round=0)` (2D polygon in the local XY plane extruded along Z with rounded edges: wing membranes, fins, ears, frills; give concave notches for scalloped edges, or `carve(ball(..))` them)\n\
             - Colour: any shape takes `color=(r,g,b)` (0..1 or \"#rrggbb\", plus `name=`, `metallic=`, `roughness=`); `sdf | paint((r,g,b))` or `paint(\"name\", color=(..), metallic=, roughness=)` assigns a material to every leaf below it (an outer paint overrides inner ones). At meshing each face gets the material of the leaf that defines the surface there: blend/union -> the nearest operand, carve -> the cutter's material if it has one (eye sockets), else the base's; unpainted leaves use the default material when others are painted. Materials survive smooth, decimate (colour seams are pinned) and .glb/.obj/.3mf export (one glTF primitive per material)\n\
             - Combine: `a | blend(b, k=0.1)` smooth union | `carve(b, k=0.05)` smooth subtract (eyes, nostrils) | `overlap(b, k)` smooth intersect; `blend(a, b, k=)` also works\n\
             - Place: `move(x,y,z)` | `rot(rx,ry,rz)` | `scale(s)` uniform | `mirror(x)` keeps the x>=0 half and reflects it (build one side only)\n\
             - `mesh(voxel=0)` -> watertight quad mesh (default voxel = size/64; 0.005-0.01 for fine detail, grid capped at ~150 cells); an SDF assigned to a name that is never used again becomes a part automatically, and any mesh op (decimate, mat, smooth, cut...) meshes it first\n\
             - Tips: k about 0.05-0.3 of the part size; finish with `| mesh(voxel=0.01) | decimate(0.5) | align_z0()` for a game-ready, ground-sitting mesh; for a ~4k-triangle game asset use `| mesh(voxel=0.008) | decimate(faces=4000) | smooth(40)` (watertight, NM=0, colours kept); keep thin slabs >= 2-3 voxels thick"
        ),
        other => Err(format!("unknown spec topic '{other}' (valid: deform, curves, uv, remesh, scene, organic, rig)")),
    }
}

/// Concise system prompt spec + EBNF for Candidate B (Forma-DSL), ~330 o200k tokens.
pub const SPEC_COMPACT: &str = r#"Forma-DSL (Z-up meters, watertight 3D line DSL; last modified part exports):
EBNF:
  stmt := 'new' ID prim | ('add'|'sub'|'int') ID (ID|prim) ['@' x y z (',' x y z)*] | mod | tx
  prim := 'box' sx sy sz [opts] | 'cyl' r h [segs] [ax] [opts] | 'cone' r0 r1 h [segs] [ax] [opts]
        | 'sph' r [opts] | 'tor' R r [opts] | 'rev' segs r0,z0 r1,z1 ...
        | 'arc' cx cy cz rx rz a0 a1 r [segs] | 'tube' r x0,y0,z0 ... | 'ext2' z0 z1 x0,y0 ...
  opts := ('@' x y z | 'z0' z | 'ax' x|y|z | 'rot' rx ry rz)*
  mod  := 'bev' ID vertical|top_rim|bottom_rim|outer_rim|sharp|all w [segs]
        | 'shl' ID t [open|closed] | 'ext' ID top|bottom|sides d | 'ins' ID top|bottom a [d]
        | 'subdiv' ID n | 'mov'|'rot'|'scl' ID a b c | 'z0' ID z | 'mir' ID x|y|z
  tx   := 'ckpt' ID | 'rb' ID | 'undo'
Notes: centered unless `@ x y z` or `z0 z`. `cyl` 6 segs vertices at k*60deg. `rev` auto-closes to r=0. `arc` is XZ ellipse (deg)."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_issue_2_unknown_kwargs_and_clamp_warnings() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        // Unknown kwarg rejected
        let err = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, foo=3)").unwrap_err();
        assert!(err.contains("unknown keyword argument 'foo'"), "err={err}");

        // Typo triggers "did you mean" suggestion
        let err2 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1, widht=2)").unwrap_err();
        assert!(err2.contains("did you mean 'width'"), "err2={err2}");

        let err3 = eval_script(&mut s, Dialect::Pipe, "p = box(1, 1, 1) | bevel(vertical, 0.1, wdth=0.2)").unwrap_err();
        assert!(err3.contains("did you mean 'width'"), "err3={err3}");

        // Clamped segs emits WARN without failing valid geometry
        let obs = eval_script(
            &mut s,
            Dialect::Pipe,
            "p = loft([(0, [(-1,-1),(1,-1),(1,1),(-1,1)]), (2, [(-0.5,-0.5),(0.5,-0.5),(0.5,0.5),(-0.5,0.5)])], segs=200)",
        )
        .unwrap();
        assert!(obs.ok);
        assert!(
            obs.warnings.iter().any(|w| w.contains("loft: segs=200 clamped to 128")),
            "expected clamp warning, got {:?}",
            obs.warnings
        );
        assert!(obs.text.contains("WARN:"));
    }
}
