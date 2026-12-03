---
name: forma
description: Create, modify, inspect, render, and export watertight 3D polyhedral models in milliseconds using Forma (a ~1.7 MB native / ~0.8 MB WASM pure-Rust headless 3D modeling engine). Use whenever a task involves 3D mesh/CAD generation, mechanical parts, enclosures, brackets, threads, lofts, pipes, booleans, .glb/faceted .step/.3mf/.stl/.obj/.blend export, 4-view .png studio previews, or dimensioned .svg engineering blueprints.
---

# Forma — Headless 3D Modeling Skill

Forma is a lightweight pure-Rust headless 3D modeling engine (~1.7 MB native / ~0.8 MB WASM) built for AI agents. It evaluates a compact declarative pipe language (`Forma-Pipe`) into strict, watertight polyhedral solid geometry in ~5–17 ms with zero GPU required.

## 1. Choose Your Interface

### Option A — MCP Server (preferred for iterative modeling)
Connect `forma-mcp` (native binary) or `npx -y -p forma-3d forma-3d-mcp` (zero-install WASM via npm):
```json
{
  "mcpServers": {
    "forma": {
      "command": "npx",
      "args": ["-y", "-p", "forma-3d", "forma-3d-mcp"]
    }
  }
}
```
Exposed tools (4 tools, 789 `o200k` tokens total):
- `eval` — Run transactional `Forma-Pipe` code (`strict: true` auto-rolls back any non-manifold result) and return a ~100-token spatial diff (`WT`, `NM`, `g`, `vol`, `bbox`, `size`, tags).
- `inspect` — Read current scene invariants and bounding boxes without mutating state.
- `tx` — Instant copy-on-write state control: `checkpoint`, `rollback`, `undo`, `reset`.
- `export` — Export to `.glb`, `.step`, `.3mf`, `.stl`, `.obj`, `.svg`, `.png` (4-view studio), or `.blend` (via optional Blender bridge).

### Option B — CLI (single-shot Unix pipes)
Use either the compiled native binary (`forma`) or the cross-platform npm CLI (`npx -y forma-3d`):
```bash
forma spec                                       # Print ~355-token language reference
forma spec --gbnf                                # Print GBNF grammar for constrained decoding
forma eval --strict \
  --out part.glb \
  --render preview.png \
  --draw blueprint.svg <<'EOF'
...Forma-Pipe script...
EOF
```

---

## 2. Standard 5-Step Modeling Workflow

1. **Plan coordinates (Z-up, meters).** Primitives are centered at `(0, 0, 0)` unless placed with `at=(x,y,z)` or `z0=Z` (sets bottom Z; if both `at=` and `z0=` are given, `z0=` overrides the Z coordinate after `at=` positions X/Y).
2. **Checkpoint before risky ops (MCP).** Call `tx(action="checkpoint", tag="base")` before complex cuts/bevels so you can roll back in O(1).
3. **Write declarative `Forma-Pipe`.** Chain operations with `|`. Intermediate named parts still appear in the spatial diff (`parts=N`), while the **last assigned variable** is exported by default (or pass `part` in MCP `export` to pick a specific part).
4. **Always evaluate with `--strict` / `strict: true`.** Verify the returned spatial diff reports `WT=ok` and `NM=0`, plus exact `bbox` / `size` / `section` / `clearance`.
5. **Visually inspect & export.** Render a 4-view `.png` (`--render preview.png`) to confirm proportions visually, then export `.glb` (PBR + triplanar UVs), `.step`, `.3mf`, `.stl`, `.obj`, `.blend` (native CLI with Blender installed), or `.svg` blueprint (`--draw blueprint.svg`).

---

## 3. Forma-Pipe Language Reference

- **Syntax:** `name = expr | op | op` (multi-line `|` supported; math `+ - * / sqrt sin cos asin acos abs pi`).
- **Common primitive kwargs:** `at=(x,y,z)` or `at=[(x,y,z), ...]` (batch), `z0=Z`, `rot=(rx,ry,rz)`.

### Primitives
| Primitive | Notes |
|---|---|
| `box(sx, sy, sz, at=, z0=)` | Axis-aligned box |
| `cyl(r, h, segs=32, axis=x\|y\|z, at=, z0=)` | Cylinder (`axis=x`, `y`, or `z` unquoted, default `z`; `segs=6` gives hex vertices at `k*60°`) |
| `cone(r0, r1, h)` | Frustum / cone |
| `sphere(r)` | UV sphere |
| `torus(R, r)` | Major radius `R`, tube radius `r` |
| `pipe(ro, ri, h)` | Hollow cylindrical tube |
| `extrude2d([(x,y), ...], z0, z1)` | Extrude closed 2D polygon |
| `revolve([(r,z), ...], segs=32)` | Lathe profile around Z (auto-closes at `r=0`) |
| `loft([(z, [(x,y), ...]), ...], segs=24)` | Multi-section smooth loft (`segs` 8..128; warns if clamped) |
| `thread(r0, r1, pitch, turns)` | Watertight helical screw thread |
| `arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)` | Curved handle / arc sweep |
| `tube([(x,y,z), ...], r=0.08)` | Polyline pipe sweep |
| `text3d("TEXT", height=0.3, depth=0.08)` | Watertight 3D extruded vector text |
| `load("path.glb\|obj\|stl")` | Import existing `.glb`, `.obj`, or `.stl` mesh (or uploaded asset key in `forma-server`) |

### Operations & Selectors
- **Booleans:** `add(b, at=)`, `cut(b, at=)`, `intersect(b)` — `at=[...]` runs fast batch CSG.
- **Features:**
  - `bevel(edges, w, segs=1)` — semantic selectors: `vertical`, `top_rim`, `bottom_rim`, `outer_rim`, `sharp`, `all` (never guess integer edge indices).
  - `shell(t, open_top=true)` — hollow solid with wall thickness `t`.
  - `subsurf(levels=1, crease=false)` — Catmull-Clark subdivision (`crease=true` preserves sharp rims).
  - `extrude(faces, d)` | `inset(faces, amt, depth=0)` — face selectors: `top`, `bottom`, `sides`, `all`.
  - `mirror(x|y|z)` | `pattern_linear(n, step=(dx,dy,dz))` / `array(n, step=)` | `pattern_radial(n, r=, axis=z)` / `radial(n, r=, axis=z)` | `decimate(ratio=0.5, faces=)` (QEM LOD reduction preserving watertightness)
- **Transforms & Relational Placement:**
  - `move(x, y, z)` | `rot(rx, ry, rz)` (degrees) | `scale(sx, sy, sz)`
  - `on(base)` (rests cleanly on top of `base`) | `align(x|y|z, min|center|max, val)` | `align_z0(z)`
- **Materials & Spatial Queries:**
  - `mat("name", color=(r,g,b), metallic=0.1, roughness=0.5)` | `color(r,g,b)`
  - `section(part, z)` — returns 2D cross-section loop count & area at plane `Z`.
  - `clearance(a, b)` — returns exact minimum 3D distance between parts `a` and `b`.

---

## 4. Verified Recipes

### Brushed-Steel 5-Hole Mounting Flange
```forma
flange = box(4, 2, 0.4)
  | mat("brushed_steel", color=(0.55, 0.68, 0.85), metallic=0.9, roughness=0.25)
  | cut(cyl(0.5, 1.0))
  | cut(cyl(0.25, 1.0), at=[(-1.4,-0.5,0), (-1.4,0.5,0), (1.4,-0.5,0), (1.4,0.5,0)])
section(flange, 0.0)
```

### Beveled Hollow Enclosure
```forma
enclosure = box(3.0, 2.0, 1.0, z0=0)
  | bevel(vertical, 0.2, segs=3)
  | shell(0.15, open_top=true)
  | mat("anodized_teal", color=(0.18, 0.56, 0.60), metallic=0.7, roughness=0.35)
```

### Helical Threaded Hex Bolt
```forma
head = cyl(0.7, 0.4, segs=6, z0=0)
shank = thread(0.32, 0.42, 0.16, 6) | align_z0(0.38)
bolt = head | add(shank)
  | mat("titanium", color=(0.74, 0.78, 0.84), metallic=0.92, roughness=0.22)
```

### Ceramic Mug (Shell + Arc Handle)
```forma
body = cyl(0.5, 1.0, segs=32, z0=0) | shell(0.08, open_top=true)
handle = arc_tube(center=(0.48, 0, 0.5), rx=0.26, rz=0.28, start=-85, end=85, r=0.065)
mug = body | add(handle)
  | mat("terracotta", color=(0.72, 0.36, 0.24), metallic=0.0, roughness=0.72)
```

### Organic shapes (SDF) — characters & creatures
Signed-distance shapes blend smoothly and mesh to one watertight, manifold surface (`organic` faces). Build the +x half, then `mirror(x)`.

| Shape | Notes |
|---|---|
| `ball(r)` · `ellipsoid(rx,ry,rz)` | `at=(x,y,z)`, `rot=(rx,ry,rz)` work on every shape |
| `capsule(a, b, r)` · `rcone(a, b, ra, rb)` | `a`,`b` = `(x,y,z)` ends; `rcone` tapers (horns, legs) |
| `rbox(w, d, h, round)` | rounded box (overall size `w,d,h`) |
| `limb(points_or_bezier, r0, r1)` | tube along a polyline or `bezier()`/`bspline()` curve, radius tapers `r0 -> r1` (tails, necks) |
| `slab(points2d, thickness, round=0)` | polygon `[(u,v),...]` in the local XY plane, extruded symmetrically along local Z, edges rounded by `round`; exact polygon distance (any winding, concave ok). Wing membranes, fins, ears, frills: `rot=(90,0,0)` stands it up |

Colour (per part): `ball(0.1, color=(r,g,b))` or `sdf | paint((r,g,b))` / `paint("name", color=(r,g,b), metallic=0, roughness=0.6)`; `color` also takes `"#rrggbb"`. `paint` assigns the material to **every leaf below it and overrides inner paints**. When meshing, each face gets the material of the leaf that defines the surface at its centroid: `blend` -> the nearer operand, `overlap` -> the farther one, `carve` -> the cutter's material if it has one (dark eye sockets), else the base's. If some leaves are unpainted they get the default material. Materials survive `smooth`, `decimate` (colour seams are pinned so they keep their shape) and export (.glb has one primitive per material, `--scene` names the node after the part). The 4-view preview shades `organic` meshes smoothly and only draws creases above 60 degrees.

Ops: `blend(o, k=0.1)` smooth union · `carve(o, k=0.05)` smooth subtract · `overlap(o, k)` smooth intersect · `move` / `rot` / `scale(s)` (uniform only) · `mirror(x)` · `mesh(voxel=0)` (alias `voxelize`).
An SDF assigned to a name that is not used again becomes a part automatically (default voxel = size/64); any mesh op (`decimate`, `mat`, `smooth`, `cut`, ...) meshes it first.

```forma
body  = rcone((0, 0.02, 0.24), (0, -0.02, 0.46), 0.22, 0.18)
head  = ellipsoid(0.29, 0.26, 0.24, at=(0, -0.05, 0.68))
horns = limb([(0.12, 0, 0.85), (0.17, 0.04, 0.97), (0.2, 0.13, 1.05)], 0.055, 0.008) | mirror(x)
legs  = rcone((0.13, 0, 0.22), (0.14, -0.06, 0.08), 0.085, 0.07) | mirror(x)
tail  = limb(bezier([(0, 0.16, 0.2), (0, 0.45, 0.12), (0.3, 0.55, 0.12), (0.38, 0.38, 0.27)]), 0.12, 0.02)
eyes  = ball(0.06, at=(0.115, -0.25, 0.72), color=(0.06, 0.07, 0.1)) | mirror(x)
dragon = body | blend(head, 0.12) | blend(horns, 0.03) | blend(legs, 0.08) | blend(tail, 0.1)
  | carve(eyes, 0.02) | mesh(voxel=0.01) | decimate(0.5) | align_z0()
```
Bat wing recipe (flat in a local plane, then tilted and mounted): `membrane = slab(pts, 0.024, round=0.01, color=tint) | carve(ball(0.07, at=notch), 0.02)` for the scalloped trailing edge, `| blend(finger_limb, 0.015)` for the finger bones, then `| rot(58, 0, 35) | translate(shoulder) | mirror(x)`.
Full painted model: `examples/characters/dragon.forma` (about 15k faces, 9 materials); game-ready ~4k-triangle version: `examples/characters/dragon_lowpoly.forma` (`| decimate(faces=4000) | smooth(40)`).

Tips:
- `k` of about 0.05–0.3 of the part size; small `k` keeps creases (horn tips, eyes), large `k` melts parts together.
- `mirror(x)` keeps only the x >= 0 half of what it is applied to and reflects it: put each side part at x > 0 (parts centred on x = 0 are fine).
- Smaller `voxel` = more detail but slower (grid capped at ~150 cells per axis); features thinner than ~2 voxels vanish. Start with `mesh(voxel=0.01)` for a 1 m character.
- Follow with `| decimate(0.5)` (or `decimate(faces=4000)`) for a game-ready poly count and `| align_z0()` to sit on the ground. Decimation keeps the solid watertight/manifold and the colour seams; add `| smooth(40)` for smooth shading in the export.
- Thin shapes (`slab`, thin `limb` tips) need >= 2-3 voxels of thickness or they get ragged or vanish: use 0.02-0.03 m at `voxel=0.008`.
- Two separate 1-voxel specks usually mean a shape floating inside a carved cavity: overlap it with the cavity wall.
- `scale` on SDFs is uniform only; use `ellipsoid`/`rbox` radii for non-uniform shapes.

### Rigging & animation — skinned, animated `.glb` for game engines

Put `rig(..)` and `anim(..)` at the very end of the pipe of a character (a part from SDFs or any watertight mesh):

```
dragon = ... | mesh(voxel=0.008) | align_z0() | decimate(faces=6000) | smooth(40)
  | rig("dragon")          # or "biped" | "quadruped"; landmarks optional: tail_tip=(x,y,z), head=, hips=, wing_tip_l=, wing_tip_r=, hand_l=, foot_l=, ...
  | anim("all")            # idle, tail_sway, wing_flap, walk, look_around, jump
  | anim("walk", amplitude=1.5, name="walk_big")   # repeatable; amplitude 0..3
```

- `rig` fits a skeleton preset (dragon 27 bones, biped, quadruped) to the mesh and computes skin weights (surface-distance, max 4 influences). Pass `tail_tip=(x,y,z)` when the tail curls so the tail chain follows it. `rig("custom")` + `| bone("name", head=(x,y,z), tail=(x,y,z), parent="other")` builds your own skeleton (parents first).
- `anim(kind)` adds procedural clips and needs `rig` before it (error otherwise). Clip names: `idle`, `tail_sway`, `wing_flap`, `walk`, `look_around`, `jump` (loops, 30 fps); `name=` renames one clip.
- **Order rule:** rig/anim must come after the last mesh op. Any mesh op after `rig` (`move`, `decimate`, `smooth`, `mat`, ...) drops the rig and reports a warning; re-assigning the part later also clears it. Use a light mesh (`decimate(faces=6000)`): weights cost time per vertex.
- Export: `forma eval --out dragon.glb script.forma` (or MCP `export` to `.glb`) writes the skinned, animated file with materials and the part name. `.stl/.obj/.3mf/.step` stay static. A multi-part scene export is static unless the scene is just that one rigged part.
- Preview: `forma render --pose walk@25% --out p.png script.forma` (`clip@seconds` or `clip@percent`), or `--anim-sheet walk` for a 4-frame strip, optionally `--view front|right|top|iso`. MCP has no pose parameter (tool-schema budget): export a `.glb` and view it elsewhere.
- **Orientation:** Forma is Z-up metres and the character faces -Y, `.L` bones on +X, `.R` on -X. The `.glb` is glTF Y-up: (x, y, z) becomes (x, z, -y), so the character stands on Y=0 facing **+Z** (the glTF front), left side on +X, 1 unit = 1 m, root bone `hips` with the skin on a node named after the part. Clips are glTF animations on the joint nodes.
- Import: **three.js** `GLTFLoader` then `new AnimationMixer(gltf.scene).clipAction(THREE.AnimationClip.findByName(gltf.animations, "walk")).play()` (use `SkeletonUtils.clone` for copies). **Godot 4** imports the `.glb` as a scene with a Skeleton3D and an AnimationPlayer (Godot's forward is -Z, so rotate the instance 180 degrees about Y or set the import root). **Unity** reads the `.glb` through the glTFast package (Unity's forward is +Z, so the character faces forward as imported). **Blender** File > Import > glTF 2.0 keeps armature + actions; each clip is an Action (push down to NLA to keep all).
- Check the result with a glTF validator (expect 0 errors, 0 warnings) and, when it looks torn in a pose, give `tail_tip=` or reduce `amplitude`.

---

## 5. Troubleshooting & Best Practices

- **Through-cuts:** Always make cutting cylinders/boxes taller than the target solid (e.g., cut a `0.4`-thick plate with a `1.0`-tall cylinder) to avoid grazing coplanar ambiguity.
- **Overlapping joins:** When joining two solids with `add()` (like a bolt head + thread or mug body + handle), overlap them slightly (`0.02` units) rather than kissing at an exact zero-thickness plane.
- **Bevel order:** Apply `bevel(vertical, w)` *before* `shell(t)` when hollowing an enclosure so inner and outer walls stay clean and uniform.
- **Batch multi-hole cuts:** Pass a coordinate list `cut(cyl(r, h), at=[(x1,y1,0), ...])` instead of chaining separate `cut()` calls — it is faster and produces cleaner topology.
- **Strict verification:** Never deliver a mesh that fails `--strict` (`WT=ok NM=0`). If a boolean fails, adjust cutter clearance/overlap or roll back with `tx(action="undo")`.
