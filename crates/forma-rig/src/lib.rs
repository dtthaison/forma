//! forma-rig: skeletons, automatic skin weights, procedural animation and skinned glTF export for
//! `forma_core::PolyMesh` characters (companion to forma-core; nothing here is needed to model).
//!
//! Conventions: Z-up meters, the character faces -Y, `.L` bones are on +X and `.R` bones on -X.
//!
//! ```ignore
//! let skel = Skeleton::preset("dragon", &mesh, &Landmarks::default())?;
//! let weights = compute_weights(&mesh, &skel)?;
//! let clips = Clip::presets(&skel, &AnimOptions::default());
//! let glb = write_skinned_glb(&mesh, &skel, &weights, &clips, true)?;
//! ```

pub mod anim;
pub mod gltf_export;
pub mod quat;
pub mod sample;
pub mod skeleton;
pub mod skin;

pub use anim::{is_quadruped, pose_mesh, pose_mesh_with, world_transforms, AnimOptions, Clip, Pose, Track};
pub use gltf_export::{write_scene_skinned_glb, write_skinned_glb, write_skinned_glb_named, RigRef, ScenePart};
pub use quat::Quat;
pub use skeleton::{Bone, Landmarks, Skeleton, MAX_BONES};
pub use skin::{compute_weights, compute_weights_with, SkinOptions, SkinWeights, MAX_SKIN_WORK};
