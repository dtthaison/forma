//! Unit quaternion (f64) used for bone rotations. Convention: `(x, y, z, w)`, Hamilton product,
//! `q.rotate(v)` rotates a vector by `q` (counter-clockwise about the axis, right-handed).

use forma_core::math::Vec3;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    /// Rotation of `rad` radians about `axis` (need not be normalized; a zero axis gives identity).
    pub fn from_axis_angle(axis: Vec3, rad: f64) -> Self {
        let a = axis.normalized();
        if a.len_sq() < 0.5 {
            return Self::IDENTITY;
        }
        let (s, c) = (rad * 0.5).sin_cos();
        Self::new(a.x * s, a.y * s, a.z * s, c)
    }

    /// Euler angles in degrees applied X first, then Y, then Z (same order as
    /// `Vec3::rotate_euler_xyz_deg` / `PolyMesh::rotate_deg`), i.e. `q = qz * qy * qx`.
    pub fn from_euler_deg(rx: f64, ry: f64, rz: f64) -> Self {
        let qx = Self::from_axis_angle(Vec3::X, rx.to_radians());
        let qy = Self::from_axis_angle(Vec3::Y, ry.to_radians());
        let qz = Self::from_axis_angle(Vec3::Z, rz.to_radians());
        (qz * qy * qx).normalized()
    }

    pub fn dot(self, o: Self) -> f64 {
        self.x * o.x + self.y * o.y + self.z * o.z + self.w * o.w
    }

    pub fn conj(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, self.w)
    }

    pub fn normalized(self) -> Self {
        let l = self.dot(self).sqrt();
        if l > 1e-15 {
            Self::new(self.x / l, self.y / l, self.z / l, self.w / l)
        } else {
            Self::IDENTITY
        }
    }

    pub fn negated(self) -> Self {
        Self::new(-self.x, -self.y, -self.z, -self.w)
    }

    pub fn is_identity(self, eps: f64) -> bool {
        self.x.abs() < eps && self.y.abs() < eps && self.z.abs() < eps && (self.w.abs() - 1.0).abs() < eps
    }

    /// Rotate a vector.
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let t = qv.cross(v) * 2.0;
        v + t * self.w + qv.cross(t)
    }

    /// Shortest-path spherical interpolation (falls back to nlerp for nearly parallel inputs).
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let mut b = other;
        let mut d = self.dot(b);
        if d < 0.0 {
            b = b.negated();
            d = -d;
        }
        if d > 0.9995 {
            return Self::new(
                self.x + (b.x - self.x) * t,
                self.y + (b.y - self.y) * t,
                self.z + (b.z - self.z) * t,
                self.w + (b.w - self.w) * t,
            )
            .normalized();
        }
        let th = d.clamp(-1.0, 1.0).acos();
        let s = th.sin();
        let wa = ((1.0 - t) * th).sin() / s;
        let wb = (t * th).sin() / s;
        Self::new(
            self.x * wa + b.x * wb,
            self.y * wa + b.y * wb,
            self.z * wa + b.z * wb,
            self.w * wa + b.w * wb,
        )
        .normalized()
    }

    pub fn to_f32_array(self) -> [f32; 4] {
        [self.x as f32, self.y as f32, self.z as f32, self.w as f32]
    }
}

impl std::ops::Mul for Quat {
    type Output = Self;
    /// Hamilton product: `(a * b).rotate(v) == a.rotate(b.rotate(v))`.
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        )
    }
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}
