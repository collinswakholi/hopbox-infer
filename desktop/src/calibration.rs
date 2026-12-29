use anyhow::{ensure, Context, Result};
use ccp_detect::{
    geom::{chart_rows_cols, quad_center},
    ChartDetection,
};
use opencv::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    pub width_mm: f64,
    pub height_mm: Option<f64>,
    #[serde(default = "minimum")]
    pub minimum: usize,
    #[serde(default)]
    pub independent: bool,
    #[serde(default)]
    pub reference: Option<PathBuf>,
}
fn minimum() -> usize {
    12
}
impl Calibration {
    pub fn validate(&self) -> Result<()> {
        for v in [self.width_mm, self.height()] {
            ensure!(
                v.is_finite() && v > 0.,
                "Patch dimensions must be positive, finite millimetres"
            )
        }
        ensure!(
            (1..=140).contains(&self.minimum),
            "Minimum valid patches must be 1–140"
        );
        Ok(())
    }
    pub fn height(&self) -> f64 {
        self.height_mm.unwrap_or(self.width_mm)
    }
}

type XY = [f64; 2];
fn add(a: XY, b: XY, s: f64) -> XY {
    [a[0] + s * b[0], a[1] + s * b[1]]
}
fn len(a: XY) -> f64 {
    a[0].hypot(a[1])
}
fn unit(a: XY) -> XY {
    let l = len(a);
    [a[0] / l, a[1] / l]
}
fn median(mut a: Vec<f64>) -> f64 {
    a.sort_unstable_by(f64::total_cmp);
    (a[a.len() / 2] + a[(a.len() - 1) / 2]) / 2.
}
#[derive(Clone, Debug)]
pub struct Patch {
    pub size: XY,
    pub corners: [XY; 4],
}
#[derive(Clone, Debug)]
pub struct Reading {
    pub count: usize,
    pub mean: XY,
    pub sd: XY,
    pub patches: Vec<Option<Patch>>,
    pub pitch: XY,
    pub axes: [XY; 2],
    pub shape: [i32; 2],
    pub chart: String,
    pub status: String,
    pub scale: Option<Scale>,
}
#[derive(Clone, Copy, Debug)]
pub struct Scale {
    pub combined: Option<f64>,
    pub directional: XY,
    pub axes: [XY; 2],
}
impl Scale {
    pub fn transform(&self, p: XY) -> XY {
        if let Some(s) = self.combined {
            return [s * p[0], s * p[1]];
        }
        let [u, v] = self.axes;
        let d = u[0] * v[1] - u[1] * v[0];
        [
            (p[0] * v[1] - p[1] * v[0]) / d * self.directional[0],
            (p[1] * u[0] - p[0] * u[1]) / d * self.directional[1],
        ]
    }
}
impl Reading {
    pub fn summary(&self, c: &Calibration) -> String {
        let status = match self.scale {
            Some(Scale {
                combined: Some(s), ..
            }) => format!("{s:.6} mm/px"),
            Some(s) => format!("{:.6} × {:.6} mm/px", s.directional[0], s.directional[1]),
            None => format!("No scale · {}", self.status),
        };
        let source = c
            .reference
            .as_ref()
            .map(|p| {
                format!(
                    " · Reference {}",
                    p.file_name().unwrap_or_default().to_string_lossy()
                )
            })
            .unwrap_or_default();
        format!(
            "{} / {} patches · minimum {} · {:.2} × {:.2} px · {status}{source}",
            self.count,
            self.patches.len(),
            c.minimum,
            self.mean[0],
            self.mean[1]
        )
    }
    fn reject(&mut self, reason: &str) {
        self.scale = None;
        self.status = reason.to_string()
    }
    fn share(&mut self, reference: &Self) {
        if self.shape != reference.shape {
            self.reject("Reference image dimensions differ")
        } else if self.chart != reference.chart {
            self.reject("Reference chart type differs")
        } else if (0..2).any(|i| (self.pitch[i] / reference.pitch[i] - 1.).abs() > 0.03 + 1e-12) {
            self.reject("Reference spacing differs by more than 3%")
        } else if self.scale.is_some() {
            // Transfer only the reference factors. Target contours still live
            // in the target camera's coordinate system.
            self.scale = reference.scale.map(|s| Scale {
                axes: self.axes,
                ..s
            });
            if self.scale.is_none() {
                self.reject("Invalid reference")
            }
        }
    }
}

// Sample uncorrected BGR brightness. Linear interpolation locates threshold
// crossings between pixel centers instead of measuring a contour's center span.
struct Photo<'a> {
    data: &'a [u8],
    w: usize,
    h: usize,
}
impl Photo<'_> {
    fn at(&self, p: XY) -> Option<f64> {
        if p[0] < 0. || p[1] < 0. || p[0] >= self.w as f64 - 1. || p[1] >= self.h as f64 - 1. {
            return None;
        }
        let i = p[1] as usize * self.w + p[0] as usize;
        let v = |j: usize| *self.data[3 * j..3 * j + 3].iter().max().unwrap() as f64;
        let (x, y) = (p[0].fract(), p[1].fract());
        let row = |j| v(j) * (1. - x) + v(j + 1) * x;
        Some(row(i) * (1. - y) + row(i + self.w) * y)
    }
    fn edge(&self, center: XY, axis: XY, side: XY, sign: f64) -> Option<f64> {
        let pitch = len(axis);
        let mut distances = vec![];
        for line in -4..=4 {
            let origin = add(center, side, line as f64 * 0.04);
            let bright = median(
                [-0.12, 0., 0.12]
                    .into_iter()
                    .map(|t| self.at(add(origin, axis, t)))
                    .collect::<Option<_>>()?,
            );
            let mut dark = 255f64;
            let mut end = 0.;
            for t in 0..=24 {
                let f = 0.39 + t as f64 * 0.0075;
                let v = self.at(add(origin, axis, sign * f))?;
                if v < dark {
                    dark = v;
                    end = f
                }
            }
            if bright - dark < 20. {
                continue;
            }
            let th = (bright + dark) / 2.;
            let mut prev = bright;
            let steps = (end * pitch * 2.).ceil().max(1.) as usize;
            for i in 1..=steps {
                let v = self.at(add(origin, axis, sign * end * i as f64 / steps as f64))?;
                if v <= th {
                    let t = (i as f64 - 1. + (prev - th) / (prev - v)) * end / steps as f64;
                    if (0.19..0.53).contains(&t) {
                        distances.push(t * pitch);
                    }
                    break;
                }
                prev = v;
            }
        }
        if distances.len() < 6 {
            return None;
        }
        let m = median(distances.clone());
        (distances
            .iter()
            .filter(|d| (**d - m).abs() < 1.5f64.max(0.025 * pitch))
            .count()
            >= 6)
            .then_some(sign * m)
    }
    fn patch(&self, center: XY, u: XY, v: XY) -> Option<Patch> {
        let (l, r, t, b) = (
            self.edge(center, u, v, -1.)?,
            self.edge(center, u, v, 1.)?,
            self.edge(center, v, u, -1.)?,
            self.edge(center, v, u, 1.)?,
        );
        if !(0.42..0.96).contains(&((r - l) / len(u)))
            || !(0.42..0.96).contains(&((b - t) / len(v)))
        {
            return None;
        }
        let corners =
            [(l, t), (r, t), (r, b), (l, b)].map(|(x, y)| add(add(center, unit(u), x), unit(v), y));
        for p in corners {
            self.at(p)?;
        }
        Some(Patch {
            size: [r - l, b - t],
            corners,
        })
    }
}

pub fn measure(
    img: &Mat,
    face: &ChartDetection,
    c: &Calibration,
    reference: Option<&Reading>,
) -> Result<Reading> {
    c.validate()?;
    let (rows, cols) = chart_rows_cols(&face.chart_type).context("Unknown chart")?;
    let (nr, nc) = (rows as usize, cols as usize);
    ensure!(
        face.patch_cells.len() == nr * nc && img.typ() == opencv::core::CV_8UC3,
        "Invalid chart or photo"
    );
    let photo = Photo {
        data: img.data_bytes()?,
        w: img.cols() as _,
        h: img.rows() as _,
    };
    let centers: Vec<XY> = face
        .patch_cells
        .iter()
        .map(|q| {
            let p = quad_center(*q);
            [p.x, p.y]
        })
        .collect();
    ensure!(
        centers.iter().flatten().all(|v| v.is_finite()),
        "Invalid grid coordinates"
    );
    let mut steps = [vec![], vec![]];
    let mut patches = vec![];
    for (k, &center) in centers.iter().enumerate() {
        let mut local = [[0.; 2]; 2];
        for (i, stride, j, end) in [(0, 1, k % nc, nc), (1, nc, k / nc, nr)] {
            let before = if j > 0 { k - stride } else { k };
            let after = if j + 1 < end { k + stride } else { k };
            let delta = add(centers[after], centers[before], -1.);
            local[i] = delta.map(|x| x / ((after - before) / stride) as f64);
            if after != k {
                steps[i].push(add(centers[after], center, -1.))
            }
        }
        let duplicate = centers[..k]
            .iter()
            .any(|other| len(add(center, *other, -1.)) < 1.);
        patches.push(
            if !duplicate
                && local
                    .iter()
                    .all(|v| len(*v) >= 10. && len(*v) < photo.w.max(photo.h) as f64)
            {
                photo.patch(center, local[0], local[1])
            } else {
                None
            },
        );
    }
    let mut axes = [[0.; 2]; 2];
    let mut pitch = [0.; 2];
    let mut perspective = false;
    for i in 0..2 {
        axes[i] = unit([0, 1].map(|j| median(steps[i].iter().map(|v| v[j]).collect())));
        let sizes: Vec<_> = steps[i].iter().map(|v| len(*v)).collect();
        pitch[i] = median(sizes.clone());
        let spread = sizes.iter().copied().fold(0., f64::max)
            - sizes.iter().copied().fold(f64::INFINITY, f64::min);
        perspective |= spread > 0.05 * pitch[i] || pitch[i] < 10.;
    }
    // One observation per distinct lattice cell. Require both dimensions to
    // survive a median absolute deviation filter before either enters the mean.
    let mut ok = vec![true; patches.len()];
    for i in 0..2 {
        let v: Vec<_> = patches.iter().flatten().map(|p| p.size[i]).collect();
        if v.is_empty() {
            break;
        }
        let m = median(v.clone());
        let mad = median(v.iter().map(|x| (x - m).abs()).collect());
        let limit = (4.45 * mad).clamp(m * 0.035, m * 0.12);
        for (j, p) in patches.iter().enumerate() {
            if let Some(p) = p {
                ok[j] &= (p.size[i] - m).abs() <= limit
            }
        }
    }
    for (p, keep) in patches.iter_mut().zip(ok) {
        if !keep {
            *p = None
        }
    }
    let count = patches.iter().flatten().count();
    let mean = [0, 1]
        .map(|i| patches.iter().flatten().map(|p| p.size[i]).sum::<f64>() / count.max(1) as f64);
    let sd = [0, 1].map(|i| {
        (patches
            .iter()
            .flatten()
            .map(|p| (p.size[i] - mean[i]).powi(2))
            .sum::<f64>()
            / count.max(1) as f64)
            .sqrt()
    });
    let mut result = Reading {
        count,
        mean,
        sd,
        patches,
        pitch,
        axes,
        shape: [img.cols(), img.rows()],
        chart: face.chart_type.clone(),
        status: "OK".into(),
        scale: None,
    };
    if c.minimum > nr * nc {
        result.reject("Minimum exceeds chart patch count")
    } else if count < c.minimum {
        result.reject("Too few valid patches")
    } else if perspective {
        result.reject("Grid spacing varies by more than 5%")
    } else if !(0.97..).contains(&(axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0]).abs()) {
        result.reject("Distorted chart axes")
    } else {
        let [sx, sy] = [c.width_mm / mean[0], c.height() / mean[1]];
        let s = (c.width_mm + c.height()) / (mean[0] + mean[1]);
        if [sx, sy, s]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0. || !(v * v).is_finite())
        {
            result.reject("Invalid physical scale")
        } else if !c.independent && (sx - sy).abs() > 0.05 * (sx + sy) / 2. {
            result.reject("Axis scales disagree by more than 5%")
        } else {
            result.scale = Some(Scale {
                combined: (!c.independent).then_some(s),
                directional: [sx, sy],
                axes,
            })
        }
    }
    if let Some(reference) = reference {
        result.share(reference)
    }
    Ok(result)
}
