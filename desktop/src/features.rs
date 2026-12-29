use crate::{
    calibration::{Reading, Scale},
    config::{Role, Settings},
    segment::Object,
    texture,
};
use anyhow::{ensure, Result};
use opencv::{
    core::{self, Point, Point2f, Scalar, Vector},
    imgproc,
    prelude::*,
};
use rayon::prelude::*;

// Calculation order is the legacy CSV order. The writer handles presentation.
const SHAPE: &str = "
    RP_Area RP_Perimeter RP_BB_x RP_BB_y RP_BB_w RP_BB_h
    RP_Hu_0 RP_Hu_1 RP_Hu_2 RP_Hu_3 RP_Hu_4 RP_Hu_5 RP_Hu_6
    RP_Aspect_ratio RP_Extent RP_Solidity RP_Equivalent_diameter
    RP_Orientation RP_Major_axis_length RP_Minor_axis_length
    RP_Feret_diameter_max RP_Feret_diameter_min";
const CHANNEL_STATS: &str = "
    Color_Mean Color_Median Color_Std Color_Skew Color_Kurtosis
    GLCM_contrast GLCM_dissimilarity GLCM_correlation GLCM_homogeneity GLCM_energy GLCM_ASM";
const METRIC: &str = "
    Patch_width_px Patch_height_px Patch_size Patch_width_mm Patch_height_mm
    Valid_patches Min_valid_patches Patch_width_sd_px Patch_height_sd_px
    mm_per_px mm_per_px_width mm_per_px_height
    Calibration_status Calibration_scope Calibration_method Calibration_reference
    RP_Area_mm2 RP_Perimeter_mm RP_BB_w_mm RP_BB_h_mm RP_Equivalent_diameter_mm
    RP_Major_axis_length_mm RP_Minor_axis_length_mm RP_Rect_long_mm RP_Rect_short_mm";

fn class_column(s: &Settings) -> bool {
    let mut measured = s.classes.iter().filter(|c| c.role == Role::Measure);
    measured.next().is_none_or(|c| c.source != "Hops") || measured.next().is_some()
}
pub fn header(s: &Settings) -> Vec<String> {
    let mut v = vec!["Image_name".into(), "ID".into()];
    if class_column(s) {
        v.push("Class".into())
    }
    v.push("QR_info".into());
    v.extend(SHAPE.split_whitespace().map(String::from));
    for color in ["Blue", "Green", "Red"] {
        for suf in [
            "Entropy_Smoothness",
            "Entropy_Uniformity",
            "Entropy_Entropy",
        ] {
            v.push(format!("{color}_{suf}"))
        }
        for i in 0..16 {
            v.push(format!("{color}_LBP_{i}"))
        }
        for suffix in CHANNEL_STATS.split_whitespace() {
            v.push(format!("{color}_{suffix}"));
        }
    }
    v.extend(["CC_model", "CC_deltaE", "CC_deltaE_holdout"].map(String::from));
    if s.calibration.is_some() {
        v.extend(METRIC.split_whitespace().map(String::from))
    }
    v
}

fn number(x: f64) -> String {
    if x.is_finite() {
        x.to_string()
    } else {
        String::new()
    }
}
fn diameter(area: f64) -> f64 {
    (4. * area / std::f64::consts::PI).sqrt()
}
pub fn shape(poly: &[Point]) -> Result<Vec<f64>> {
    let p = Vector::<Point>::from_slice(poly);
    let area = imgproc::contour_area_def(&p)?;
    let perimeter = imgproc::arc_length(&p, true)?;
    let rect = imgproc::bounding_rect(&p)?;
    let (w, h) = (rect.width as f64, rect.height as f64);
    let mut v = vec![area, perimeter, rect.x as f64, rect.y as f64, w, h];
    let mut hu = [0.; 7];
    imgproc::hu_moments(imgproc::moments_def(&p)?, &mut hu)?;
    v.extend(hu);
    let mut hull = Vector::<Point>::new();
    imgproc::convex_hull_def(&p, &mut hull)?;
    let ha = imgproc::contour_area_def(&hull)?;
    v.extend([w / h, area / (w * h), area / ha, diameter(area)]);
    if p.len() >= 5 {
        let ellipse = imgproc::fit_ellipse(&p)?;
        v.extend([
            ellipse.angle as f64,
            ellipse.size.width as f64,
            ellipse.size.height as f64,
        ]);
    } else {
        v.extend([f64::NAN; 3]);
    }
    let rotated = imgproc::min_area_rect(&p)?;
    let sides = rotated.size;
    // Map the 4.12 (0, 90] convention to the reference [-90, 0).
    if rotated.angle == 90. || rotated.angle < 0. {
        v.extend([sides.width as f64, sides.height as f64]);
    } else {
        v.extend([sides.height as f64, sides.width as f64]);
    }
    Ok(v)
}
fn physical(obj: &Object, v: &[f64], s: Scale) -> Result<[f64; 9]> {
    if let Some(m) = s.combined {
        return Ok([
            v[0] * m * m,
            v[1] * m,
            v[4] * m,
            v[5] * m,
            v[16] * m,
            v[18].max(v[19]) * m,
            v[18].min(v[19]) * m,
            v[20].max(v[21]) * m,
            v[20].min(v[21]) * m,
        ]);
    }
    let mut p = Vector::<Point2f>::new();
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    let origin = obj.poly[0];
    for a in &obj.poly {
        let t = s.transform([(a.x - origin.x) as f64, (a.y - origin.y) as f64]);
        p.push(Point2f::new(t[0] as _, t[1] as _));
        for i in 0..2 {
            lo[i] = lo[i].min(t[i]);
            hi[i] = hi[i].max(t[i]);
        }
    }
    let dx = s.transform([1., 0.]);
    let dy = s.transform([0., 1.]);
    let [w, h] = [0, 1].map(|i| hi[i] - lo[i] + dx[i].abs() + dy[i].abs());
    let area = imgproc::contour_area_def(&p)?;
    let rect = imgproc::min_area_rect(&p)?.size;
    let (a, b) = if p.len() >= 5 {
        let e = imgproc::fit_ellipse(&p)?.size;
        (e.width as f64, e.height as f64)
    } else {
        (f64::NAN, f64::NAN)
    };
    Ok([
        area,
        imgproc::arc_length(&p, true)?,
        w,
        h,
        diameter(area),
        a.max(b),
        a.min(b),
        rect.width.max(rect.height) as f64,
        rect.width.min(rect.height) as f64,
    ])
}

// Fill the complete integer contour before clipping to the legacy detection
// box. Clipping vertices first changes rasterization on real hop boundaries.
fn raster(img: &Mat, obj: &Object) -> Result<(Mat, core::Rect)> {
    let [l, t, r, b] = obj.bbox.map(|v| v as i32);
    ensure!(
        r > l && b > t && l >= 0 && t >= 0 && r <= img.cols() && b <= img.rows(),
        "Invalid crop"
    );
    let poly = Vector::<Point>::from_slice(&obj.poly);
    let rect = imgproc::bounding_rect(&poly)?;
    let (x, y) = (l.min(rect.x), t.min(rect.y));
    let wide = r.max(rect.x + rect.width) - x;
    let tall = b.max(rect.y + rect.height) - y;
    let mut mask = Mat::zeros(tall, wide, core::CV_8UC1)?.to_mat()?;
    let mut polys = Vector::<Vector<Point>>::new();
    polys.push(poly);
    imgproc::fill_poly(
        &mut mask,
        &polys,
        Scalar::all(255.),
        imgproc::LINE_8,
        0,
        Point::new(-x, -y),
    )?;
    Ok((mask, core::Rect::new(l - x, t - y, r - l, b - t)))
}
pub fn mask_digest(img: &Mat, obj: &Object) -> Result<String> {
    use sha2::{Digest, Sha256};
    let (mask, roi) = raster(img, obj)?;
    let bytes = mask.roi(roi)?.try_clone()?;
    Ok(format!("{:x}", Sha256::digest(bytes.data_bytes()?)))
}
pub fn channels(img: &Mat, obj: &Object) -> Result<[Vec<u8>; 3]> {
    let (mask, roi) = raster(img, obj)?;
    let wide = mask.cols();
    let [l, t, r, b] = obj.bbox.map(|v| v as i32);
    let pixels = img.data_bytes()?;
    let stride = img.cols() as usize * 3;
    let m = mask.data_bytes()?;
    let mut out = std::array::from_fn(|_| vec![0; (r - l) as usize * (b - t) as usize]);
    for j in t..b {
        for i in l..r {
            if m[((j - t + roi.y) * wide + i - l + roi.x) as usize] != 0 {
                let idx = ((j - t) * (r - l) + i - l) as usize;
                let a = j as usize * stride + i as usize * 3;
                for c in 0..3 {
                    out[c][idx] = pixels[a + c];
                }
            }
        }
    }
    Ok(out)
}

pub struct Photo<'a> {
    pub name: &'a str,
    pub qr: &'a str,
    pub settings: &'a Settings,
    pub report: &'a serde_json::Value,
    pub reading: Option<&'a Reading>,
}
impl Photo<'_> {
    pub fn rows(&self, img: &Mat, objects: &[Object]) -> Result<Vec<Vec<String>>> {
        let s = self.settings;
        ensure!(
            s.calibration.is_some() == self.reading.is_some(),
            "Missing calibration diagnostics"
        );
        let include_class = class_column(s);
        let measured = s
            .classes
            .iter()
            .enumerate()
            .filter(|(_, c)| c.role == Role::Measure)
            .flat_map(|(i, _)| objects.iter().filter(move |o| o.class == i))
            .collect::<Vec<_>>();
        measured
            .par_iter()
            .enumerate()
            .map(|(id, obj)| {
                let mut row = vec![self.name.into(), id.to_string()];
                if include_class {
                    row.push(s.classes[obj.class].display.clone())
                }
                row.push(self.qr.into());
                let geometry = shape(&obj.poly)?;
                row.extend(geometry.iter().copied().map(number));
                let [x, y, r, b] = obj.bbox.map(|v| v as usize);
                for ch in channels(img, obj)? {
                    let values = texture::channel(&ch, b - y, r - x)?;
                    row.extend(values.map(number));
                }
                row.push(s.method.clone());
                for (k, v) in [
                    ("delta_e_2000", "mean_after"),
                    ("validation_delta_e_2000", "mean"),
                ] {
                    row.push(self.report[k][v].as_f64().map(number).unwrap_or_default());
                }
                if let (Some(c), Some(a)) = (&s.calibration, self.reading) {
                    let stat = |v| {
                        if a.count == 0 {
                            String::new()
                        } else {
                            number(v)
                        }
                    };
                    row.extend([
                        stat(a.mean[0]),
                        stat(a.mean[1]),
                        stat((a.mean[0] + a.mean[1]) / 2.),
                        number(c.width_mm),
                        number(c.height()),
                        a.count.to_string(),
                        c.minimum.to_string(),
                        stat(a.sd[0]),
                        stat(a.sd[1]),
                    ]);
                    row.push(
                        a.scale
                            .and_then(|v| v.combined)
                            .map(number)
                            .unwrap_or_default(),
                    );
                    for i in 0..2 {
                        row.push(
                            a.scale
                                .map(|v| number(v.directional[i]))
                                .unwrap_or_default(),
                        );
                    }
                    row.extend([
                        a.status.clone(),
                        if c.reference.is_some() {
                            "reference"
                        } else {
                            "photo"
                        }
                        .into(),
                        if c.independent {
                            "independent"
                        } else {
                            "combined"
                        }
                        .into(),
                        c.reference
                            .as_ref()
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                    ]);
                    if let Some(scale) = a.scale {
                        row.extend(physical(obj, &geometry, scale)?.map(number))
                    } else {
                        row.resize(row.len() + 9, String::new());
                    }
                }
                Ok(row)
            })
            .collect()
    }
}
