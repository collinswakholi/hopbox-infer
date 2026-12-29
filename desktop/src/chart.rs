use crate::{
    color_cpu,
    config::{models, Settings},
    runtime::{self, Adapter},
};
use anyhow::{ensure, Context, Result};
use ccp_bridge::run_pipeline::{fit_chart, SavedPipeline};
use ccp_detect::{
    assemble_charts, cli_chart_from_detector, decode_obb, dets_from_raw, preds_to_obb_rows,
    ChartDetection,
};
use opencv::{
    core::{self, Mat, Rect},
    imgproc,
    prelude::*,
};
use ort::{session::Session, value::TensorRef};
use serde_json::{json, Value};

#[derive(Default)]
pub struct Detector {
    sessions: [Option<Session>; 2],
    buffer: Vec<f32>,
}
impl Detector {
    pub fn cold(&self) -> bool {
        self.sessions[0].is_none()
    }

    pub fn find(&mut self, img: &Mat, device: &Adapter) -> Result<Vec<ChartDetection>> {
        let (w, h) = (img.cols(), img.rows());
        for (idx, side) in [1280usize, 1536].into_iter().enumerate() {
            let slot = &mut self.sessions[idx];
            if slot.is_none() {
                *slot = Some(runtime::session(
                    &models().join(format!("best_assemble_fp32_{side}.onnx")),
                    device,
                    None,
                )?);
            }
            let gain = side as f64 / w.max(h) as f64;
            let (nw, nh) = (
                (w as f64 * gain).round_ties_even() as usize,
                (h as f64 * gain).round_ties_even() as usize,
            );
            let (left, top) = ((side - nw) / 2, (side - nh) / 2);
            self.buffer.resize(3 * side * side, 0.);
            preprocess(img, nw, nh, left, top, side, &mut self.buffer)?;
            let input = TensorRef::from_array_view(([1, 3, side, side], self.buffer.as_slice()))?;
            let out = slot.as_mut().unwrap().run(ort::inputs![input])?;
            let (shape, data) = out[0].try_extract_tensor::<f32>()?;
            let dims = shape.iter().map(|s| *s as usize).collect::<Vec<_>>();
            let rows = preds_to_obb_rows(data, &dims);
            let dets = dets_from_raw(
                &decode_obb(&rows, if idx == 0 { 0.15 } else { 0.05 }, 0.7, 300),
                side as i32,
                gain,
                left as _,
                top as _,
            );
            let faces = assemble_charts(&dets, "classic", 0.75, w, h);
            if !faces.is_empty() {
                return Ok(faces);
            }
        }
        Ok(vec![])
    }
}
// The qualified IPP float resize uses f64 positions and fused f32 lerps.
// OpenCV builds without IPP otherwise shift chart corners. Only visit the
// four input pixels needed for each output pixel, avoiding a full float frame.
fn preprocess(
    img: &Mat,
    nw: usize,
    nh: usize,
    left: usize,
    top: usize,
    side: usize,
    dst: &mut [f32],
) -> Result<()> {
    use rayon::prelude::*;
    let (w, h) = (img.cols() as usize, img.rows() as usize);
    let src = img.data_bytes()?;
    let table = std::array::from_fn::<_, 256, _>(|i| i as f32 / 255.);
    let axis = |n: usize, d: usize| {
        (0..d)
            .map(|i| {
                let p = ((i as f64 + 0.5) * n as f64 / d as f64 - 0.5).clamp(0., (n - 1) as f64);
                (p as usize, (p as usize + 1).min(n - 1), p.fract() as f32)
            })
            .collect::<Vec<_>>()
    };
    let xs = axis(w, nw);
    let ys = axis(h, nh);
    dst.par_chunks_mut(side).enumerate().for_each(|(i, row)| {
        row.fill(114. / 255.);
        let y = i % side;
        if !(top..top + nh).contains(&y) {
            return;
        }
        let c = 2 - i / side;
        let (j, k, fy) = ys[y - top];
        for (v, &(x, x1, fx)) in row[left..left + nw].iter_mut().zip(&xs) {
            let line = |r| {
                let a = table[src[(r * w + x) * 3 + c] as usize];
                let b = table[src[(r * w + x1) * 3 + c] as usize];
                (b - a).mul_add(fx, a)
            };
            let a = line(j);
            *v = ((line(k) - a).mul_add(fy, a) * 255.).round_ties_even() / 255.;
        }
    });
    Ok(())
}
pub fn fit(img: &Mat, chart: &ChartDetection, opts: &Settings) -> Result<(Mat, Value)> {
    let (mut x, mut y, mut r, mut b) = (img.cols(), img.rows(), 0, 0);
    for p in chart.patch_obbs.iter().flat_map(|q| q.points()) {
        x = x.min((p.x.floor() as i32 - 8).max(0));
        y = y.min((p.y.floor() as i32 - 8).max(0));
        r = r.max((p.x.ceil() as i32 + 9).min(img.cols()));
        b = b.max((p.y.ceil() as i32 + 9).min(img.rows()));
    }
    ensure!(r > x && b > y, "Empty correction window");
    if (r - x) as f64 * (b - y) as f64 > 0.55 * img.total() as f64 {
        (x, y, r, b) = (0, 0, img.cols(), img.rows())
    }
    let obbs = chart
        .patch_obbs
        .iter()
        .map(|q| q.points().map(|p| [p.x - x as f64, p.y - y as f64]))
        .collect::<Vec<_>>();
    let handshake = json!({"patch_obbs":obbs,"cli_chart":cli_chart_from_detector(&chart.chart_type),"chart_type":chart.chart_type});
    let mut crop = Mat::default();
    imgproc::cvt_color_def(
        &img.roi(Rect::new(x, y, r - x, b - y))?,
        &mut crop,
        imgproc::COLOR_BGR2RGB,
    )?;
    let rgb = image::RgbImage::from_raw(
        crop.cols() as _,
        crop.rows() as _,
        crop.data_bytes()?.to_vec(),
    )
    .context("Invalid chart crop")?;
    let mut timer = runtime::StageTimer::start();
    let outcome = fit_chart(
        &rgb,
        handshake,
        &opts.method,
        opts.gamma,
        opts.white_balance,
    )?;
    timer.record("chart_fit");
    let corrected = apply(img, &outcome.saved)?;
    timer.record("color_apply");
    Ok((corrected, outcome.report_json))
}

// The original full-frame kernel expects an RGB-major 33³ encoded LUT,
// followed by the sRGB D65 matrices, white point and fitted stage parameters.
fn apply(img: &Mat, saved: &SavedPipeline) -> Result<Mat> {
    let m = saved.correction.as_ref().context("Missing correction")?;
    let n = m.coefficients.len() / 3;
    ensure!([3, 6, 13].contains(&n), "Unexpected color model");
    let values: Vec<_> = (0..=32)
        .map(|i| {
            let x = i as f64 / 32.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
        .collect();
    let mut p = Vec::<f32>::with_capacity(33 * 33 * 33 * 3 + 56);
    for &r in &values {
        for &g in &values {
            for &b in &values {
                let mut f = [0.; 13];
                f[..3].copy_from_slice(&[r, g, b]);
                if n >= 6 {
                    f[3..6].copy_from_slice(&[(r * g).sqrt(), (r * b).sqrt(), (g * b).sqrt()]);
                }
                if n == 13 {
                    f[6..].copy_from_slice(
                        &[
                            r * r * g,
                            g * g * b,
                            b * b * r,
                            r * g * g,
                            g * b * b,
                            b * r * r,
                            r * g * b,
                        ]
                        .map(f64::cbrt),
                    );
                }
                for c in 0..3 {
                    let v = (0..n)
                        .map(|k| f[k] * m.coefficients[3 * k + c])
                        .sum::<f64>()
                        .clamp(0., 1.);
                    p.push(if v <= 0.0031308 {
                        12.92 * v
                    } else {
                        1.055 * v.powf(1. / 2.4) - 0.055
                    } as f32);
                }
            }
        }
    }
    p.extend([
        0.41238657,
        0.35759148,
        0.18045048,
        0.21263683,
        0.71518296,
        0.0721802,
        0.01933062,
        0.11919716,
        0.9503726,
        3.2410033,
        -1.5373989,
        -0.4986159,
        -0.9692243,
        1.87593,
        0.041554227,
        0.05563942,
        -0.2040112,
        1.0571489,
        0.95042855,
        1.,
        1.0889003,
    ]);
    p.extend(saved.wb_diag.unwrap_or([1.; 3]).map(|v| v as f32));
    let mut knots = 0;
    let mut coeff = 0;
    if let Some(gc) = &saved.gc_model {
        knots = gc.knots.len();
        coeff = gc.coeffs.len();
        for row in [&gc.knots, &gc.values, &gc.slopes, &gc.coeffs] {
            ensure!(row.len() <= 8, "Gamma model too large");
            p.extend(row.iter().map(|&v| v as f32));
            p.resize(p.len() + 8 - row.len(), 0.);
        }
    } else {
        p.resize(p.len() + 32, 0.);
    }
    let mut out = Mat::new_rows_cols_with_default(
        img.rows(),
        img.cols(),
        core::CV_8UC3,
        core::Scalar::all(0.),
    )?;
    let bytes = img.data_bytes()?;
    ensure!(bytes.len() == img.total() * 3, "Invalid frame length");
    let correct = |src: &[u8], dst: &mut [u8]| -> Result<()> {
        ensure!(
            src.len() == dst.len() && src.len().is_multiple_of(3),
            "Invalid BGR buffer"
        );
        // The original kernel has no spatial dependencies. Pass the full
        // frame's mode flag even when the palette has fewer than 1024 entries.
        let code = unsafe {
            color_cpu::hopbox_color_cpu(
                src.as_ptr(),
                dst.as_mut_ptr(),
                src.len() / 3,
                p.as_ptr(),
                p.len(),
                saved.gc_model.is_some() as i32,
                saved.wb_diag.is_some() as i32,
                (img.total() >= 1024) as i32,
                (knots >= 2) as i32,
                knots as _,
                coeff as _,
            )
        };
        ensure!(code == 0, "Color application failed");
        Ok(())
    };
    map_colors(bytes, out.data_bytes_mut()?, correct)?;
    Ok(out)
}

// One exact 24-bit BGR key per observed color. Never share a palette across
// photos, even when their chart type and fitted method match.
fn map_colors(
    src: &[u8],
    dst: &mut [u8],
    correct: impl Fn(&[u8], &mut [u8]) -> Result<()>,
) -> Result<()> {
    use rayon::prelude::*;
    let pixels = src.len() / 3;
    let limit = (pixels / 4).min(1 << 20);
    let mut map = Vec::<[u8; 3]>::new();
    let mut colors = Vec::new();
    let mut mapped = Vec::new();
    if pixels < 1_000_000
        || !runtime::memory_available(96 << 20)
        || map.try_reserve_exact(1 << 24).is_err()
        || colors.try_reserve_exact(limit * 3).is_err()
        || mapped.try_reserve_exact(limit * 3).is_err()
    {
        return correct(src, dst);
    }
    map.resize(1 << 24, [0; 3]);
    let key = |c: &[u8]| c[0] as usize | (c[1] as usize) << 8 | (c[2] as usize) << 16;
    for c in src.chunks_exact(3) {
        let seen = &mut map[key(c)][0];
        if *seen == 0 {
            if colors.len() == limit * 3 {
                // High-entropy input. Bound scratch memory and use the dense path.
                return correct(src, dst);
            }
            colors.extend_from_slice(c);
            *seen = 1;
        }
    }
    mapped.resize(colors.len(), 0);
    correct(&colors, &mut mapped)?;
    for (a, b) in colors.chunks_exact(3).zip(mapped.chunks_exact(3)) {
        map[key(a)].copy_from_slice(b);
    }
    dst.par_chunks_mut(3 * 16384)
        .zip(src.par_chunks(3 * 16384))
        .for_each(|(out, input)| {
            for (a, b) in input.chunks_exact(3).zip(out.chunks_exact_mut(3)) {
                b.copy_from_slice(&map[key(a)]);
            }
        });
    Ok(())
}
#[test]
fn palette_preserves_black_white_and_distinct_channel_triples() -> Result<()> {
    let input = [0u8, 0, 0, 255, 255, 255, 1, 0, 0, 0, 1, 0, 0, 0, 1].repeat(210_000);
    let mut dst = vec![0; input.len()];
    for k in [0x17, 0xca] {
        map_colors(&input, &mut dst, |src, out| {
            for (a, b) in src.iter().zip(out) {
                *b = a ^ k;
            }
            Ok(())
        })?;
        assert!(input.iter().zip(&dst).all(|(a, b)| a ^ k == *b));
    }
    Ok(())
}
