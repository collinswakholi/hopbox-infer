//! Scatter plot and paired color patches, rendered off the UI thread.
use anyhow::{ensure, Context, Result};
use eframe::egui;
use opencv::{
    core::{Mat, Point, Rect, Scalar, Vector, CV_8UC3},
    imgproc,
    prelude::*,
};
use serde_json::Value;

type Rgb = [f64; 3];
fn mean(v: Rgb) -> f64 {
    v.iter().sum::<f64>() / 3.
}
fn color(v: Rgb) -> Scalar {
    Scalar::new(v[2] * 255., v[1] * 255., v[0] * 255., 0.)
}
fn rgb(row: &Value, key: &str) -> Result<Rgb> {
    let c = row[key].as_array().context("Missing patch values")?;
    ensure!(c.len() >= 3, "Invalid patch");
    let mut values = [0.; 3];
    for (v, k) in values.iter_mut().zip(c) {
        *v = k.as_f64().context("Invalid patch intensity")?.clamp(0., 1.);
    }
    Ok(values)
}

pub fn render(patches: &Value) -> Result<(egui::ColorImage, Vec<u8>)> {
    let list = patches.as_array().context("No chart readings")?;
    ensure!(
        !list.is_empty() && list.len() <= 140,
        "Unsupported patch count"
    );
    let mut canvas =
        Mat::new_rows_cols_with_default(784, 1120, CV_8UC3, Scalar::new(43., 37., 32., 0.))?;
    let label = |canvas: &mut Mat, s: &str, x, y, size| {
        imgproc::put_text(
            canvas,
            s,
            Point::new(x, y),
            imgproc::FONT_HERSHEY_SIMPLEX,
            size,
            Scalar::all(230.),
            1,
            imgproc::LINE_AA,
            false,
        )
    };
    label(
        &mut canvas,
        "Mean RGB intensity   /   reference vs patch",
        32,
        38,
        0.82,
    )?;
    for (side, key) in ["measured", "corrected"].into_iter().enumerate() {
        let x = 66 + side as i32 * 540;
        let pt = |a: f64, b: f64| {
            Point::new(
                x + (450. * a).round() as i32,
                393 - (275. * b).round() as i32,
            )
        };
        label(
            &mut canvas,
            if side == 0 { "Measured" } else { "Corrected" },
            x,
            87,
            0.72,
        )?;
        for tick in 0..=5 {
            let v = tick as f64 / 5.;
            let t = format!("{v:.1}");
            for (from, to) in [(pt(0., v), pt(1., v)), (pt(v, 0.), pt(v, 1.))] {
                imgproc::line(&mut canvas, from, to, Scalar::all(77.), 1, 8, 0)?;
            }
            label(&mut canvas, &t, x - 38, pt(0., v).y + 5, 0.48)?;
            label(&mut canvas, &t, pt(v, 0.).x - 12, 416, 0.48)?;
        }
        imgproc::line(
            &mut canvas,
            pt(0., 0.),
            pt(1., 1.),
            Scalar::all(145.),
            1,
            16,
            0,
        )?;
        label(&mut canvas, "Reference mean RGB", x + 122, 446, 0.55)?;
        label(
            &mut canvas,
            "Reference (left) and patch (right)",
            x - 14,
            487,
            0.58,
        )?;
        let cols = if list.len() > 24 { 14 } else { 6 };
        let rows = list.len().div_ceil(cols);
        let (w, h) = (486 / cols, 265 / rows);
        let mut sums = [0.; 4];
        for (i, patch) in list.iter().enumerate() {
            let reference = rgb(patch, "reference")?;
            let value = rgb(patch, key)?;
            let (a, b) = (mean(reference), mean(value));
            for (v, t) in sums.iter_mut().zip([a, b, a * a, a * b]) {
                *v += t;
            }
            for (k, c) in [reference, value].into_iter().enumerate() {
                imgproc::rectangle(
                    &mut canvas,
                    Rect::new(
                        x - 14 + (i % cols * w + k * w / 2) as i32,
                        505 + (i / cols * h) as i32,
                        (w / 2 - 1) as i32,
                        (h - 3) as i32,
                    ),
                    color(c),
                    -1,
                    8,
                    0,
                )?;
            }
            imgproc::circle(&mut canvas, pt(a, b), 7, color(value), -1, 16, 0)?;
            imgproc::circle(&mut canvas, pt(a, b), 7, Scalar::all(236.), 1, 16, 0)?;
        }
        let [sx, sy, sxx, sxy] = sums;
        let n = list.len() as f64;
        let denom = n * sxx - sx * sx;
        if denom.abs() > 1e-12 {
            let m = (n * sxy - sx * sy) / denom;
            let b = (sy - m * sx) / n;
            let (mut start, mut end) = (pt(0., b), pt(1., m + b));
            if imgproc::clip_line(Rect::new(x, 118, 451, 276), &mut start, &mut end)? {
                imgproc::line(
                    &mut canvas,
                    start,
                    end,
                    if side == 0 {
                        Scalar::new(31., 166., 248., 0.)
                    } else {
                        Scalar::new(161., 212., 77., 0.)
                    },
                    2,
                    16,
                    0,
                )?;
            }
        }
    }
    let mut encoded = Vector::new();
    opencv::imgcodecs::imencode(".png", &canvas, &mut encoded, &Vector::new())?;
    let mut rgb = Mat::default();
    imgproc::cvt_color_def(&canvas, &mut rgb, imgproc::COLOR_BGR2RGB)?;
    Ok((
        egui::ColorImage::from_rgb([1120, 784], rgb.data_bytes()?),
        encoded.to_vec(),
    ))
}
