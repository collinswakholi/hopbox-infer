use anyhow::Result;
use ccp_detect::{
    geom::{Quad, Vec2},
    ChartDetection,
};
use hopbox_desktop::{
    calibration::{measure, Calibration},
    config::Settings,
    features::{self, Photo},
    segment::Object,
};
use opencv::{
    core::{self, Mat, Point, Scalar, Vector},
    imgproc,
    prelude::*,
};

fn square() -> Calibration {
    serde_json::from_str(r#"{"width_mm":15}"#).unwrap()
}

// Rasterize actual painted regions independently. Nominal grid squares are
// intentionally wider than the colored faces and their centers are half-integral.
fn scene(n: usize, angle: f64, pitch: f64, height: f64) -> Result<(Mat, ChartDetection)> {
    let mut image = Mat::zeros(500, 500, core::CV_8UC3)?.to_mat()?;
    let mut chart = ChartDetection {
        chart_type: "classic_4x6".into(),
        ..Default::default()
    };
    let pixels = image.data_bytes_mut()?;
    let (s, c) = angle.to_radians().sin_cos();
    for k in 0..24 {
        let (u, v) = ((k % 6) as f64 - 2.5, (k / 6) as f64 - 1.5);
        let pos = |a: f64, b: f64| Vec2 {
            x: 249.5 + pitch * ((u + a) * c - (v + b) * s),
            y: 249.5 + pitch * ((u + a) * s + (v + b) * c),
        };
        chart.patch_cells.push(Quad::new(
            pos(-0.5, -0.5),
            pos(0.5, -0.5),
            pos(0.5, 0.5),
            pos(-0.5, 0.5),
        ));
        if k >= n {
            continue;
        }
        let center = pos(0., 0.);
        for y in 0..500 {
            for x in 0..500 {
                let (dx, dy) = (x as f64 - center.x, y as f64 - center.y);
                if (dx * c + dy * s).abs() < 15. && (-dx * s + dy * c).abs() < height / 2. {
                    let i = 3 * (y * 500 + x);
                    pixels[i..i + 3].copy_from_slice(&[130, 180, 110]);
                }
            }
        }
    }
    Ok((image, chart))
}
#[test]
fn editable_threshold_and_true_pixel_width() -> Result<()> {
    let mut opts = square();
    assert_eq!(opts.minimum, 12);
    for n in [11, 12, 13] {
        let (img, chart) = scene(n, 0., 40., 30.)?;
        for threshold in [1, 11, 12, 13, 14, 25, 140] {
            opts.minimum = threshold;
            let r = measure(&img, &chart, &opts, None)?;
            assert_eq!(r.count, n);
            assert_eq!(r.scale.is_some(), n >= threshold);
            if threshold > 24 {
                assert!(r.status.contains("exceeds"))
            }
            for side in r.mean {
                assert!((side - 30.).abs() < 1e-8, "{side}")
            }
            if let Some(scale) = r.scale {
                assert!((scale.combined.unwrap() - 0.5).abs() < 1e-8)
            }
        }
    }
    for invalid in [0, 141] {
        opts.minimum = invalid;
        assert!(opts.validate().is_err())
    }
    opts.minimum = 12;
    for width in [0., -1., f64::NAN, f64::INFINITY] {
        opts.width_mm = width;
        assert!(opts.validate().is_err())
    }
    Ok(())
}
#[test]
fn rotated_rectangle_and_axis_disagreement() -> Result<()> {
    for angle in [0., 27., 90., 147.] {
        let (img, chart) = scene(24, angle, 40., 24.)?;
        let mut opts = square();
        let bad = measure(&img, &chart, &opts, None)?;
        assert!(bad.status.contains("disagree"));
        opts.height_mm = Some(12.);
        let r = measure(&img, &chart, &opts, None)?;
        assert_eq!(r.count, 24);
        assert!((r.mean[0] - 30.).abs() < 0.3 && (r.mean[1] - 24.).abs() < 0.3);
        assert!((r.scale.unwrap().combined.unwrap() - 0.5).abs() < 0.005);
        opts.independent = true;
        opts.height_mm = Some(24.);
        let scale = measure(&img, &chart, &opts, None)?.scale.unwrap();
        assert!(scale.combined.is_none());
        let (s, c) = angle.to_radians().sin_cos();
        let p = scale.transform([30. * c - 24. * s, 30. * s + 24. * c]);
        assert!((p[0] - 15.).abs() < 0.2 && (p[1] - 24.).abs() < 0.3);
    }
    Ok(())
}
#[test]
fn shared_checks_each_target_and_preserves_reference() -> Result<()> {
    let (img, chart) = scene(24, 0., 40., 30.)?;
    let opts = square();
    let reference = measure(&img, &chart, &opts, None)?;
    for pitch in [41., 42.] {
        let (other, cells) = scene(24, 0., pitch, 30.)?;
        let r = measure(&other, &cells, &opts, Some(&reference))?;
        if pitch == 41. {
            assert_eq!(r.scale.unwrap().combined, reference.scale.unwrap().combined)
        } else {
            assert!(r.scale.is_none());
            assert!(r.status.contains("3%"))
        }
    }
    let smaller = img.roi(core::Rect::new(0, 0, 490, 500))?.try_clone()?;
    assert!(measure(&smaller, &chart, &opts, Some(&reference))?
        .status
        .contains("dimensions"));
    let (other, cells) = scene(10, 0., 40., 30.)?;
    assert!(measure(&other, &cells, &opts, Some(&reference))?
        .scale
        .is_none());
    let mut distorted = chart.clone();
    distorted.patch_cells[1] = chart.patch_cells[0];
    let r = measure(&img, &distorted, &opts, None)?;
    assert!(r.count < 24 && r.scale.is_none() && r.status.contains("5%"));
    Ok(())
}
#[test]
fn clipped_outliers_and_washout_are_excluded() -> Result<()> {
    let (mut img, chart) = scene(24, 0., 40., 30.)?;
    imgproc::rectangle(
        &mut img,
        core::Rect::new(135, 175, 8, 30),
        Scalar::all(0.),
        -1,
        8,
        0,
    )?;
    imgproc::rectangle(
        &mut img,
        core::Rect::new(171, 171, 38, 38),
        Scalar::all(254.),
        -1,
        8,
        0,
    )?;
    let clipped = img.roi(core::Rect::new(0, 0, 358, 500))?.try_clone()?;
    let r = measure(&clipped, &chart, &square(), None)?;
    assert!(r.scale.is_some() && r.count <= 18);
    assert!(r.patches[0].is_none() && r.patches[1].is_none());
    Ok(())
}
#[test]
fn per_object_geometry_and_missing_metrics() -> Result<()> {
    let (img, chart) = scene(24, 0., 40., 30.)?;
    let mut s = Settings::default();
    let pixel = features::header(&s);
    assert_eq!(pixel.len(), 118);
    let obj = Object {
        class: 2,
        bbox: [130., 170., 168., 210.],
        poly: [
            (134, 180),
            (144, 180),
            (154, 180),
            (154, 190),
            (144, 190),
            (134, 190),
        ]
        .map(|(x, y)| Point::new(x, y))
        .to_vec(),
    };
    for independent in [false, true] {
        for min in [12, 25] {
            let mut opts = square();
            opts.minimum = min;
            opts.independent = independent;
            if independent {
                opts.height_mm = Some(30.)
            }
            let r = measure(&img, &chart, &opts, None)?;
            s.calibration = Some(opts);
            let hdr = features::header(&s);
            assert_eq!(hdr.len(), 143);
            assert_eq!(pixel, hdr[..118]);
            let table = Photo {
                name: "test",
                qr: "NA",
                settings: &s,
                report: &serde_json::Value::Null,
                reading: Some(&r),
            }
            .rows(&img, std::slice::from_ref(&obj))?;
            let row = &table[0];
            assert_eq!(row.len(), hdr.len());
            let get = |name: &str| row[hdr.iter().position(|v| v == name).unwrap()].as_str();
            assert_eq!(get("RP_Area"), "200");
            if min > 24 {
                assert!(row[134..].iter().all(String::is_empty));
                assert!(get("mm_per_px_width").is_empty());
                continue;
            }
            let num = |key: &str| get(key).parse::<f64>().unwrap();
            assert!((num("RP_Area_mm2") - if independent { 100. } else { 50. }).abs() < 1e-5);
            assert!((num("RP_Perimeter_mm") - if independent { 40. } else { 30. }).abs() < 1e-5);
            assert!(num("RP_Major_axis_length_mm") >= num("RP_Minor_axis_length_mm"));
            assert!(num("RP_Rect_long_mm") >= num("RP_Rect_short_mm"));
        }
    }
    Ok(())
}
#[test]
fn contour_raster_matches_full_frame_outside_box() -> Result<()> {
    let img = Mat::new_rows_cols_with_default(80, 80, core::CV_8UC3, Scalar::all(255.))?;
    let obj = Object {
        class: 2,
        bbox: [11., 10., 68., 61.],
        poly: vec![
            Point::new(1, 28),
            Point::new(60, 3),
            Point::new(72, 72),
            Point::new(10, 60),
        ],
    };
    let mut expected = Mat::zeros(80, 80, core::CV_8UC1)?.to_mat()?;
    let mut polys = Vector::<Vector<Point>>::new();
    polys.push(Vector::from_slice(&obj.poly));
    imgproc::fill_poly_def(&mut expected, &polys, Scalar::all(255.))?;
    let crop = expected.roi(core::Rect::new(11, 10, 57, 51))?.try_clone()?;
    for ch in features::channels(&img, &obj)? {
        assert_eq!(crop.data_bytes()?, ch);
    }
    Ok(())
}
