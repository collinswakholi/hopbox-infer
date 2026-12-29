use super::*;

#[test]
fn opt_in_with_bounded_worker_count() {
    let old: Settings = serde_json::from_str(r#"{"outlines": true}"#).unwrap();
    assert!(!old.refine);
    assert_eq!(worker_limit(1, 0), 1);
    assert_eq!(worker_limit(8, 4 << 30), 4);
    assert_eq!(worker_limit(32, 288 << 20), 3);
    assert_eq!(worker_limit(64, 8 << 30), 16);
}

// A soft boundary and deliberately offset initial labels exercise both
// directions of boundary movement. Compare with the linked OpenCV solver.
fn fixture(flat: bool) -> Result<(Mat, Mat)> {
    let mut image = Mat::zeros(96, 128, core::CV_8UC3)?.to_mat()?;
    let mut prior = Mat::zeros(96, 128, core::CV_8UC1)?.to_mat()?;
    let labels = prior.data_bytes_mut()?;
    for (i, bgr) in image.data_bytes_mut()?.chunks_exact_mut(3).enumerate() {
        let (x, y) = ((i % 128) as i32 - 64, (i / 128) as i32 - 48);
        let radius = x * x + y * y;
        let value = if radius < 30 * 30 { 135 } else { 95 };
        if !flat {
            bgr.copy_from_slice(&[
                value + (i % 40) as u8,
                60 + (i % 61) as u8,
                85 + ((i * i) % 93) as u8,
            ]);
        }
        labels[i] = if radius < 15 * 15 {
            1
        } else if radius < 27 * 27 {
            3
        } else if radius < 40 * 40 {
            2
        } else {
            0
        };
    }
    Ok((image, prior))
}

#[test]
fn matches_opencv_and_recovers_from_empty_clusters() -> Result<()> {
    for flat in [false, true] {
        let (image, mut labels) = fixture(flat)?;
        let mut expected = labels.try_clone()?;
        core::set_rng_seed(0)?;
        ip::grab_cut(
            &image,
            &mut expected,
            Rect::default(),
            &mut Mat::default(),
            &mut Mat::default(),
            3,
            ip::GC_INIT_WITH_MASK,
        )?;
        let outcome = solve(&image, &mut labels, &AtomicBool::new(false))?;
        assert_eq!(matches!(outcome, Outcome::OpenCv), flat);
        assert_eq!(labels.data_bytes()?, expected.data_bytes()?);
    }
    Ok(())
}

#[test]
fn skip_auxiliary_and_small_crops_and_honor_stop() -> Result<()> {
    let stop = AtomicBool::new(false);
    let refine = Refiner::new(&stop)?;
    let (image, _) = fixture(false)?;
    let cfg = Settings::default();
    let rect = vec![
        Point::new(20, 20),
        Point::new(20, 80),
        Point::new(90, 80),
        Point::new(90, 20),
    ];
    let mut objects = vec![
        Object {
            class: 3,
            bbox: [20., 20., 90., 80.],
            poly: rect.clone(),
        },
        Object {
            class: 2,
            bbox: [20., 20., 23., 23.],
            poly: vec![Point::new(21, 21)],
        },
    ];
    assert!(refine.apply(&image, &mut objects, &cfg)?.contains("0/1"));
    assert_eq!(objects[0].poly, rect);
    assert_eq!(objects[1].bbox, [20., 20., 23., 23.]);
    stop.store(true, Ordering::Relaxed);
    assert_eq!(
        refine
            .apply(&image, &mut objects, &cfg)
            .unwrap_err()
            .to_string(),
        "Stopped"
    );
    Ok(())
}
