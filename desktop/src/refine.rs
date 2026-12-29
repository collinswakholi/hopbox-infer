//! Optional Pheno Studio outline refinement for measured objects only.
mod band;
mod graph;
#[cfg(test)]
mod tests;

use crate::{
    config::{Role, Settings},
    runtime,
    segment::Object,
};
use anyhow::{ensure, Result};
use opencv::{
    core::{self, Point, Rect, Scalar, Size, Vector},
    imgproc as ip,
    prelude::*,
};
use rayon::prelude::*;
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

const ITERATIONS: i32 = 3;

pub struct Refiner<'a> {
    pool: rayon::ThreadPool,
    stop: &'a AtomicBool,
}

fn worker_limit(cores: usize, budget: u64) -> usize {
    // Leave room for image decoding, model execution and the desktop.
    cores
        .div_ceil(2)
        .min((budget / (96 << 20)) as usize)
        .clamp(1, 16)
}

enum Outcome {
    Refined,
    OpenCv,
    Original,
}

impl<'a> Refiner<'a> {
    pub fn new(stop: &'a AtomicBool) -> Result<Self> {
        let cores = runtime::available_cpus();
        let count = worker_limit(cores, runtime::working_budget().unwrap_or(0));
        let pool = rayon::ThreadPoolBuilder::new().num_threads(count).build()?;
        Ok(Self { pool, stop })
    }
    pub fn threads(&self) -> usize {
        self.pool.current_num_threads()
    }

    pub fn apply(&self, img: &Mat, objects: &mut [Object], s: &Settings) -> Result<String> {
        let start = Instant::now();
        let mut measured = objects
            .iter_mut()
            .filter(|obj| s.classes[obj.class].role == Role::Measure)
            .map(|obj| (bounds(img, obj), obj))
            .collect::<Vec<_>>();
        // Limit concurrent allocations for unusually large objects. Budget
        // for both pending photos and for a possible full OpenCV graph.
        let budget = runtime::working_budget().unwrap_or(192 << 20) / 2;
        let estimate = |r: Rect| {
            (r.width as u64)
                .saturating_mul(r.height as u64)
                .saturating_mul(512)
        };
        let largest = measured
            .iter()
            .map(|(r, _)| estimate(*r))
            .max()
            .unwrap_or(0);
        let limit = (budget / largest.max(1)).clamp(1, self.threads() as u64) as usize;
        let mut kept = 0;
        let mut native = 0;
        for part in measured.chunks_mut(limit) {
            let outcomes = self.pool.install(|| {
                part.par_iter_mut()
                    .map(|(rect, obj)| {
                        ensure!(!self.stop.load(Ordering::Relaxed), "Stopped");
                        if rect.width < 16 || rect.height < 16 || estimate(*rect) > budget {
                            return Ok(Outcome::Original);
                        }
                        match refine_one(img, obj, *rect, self.stop) {
                            Err(e) if !runtime::oom(&e) && !self.stop.load(Ordering::Relaxed) => {
                                Ok(Outcome::Original)
                            }
                            result => result,
                        }
                    })
                    .collect::<Result<Vec<_>>>()
            })?;
            for outcome in outcomes {
                match outcome {
                    Outcome::Original => kept += 1,
                    Outcome::OpenCv => native += 1,
                    Outcome::Refined => {}
                }
            }
        }
        ensure!(!self.stop.load(Ordering::Relaxed), "Stopped");
        let mut status = format!(
            "GrabCut {}/{} · {:.3}s",
            measured.len() - kept,
            measured.len(),
            start.elapsed().as_secs_f64()
        );
        if native > 0 {
            status += &format!(" · OpenCV fallback on {native}");
        }
        if kept > 0 {
            status += &format!(" · warning · {kept} original outlines retained");
        }
        Ok(status)
    }
}

fn bounds(img: &Mat, obj: &Object) -> Rect {
    let [l, t, r, b] = obj.bbox.map(|v| v as i32);
    let (dx, dy) = ((r - l) / 10, (b - t) / 10);
    let x = (l - dx).max(0);
    let y = (t - dy).max(0);
    Rect::new(
        x,
        y,
        (r + dx).min(img.cols()) - x,
        (b + dy).min(img.rows()) - y,
    )
}

// A failed fast solve may already have completed one or more iterations.
// Always restart OpenCV from the untouched four-class prior.
fn solve(crop: &Mat, labels: &mut Mat, stop: &AtomicBool) -> Result<Outcome> {
    let mut candidate = labels.try_clone()?;
    match band::solve(crop, &mut candidate, stop) {
        Ok(()) => {
            *labels = candidate;
            Ok(Outcome::Refined)
        }
        Err(e) if runtime::oom(&e) || stop.load(Ordering::Relaxed) => Err(e),
        Err(_) => {
            core::set_rng_seed(0)?;
            ip::grab_cut(
                crop,
                labels,
                Rect::default(),
                &mut Mat::default(),
                &mut Mat::default(),
                ITERATIONS,
                ip::GC_INIT_WITH_MASK,
            )?;
            Ok(Outcome::OpenCv)
        }
    }
}

fn ellipse(radius: i32) -> Result<Mat> {
    Ok(ip::get_structuring_element_def(
        ip::MORPH_ELLIPSE,
        Size::new(radius * 2 + 1, radius * 2 + 1),
    )?)
}

fn refine_one(img: &Mat, o: &mut Object, rect: Rect, stop: &AtomicBool) -> Result<Outcome> {
    let [l, t, r, b] = o.bbox.map(|v| v as i32);
    let (x, y, w, h) = (rect.x, rect.y, rect.width, rect.height);
    let crop = img.roi(rect)?.try_clone()?;
    let mut prior = Mat::zeros(h, w, core::CV_8UC1)?.to_mat()?;
    let poly = Vector::<Point>::from_slice(&o.poly);
    let mut polys = Vector::<Vector<Point>>::new();
    polys.push(poly);
    ip::fill_poly(
        &mut prior,
        &polys,
        Scalar::all(255.),
        ip::LINE_8,
        0,
        Point::new(-x, -y),
    )?;
    let old = core::count_non_zero(&prior)?;
    if old == 0 {
        return Ok(Outcome::Original);
    }
    let mut dilated = Mat::default();
    let mut core_mask = Mat::default();
    ip::dilate_def(&prior, &mut dilated, &ellipse(5)?)?;
    for radius in [15, 7, 5, 3] {
        ip::erode_def(&prior, &mut core_mask, &ellipse(radius)?)?;
        if core::count_non_zero(&core_mask)? > 0 {
            break;
        }
    }
    let mut labels = Mat::zeros(h, w, core::CV_8UC1)?.to_mat()?;
    labels.set_to(&Scalar::all(ip::GC_PR_BGD as f64), &dilated)?;
    labels.set_to(&Scalar::all(ip::GC_PR_FGD as f64), &prior)?;
    if core::count_non_zero(&core_mask)? > 0 {
        labels.set_to(&Scalar::all(ip::GC_FGD as f64), &core_mask)?;
    } else {
        let m = ip::moments_def(&prior)?;
        let center = Point::new((m.m10 / m.m00) as i32, (m.m01 / m.m00) as i32);
        ip::circle(
            &mut labels,
            center,
            5.min(w / 10).min(h / 10),
            Scalar::all(ip::GC_FGD as f64),
            -1,
            8,
            0,
        )?;
    }
    let outcome = solve(&crop, &mut labels, stop)?;
    for m in labels.data_bytes_mut()? {
        *m = (*m & 1) * 255;
    }
    let mut fg = Mat::default();
    ip::morphology_ex_def(&labels, &mut fg, ip::MORPH_CLOSE, &ellipse(3)?)?;
    let mut stats = Mat::default();
    let mut components = Mat::default();
    let n = ip::connected_components_with_stats_def(
        &fg,
        &mut components,
        &mut stats,
        &mut Mat::default(),
    )?;
    if n > 2 {
        let mut areas = vec![0i32];
        for i in 1..n {
            areas.push(*stats.at_2d::<i32>(i, ip::CC_STAT_AREA)?);
        }
        let cutoff = *areas.iter().max().unwrap() as f64 * 0.05;
        for (v, &i) in fg
            .data_bytes_mut()?
            .iter_mut()
            .zip(components.data_typed::<i32>()?)
        {
            if (areas[i as usize] as f64) < cutoff {
                *v = 0
            }
        }
    }
    // If foreground touches the flood-fill seed, filling holes would
    // make the entire crop foreground. Keep the original instead.
    if *fg.at_2d::<u8>(0, 0)? != 0 {
        return Ok(Outcome::Original);
    }
    let mut flood = fg.try_clone()?;
    ip::flood_fill_def(&mut flood, Point::new(0, 0), Scalar::all(255.))?;
    for (m, &f) in fg.data_bytes_mut()?.iter_mut().zip(flood.data_bytes()?) {
        *m |= !f;
    }
    let new = core::count_non_zero(&fg)?;
    if (new as f64) < old as f64 * 0.4 {
        return Ok(Outcome::Original);
    }
    let mut contours = Vector::<Vector<Point>>::new();
    ip::find_contours(
        &fg,
        &mut contours,
        ip::RETR_EXTERNAL,
        ip::CHAIN_APPROX_NONE,
        Point::new(x, y),
    )?;
    let mut largest = 0.;
    let mut best = Vec::new();
    for c in contours.iter() {
        let a = ip::contour_area_def(&c)?;
        if a > largest {
            best = c.to_vec();
            largest = a;
        }
    }
    ensure!(best.len() >= 3, "No contour");
    let q = ip::bounding_rect(&Vector::<Point>::from_slice(&best))?;
    let enlarged = [
        l.min(q.x),
        t.min(q.y),
        r.max(q.x + q.width),
        b.max(q.y + q.height),
    ];

    o.poly = best;
    // Include any new boundary pixels in color and texture rasterization.
    o.bbox = enlarged.map(|a| a as f32);
    Ok(outcome)
}
