use crate::{
    config::{bundle, Settings},
    postprocess,
    runtime::{self, Adapter},
    science,
};
use anyhow::{ensure, Context, Result};
use opencv::{
    core::{Point, Vector},
    imgproc,
    prelude::*,
};
use ort::{session::Session, value::TensorRef};
use std::collections::BTreeMap;
#[derive(Debug)]
pub struct Object {
    pub class: usize,
    pub bbox: [f32; 4],
    pub poly: Vec<Point>,
}
type Shape = [usize; 2];
pub struct Segmenter {
    stride: usize,
    session: Option<([usize; 3], Session)>,
    standby: Option<([usize; 3], Session)>,
    consecutive: usize,
    input: Vec<f32>,
}
impl Segmenter {
    pub fn new(opts: &Settings) -> Result<Self> {
        let b = bundle(&opts.graph())?;
        ensure!(
            b.names.values().eq(opts.classes.iter().map(|x| &x.source)),
            "Class mapping does not match the model"
        );
        Ok(Self {
            stride: b.stride,
            session: None,
            standby: None,
            consecutive: 0,
            input: vec![],
        })
    }
    pub(crate) fn release_standby(&mut self) {
        self.standby = None;
    }
    pub fn clear(&mut self) {
        self.session = None;
        self.consecutive = 0;
        self.release_standby();
        self.input = vec![];
    }
    pub fn batch(
        &mut self,
        frames: &[Mat],
        opts: &Settings,
        device: &Adapter,
    ) -> Result<Vec<Vec<Object>>> {
        let mut groups = BTreeMap::<Shape, Vec<usize>>::new();
        for (i, img) in frames.iter().enumerate() {
            let [h, w] = scaled(img.rows() as _, img.cols() as _, opts.imgsz, opts.imgsz);
            groups
                .entry([h, w].map(|x| x + (opts.imgsz - x) % self.stride))
                .or_default()
                .push(i)
        }
        let mut results: Vec<Vec<Object>> = (0..frames.len()).map(|_| vec![]).collect();
        for ([h, w], ids) in groups {
            let mut timer = runtime::StageTimer::start();
            let key = [ids.len(), h, w];
            // Keep a second model only for actively interleaved shapes.
            // A long run of one shape should cost just one model.
            let interleaved = self.consecutive < 4;
            if self.standby.is_some()
                && (!interleaved
                    || !runtime::memory_available(1024 << 20)
                    || runtime::remaining_vram(device).is_none_or(|b| b < 2 << 30))
            {
                self.release_standby();
            }
            if self.session.as_ref().is_none_or(|x| x.0 != key) {
                self.consecutive = 0;
                // One spare batch-one graph, for alternating portrait,
                // landscape and square inputs. Never retain large batch graphs.
                let keep = interleaved
                    && device.discrete
                    && !device.generic
                    && opts.imgsz <= 2048
                    && ids.len() == 1
                    && self
                        .session
                        .as_ref()
                        .is_some_and(|x| x.0[0] == 1 && x.0[1].max(x.0[2]) <= 2048)
                    && runtime::memory_available(1536 << 20)
                    && runtime::remaining_vram(device).is_some_and(|b| b > 6 << 30);
                if !keep {
                    self.release_standby();
                }
                if self.standby.as_ref().is_some_and(|v| v.0 == key) {
                    std::mem::swap(&mut self.session, &mut self.standby);
                } else {
                    self.standby = if keep { self.session.take() } else { None };
                    self.session = None;
                    let build = || runtime::session(&opts.graph(), device, Some(key));
                    let session = match build() {
                        Err(err) if self.standby.is_some() && runtime::oom(&err) => {
                            self.release_standby();
                            build()?
                        }
                        result => result?,
                    };
                    self.session = Some((key, session));
                }
            }
            self.consecutive = self.consecutive.saturating_add(1);
            let len = ids.len() * 3 * h * w;
            timer.record("segment_session");
            self.input
                .try_reserve(len.saturating_sub(self.input.len()))
                .context("Unable to allocate batch")?;
            self.input.resize(len, 114. / 255.);
            for (id, tensor) in ids.iter().zip(self.input.chunks_exact_mut(3 * h * w)) {
                let img = &frames[*id];
                let [nh, nw] = scaled(img.rows() as _, img.cols() as _, opts.imgsz, opts.imgsz);
                let resized = runtime::resize(img, nw, nh, imgproc::INTER_LINEAR)?;
                let pixels = resized.data_bytes()?;
                let (left, top) = ((w - nw) / 2, (h - nh) / 2);
                use rayon::prelude::*;
                tensor.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
                    let y = i % h;
                    if !(top..top + nh).contains(&y) {
                        row.fill(114. / 255.);
                        return;
                    }
                    row[..left].fill(114. / 255.);
                    row[left + nw..].fill(114. / 255.);
                    let channel = 2 - i / h;
                    let offset = (y - top) * nw * 3;
                    for (value, bgr) in row[left..left + nw]
                        .iter_mut()
                        .zip(pixels[offset..].chunks_exact(3))
                    {
                        *value = bgr[channel] as f32 / 255.;
                    }
                });
            }
            let input = TensorRef::from_array_view(([ids.len(), 3, h, w], self.input.as_slice()))?;
            timer.record("segment_input");
            let out = self.session.as_mut().unwrap().1.run(ort::inputs![input])?;
            timer.record("segment_onnx");
            ensure!(
                out.len() >= 2,
                "Expected segmentation predictions and prototypes"
            );
            let (ps, p) = out[0].try_extract_tensor::<f32>()?;
            let (ms, m) = out[1].try_extract_tensor::<f32>()?;
            ensure!(
                ps.len() == 3
                    && ms.len() == 4
                    && ps[0] == ids.len() as i64
                    && ms[0] == ps[0]
                    && ms.iter().all(|&s| s > 0),
                "Invalid graph output dimensions"
            );
            for (i, &id) in ids.iter().enumerate() {
                let chunk = |n: usize| i * (n / ids.len())..(i + 1) * (n / ids.len());
                let orig = [frames[id].rows() as usize, frames[id].cols() as usize];
                results[id] = decode(
                    &p[chunk(p.len())],
                    [ps[1] as _, ps[2] as _],
                    &m[chunk(m.len())],
                    [ms[1] as _, ms[2] as _, ms[3] as _],
                    orig,
                    [h, w],
                    opts,
                )?;
            }
            timer.record("segment_contours");
            if ids.len() > 1 && device.id == "cpu" {
                drop(out);
                self.clear()
            }
        }
        // Retain at most one 64 MiB tensor across calls. Large batches
        // return their allocation to keep headroom for OCR and chart fits.
        if self.input.capacity() > (64 << 20) / size_of::<f32>() {
            self.input = vec![];
        }
        Ok(results)
    }
}
fn scaled(h: usize, w: usize, th: usize, tw: usize) -> Shape {
    let g = (th as f64 / h as f64).min(tw as f64 / w as f64);
    [h, w].map(|d| ((d as f64 * g).round_ties_even() as usize).max(1))
}
fn sample_support(first: usize, end: usize, full: usize, reduced: usize) -> std::ops::Range<usize> {
    // Match the FP32 pixel-center coordinates in hopbox_mask_roi. The last
    // interpolated point can access both floor(x) and floor(x) + 1.
    let scale = (reduced as f64 / full as f64) as f32;
    let floor =
        |x: usize| ((x as f32 + 0.5) * scale - 0.5).clamp(0., (reduced - 1) as f32) as usize;
    floor(first)..(floor(end - 1) + 2).min(reduced)
}
fn decode(
    p: &[f32],
    ps: Shape,
    m: &[f32],
    [nm, mh, mw]: [usize; 3],
    [h, w]: Shape,
    [ih, iw]: Shape,
    o: &Settings,
) -> Result<Vec<Object>> {
    let nc = o.classes.len();
    let d = 4 + nc + nm;
    ensure!(
        ps.contains(&d) && p.len() == ps[0] * ps[1] && m.len() == nm * mh * mw,
        "Invalid class or mask metadata"
    );
    let n = p.len() / d;
    let at = |i: usize, j: usize| {
        if ps[0] == d {
            p[j * n + i]
        } else {
            p[i * d + j]
        }
    };
    let (mut boxes, mut classes, mut scores, mut ids) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        let mut class = 0;
        for j in 1..nc {
            if at(i, j + 4) > at(i, class + 4) {
                class = j;
            }
        }
        let score = at(i, 4 + class);
        if score <= o.confidence {
            continue;
        }
        let (x, y, dx, dy) = (at(i, 0), at(i, 1), at(i, 2) / 2., at(i, 3) / 2.);
        ensure!(
            [x, y, dx, dy, score].iter().all(|x| x.is_finite()),
            "Nonfinite model output"
        );
        boxes.push([x - dx, y - dy, x + dx, y + dy]);
        classes.push(class as i64);
        scores.push(score);
        ids.push(i);
    }
    let mut keep = vec![0i64; scores.len().min(300)];
    let k = unsafe {
        postprocess::hopbox_nms(
            boxes.as_ptr().cast(),
            scores.as_ptr(),
            classes.as_ptr(),
            scores.len(),
            0.75,
            300,
            keep.as_mut_ptr(),
        )
    };
    let [nh, nw] = scaled(h, w, ih, iw);
    let [ch, cw] = scaled(h, w, mh, mw);
    let mut objects = vec![];
    let mut content = vec![0f32; ch * cw];
    for &idx in &keep[..k] {
        let id = idx as usize;
        let mut bbox = boxes[id];
        for (j, coordinate) in bbox.iter_mut().enumerate() {
            let (dim, new, original) = if j % 2 == 0 { (iw, nw, w) } else { (ih, nh, h) };
            *coordinate = ((*coordinate - ((dim - new) / 2) as f32)
                / (new as f32 / original as f32))
                .clamp(0., original as f32);
        }
        let [x0, y0, x1, y1] = bbox.map(|x| x.ceil() as usize);
        if x1 <= x0 || y1 <= y0 {
            continue;
        }
        // Only materialize prototype values that the unmodified bilinear
        // sampler can read. Keep global coordinates and coefficient order.
        let xs = sample_support(x0, x1, w, cw);
        let ys = sample_support(y0, y1, h, ch);
        for y in ys.clone() {
            content[y * cw + xs.start..y * cw + xs.end].fill(0.);
        }
        for j in 0..nm {
            let coef = at(ids[id], 4 + nc + j);
            for y in ys.clone() {
                let i = (j * mh + y + (mh - ch) / 2) * mw + (mw - cw) / 2 + xs.start;
                let line = &mut content[y * cw + xs.start..y * cw + xs.end];
                for (a, b) in line.iter_mut().zip(&m[i..i + xs.len()]) {
                    *a += coef * b;
                }
            }
        }
        let mut mask = vec![0u8; (x1 - x0) * (y1 - y0)];
        let code = unsafe {
            science::hopbox_mask_roi(
                content.as_ptr(),
                ch,
                cw,
                h,
                w,
                x0,
                y0,
                x1,
                y1,
                mask.as_mut_ptr(),
            )
        };
        ensure!(code == 0, "Mask reconstruction failed");
        let mat = Mat::new_rows_cols_with_data((y1 - y0) as _, (x1 - x0) as _, &mask)?;
        let mut contours = Vector::<Vector<Point>>::new();
        imgproc::find_contours(
            &mat,
            &mut contours,
            imgproc::RETR_EXTERNAL,
            imgproc::CHAIN_APPROX_SIMPLE,
            Point::new(x0 as _, y0 as _),
        )?;
        if contours.is_empty() {
            continue;
        }
        let poly = join(contours.iter().map(|c| c.to_vec()).collect());
        objects.push(Object {
            class: classes[id] as _,
            bbox,
            poly,
        });
    }
    Ok(objects)
}
// Preserve the original forward and reverse traversal of disconnected masks.
fn join(mut paths: Vec<Vec<Point>>) -> Vec<Point> {
    if paths.len() == 1 {
        return paths.pop().unwrap();
    }
    let mut links = vec![Vec::new(); paths.len()];
    for i in 1..paths.len() {
        let (a, b) = (&paths[i - 1], &paths[i]);
        let mut link = [0usize; 2];
        unsafe {
            science::hopbox_closest_contours(
                a.as_ptr().cast(),
                a.len(),
                b.as_ptr().cast(),
                b.len(),
                link.as_mut_ptr(),
            );
        }
        links[i - 1].push(link[0]);
        links[i].push(link[1]);
    }
    let mut out = vec![];
    for (path, pair) in paths.iter_mut().zip(&links) {
        if pair.len() == 2 && pair[0] > pair[1] {
            path.reverse()
        }
        path.rotate_left(*pair.iter().min().unwrap());
        path.push(path[0]);
        if pair.len() == 1 {
            out.extend_from_slice(path)
        } else {
            out.extend_from_slice(&path[..=pair[0].abs_diff(pair[1])])
        }
    }
    for i in (1..paths.len() - 1).rev() {
        out.extend_from_slice(&paths[i][links[i][0].abs_diff(links[i][1])..])
    }
    out
}
#[test]
fn prototype_support_agrees_with_dense_sampler_at_edges() {
    for (w, h, cw, ch) in [(45, 71, 11, 18), (23, 9, 44, 18), (137, 77, 1, 1)] {
        let dense: Vec<_> = (0..cw * ch).map(|i| ((i * 17) % 37) as f32 - 18.).collect();
        for (x0, y0, x1, y1) in [
            (0, 0, 1, 1),
            (w - 3, h - 5, w, h),
            (1, 2, w / 2, h / 2 + 1),
            (0, 0, w, h),
        ] {
            let mut sparse = vec![f32::NAN; cw * ch];
            for y in sample_support(y0, y1, h, ch) {
                for x in sample_support(x0, x1, w, cw) {
                    sparse[y * cw + x] = dense[y * cw + x];
                }
            }
            let sample = |field: &[f32]| {
                let mut values = vec![0; (x1 - x0) * (y1 - y0)];
                let code = unsafe {
                    science::hopbox_mask_roi(
                        field.as_ptr(),
                        ch,
                        cw,
                        h,
                        w,
                        x0,
                        y0,
                        x1,
                        y1,
                        values.as_mut_ptr(),
                    )
                };
                assert_eq!(code, 0);
                values
            };
            assert_eq!(sample(&sparse), sample(&dense));
        }
    }
}
