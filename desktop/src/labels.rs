// CRAFT and text-line grouping follow the EasyOCR-derived reference in
// app/hopbox/inference/ocr_geometry (Apache-2.0 and NAVER MIT notices).
use crate::{
    config::{models, Role, Settings},
    runtime::{self, Adapter},
    science,
    segment::Object,
};
use anyhow::{ensure, Context, Result};
use opencv::{
    core::{self, Point, Point2f, Rect, Size, Vector},
    imgproc,
    prelude::*,
    wechat_qrcode::WeChatQRCode,
};
use ort::{session::Session, value::TensorRef};

#[derive(Default)]
pub struct Reader {
    qr: Option<WeChatQRCode>,
    ocr: Option<Ocr>,
    cpu_only: bool,
}
impl Reader {
    pub(crate) fn has_gpu_session(&self) -> bool {
        self.ocr.is_some() && !self.cpu_only
    }
    pub fn release_ocr(&mut self) {
        self.ocr = None;
        self.cpu_only = false;
    }
    pub fn read(
        &mut self,
        img: &Mat,
        objects: &[Object],
        s: &Settings,
        a: &Adapter,
        mut log: impl FnMut(String),
    ) -> Result<String> {
        if s.qr == "off" || !s.classes.iter().any(|c| c.role == Role::Qr) {
            return Ok("NA".into());
        }
        let hit = objects.iter().find(|o| s.classes[o.class].role == Role::Qr);
        let crop = |pad: f64| -> Result<Rect> {
            let Some(o) = hit else {
                return Ok(Rect::new(0, 0, img.cols(), img.rows()));
            };
            let [x, y, r, b] = o.bbox.map(f64::from);
            let (dx, dy) = ((r - x) * pad, (b - y) * pad);
            let (l, t) = (
                ((x - dx).floor() as i32).max(0),
                ((y - dy).floor() as i32).max(0),
            );
            Ok(Rect::new(
                l,
                t,
                ((r + dx).ceil() as i32).min(img.cols()) - l,
                ((b + dy).ceil() as i32).min(img.rows()) - t,
            ))
        };
        let mut timer = runtime::StageTimer::start();
        if self.qr.is_none() {
            let dir = models().join("qr");
            self.qr = Some(WeChatQRCode::new(
                dir.join("detect.prototxt"),
                dir.join("detect.caffemodel"),
                dir.join("sr.prototxt"),
                dir.join("sr.caffemodel"),
            )?);
        }
        let tags = self
            .qr
            .as_mut()
            .unwrap()
            .detect_and_decode_def(&img.roi(crop(0.)?)?)?;
        timer.record("qr_decode");
        if !tags.is_empty() {
            // Historical QR_info is the Python tuple representation.
            let items = tags
                .iter()
                .map(|s| {
                    let quote = if s.contains('\'') && !s.contains('"') {
                        '"'
                    } else {
                        '\''
                    };
                    let value = s
                        .replace('\\', "\\\\")
                        .replace(quote, &format!("\\{quote}"))
                        .replace('\n', "\\n")
                        .replace('\r', "\\r")
                        .replace('\t', "\\t");
                    format!("{quote}{value}{quote}")
                })
                .collect::<Vec<_>>();
            return Ok(format!(
                "({}{})",
                items.join(", "),
                if items.len() == 1 { "," } else { "" }
            ));
        }
        if s.qr != "qr_ocr" {
            return Ok("NA".into());
        }
        let zone = img.roi(crop(0.9)?)?.try_clone()?;
        let run = |cache: &mut Option<Ocr>, device: &Adapter| -> Result<String> {
            if cache.is_none() {
                let mut timer = runtime::StageTimer::start();
                *cache = Some(Ocr::new(device)?);
                timer.record("ocr_init");
            }
            cache.as_mut().unwrap().text(&zone)
        };
        if self.ocr.is_none() && !self.cpu_only {
            // CRAFT plus recognition added about 4.4 GiB on the test corpus.
            // Keep a margin and never reserve that space on shared graphics.
            self.cpu_only = s.ocr_cpu
                || !a.discrete
                || runtime::remaining_vram(a).unwrap_or_default() < (5u64 << 30);
            if a.id != "cpu" && self.cpu_only {
                log("Using CPU for OCR to conserve graphics memory".into())
            }
        }
        let result = if self.cpu_only {
            run(&mut self.ocr, &runtime::cpu())
        } else {
            run(&mut self.ocr, a)
        };
        let text = match result {
            Err(e) if a.id != "cpu" && !self.cpu_only => {
                log(format!("OCR fallback to CPU · {e:#}"));
                self.ocr = None;
                self.cpu_only = true;
                run(&mut self.ocr, &runtime::cpu())?
            }
            v => v?,
        };
        Ok(if text.is_empty() {
            "NA".into()
        } else {
            format!("OCR({text})")
        })
    }
}

struct Ocr {
    detect: Session,
    recognize: Session,
    alphabet: Vec<char>,
}
type Record = (f64, f64, String);
impl Ocr {
    fn new(a: &Adapter) -> Result<Self> {
        let dir = models().join("ocr");
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("metadata.json"))?)?;
        Ok(Self {
            detect: runtime::session(&dir.join("craft.onnx"), a, None)?,
            recognize: runtime::line_session(&dir.join("english.onnx"))?,
            alphabet: meta["characters"]
                .as_str()
                .context("OCR alphabet")?
                .chars()
                .collect(),
        })
    }
    fn text(&mut self, img: &Mat) -> Result<String> {
        let mut timer = runtime::StageTimer::start();
        let lines = self.lines(img)?;
        timer.record("ocr_detect");
        let mut records = self.read_lines(&lines, false)?;
        if img.rows().min(img.cols()) < 140 {
            let up = runtime::resize(
                img,
                img.cols() as usize * 2,
                img.rows() as usize * 2,
                imgproc::INTER_CUBIC,
            )?;
            let more = self.lines(&up)?;
            records.extend(self.read_lines(&more, false)?);
        }
        if !records.iter().any(|r| r.2.chars().any(|c| c.is_numeric())) {
            records.extend(self.read_lines(&lines, true)?);
        }
        timer.record("ocr_recognize");
        records.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.cmp(&b.2))
        });
        let mut parts = Vec::new();
        for (_, _, s) in records {
            if !s.is_empty() && !parts.contains(&s) {
                parts.push(s)
            }
        }
        Ok(parts.join(" "))
    }
    fn lines(&mut self, img: &Mat) -> Result<Vec<(f64, f64, Mat)>> {
        let scale = (2560. / img.rows().max(img.cols()) as f64).min(1.);
        let [w, h] = [img.cols(), img.rows()].map(|d| (d as f64 * scale) as usize);
        let small = runtime::resize(img, w, h, imgproc::INTER_LINEAR)?;
        let (pw, ph) = (w.next_multiple_of(32), h.next_multiple_of(32));
        let mut input = vec![0f32; pw * ph * 3];
        let bytes = small.data_bytes()?;
        for (c, plane) in input.chunks_exact_mut(pw * ph).enumerate() {
            let mean = [123.675f32, 116.28, 103.53][c];
            let std = [58.395f32, 57.12, 57.375][c];
            plane.fill(-mean / std);
            for j in 0..h {
                for i in 0..w {
                    plane[j * pw + i] = (bytes[(j * w + i) * 3 + 2 - c] as f32 - mean) / std;
                }
            }
        }
        let tensor = TensorRef::from_array_view(([1, 3, ph, pw], input.as_slice()))?;
        let out = self.detect.run(ort::inputs![tensor])?;
        let (dims, data) = out[0].try_extract_tensor::<f32>()?;
        ensure!(dims.len() == 4 && dims[3] == 2, "Invalid CRAFT output");
        let boxes = components(data, dims[1] as usize, dims[2] as usize, 2. / scale)?;
        group(img, boxes)
    }
    fn read_lines(&mut self, lines: &[(f64, f64, Mat)], rotate: bool) -> Result<Vec<Record>> {
        let mut out = vec![];
        for (y, x, crop) in lines {
            let mut best = (String::new(), -1.);
            for turn in 0..if rotate { 3 } else { 1 } {
                let mut tmp = Mat::default();
                let view = if turn == 0 {
                    crop
                } else {
                    core::rotate(
                        crop,
                        &mut tmp,
                        if turn == 1 {
                            core::ROTATE_90_COUNTERCLOCKWISE
                        } else {
                            core::ROTATE_90_CLOCKWISE
                        },
                    )?;
                    &tmp
                };
                let (w, h) = (view.cols() as usize, view.rows() as usize);
                let pixels = view.data_bytes()?;
                let mut candidate = self.line(pixels.to_vec(), w, h)?;
                if candidate.1 < 0.1 {
                    if let Some(enhanced) = contrast_retry(pixels) {
                        let retry = self.line(enhanced, w, h)?;
                        if retry.1 > candidate.1 {
                            candidate = retry
                        }
                    }
                }
                if candidate.1 > best.1 {
                    best = candidate;
                }
            }
            out.push((
                *y,
                *x,
                best.0.split_whitespace().collect::<Vec<_>>().join(" "),
            ));
        }
        Ok(out)
    }
    fn line(&mut self, grey: Vec<u8>, w: usize, h: usize) -> Result<(String, f32)> {
        let width = w.div_ceil(h) * 64;
        let real = (64 * w).div_ceil(h);
        let source =
            image::GrayImage::from_raw(w as _, h as _, grey).context("Invalid text line")?;
        let resized = image::imageops::resize(
            &source,
            real as _,
            64,
            image::imageops::FilterType::CatmullRom,
        );
        let mut input = Vec::with_capacity(width * 64);
        for row in resized.as_raw().chunks_exact(real) {
            for x in 0..width {
                input.push((row[x.min(real - 1)] as f32 / 255. - 0.5) / 0.5);
            }
        }
        let out = self
            .recognize
            .run(ort::inputs![TensorRef::from_array_view((
                [1, 1, 64, width],
                input.as_slice()
            ))?])?;
        let (dims, data) = out[0].try_extract_tensor::<f32>()?;
        ensure!(
            dims.last().copied() == Some(self.alphabet.len() as i64 + 1),
            "Unexpected OCR classes"
        );
        let (mut prev, mut text, mut score, mut n) = (0, String::new(), 1f32, 0usize);
        for row in data.chunks_exact(self.alphabet.len() + 1) {
            let (k, v) = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            if k != 0 {
                score /= row.iter().map(|a| (a - v).exp()).sum::<f32>();
                n += 1;
                if k != prev {
                    text.push(self.alphabet[k - 1]);
                }
            }
            prev = k;
        }
        Ok((
            text,
            if n > 0 {
                score.powf(2. / (n as f32).sqrt())
            } else {
                0.
            },
        ))
    }
}

// An unchanged crop would repeat exactly the same normalization and recognition.
fn contrast_retry(pixels: &[u8]) -> Option<Vec<u8>> {
    if pixels.is_empty() {
        return None;
    }
    let mut vals = pixels.to_vec();
    vals.sort_unstable();
    let percentile = |q: f64| {
        let i = q * (vals.len() - 1) as f64;
        vals[i.floor() as usize] as f64 * (1. - i.fract())
            + vals[i.ceil() as usize] as f64 * i.fract()
    };
    let (low, high) = (percentile(0.1), percentile(0.9));
    if (high - low) / (high + low).max(10.) >= 0.5 {
        return None;
    }
    // Reuse the percentile buffer, writing the transformed pixels in crop order.
    for (out, &v) in vals.iter_mut().zip(pixels) {
        *out = ((v as f64 - low + 25.) * (200. / (high - low).max(10.))).clamp(0., 255.) as u8;
    }
    (vals != pixels).then_some(vals)
}

#[test]
fn retry_only_for_changed_low_contrast_crops() {
    assert_eq!(contrast_retry(&[0, 255, 0, 255]), None);
    assert_eq!(contrast_retry(&[10, 10, 30, 30]), None);
    assert_eq!(contrast_retry(&[255; 16]), None);
    assert_eq!(
        contrast_retry(&[180, 80, 80, 180]),
        Some(vec![250, 50, 50, 250])
    );
}

type Box4 = [Point2f; 4];
fn dist(a: Point2f, b: Point2f) -> f32 {
    (a.x - b.x).hypot(a.y - b.y)
}
fn components(data: &[f32], h: usize, w: usize, factor: f64) -> Result<Vec<Box4>> {
    ensure!(data.len() == h * w * 2, "Invalid OCR map");
    let src = data
        .chunks_exact(2)
        .map(|p| u8::from(p[0] > 0.4 || p[1] > 0.4))
        .collect::<Vec<_>>();
    let cap = src.len().div_ceil(2) + 1;
    let mut labels = vec![0i32; h * w];
    let mut stats = vec![0i32; cap * 5];
    let mut centers = vec![0.; cap * 2];
    let n = unsafe {
        science::hopbox_components(
            src.as_ptr(),
            h,
            w,
            labels.as_mut_ptr(),
            stats.as_mut_ptr(),
            centers.as_mut_ptr(),
            cap,
        )
    };
    ensure!(n >= 0, "Text components failed");
    let mut boxes = vec![];
    for k in 1..n as usize {
        let s = &stats[5 * k..];
        if s[4] < 10 {
            continue;
        }
        let (x, y, bw, bh) = (s[0], s[1], s[2], s[3]);
        let it = ((s[4] as f64 * bw.min(bh) as f64 / (bw * bh) as f64).sqrt() * 2.) as i32;
        let (l, t) = ((x - it).max(0), (y - it).max(0));
        let (rw, rh) = (
            (x + bw + it + 1).min(w as i32) - l,
            (y + bh + it + 1).min(h as i32) - t,
        );
        let mut buf = vec![0u8; (rw * rh) as usize];
        let mut strong = false;
        for j in y..y + bh {
            for i in x..x + bw {
                let pos = j as usize * w + i as usize;
                if labels[pos] == k as i32 && data[2 * pos] > 0.4 {
                    strong |= data[2 * pos] >= 0.7;
                    buf[((j - t) * rw + i - l) as usize] = 255;
                }
            }
        }
        if !strong {
            continue;
        }
        let kernel =
            imgproc::get_structuring_element_def(imgproc::MORPH_RECT, Size::new(it + 1, it + 1))?;
        let mut dilated = Mat::default();
        imgproc::dilate_def(
            &Mat::new_rows_cols_with_data(rh, rw, &buf)?,
            &mut dilated,
            &kernel,
        )?;
        let points = Vector::<Point>::from_iter(
            dilated
                .data_bytes()?
                .iter()
                .enumerate()
                .filter(|(_, v)| **v != 0)
                .map(|(i, _)| Point::new(i as i32 % rw + l, i as i32 / rw + t)),
        );
        if points.is_empty() {
            continue;
        }
        // Recreate the reference angle convention before computing corners.
        // Rounding after a 90° side swap can move a truncated text bound by one pixel.
        let mut rr = imgproc::min_area_rect(&points)?;
        if rr.angle > 0. && rr.angle < 90. {
            std::mem::swap(&mut rr.size.width, &mut rr.size.height);
            rr.angle -= 90.;
        }
        let mut b = [Point2f::default(); 4];
        rr.points(&mut b)?;
        let (w0, h0) = (dist(b[0], b[1]), dist(b[1], b[2]));
        let ratio = w0.max(h0) / (w0.min(h0) + 1e-5);
        if (1. - ratio).abs() <= 0.1 {
            let r = imgproc::bounding_rect(&points)?;
            b = [(0, 0), (1, 0), (1, 1), (0, 1)].map(|(i, j)| {
                Point2f::new(
                    (r.x + i * (r.width - 1)) as _,
                    (r.y + j * (r.height - 1)) as _,
                )
            });
        }
        let start = (0..4)
            .min_by(|&i, &j| (b[i].x + b[i].y).total_cmp(&(b[j].x + b[j].y)))
            .unwrap();
        b.rotate_left(start);
        boxes.push(b.map(|p| {
            Point2f::new(
                ((p.x as f64 * factor) as f32).trunc(),
                ((p.y as f64 * factor) as f32).trunc(),
            )
        }));
    }
    Ok(boxes)
}

fn group(img: &Mat, boxes: Vec<Box4>) -> Result<Vec<(f64, f64, Mat)>> {
    let mut grey = Mat::default();
    imgproc::cvt_color_def(img, &mut grey, imgproc::COLOR_BGR2GRAY)?;
    let mut upright = vec![];
    let mut lines = vec![];
    for [a, b, c, d] in boxes {
        if ((b.y - a.y) / (b.x - a.x).max(10.))
            .abs()
            .max(((c.y - d.y) / (c.x - d.x).max(10.)).abs())
            < 0.1
        {
            let pts = [a, b, c, d];
            let xx = pts.map(|p| p.x as i32);
            let yy = pts.map(|p| p.y as i32);
            upright.push([
                *xx.iter().min().unwrap(),
                *xx.iter().max().unwrap(),
                *yy.iter().min().unwrap(),
                *yy.iter().max().unwrap(),
            ]);
        } else {
            let m = (0.144 * dist(a, d).min(dist(a, b))) as i32 as f32;
            let angle = |u: Point2f, v: Point2f| ((u.y - v.y) / (u.x - v.x).max(10.)).atan().abs();
            let (s, t) = (angle(a, c), angle(b, d));
            let q = [
                a - Point2f::new(s.cos() * m, s.sin() * m),
                b + Point2f::new(t.cos() * m, -t.sin() * m),
                c + Point2f::new(s.cos() * m, s.sin() * m),
                d + Point2f::new(-t.cos() * m, t.sin() * m),
            ];
            let w = dist(q[0], q[1]).max(dist(q[2], q[3])) as i32;
            let h = dist(q[0], q[3]).max(dist(q[1], q[2])) as i32;
            if w.max(h) <= 20 || w.min(h) < 1 {
                continue;
            }
            let dst = [(0, 0), (1, 0), (1, 1), (0, 1)]
                .map(|(x, y)| Point2f::new((x * (w - 1)) as _, (y * (h - 1)) as _));
            let mut crop = Mat::default();
            imgproc::warp_perspective_def(
                &grey,
                &mut crop,
                &imgproc::get_perspective_transform_slice_def(q, dst)?,
                Size::new(w, h),
            )?;
            lines.push((
                q.iter().map(|p| p.y as f64).sum::<f64>() / 4.,
                q.iter().map(|p| p.x as f64).sum::<f64>() / 4.,
                crop,
            ));
        }
    }
    upright.sort_by_key(|r| r[2] + r[3]);
    let mut rows: Vec<Vec<[i32; 4]>> = vec![];
    for r in upright {
        if let Some(last) = rows.last_mut() {
            let y = last.iter().map(|p| (p[2] + p[3]) as f64).sum::<f64>() / last.len() as f64;
            let h = last.iter().map(|p| (p[3] - p[2]) as f64).sum::<f64>() / last.len() as f64;
            if (y - (r[2] + r[3]) as f64).abs() < h {
                last.push(r);
                continue;
            }
        }
        rows.push(vec![r]);
    }
    for mut row in rows {
        row.sort_by_key(|p| p[0]);
        let mut merged: Vec<([i32; 4], i32, i32)> = vec![];
        for r in row {
            let h = r[3] - r[2];
            if let Some((p, sum, n)) = merged.last_mut() {
                let avg = *sum as f64 / *n as f64;
                if (avg - h as f64).abs() < avg * 0.5 && ((r[0] - p[1]) as f64) < 0.7 * h as f64 {
                    p[1] = p[1].max(r[1]);
                    p[2] = p[2].min(r[2]);
                    p[3] = p[3].max(r[3]);
                    *sum += h;
                    *n += 1;
                    continue;
                }
            }
            merged.push((r, h, 1));
        }
        for ([l, r, t, b], _, _) in merged {
            let m = (r - l).min(b - t) / 10;
            if (r - l).max(b - t) + 2 * m <= 20 {
                continue;
            }
            let (x, y) = ((l - m).max(0), (t - m).max(0));
            let (xx, yy) = ((r + m).min(img.cols()), (b + m).min(img.rows()));
            if xx > x && yy > y {
                lines.push((
                    (y + yy) as f64 / 2.,
                    (x + xx) as f64 / 2.,
                    grey.roi(Rect::new(x, y, xx - x, yy - y))?.try_clone()?,
                ))
            }
        }
    }
    for (_, _, img) in &mut lines {
        let (w, h) = (img.cols(), img.rows());
        *img = runtime::resize(
            img,
            (64 * w / w.min(h)) as _,
            (64 * h / w.min(h)) as _,
            imgproc::INTER_LINEAR,
        )?;
    }
    Ok(lines)
}
