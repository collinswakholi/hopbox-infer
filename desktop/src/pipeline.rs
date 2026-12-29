use crate::{
    calibration::{self, Reading},
    chart::{self, Detector},
    config::*,
    export::Table,
    features,
    labels::Reader,
    refine::Refiner,
    runtime::{self, Adapter},
    segment::{Object, Segmenter},
};
use anyhow::{bail, ensure, Context, Result};
use ccp_detect::ChartDetection;
use opencv::{
    core::{Point, Scalar, Vector},
    imgproc,
    prelude::*,
};
use std::{
    collections::{BTreeMap, HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

struct Engine {
    device: Adapter,
    model: PathBuf,
    stamp: Vec<(u64, std::time::SystemTime)>,
    segment: Segmenter,
    detector: Detector,
    labels: Reader,
}
#[derive(Default)]
pub struct Worker {
    engine: Option<Engine>,
}
struct Progress<'a> {
    send: &'a mut dyn FnMut(Event),
    stop: &'a AtomicBool,
}
impl Progress<'_> {
    fn check(&self) -> Result<()> {
        ensure!(!self.stop.load(Ordering::Relaxed), "Stopped");
        Ok(())
    }
    fn log(&mut self, s: String) {
        (self.send)(Event::Log(s));
    }
}
#[derive(Default)]
struct Summary {
    calibrated: usize,
    rejected: usize,
    missing: usize,
    errors: usize,
    rows: usize,
}
fn plan(job: &Job) -> Result<BTreeMap<PathBuf, Vec<PathBuf>>> {
    ensure!(!job.photos.is_empty(), "Select photos or folders");
    let mut groups = BTreeMap::<PathBuf, Vec<PathBuf>>::new();
    let mut destinations = HashSet::new();
    let mut folders = HashSet::new();
    for p in &job.photos {
        ensure!(image_file(p), "Unsupported file {}", p.display());
        let folder = p.parent().context("Invalid photo path")?.to_owned();
        let name = folder
            .file_name()
            .context("Choose a named folder")?
            .to_string_lossy();
        if job.mode == Mode::Batch {
            if !groups.contains_key(&folder) {
                ensure!(
                    folders.insert(name.to_lowercase()),
                    "Duplicate folder name {name}. Run separately."
                );
                ensure!(
                    !job.output.join(name.as_ref()).try_exists()?,
                    "Output for {name} already exists. Choose a fresh folder."
                );
            }
            let key = (
                name.to_lowercase(),
                p.file_stem().unwrap().to_string_lossy().to_lowercase(),
            );
            ensure!(
                destinations.insert(key),
                "Duplicate output filename for {}",
                p.display()
            );
        }
        groups.entry(folder).or_default().push(p.clone());
    }
    Ok(groups)
}
impl Worker {
    pub fn run(&mut self, job: Job, stop: &AtomicBool, send: impl FnMut(Event)) -> Result<String> {
        let batch = job.mode == Mode::Batch;
        let result = self.process(job, stop, send);
        // DirectML can retain the largest CRAFT feature maps. Keep sessions
        // for the folder run, then return that memory even on cancellation.
        if let Some(engine) = &mut self.engine {
            if batch && engine.device.discrete {
                engine.labels.release_ocr();
            }
        }
        result
    }
    fn process(
        &mut self,
        job: Job,
        stop: &AtomicBool,
        mut send: impl FnMut(Event),
    ) -> Result<String> {
        let start = Instant::now();
        let s = &job.settings;
        s.validate()?;
        let mut p = Progress {
            send: &mut send,
            stop,
        };
        p.check()?;
        ensure!(
            !job.output.as_os_str().is_empty(),
            "Choose an output folder"
        );
        let groups = plan(&job)?;
        let model = s.graph();
        // Each session uses a fixed graph. A replaced bundle or auxiliary model
        // invalidates the sessions even if the user keeps the same filename.
        let stamp = model_stamp(&model)?;
        let device = runtime::select(&s.device)?;
        if self
            .engine
            .as_ref()
            .is_none_or(|e| e.device != device || e.model != model || e.stamp != stamp)
        {
            self.engine = None;
            self.engine = Some(Engine {
                device,
                model,
                stamp,
                segment: Segmenter::new(s)?,
                detector: Detector::default(),
                labels: Reader::default(),
            });
        } else {
            let meta: Bundle = serde_json::from_slice(&fs::read(model.with_extension("json"))?)?;
            ensure!(
                meta.names.values().eq(s.classes.iter().map(|x| &x.source)),
                "Model classes changed. Reload model."
            );
        }
        let e = self.engine.as_mut().unwrap();
        p.log(format!(
            "{} · FP32 · batch {} · {} px · {} · {} files",
            e.device.name,
            s.batch_size,
            s.imgsz,
            s.method,
            job.photos.len()
        ));
        let mut reference = None;
        if let Some(c) = &s.calibration {
            if let Some(path) = &c.reference {
                let img = runtime::read(path).context("Cannot open reference")?;
                let faces = e.charts(&img, s, &mut p)?;
                ensure!(
                    faces.len() == 1,
                    "Reference must contain exactly one detectable chart"
                );
                let a = calibration::measure(&img, &faces[0], c, None)?;
                p.log(a.summary(c));
                ensure!(a.scale.is_some(), "Invalid reference: {}", a.status);
                reference = Some(a);
            }
        }
        p.check()?;
        fs::create_dir_all(&job.output)?;
        let refinement = if s.refine && matches!(job.mode, Mode::Batch | Mode::Detections) {
            let pool = Refiner::new(stop)?;
            p.log(format!(
                "GrabCut enabled · up to {} CPU workers",
                pool.threads()
            ));
            Some(pool)
        } else {
            None
        };
        let refiner = refinement.as_ref();
        if job.mode != Mode::Batch {
            ensure!(job.photos.len() == 1, "Select one photo to preview");
            e.preview(&job, reference.as_ref(), refiner, &mut p)?;
            return Ok(format!(
                "Preview ready · {:.2}s",
                start.elapsed().as_secs_f64()
            ));
        }
        let mut summary = Summary::default();
        let mut done = 0;
        let batch = runtime::batch_limit(&e.device, s.imgsz, s.batch_size);
        if batch < s.batch_size {
            p.log(format!("Memory limit · using batches of {batch} photos"))
        }
        for (folder, photos) in groups {
            p.check()?;
            let dest = job.output.join(folder.file_name().unwrap());
            let staging = tempfile::Builder::new()
                .prefix(".hopbox-")
                .tempdir_in(&job.output)?;
            let dir = staging.path();
            fs::create_dir(dir.join("Chart_Detections"))?;
            fs::create_dir(dir.join("Image_Predictions"))?;
            let mut table = Table::create(dir, s)?;
            std::thread::scope(|scope| -> Result<()> {
                let mut pending = VecDeque::new();
                // A rendezvous channel permits just one decoded frame ahead.
                // The receiver lives inside the scope so every early return
                // unblocks the reader before the staging directory is dropped.
                let prefetched = if photos.len() > 1 && runtime::memory_available(1024 << 20) {
                    let (tx, rx) = std::sync::mpsc::sync_channel(0);
                    let paths = &photos;
                    scope.spawn(move || {
                        for path in paths {
                            if stop.load(Ordering::Relaxed) || tx.send(runtime::read(path)).is_err()
                            {
                                break;
                            }
                        }
                    });
                    Some(rx)
                } else {
                    None
                };
                for paths in photos.chunks(batch) {
                    p.check()?;
                    (p.send)(Event::Progress(
                        done,
                        job.photos.len(),
                        "Finding objects".into(),
                    ));
                    let tick = Instant::now();
                    let mut frames = vec![];
                    let mut names = vec![];
                    for path in paths {
                        p.check()?;
                        let decoded = match &prefetched {
                            Some(rx) => {
                                let frame = rx.recv();
                                // Stop can close the channel while we wait for
                                // a decode. Keep the UI's cancellation contract.
                                p.check()?;
                                frame.context("Photo decoder stopped")?
                            }
                            None => runtime::read(path),
                        };
                        match decoded {
                            Ok(img) => {
                                frames.push(img);
                                names.push(path);
                            }
                            Err(err) if !runtime::oom(&err) => {
                                p.log(format!("Skipped {} · {err:#}", path.display()));
                                summary.errors += 1;
                                done += 1;
                            }
                            Err(err) => return Err(err),
                        }
                    }
                    if frames.is_empty() {
                        continue;
                    }
                    let (objects, mut first_chart) =
                        e.detect_batch(&frames, s, &mut p, done == 0)?;
                    p.log(format!(
                        "Decode + segmentation · {:.3}s / {} photos",
                        tick.elapsed().as_secs_f64(),
                        frames.len()
                    ));
                    for ((path, img), det) in names.into_iter().zip(frames).zip(objects) {
                        p.check()?;
                        let name = path.file_name().unwrap().to_string_lossy();
                        (p.send)(Event::Progress(done, job.photos.len(), name.to_string()));
                        let t = Instant::now();
                        let faces = match first_chart.take() {
                            Some(faces) => faces,
                            None => e.charts(&img, s, &mut p)?,
                        };
                        let Some(face) = faces.into_iter().next() else {
                            summary.missing += 1;
                            p.log(format!("{name} · No chart, skipped"));
                            done += 1;
                            continue;
                        };
                        let a = reading(s, &img, &face, reference.as_ref())?;
                        if let (Some(c), Some(a)) = (&s.calibration, &a) {
                            p.log(format!("{name} · {}", a.summary(c)));
                        }
                        let t1 = Instant::now();
                        p.check()?;
                        let (corrected, report) = match chart::fit(&img, &face, s) {
                            Err(err) if !runtime::oom(&err) => {
                                p.log(format!("{name} · Color fit failed · {err:#}"));
                                summary.errors += 1;
                                done += 1;
                                continue;
                            }
                            v => v?,
                        };
                        let t2 = Instant::now();
                        p.check()?;
                        let qr = match e
                            .labels
                            .read(&corrected, &det, s, &e.device, |line| p.log(line))
                        {
                            Err(err) if !runtime::oom(&err) => {
                                p.log(format!("{name} · Label failed · {err:#}"));
                                "NA".into()
                            }
                            v => v?,
                        };
                        let t3 = Instant::now();
                        p.check()?;
                        drop(img);
                        let parallel = e.device.discrete && runtime::memory_available(512 << 20);
                        // Drain in input order, including when a GPU retry or a
                        // drop in free memory switches the next export to synchronous.
                        let keep_one = parallel
                            && refiner.is_some_and(|r| r.threads() >= 4)
                            && runtime::memory_available(1536 << 20);
                        let drain = pending.len().saturating_sub(usize::from(keep_one));
                        for task in pending.drain(..drain) {
                            finish_export(task, &mut table, &mut p)?;
                        }
                        if let Some(reading) = &a {
                            if reading.scale.is_some() {
                                summary.calibrated += 1
                            } else {
                                summary.rejected += 1
                            }
                        }
                        let output = PhotoExport {
                            name: name.into_owned(),
                            corrected,
                            det,
                            face,
                            reading: a,
                            qr,
                            report,
                            trace: job.trace,
                            timings: [t1 - t, t2 - t1, t3 - t2],
                        };
                        let save = move || output.render(dir, s, parallel, refiner);
                        done += 1;
                        if parallel {
                            pending.push_back(scope.spawn(save));
                        } else {
                            save()?.append(&mut table, &mut p)?;
                        }
                    }
                }
                for task in pending {
                    finish_export(task, &mut table, &mut p)?;
                }
                Ok(())
            })?;
            let folder_rows = table.finish()?;
            (p.send)(Event::Progress(
                done,
                job.photos.len(),
                "Saving results".into(),
            ));
            p.check()?;
            if folder_rows > 0 {
                ensure!(!dest.try_exists()?, "Output already exists");
                fs::rename(dir, &dest)
                    .with_context(|| format!("Cannot finalize {}", dest.display()))?;
                summary.rows += folder_rows;
                p.log(format!(
                    "{folder_rows} rows saved · {}",
                    dest.join("Features.csv").display()
                ));
            } else {
                p.log(format!("{} · No measurable objects", folder.display()));
            }
        }
        Ok(format!(
            "{} rows · {} calibrated · {} withheld · {} missing chart · {} errors · {:.2}s",
            summary.rows,
            summary.calibrated,
            summary.rejected,
            summary.missing,
            summary.errors,
            start.elapsed().as_secs_f64()
        ))
    }
}
fn trace_detections(
    dir: &Path,
    name: &str,
    img: &Mat,
    face: &ChartDetection,
    det: &[Object],
    s: &Settings,
) -> Result<()> {
    fs::write(
        dir.join(format!("{name}.chart.json")),
        serde_json::to_vec(face)?,
    )?;
    let polys = det
        .iter()
        .map(|o| -> Result<_> {
            let digest = if s.classes[o.class].role == Role::Measure {
                Some(features::mask_digest(img, o)?)
            } else {
                None
            };
            Ok(serde_json::json!({
                "class":o.class, "bbox":o.bbox,
                "poly":o.poly.iter().map(|p| [p.x,p.y]).collect::<Vec<_>>(),
                "mask":digest,
            }))
        })
        .collect::<Result<Vec<_>>>()?;
    fs::write(
        dir.join(format!("{name}.json")),
        serde_json::to_vec(&polys)?,
    )?;
    Ok(())
}

// The export task owns just the corrected image and its measurements. It
// cannot retain input frames, model sessions, the CSV writer or UI locks.
struct PhotoExport {
    name: String,
    trace: bool,
    corrected: Mat,
    det: Vec<Object>,
    face: ChartDetection,
    reading: Option<Reading>,
    qr: String,
    report: serde_json::Value,
    timings: [std::time::Duration; 3],
}
impl PhotoExport {
    fn render(
        mut self,
        dir: &Path,
        s: &Settings,
        parallel: bool,
        refiner: Option<&Refiner>,
    ) -> Result<CompletedPhoto> {
        let jpg = Path::new(&self.name).with_extension("jpg");
        let chart_image = || -> Result<_> {
            let start = Instant::now();
            let mut annotated = self.corrected.try_clone()?;
            draw_chart(&mut annotated, &self.face, self.reading.as_ref())?;
            runtime::jpeg(&annotated, &dir.join("Chart_Detections").join(&jpg), false)?;
            Ok(start.elapsed())
        };
        let mut traits = || -> Result<_> {
            let refinement = refiner
                .map(|r| r.apply(&self.corrected, &mut self.det, s))
                .transpose()?;
            if self.trace {
                trace_detections(dir, &self.name, &self.corrected, &self.face, &self.det, s)?;
            }
            let tick = Instant::now();
            let rows = features::Photo {
                name: &self.name,
                qr: &self.qr,
                settings: s,
                report: &self.report,
                reading: self.reading.as_ref(),
            }
            .rows(&self.corrected, &self.det)?;
            Ok((rows, tick.elapsed(), refinement))
        };
        let (image_result, feature_result) = if parallel {
            rayon::join(chart_image, traits)
        } else {
            (chart_image(), traits())
        };
        let chart_duration = image_result?;
        let (rows, elapsed, refinement) = feature_result?;
        let tick = Instant::now();
        if !rows.is_empty() {
            if s.outlines {
                draw_objects(&mut self.corrected, &self.det, s, false)?;
            }
            runtime::jpeg(
                &self.corrected,
                &dir.join("Image_Predictions").join(&jpg),
                false,
            )?;
        }
        let images = (chart_duration + tick.elapsed()).as_secs_f64();
        let [chart, color, label] = self.timings.map(|t| t.as_secs_f64());
        let mut log = format!(
            "{} · {} rows · chart {chart:.3}s · color {color:.3}s · label {label:.3}s · traits {:.3}s · images {images:.3}s",
            self.name, rows.len(), elapsed.as_secs_f64()
        );
        if let Some(status) = refinement {
            log += &format!(" · {status}");
        }
        Ok(CompletedPhoto { rows, log })
    }
}
struct CompletedPhoto {
    rows: Vec<Vec<String>>,
    log: String,
}
impl CompletedPhoto {
    fn append(self, table: &mut Table, p: &mut Progress) -> Result<()> {
        p.check()?;
        table.append(&self.rows)?;
        p.log(self.log);
        Ok(())
    }
}
fn finish_export(
    task: std::thread::ScopedJoinHandle<'_, Result<CompletedPhoto>>,
    table: &mut Table,
    p: &mut Progress,
) -> Result<()> {
    task.join()
        .map_err(|_| anyhow::anyhow!("Photo export interrupted"))??
        .append(table, p)
}
fn reading(
    s: &Settings,
    img: &Mat,
    face: &ChartDetection,
    reference: Option<&Reading>,
) -> Result<Option<Reading>> {
    s.calibration
        .as_ref()
        .map(|c| calibration::measure(img, face, c, reference))
        .transpose()
}
type DetectedBatch = (Vec<Vec<Object>>, Option<Vec<ChartDetection>>);
impl Engine {
    fn detect_batch(
        &mut self,
        frames: &[Mat],
        s: &Settings,
        p: &mut Progress,
        first: bool,
    ) -> Result<DetectedBatch> {
        let adapter = &self.device;
        if first && adapter.generic && !adapter.discrete {
            // Integrated DirectML needs the smaller graph first.
            let chart = self.charts(&frames[0], s, p)?;
            return Ok((self.detect(frames, s, p)?, Some(chart)));
        }
        if !adapter.discrete
            || adapter.generic
            || !self.detector.cold()
            || !runtime::memory_available(1024 << 20)
            || runtime::remaining_vram(adapter).unwrap_or_default() < (6 << 30)
        {
            return Ok((self.detect(frames, s, p)?, None));
        }
        // Cold discrete GPU sessions can start independently. A CPU retry
        // invalidates both GPU sessions, including the speculative result.
        let device = adapter.clone();
        let mut detector = std::mem::take(&mut self.detector);
        let (objects, result) = std::thread::scope(|init| {
            let chart = init.spawn(|| detector.find(&frames[0], &device));
            (self.detect(frames, s, p), chart.join())
        });
        let objects = objects?;
        if self.device != device {
            return Ok((objects, None));
        }
        self.detector = detector;
        let chart = result.map_err(|_| anyhow::anyhow!("Chart initialization interrupted"))?;
        Ok((objects, Some(self.resolve_chart(chart, &frames[0], s, p)?)))
    }
    fn fallback(&mut self) {
        self.segment.clear();
        self.detector = Detector::default();
        self.labels = Reader::default();
        self.device = runtime::cpu();
    }
    fn charts(&mut self, img: &Mat, s: &Settings, p: &mut Progress) -> Result<Vec<ChartDetection>> {
        let chart = self.detector.find(img, &self.device);
        self.resolve_chart(chart, img, s, p)
    }
    fn resolve_chart(
        &mut self,
        chart: Result<Vec<ChartDetection>>,
        img: &Mat,
        s: &Settings,
        p: &mut Progress,
    ) -> Result<Vec<ChartDetection>> {
        match chart {
            Err(err) if self.device.id != "cpu" && (s.device == "auto" || runtime::oom(&err)) => {
                p.log(format!("Chart GPU error · switching to CPU · {err:#}"));
                self.fallback();
                self.detector.find(img, &self.device)
            }
            v => v,
        }
    }
    fn detect(
        &mut self,
        frames: &[Mat],
        s: &Settings,
        p: &mut Progress,
    ) -> Result<Vec<Vec<Object>>> {
        p.check()?;
        match self.segment.batch(frames, s, &self.device) {
            Err(err) if runtime::oom(&err) && frames.len() > 1 => {
                self.segment.clear();
                p.log("Memory pressure · retrying smaller batches".into());
                let (a, b) = frames.split_at(frames.len() / 2);
                let mut out = self.detect(a, s, p)?;
                out.extend(self.detect(b, s, p)?);
                Ok(out)
            }
            Err(err) if self.device.id != "cpu" && (s.device == "auto" || runtime::oom(&err)) => {
                p.log(format!("GPU error · switching to CPU · {err:#}"));
                self.fallback();
                self.segment.batch(frames, s, &self.device)
            }
            r => r,
        }
    }
    fn preview(
        &mut self,
        job: &Job,
        reference: Option<&Reading>,
        refiner: Option<&Refiner>,
        p: &mut Progress,
    ) -> Result<()> {
        let mut img = runtime::read(&job.photos[0])?;
        let s = &job.settings;
        let faces = self.charts(&img, s, p)?;
        let mut summary = "No chart detected".to_string();
        let mut patches = serde_json::Value::Null;
        let mut objects = if job.mode == Mode::Detections {
            self.detect(std::slice::from_ref(&img), s, p)?.remove(0)
        } else {
            vec![]
        };
        if let Some(face) = faces.first() {
            let a = reading(s, &img, face, reference)?;
            summary = format!("{} · {:.0}%", face.chart_type, face.score * 100.);
            if let (Some(a), Some(c)) = (&a, &s.calibration) {
                summary = a.summary(c);
            }
            if job.mode != Mode::Chart {
                p.check()?;
                match chart::fit(&img, face, s) {
                    Ok((corrected, report)) => {
                        img = corrected;
                        if let Some(refiner) = refiner {
                            let status = refiner.apply(&img, &mut objects, s)?;
                            summary += &format!(" · {status}");
                            p.log(status);
                        }
                        patches = plot_colors(&report);
                        if let Some(de) = report["delta_e_2000"]["mean_after"].as_f64() {
                            summary += &format!(" · ΔE {de:.2}")
                        }
                    }
                    Err(e) if job.mode == Mode::Detections => {
                        if refiner.is_some() {
                            summary += " · GrabCut unavailable without color correction";
                        }
                        p.log(format!("Color unavailable · {e}"))
                    }
                    Err(e) => return Err(e),
                }
            }
            if job.mode != Mode::Corrected {
                draw_chart(&mut img, face, a.as_ref())?;
            }
        } else if job.mode != Mode::Detections {
            bail!("No chart found")
        } else if refiner.is_some() {
            summary += " · GrabCut unavailable without a chart";
        }
        if job.mode == Mode::Detections {
            draw_objects(&mut img, &objects, s, true)?;
            summary += &format!(
                " · {} objects",
                objects
                    .iter()
                    .filter(|o| s.classes[o.class].role == Role::Measure)
                    .count()
            );
        }
        p.check()?;
        let path = job.output.join("preview.jpg");
        runtime::jpeg(&img, &path, true)?;
        (p.send)(Event::Preview {
            path,
            summary,
            patches,
        });
        Ok(())
    }
}
fn plot_colors(report: &serde_json::Value) -> serde_json::Value {
    let rows=report["patches"].as_array().map(|rows|rows.iter().map(|p|{
        let rgb=|key:&str|p.get(format!("{key}_display_srgb")).or_else(||p.get(format!("{key}_srgb")));
        serde_json::json!({"name":p["name"],"reference":rgb("reference"),"measured":rgb("measured"),"corrected":rgb("corrected")})
    }).collect::<Vec<_>>());
    serde_json::json!(rows)
}
fn draw_chart(img: &mut Mat, face: &ChartDetection, a: Option<&Reading>) -> Result<()> {
    let width = (img.cols().max(img.rows()) / 700).max(2);
    for (i, q) in face.patch_obbs.iter().enumerate() {
        let valid = a.and_then(|a| a.patches.get(i)?.as_ref());
        let corners = valid
            .map(|p| p.corners)
            .unwrap_or_else(|| q.points().map(|p| [p.x, p.y]));
        let pts = Vector::<Point>::from_slice(
            &corners.map(|[x, y]| Point::new(x.round() as _, y.round() as _)),
        );
        let color = if a.is_some() && valid.is_none() {
            Scalar::new(0., 80., 255., 0.)
        } else {
            Scalar::new(0., 224., 60., 0.)
        };
        imgproc::polylines(img, &pts, true, color, width, imgproc::LINE_AA, 0)?;
    }
    let corners = Vector::<Point>::from_slice(
        &face
            .corners
            .points()
            .map(|v| Point::new(v.x as _, v.y as _)),
    );
    imgproc::polylines(
        img,
        &corners,
        true,
        Scalar::new(0., 0., 255., 0.),
        width + 2,
        imgproc::LINE_AA,
        0,
    )?;
    Ok(())
}
fn draw_objects(img: &mut Mat, objects: &[Object], s: &Settings, all: bool) -> Result<()> {
    let w = (img.cols().max(img.rows()) / 700).max(3);
    for (id, class) in s.classes.iter().enumerate() {
        if class.role == Role::Skip || (!all && class.role != Role::Measure) {
            continue;
        }
        for (n, o) in objects.iter().filter(|o| o.class == id).enumerate() {
            let [x, y, r, b] = o.bbox.map(|v| v as i32);
            imgproc::rectangle(
                img,
                opencv::core::Rect::new(x, y, r - x + 1, b - y + 1),
                Scalar::new(0., 0., 255., 0.),
                w * 3 / 2,
                8,
                0,
            )?;
            imgproc::polylines(
                img,
                &Vector::<Point>::from_slice(&o.poly),
                true,
                Scalar::new(255., 0., 0., 0.),
                w,
                8,
                0,
            )?;
            imgproc::put_text(
                img,
                &format!("{}_ID_{n}", class.display),
                Point::new(x, (y - 5).max(30)),
                imgproc::FONT_HERSHEY_SIMPLEX,
                3.,
                Scalar::all(0.),
                w,
                imgproc::LINE_AA,
                false,
            )?;
        }
    }
    Ok(())
}
