use anyhow::{ensure, Context, Result};
use eframe::egui;
use hopbox_desktop::{
    config::{self, Class, Event, Job, Role},
    runtime,
};
use opencv::{imgproc, prelude::*};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
};

use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
fn list(path: &Path) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
    use std::os::windows::fs::MetadataExt;
    let (mut dirs, mut photos) = (vec![], vec![]);
    for item in fs::read_dir(path).with_context(|| format!("Cannot read {}", path.display()))? {
        let e = item?;
        let n = e.file_name();
        let n = n.to_string_lossy();
        let t = e.file_type()?;
        if t.is_symlink() || (t.is_dir() && e.metadata()?.file_attributes() & 0x400 != 0) {
            continue;
        }
        if t.is_dir() {
            if n.starts_with(['.', '_'])
                || ["_complete", "_Results", "_HopBox", "_HopBox-Infer"]
                    .iter()
                    .any(|s| n.ends_with(s))
                || matches!(&*n, "Chart_Detections" | "Image_Predictions")
            {
                continue;
            }
            dirs.push(e.path())
        } else if t.is_file() && config::image_file(&e.path()) {
            photos.push(e.path())
        }
    }
    for files in [&mut dirs, &mut photos] {
        files.sort_by_cached_key(|p| name(p).to_lowercase());
    }
    Ok((dirs, photos))
}

pub struct Folder {
    pub path: PathBuf,
    pub depth: usize,
    pub end: usize,
    pub photos: Vec<PathBuf>,
    pub checked: bool,
    pub total: usize,
    pub count: usize,
    pub collapsed: bool,
}
impl Folder {
    fn add(out: &mut Vec<Self>, path: PathBuf, depth: usize, photos: Vec<PathBuf>) {
        let total = photos.len();
        out.push(Self {
            path,
            depth,
            end: out.len() + 1,
            photos,
            checked: true,
            total,
            count: total,
            collapsed: false,
        });
    }
}
pub fn scan(paths: Vec<PathBuf>) -> Result<Vec<Folder>> {
    fn visit(path: PathBuf, depth: usize, out: &mut Vec<Folder>) -> Result<usize> {
        let (dirs, photos) = list(&path)?;
        let i = out.len();
        let mut total = photos.len();
        Folder::add(out, path, depth, photos);
        for child in dirs {
            total += visit(child, depth + 1, out)?;
        }
        if total == 0 {
            out.pop();
        } else {
            out[i].end = out.len();
            out[i].total = total;
            out[i].count = total;
        }
        Ok(total)
    }
    let mut out = Vec::new();
    let mut roots = BTreeSet::new();
    let mut loose = BTreeMap::<PathBuf, BTreeSet<PathBuf>>::new();
    for p in paths {
        if p.is_dir() {
            roots.insert(p);
        } else if p.is_file() && config::image_file(&p) {
            loose
                .entry(p.parent().context("No folder")?.to_owned())
                .or_default()
                .insert(p);
        }
    }
    for p in &roots {
        if !p.ancestors().skip(1).any(|a| roots.contains(a)) {
            visit(p.clone(), 0, &mut out)?;
        }
    }
    for (p, files) in loose {
        if !p.ancestors().any(|a| roots.contains(a)) {
            Folder::add(&mut out, p, 0, files.into_iter().collect());
        }
    }
    ensure!(!out.is_empty(), "No supported photos found");
    Ok(out)
}
pub fn check(folders: &mut [Folder], idx: usize, on: bool) {
    let end = folders[idx].end;
    let old = folders[idx].count;
    for f in &mut folders[idx..end] {
        f.checked = on;
        f.count = if on { f.total } else { 0 };
    }
    let count = folders[idx].count;
    for parent in &mut folders[..idx] {
        if parent.end > idx {
            parent.count = parent.count - old + count;
        }
    }
}

pub struct Mapping {
    pub model: Option<PathBuf>,
    pub classes: Vec<Class>,
}
fn legacy_classes(path: &Path) -> Option<Vec<Class>> {
    let raw = fs::read(config::state().parent()?.join("models/classmap.json")).ok()?;
    let maps: Value = serde_json::from_slice(&raw).ok()?;
    let item = maps["maps"]
        .as_array()?
        .iter()
        .find(|item| item["path"].as_str().is_some_and(|p| Path::new(p) == path))?;
    serde_json::from_value(item["rows"].clone()).ok()
}
pub fn load_model(mut path: PathBuf, size: usize) -> Result<Mapping> {
    if path
        .extension()
        .is_some_and(|s| s.eq_ignore_ascii_case("pt"))
    {
        let exe = PathBuf::from(std::env::var_os("HOPBOX_EXPORTER_PYTHON").unwrap_or_default());
        let tool = PathBuf::from(std::env::var_os("HOPBOX_EXPORTER_SCRIPT").unwrap_or_default());
        ensure!(
            exe.is_absolute() && tool.is_absolute() && exe.is_file() && tool.is_file(),
            "Choose an ONNX bundle or configure the external .pt converter. Only convert trusted models."
        );
        let parent = config::state().join("models");
        fs::create_dir_all(&parent)?;
        let cache = parent.join(format!(
            "{}-{}-{size}",
            config::checksum(&path)?,
            &config::checksum(&tool)?[..12]
        ));
        let file = format!("{}_fp32.onnx", path.file_stem().unwrap().to_string_lossy());
        if !cache.join(&file).is_file() {
            let tmp = tempfile::tempdir_in(&parent)?;
            let mut child = Command::new(exe)
                .arg(tool)
                .arg(&path)
                .arg(tmp.path())
                .arg("--imgsz")
                .arg(size.to_string())
                .env_remove("PYTHONPATH")
                .env("PYTHONNOUSERSITE", "1")
                .creation_flags(0x08000000)
                .spawn()?;
            let started = std::time::Instant::now();
            loop {
                if let Some(code) = child.try_wait()? {
                    ensure!(code.success(), "Conversion failed");
                    break;
                }
                if started.elapsed().as_secs() > 600 {
                    let _ = child.kill();
                    let _ = child.wait();
                    anyhow::bail!("Conversion timed out")
                }
                thread::sleep(std::time::Duration::from_millis(200))
            }
            config::bundle(&tmp.path().join(&file))?;
            fs::rename(tmp.path(), &cache)?;
        }
        path = cache.join(file);
    }
    let bundle = config::bundle(&path)?;
    let saved = fs::read(config::state().join(format!("{}.json", bundle.sha256)))
        .ok()
        .and_then(|v| serde_json::from_slice::<Vec<Class>>(&v).ok())
        .or_else(|| legacy_classes(&path));
    let classes = saved
        .filter(|v| v.iter().map(|c| &c.source).eq(bundle.names.values()))
        .unwrap_or_else(|| {
            let mut qr = false;
            let mut card = false;
            bundle
                .names
                .into_values()
                .map(|name| {
                    let lc = name.to_lowercase();
                    let role = if lc.contains("qr") && !qr {
                        qr = true;
                        Role::Qr
                    } else if !card
                        && (lc.contains("card") || lc.contains("chart") || lc.contains("color"))
                    {
                        card = true;
                        Role::Card
                    } else if lc.contains("hop") {
                        Role::Measure
                    } else if lc == "halfcones" {
                        Role::Draw
                    } else {
                        Role::Skip
                    };
                    Class {
                        source: name.clone(),
                        display: name,
                        role,
                    }
                })
                .collect()
        });
    Ok(Mapping {
        model: Some(path),
        classes,
    })
}

pub enum Message {
    Changed(u64, bool),
    Plots(u64, Result<(egui::ColorImage, Vec<u8>)>),
    Event(Event),
    Lost(String),
    Folder(Result<Vec<Folder>>),
    Picture(u64, Result<egui::ColorImage>),
    Mapping(Result<Mapping>),
}
#[derive(Clone)]
pub struct Sender {
    pub tx: mpsc::Sender<Message>,
    pub ctx: egui::Context,
}
impl Sender {
    pub fn post(&self, m: Message) {
        if self.tx.send(m).is_ok() {
            self.ctx.request_repaint()
        }
    }
    pub fn background(&self, f: impl FnOnce() -> Message + Send + 'static) {
        let tx = self.clone();
        thread::spawn(move || tx.post(f()));
    }
    pub fn images(&self) -> mpsc::Sender<(u64, PathBuf)> {
        let tx = self.clone();
        let (send, recv) = mpsc::channel::<(u64, PathBuf)>();
        thread::spawn(move || {
            while let Ok(first) = recv.recv() {
                let (id, path) = recv.try_iter().last().unwrap_or(first);
                tx.post(Message::Picture(id, thumbnail(&path)));
            }
        });
        send
    }
}
pub fn thumbnail(path: &Path) -> Result<egui::ColorImage> {
    let mut img = runtime::read(path)?;
    let scale = 2400. / img.cols().max(img.rows()) as f64;
    if scale < 1. {
        img = runtime::resize(
            &img,
            (img.cols() as f64 * scale).max(1.) as _,
            (img.rows() as f64 * scale).max(1.) as _,
            imgproc::INTER_AREA,
        )?;
    }
    let mut rgb = Mat::default();
    imgproc::cvt_color_def(&img, &mut rgb, imgproc::COLOR_BGR2RGB)?;
    Ok(egui::ColorImage::from_rgb(
        [img.cols() as _, img.rows() as _],
        rgb.data_bytes()?,
    ))
}

// A warm worker owns all sessions. Requests and responses use private pipes.
pub struct Process {
    input: mpsc::Sender<config::Command>,
}
impl Process {
    pub fn start(tx: Sender) -> Result<Self> {
        let mut child = Command::new(std::env::current_exe()?)
            .arg("--worker")
            .creation_flags(0x08000000)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut pipe = child.stdin.take().context("Worker input")?;
        let out = child.stdout.take().context("Worker output")?;
        let (input, rx) = mpsc::channel::<config::Command>();
        thread::spawn(move || {
            for command in rx {
                if serde_json::to_writer(&mut pipe, &command).is_err()
                    || pipe.write_all(b"\n").and_then(|_| pipe.flush()).is_err()
                {
                    break;
                }
                if matches!(command, config::Command::Shutdown) {
                    break;
                }
            }
        });
        thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                match serde_json::from_str(&line) {
                    Ok(e) => tx.post(Message::Event(e)),
                    Err(_) => tx.post(Message::Event(Event::Log(line))),
                }
            }
            let status = child.wait();
            tx.post(Message::Lost(format!("Worker closed · {status:?}")));
        });
        Ok(Self { input })
    }
    pub fn run(&self, job: Job) -> Result<()> {
        self.input
            .send(config::Command::Run(Box::new(job)))
            .context("Worker unavailable")
    }
    pub fn stop(&self) {
        let _ = self.input.send(config::Command::Stop);
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.input.send(config::Command::Shutdown);
    }
}
