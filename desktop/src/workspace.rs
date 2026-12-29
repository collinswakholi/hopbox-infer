use crate::ui::Signal;
use anyhow::{ensure, Context, Result};
use hopbox_desktop::config::{self, Class, Event, Job, Role};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
};
use tao::event_loop::EventLoopProxy;

fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
fn entry(p: PathBuf) -> Value {
    json!({"name":name(&p),"path":p})
}
fn list(path: &Path, importing: bool) -> Result<(Vec<PathBuf>, Vec<PathBuf>)> {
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
            if importing
                && (n.starts_with(['.', '_'])
                    || ["_complete", "_Results", "_HopBox", "_HopBox-Infer"]
                        .iter()
                        .any(|s| n.ends_with(s))
                    || matches!(&*n, "Chart_Detections" | "Image_Predictions"))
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
pub fn browse(path: &str) -> Result<Value> {
    let path = if path.is_empty() {
        PathBuf::from(std::env::var_os("USERPROFILE").context("Home directory")?)
    } else {
        path.into()
    };
    let (dirs, files) = list(&path, false)?;
    let drives: Vec<_> = ('A'..='Z')
        .map(|d| format!("{d}:\\"))
        .filter(|d| Path::new(d).exists())
        .collect();
    Ok(json!({
        "path": path,
        "drives": drives,
        "parent": path.parent(),
        "dirs": dirs.into_iter().map(entry).collect::<Vec<_>>(),
        "files": files.into_iter().map(entry).collect::<Vec<_>>(),
    }))
}
pub fn pick(purpose: &str, start: &str) -> Result<Value> {
    let mut picker = rfd::FileDialog::new();
    if Path::new(start).is_dir() {
        picker = picker.set_directory(start);
    }
    if purpose == "import" {
        return Ok(match picker.pick_folders() {
            Some(paths) => json!({"paths":paths}),
            None => json!({"cancelled":true}),
        });
    }
    let path = match purpose {
        "output" => picker.pick_folder(),
        "model" => picker
            .add_filter("Detection model", &["onnx", "pt"])
            .pick_file(),
        "reference" => picker
            .add_filter(
                "Reference photo",
                &["jpg", "jpeg", "png", "tif", "tiff", "bmp"],
            )
            .pick_file(),
        _ => anyhow::bail!("Unknown picker"),
    };
    Ok(json!({"path":path,"cancelled":path.is_none()}))
}
fn node(path: &Path, photos: Vec<PathBuf>, children: Vec<Value>) -> Value {
    let total = photos.len()
        + children
            .iter()
            .map(|v| v["total"].as_u64().unwrap_or_default() as usize)
            .sum::<usize>();
    json!({"name":name(path),"path":path,"total":total,"images":photos.into_iter().map(entry).collect::<Vec<_>>(),"children":children})
}
pub fn scan(paths: Vec<PathBuf>) -> Result<(Value, HashSet<PathBuf>)> {
    fn visit(path: &Path, allowed: &mut HashSet<PathBuf>) -> Result<Value> {
        let (dirs, photos) = list(path, true)?;
        allowed.extend(photos.iter().cloned());
        let mut children = vec![];
        for d in dirs {
            let child = visit(&d, allowed)?;
            if child["total"] != 0 {
                children.push(child)
            }
        }
        Ok(node(path, photos, children))
    }
    let mut allowed = HashSet::new();
    let mut trees = vec![];
    let mut folders = BTreeSet::new();
    let mut loose = BTreeMap::<PathBuf, BTreeSet<PathBuf>>::new();
    for p in paths {
        if p.is_dir() {
            folders.insert(p);
        } else if p.is_file() && config::image_file(&p) {
            loose
                .entry(p.parent().context("Choose a folder")?.to_owned())
                .or_default()
                .insert(p);
        }
    }
    for path in &folders {
        if path.ancestors().skip(1).any(|p| folders.contains(p)) {
            continue;
        }
        let tree = visit(path, &mut allowed)?;
        if tree["total"] != 0 {
            trees.push(tree);
        }
    }
    for (dir, files) in loose {
        if dir.ancestors().any(|p| folders.contains(p)) {
            continue;
        }
        allowed.extend(files.iter().cloned());
        trees.push(node(&dir, files.into_iter().collect(), vec![]));
    }
    ensure!(!trees.is_empty(), "No supported photos found");
    let tree = if trees.len() == 1 {
        trees.remove(0)
    } else {
        let dir = PathBuf::from(trees[0]["path"].as_str().unwrap_or(""));
        node(dir.parent().unwrap_or(&dir), vec![], trees)
    };
    Ok((tree, allowed))
}

#[derive(Clone, Default)]
pub struct Mapping {
    pub model: Option<PathBuf>,
    pub classes: Vec<Class>,
}
impl Mapping {
    pub fn path(&self) -> PathBuf {
        self.model
            .clone()
            .unwrap_or_else(|| config::models().join("hops_fp32.onnx"))
    }
    pub fn describe(&self, pending: bool) -> Value {
        let path = self.path();
        let classes:Vec<_>=self.classes.iter().enumerate().map(|(index,c)|json!({"index":index,"source":c.source,"display":c.display,"role":c.role})).collect();
        json!({"name":name(&path),"path":path,"classes":classes,"count":classes.len(),"needs_map":pending})
    }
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

// A warm worker owns all sessions. Requests and responses use private pipes.
pub struct Process {
    input: mpsc::Sender<config::Command>,
}
impl Process {
    pub fn start(tx: EventLoopProxy<Signal>) -> Result<Self> {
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
                let e = serde_json::from_str(&line).unwrap_or(Event::Log(line));
                if tx.send_event(Signal::Worker(e)).is_err() {
                    break;
                }
            }
            let status = child.wait();
            let _ = tx.send_event(Signal::Lost(format!("Worker closed · {status:?}")));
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
