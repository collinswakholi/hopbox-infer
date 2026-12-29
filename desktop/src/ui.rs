use crate::workspace::{self, Mapping, Process};
use anyhow::{bail, ensure, Context, Result};
use hopbox_desktop::{
    config::{self, Class, Event as Update, Job, Mode, Settings},
    runtime,
};
use serde_json::{json, Value};
use std::{
    collections::HashSet,
    fs,
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy},
    window::{Icon, WindowBuilder},
};
use wry::{
    http::{Request, Response},
    WebContext, WebViewBuilder,
};
#[cfg(feature = "ui-check")]
mod check;

pub enum Signal {
    Worker(Update),
    Lost(String),
    Close,
    #[cfg(feature = "ui-check")]
    Check(String),
}
// The worker owns a single preview JPEG. Associate it with the precise
// inputs used to generate it, and retire it before another preview starts.
#[derive(PartialEq)]
struct PreviewKey {
    options: Value,
    graph: PathBuf,
    classes: Vec<Class>,
    files: Vec<(u64, std::time::SystemTime)>,
}
impl PreviewKey {
    fn read(mut options: Value, model: &Mapping) -> Result<Self> {
        let graph = model.path();
        let mut files = config::model_stamp(&graph)?;
        for photo in [
            options["image"].as_str(),
            options["calibration"]["reference"].as_str(),
        ]
        .into_iter()
        .flatten()
        {
            let m = fs::metadata(photo)?;
            files.push((m.len(), m.modified()?));
        }
        if options["mode"] == "plots" {
            options["mode"] = json!("corrected")
        }
        Ok(Self {
            options,
            graph,
            classes: model.classes.clone(),
            files,
        })
    }
}
struct State {
    preview: Option<(PreviewKey, Option<Value>)>,
    worker: Process,
    active: Option<u64>,
    serial: u64,
    ready: bool,
    device: String,
    files: HashSet<PathBuf>,
    model: Mapping,
    pending: Option<Mapping>,
    restarted: bool,
}
impl State {
    fn record_preview(&mut self, id: u64, update: &Update) {
        let Update::Preview {
            summary, patches, ..
        } = update
        else {
            return;
        };
        let Some((key, data)) = &mut self.preview else {
            return;
        };
        let plots = patches
            .as_array()
            .map(|rows| json!({"image": key.options["image"], "patches": rows}));
        *data = Some(json!({
            "hit": true,
            "previews": [{"url": format!("/api/preview.jpg?id={id}"), "title": summary}],
            "plots": plots
        }));
    }
}
struct Host {
    state: Mutex<State>,
    scratch: tempfile::TempDir,
    proxy: EventLoopProxy<Signal>,
}
impl Host {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn submit(&self, mut input: Value, preview: bool) -> Result<Value> {
        let key = if preview {
            let model = self.lock().model.clone();
            Some(PreviewKey::read(input.clone(), &model)?)
        } else {
            None
        };
        let mode = if preview {
            serde_json::from_value(input["mode"].take())?
        } else {
            Mode::Batch
        };
        ensure!(preview == (mode != Mode::Batch), "Invalid preview mode");
        let mut photos = vec![];
        if preview {
            photos.push(serde_json::from_value(input["image"].take())?);
        } else {
            for group in input["folders"].as_array_mut().context("Select a folder")? {
                photos.extend(serde_json::from_value::<Vec<PathBuf>>(
                    group["files"].take(),
                )?);
            }
        }
        // Translate the existing form names at the UI boundary only.
        for (from, to) in [
            ("model", "method"),
            ("conf", "confidence"),
            ("qr_mode", "qr"),
            ("save_hops", "outlines"),
            ("do_gc", "gamma"),
            ("do_wb", "white_balance"),
        ] {
            if let Some(v) = input
                .as_object_mut()
                .context("Invalid settings")?
                .remove(from)
            {
                input[to] = v
            }
        }
        let output = if preview {
            self.scratch.path().to_owned()
        } else {
            PathBuf::from(input["output"].as_str().unwrap_or("").trim())
        };
        if input["calibration"]["reference"] == "" {
            bail!("Choose a reference photo")
        }
        if let Some(c) = input["calibration"].as_object_mut() {
            ensure!(
                c.get("minimum").and_then(Value::as_u64).is_some(),
                "Minimum valid patches must be a whole number from 1 to 140"
            );
        }
        let mut settings: Settings = serde_json::from_value(input)?;
        let mut s = self.lock();
        ensure!(s.ready, "Worker is starting");
        ensure!(s.active.is_none(), "A job is already running");
        ensure!(s.pending.is_none(), "Confirm the detection classes first");
        ensure!(
            photos.iter().all(|p| s.files.contains(p)),
            "Import the selected photos again"
        );
        settings.classes = s.model.classes.clone();
        settings.model = s.model.model.clone();
        settings.validate()?;
        if let Some(key) = key {
            s.preview = Some((key, None))
        }
        s.worker.run(Job {
            mode,
            photos,
            settings,
            output,
            trace: false,
        })?;
        s.serial += 1;
        s.active = Some(s.serial);
        Ok(json!({"id":s.serial}))
    }
    fn api(&self, route: &str, req: &Request<Vec<u8>>) -> Result<Value> {
        let mut body: Value = if req.body().is_empty() {
            json!({})
        } else {
            serde_json::from_slice(req.body())?
        };
        let param = |k| parameter(req, k);
        let post = req.method() == "POST";
        let value = match route {
            "/api/about" => {
                json!({
                    "name": "HopBox Infer",
                    "author": "Collins Wakholi",
                    "version": env!("CARGO_PKG_VERSION"),
                    "github": "https://github.com/collinswakholi",
                    "developed": "2026-10-14",
                })
            }
            "/api/ready" => {
                let s = self.lock();
                let a = runtime::select(&s.device)?;
                json!({"ok":s.ready,"text":if s.ready{"Models ready"}else{"Starting worker"},"detail":a.name})
            }
            "/api/backend" if post => {
                let device = body["device"].as_str().unwrap_or("auto");
                runtime::select(device)?;
                self.lock().device = device.into();
                json!({})
            }
            "/api/vram" => {
                let mut choices = vec![json!({"id":"auto","label":"Auto"})];
                let list = runtime::adapters();
                for a in &list {
                    choices.push(json!({"id":a.id,"label":a.name}));
                }
                let requested = param("device");
                let a = runtime::select(&requested)?;
                let memory = runtime::remaining_vram(&a)
                    .filter(|_| a.discrete)
                    .map(|b| format!(" · {:.1} GiB budget", b as f64 / 1073741824.))
                    .unwrap_or_default();
                json!({"devices":choices,"text":format!("{} · FP32{}",a.name,memory),"batch":1})
            }
            "/api/pick" if post => workspace::pick(
                body["purpose"].as_str().unwrap_or(""),
                body["start"].as_str().unwrap_or(""),
            )?,
            "/api/browse" => workspace::browse(&param("path"))?,
            "/api/import" if post => {
                let paths = if body["paths"].is_array() {
                    serde_json::from_value(body["paths"].take())?
                } else {
                    vec![serde_json::from_value(body["path"].take())?]
                };
                let (tree, files) = workspace::scan(paths)?;
                let mut s = self.lock();
                s.files = files;
                s.preview = None;
                tree
            }
            "/api/preview-cache" => {
                let mapping = self.lock().model.clone();
                let key = PreviewKey::read(body, &mapping)?;
                let s = self.lock();
                match &s.preview {
                    Some((old, Some(result))) if old == &key && s.active.is_none() => {
                        result.clone()
                    }
                    _ => json!({"hit":false}),
                }
            }
            "/api/run" | "/api/preview" if post => self.submit(body, route == "/api/preview")?,
            "/api/model" if post => {
                let path: PathBuf = serde_json::from_value(body["path"].take())?;
                let mapping =
                    workspace::load_model(path, body["imgsz"].as_u64().unwrap_or(2048) as usize)?;
                let description = mapping.describe(true);
                let mut s = self.lock();
                ensure!(s.active.is_none(), "Stop the current job first");
                s.pending = Some(mapping);
                description
            }
            "/api/model" => {
                let s = self.lock();
                s.pending
                    .as_ref()
                    .unwrap_or(&s.model)
                    .describe(s.pending.is_some())
            }
            "/api/model/cancel" if post => {
                let mut s = self.lock();
                s.pending = None;
                s.model.describe(false)
            }
            "/api/model/map" if post => {
                let classes: Vec<Class> = serde_json::from_value(body["rows"].take())?;
                let path: PathBuf = serde_json::from_value(body["path"].take())?;
                let bundle = config::bundle(&path)?;
                ensure!(
                    bundle.names.values().eq(classes.iter().map(|c| &c.source)),
                    "Class names changed, reload the model"
                );
                let mut s = self.lock();
                ensure!(s.active.is_none(), "Stop the current job first");
                let mapping = s.pending.as_ref().unwrap_or(&s.model);
                ensure!(mapping.path() == path, "Choose this model first");
                fs::create_dir_all(config::state())?;
                fs::write(
                    config::state().join(format!("{}.json", bundle.sha256)),
                    serde_json::to_vec(&classes)?,
                )?;
                s.model = Mapping {
                    model: mapping.model.clone(),
                    classes,
                };
                s.pending = None;
                s.model.describe(false)
            }
            "/api/exit" if post => {
                let _ = self.proxy.send_event(Signal::Close);
                json!({})
            }
            uri if uri.starts_with("/api/jobs/") && uri.ends_with("/stop") && post => {
                let s = self.lock();
                if s.active
                    .is_some_and(|id| uri == format!("/api/jobs/{id}/stop"))
                {
                    s.worker.stop()
                }
                json!({})
            }
            _ => bail!("Unknown application request"),
        };
        Ok(value)
    }
    fn resource(&self, req: Request<Vec<u8>>) -> Result<(&'static str, Vec<u8>)> {
        let route = req.uri().path();
        let data = match route {
            "/" => (
                "text/html; charset=utf-8",
                include_bytes!(concat!(env!("OUT_DIR"), "/index.html")).to_vec(),
            ),
            "/static/app.js" => (
                "text/javascript; charset=utf-8",
                include_bytes!(concat!(env!("OUT_DIR"), "/app.js")).to_vec(),
            ),
            "/static/app.css" => (
                "text/css; charset=utf-8",
                concat!(
                    include_str!("../../app/hopbox/static/app.css"),
                    "\n",
                    include_str!("../web/desktop.css")
                )
                .as_bytes()
                .to_vec(),
            ),
            "/static/branding/hopbox.png" => ("image/png", LOGO.to_vec()),
            "/static/branding/hopbox.ico" => (
                "image/x-icon",
                include_bytes!("../../app/hopbox/static/branding/hopbox.ico").to_vec(),
            ),
            "/api/preview.jpg" => (
                "image/jpeg",
                fs::read(self.scratch.path().join("preview.jpg"))?,
            ),
            "/api/photo" => {
                let file = PathBuf::from(parameter(&req, "path"));
                ensure!(
                    self.lock().files.contains(&file),
                    "Photo is outside the import"
                );
                match file
                    .extension()
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .to_str()
                {
                    Some("jpg" | "jpeg") => ("image/jpeg", fs::read(file)?),
                    Some("png") => ("image/png", fs::read(file)?),
                    Some("bmp") => ("image/bmp", fs::read(file)?),
                    _ => {
                        let output = tempfile::NamedTempFile::new_in(self.scratch.path())?;
                        runtime::jpeg(&runtime::read(&file)?, output.path(), true)?;
                        ("image/jpeg", fs::read(output.path())?)
                    }
                }
            }
            _ => (
                "application/json",
                serde_json::to_vec(&self.api(route, &req)?)?,
            ),
        };
        Ok(data)
    }
}
const LOGO: &[u8] = include_bytes!("../../app/hopbox/static/branding/hopbox.png");
fn parameter(req: &Request<Vec<u8>>, key: &str) -> String {
    url::form_urlencoded::parse(req.uri().query().unwrap_or_default().as_bytes())
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.into_owned())
        .unwrap_or_default()
}
fn respond(host: &Host, req: Request<Vec<u8>>) -> Response<Vec<u8>> {
    let (status, mime, bytes) = match host.resource(req) {
        Ok((mime, bytes)) => (200, mime, bytes),
        Err(err) => (
            if err.to_string().contains("already running") {
                409
            } else {
                400
            },
            "application/json",
            json!({"error":format!("{err:#}")}).to_string().into_bytes(),
        ),
    };
    Response::builder()
        .status(status)
        .header("Content-Type", mime)
        .header("Cache-Control", "no-store")
        .header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; object-src 'none'; \
             base-uri 'none'; frame-src 'none'; form-action 'none'; img-src 'self' data: blob:",
        )
        .body(bytes)
        .unwrap()
}
pub fn run(cpu: bool) -> Result<()> {
    let events = EventLoopBuilder::<Signal>::with_user_event().build();
    let proxy = events.create_proxy();
    let model = Mapping {
        model: None,
        classes: config::defaults(),
    };
    let state = State {
        preview: None,
        worker: Process::start(proxy.clone())?,
        active: None,
        serial: 0,
        ready: false,
        device: if cpu { "cpu" } else { "auto" }.into(),
        files: HashSet::new(),
        model,
        pending: None,
        restarted: false,
    };
    let host = Arc::new(Host {
        state: Mutex::new(state),
        scratch: tempfile::Builder::new()
            .prefix("hopbox-preview")
            .tempdir()?,
        proxy,
    });
    let logo = image::load_from_memory(LOGO)?.to_rgba8();
    let (w, h) = logo.dimensions();
    let icon = Icon::from_rgba(logo.into_raw(), w, h)?;
    let window = WindowBuilder::new()
        .with_title("HopBox Infer")
        .with_window_icon(Some(icon))
        .with_inner_size(LogicalSize::new(1400., 900.))
        .with_min_inner_size(LogicalSize::new(950., 650.))
        .build(&events)?;
    let mut context = WebContext::new(Some(config::state().join("WebView2")));
    let backend = host.clone();
    let builder = WebViewBuilder::new_with_web_context(&mut context)
        .with_background_color((36, 41, 44, 255))
        .with_navigation_handler(|url| {
            matches!(
                url.as_str(),
                "hopbox://localhost/" | "http://hopbox.localhost/" | "https://hopbox.localhost/"
            )
        })
        .with_new_window_req_handler(|url, _| {
            if url == "https://github.com/collinswakholi" {
                let _ = std::process::Command::new("explorer.exe").arg(url).spawn();
            }
            wry::NewWindowResponse::Deny
        })
        .with_asynchronous_custom_protocol("hopbox".into(), move |_, req, responder| {
            let host = backend.clone();
            thread::spawn(move || responder.respond(respond(&host, req)));
        })
        .with_initialization_script(format!(
            "window.startCpu={cpu}; window.defaultMethod={};",
            json!(Settings::default().method)
        ))
        .with_url("hopbox://localhost/");
    #[cfg(feature = "ui-check")]
    let builder = check::attach(builder, host.proxy.clone());
    let view = builder.build(&window)?;
    let mut closing = false;
    events.run(move |event, _, flow| {
        *flow = ControlFlow::Wait;
        let _ = &window;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                if host.lock().active.is_some() {
                    let _ = view.evaluate_script("document.getElementById('exit').click()");
                } else {
                    *flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(Signal::Close) => {
                let s = host.lock();
                closing = true;
                if s.active.is_some() {
                    s.worker.stop()
                } else {
                    *flow = ControlFlow::Exit;
                }
            }
            Event::UserEvent(Signal::Worker(update)) => {
                let mut s = host.lock();
                if matches!(update, Update::Ready) {
                    s.ready = true;
                }
                if let Some(id) = s.active {
                    s.record_preview(id, &update);
                    let message = serde_json::to_string(&update).unwrap_or_default();
                    let _ = view.evaluate_script(&format!("window.workerEvent?.({id},{message})"));
                    if matches!(update, Update::Finished { .. }) {
                        s.active = None;
                        if closing {
                            *flow = ControlFlow::Exit;
                        }
                    }
                }
            }
            Event::UserEvent(Signal::Lost(error)) => {
                let mut s = host.lock();
                s.ready = false;
                s.preview = None;
                if let Some(id) = s.active.take() {
                    let e = json!({"Finished":{"ok":false,"message":error}});
                    let _ = view.evaluate_script(&format!("window.workerEvent?.({id},{e})"));
                }
                if closing {
                    *flow = ControlFlow::Exit;
                } else if !s.restarted {
                    s.restarted = true;
                    s.device = "cpu".into();
                    if let Ok(worker) = Process::start(host.proxy.clone()) {
                        s.worker = worker;
                        let _ = view.evaluate_script(concat!(
                            "document.getElementById('compute').value='cpu';",
                            "log('Worker stopped. Restarting on CPU.');watchReady();"
                        ));
                        return;
                    }
                    let _ = view.evaluate_script(
                        "showBackendError('Failed to start CPU worker. Reopen HopBox Infer.')",
                    );
                } else {
                    let _ = view.evaluate_script(
                        "showBackendError('Worker unavailable. Reopen HopBox Infer.')",
                    );
                }
            }
            #[cfg(feature = "ui-check")]
            Event::UserEvent(Signal::Check(m)) => check::receive(&window, &view, &host.proxy, m),
            _ => {}
        }
    })
}
