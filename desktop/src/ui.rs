use crate::workspace::{self, Folder, Mapping, Message, Process, Sender};
use anyhow::{ensure, Context, Result};
use eframe::egui::{self, Color32 as Color, *};
use hopbox_desktop::config::{Event, Role};
use hopbox_desktop::{calibration::Calibration, config::*, runtime};
use std::{
    collections::VecDeque,
    fs,
    path::{Path, PathBuf},
    sync::mpsc,
};

#[cfg(feature = "ui-check")]
mod check;
mod library;
mod settings;
#[derive(serde::Deserialize, serde::Serialize, Clone, Copy, PartialEq)]
#[serde(default)]
struct LayoutState {
    sections: [bool; 6],
    left: f32,
    right: f32,
    activity: Option<f32>,
    folders: f32,
}
impl Default for LayoutState {
    fn default() -> Self {
        Self {
            sections: [true, false, false, false, false, false],
            left: 272.,
            right: 368.,
            activity: None,
            folders: 84.,
        }
    }
}
impl LayoutState {
    fn load() -> Self {
        let load = |file: &str| -> Option<Self> {
            serde_json::from_slice(&fs::read(state().join(file)).ok()?).ok()
        };
        if let Some(layout) = load("panels.json") {
            return layout;
        }
        let mut layout = load("layout.json").unwrap_or_default();
        // Once only, retire the two-open-section startup preset. Preserve
        // user-defined widths and all other saved expansion combinations.
        if layout.sections == [true, false, false, false, false, true] {
            layout.sections = Self::default().sections;
        }
        if layout.activity == Some(132.) {
            layout.activity = None;
        }
        layout
    }
    fn save(&self) -> Result<()> {
        fs::create_dir_all(state())?;
        fs::write(state().join("panels.json"), serde_json::to_vec(self)?)?;
        Ok(())
    }
}
#[derive(Default)]
struct LibraryState {
    query: String,
    matches: Vec<usize>,
    visible: Vec<usize>,
    cursor: usize,
    jump: bool,
}

mod panels;
use panels::*;
const BACK: Color = Color::from_rgb(36, 41, 44);
const RAISED: Color = Color::from_rgb(55, 60, 64);
const LINE: Color = Color::from_rgb(77, 89, 97);
const SURFACE: Color = Color::from_rgb(42, 49, 54);
const ACTIVE: Color = Color::from_rgb(44, 120, 124);
const MINT: Color = Color::from_rgb(143, 217, 212);
const TEXT: Color = Color::from_rgb(232, 238, 241);
const MUTED: Color = Color::from_rgb(180, 192, 199);
const WARN: Color = Color::from_rgb(255, 195, 117);

#[derive(Clone, PartialEq)]
struct Physical {
    on: bool,
    rectangle: bool,
    width: String,
    height: String,
    minimum: String,
    shared: bool,
    reference: Option<PathBuf>,
    independent: bool,
}
impl Default for Physical {
    fn default() -> Self {
        Self {
            on: false,
            rectangle: false,
            width: String::new(),
            height: String::new(),
            minimum: "12".into(),
            shared: false,
            reference: None,
            independent: false,
        }
    }
}
impl Physical {
    fn options(&self) -> Result<Option<Calibration>> {
        if !self.on {
            return Ok(None);
        }
        let c = Calibration {
            width_mm: self
                .width
                .trim()
                .parse()
                .context("Enter the measured patch size in mm")?,
            height_mm: if self.rectangle {
                Some(
                    self.height
                        .trim()
                        .parse()
                        .context("Enter patch height in mm")?,
                )
            } else {
                None
            },
            minimum: self
                .minimum
                .trim()
                .parse()
                .context("Minimum valid patches must be a whole number from 1 to 140")?,
            independent: self.independent,
            reference: if self.shared {
                Some(self.reference.clone().context("Choose a reference photo")?)
            } else {
                None
            },
        };
        c.validate()?;
        Ok(Some(c))
    }
}
struct Studio {
    layout: LayoutState,
    focus: bool,
    library: LibraryState,
    #[cfg(feature = "ui-check")]
    check: check::Trial,
    active: Option<Mode>,
    preview_id: u64,
    watched: Option<Vec<(PathBuf, u64, std::time::SystemTime)>>,
    last_check: std::time::Instant,
    tx: Sender,
    rx: mpsc::Receiver<Message>,
    images: mpsc::Sender<(u64, PathBuf)>,
    worker: Option<Process>,
    ready: bool,
    busy: bool,
    loading: bool,
    restarted: bool,
    stopping: bool,
    exit: bool,
    temp: tempfile::TempDir,
    settings: Settings,
    adapters: Vec<runtime::Adapter>,
    physical: Physical,
    folders: Vec<Folder>,
    folder: usize,
    current: Option<PathBuf>,
    selected: usize,
    output: String,
    stage: Option<Mode>,
    texture: Option<TextureHandle>,
    logo: TextureHandle,
    generation: u64,
    zoom: f32,
    pan: Vec2,
    summary: String,
    progress: f32,
    task: String,
    logs: VecDeque<String>,
    mapping: Option<Mapping>,
    plots: Option<(TextureHandle, Vec<u8>)>,
    show_plots: bool,
    about: bool,
    error: String,
}
fn name(p: &Path) -> String {
    p.file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned()
}
pub fn run(cpu: bool) -> Result<()> {
    let logo = image::load_from_memory(include_bytes!(
        "../../app/hopbox/static/branding/hopbox.png"
    ))?
    .to_rgba8();
    let (w, h) = logo.dimensions();
    let icon = IconData {
        rgba: logo.into_raw(),
        width: w,
        height: h,
    };
    let viewport = ViewportBuilder::default()
        .with_inner_size([1400., 900.])
        .with_min_inner_size([950., 650.])
        .with_icon(icon.clone());
    #[cfg(feature = "ui-check")]
    let viewport = if std::env::var_os("HOPBOX_CHECK_SMALL").is_some() {
        viewport.with_inner_size([950., 650.])
    } else {
        viewport
    };
    let options = eframe::NativeOptions {
        viewport,
        centered: true,
        ..Default::default()
    };
    eframe::run_native(
        "HopBox Infer",
        options,
        Box::new(move |cc| {
            let ctx = cc.egui_ctx.clone();
            ctx.set_theme(ThemePreference::Dark);
            fonts(&ctx);
            ctx.all_styles_mut(|s| {
                s.visuals = Visuals::dark();
                s.spacing.item_spacing = vec2(7., 5.);
                s.spacing.icon_width = 16.;
                s.spacing.icon_width_inner = 10.;
                s.spacing.icon_spacing = 7.;
                s.spacing.button_padding = vec2(10., 6.);
                s.spacing.interact_size.y = 27.;
                s.animation_time = 0.10;
                s.visuals.panel_fill = BACK;
                s.visuals.window_fill = SURFACE;
                s.visuals.extreme_bg_color = BACK;
                s.visuals.widgets.noninteractive.bg_stroke =
                    Stroke::new(1., Color::from_rgb(61, 71, 78));
                for widget in [
                    &mut s.visuals.widgets.inactive,
                    &mut s.visuals.widgets.active,
                    &mut s.visuals.widgets.hovered,
                ] {
                    widget.corner_radius = CornerRadius::same(7);
                    widget.bg_stroke = Stroke::new(1., LINE);
                }
                s.spacing.scroll.bar_width = 6.;
                s.spacing.scroll.floating_width = 3.;
                s.spacing.scroll.dormant_handle_opacity = 0.55;
                s.visuals.widgets.hovered.weak_bg_fill = RAISED;
                s.visuals.widgets.hovered.bg_stroke = Stroke::new(1., MINT);
                s.visuals.widgets.active.weak_bg_fill = SURFACE;
                s.visuals.widgets.active.bg_stroke = Stroke::new(1., MINT);
                s.visuals.widgets.noninteractive.fg_stroke.color = TEXT;
                s.visuals.widgets.inactive.bg_fill = BACK;
                s.visuals.widgets.inactive.weak_bg_fill = BACK;
                s.visuals.widgets.inactive.fg_stroke.color = TEXT;
                s.visuals.selection.bg_fill = ACTIVE;
                s.visuals.selection.stroke.color = Color::WHITE;
                s.visuals.hyperlink_color = MINT;
                s.text_styles
                    .insert(TextStyle::Body, FontId::proportional(14.));
                s.text_styles.insert(TextStyle::Button, em(14.));
                s.text_styles
                    .insert(TextStyle::Small, FontId::proportional(12.5));
            });
            let texture = ctx.load_texture(
                "HopBox",
                ColorImage::from_rgba_unmultiplied([w as _, h as _], &icon.rgba),
                TextureOptions::LINEAR,
            );
            let (sender, rx) = mpsc::channel();
            let tx = Sender { tx: sender, ctx };
            let worker = Process::start(tx.clone())?;
            let mut settings = Settings {
                csv_order: CsvOrder::Grouped,
                ..Default::default()
            };
            if cpu {
                settings.device = "cpu".into()
            }
            Ok(Box::new(Studio {
                layout: LayoutState::load(),
                focus: false,
                library: LibraryState::default(),
                #[cfg(feature = "ui-check")]
                check: Default::default(),
                active: None,
                preview_id: 0,
                watched: None,
                last_check: std::time::Instant::now(),
                images: tx.images(),
                tx,
                rx,
                worker: Some(worker),
                ready: false,
                busy: false,
                loading: false,
                restarted: false,
                stopping: false,
                exit: false,
                temp: tempfile::Builder::new()
                    .prefix("hopbox-previews-")
                    .tempdir()?,
                settings,
                adapters: runtime::adapters(),
                physical: Physical::default(),
                folders: vec![],
                folder: 0,
                current: None,
                selected: 0,
                output: String::new(),
                stage: None,
                texture: None,
                logo: texture,
                generation: 0,
                zoom: 1.,
                pan: Vec2::ZERO,
                summary: String::new(),
                progress: 0.,
                task: "Starting worker".into(),
                logs: VecDeque::new(),
                mapping: None,
                plots: None,
                show_plots: false,
                about: false,
                error: String::new(),
            }))
        }),
    )
    .map_err(|e| anyhow::anyhow!(e.to_string()))
}
impl Studio {
    fn log(&mut self, s: impl Into<String>) {
        if self.logs.len() >= 500 {
            self.logs.pop_front();
        }
        self.logs.push_back(s.into());
    }
    fn fail(&mut self, e: impl ToString) {
        self.error = e.to_string();
        self.log(self.error.clone());
    }
    fn picture(&mut self, path: PathBuf) {
        self.generation += 1;
        self.texture = None;
        self.zoom = 1.;
        self.pan = Vec2::ZERO;
        let _ = self.images.send((self.generation, path));
    }
    fn original(&mut self) {
        self.watched = None;
        self.stage = None;
        self.plots = None;
        self.summary.clear();
        self.show_plots = false;
        if let Some(path) = self.current.clone() {
            self.picture(path)
        } else {
            self.texture = None;
            self.generation += 1;
        }
    }
    fn clear(&mut self) {
        self.library = LibraryState::default();
        self.folders.clear();
        self.folder = 0;
        self.current = None;
        self.selected = 0;
        self.original();
    }
    fn lock(&self) -> bool {
        self.busy || self.loading || self.mapping.is_some()
    }
    fn watch_inputs(&self) -> Result<Vec<(PathBuf, u64, std::time::SystemTime)>> {
        let mut files = model_files(&self.settings.graph());
        files.extend(self.current.clone());
        if self.physical.on && self.physical.shared {
            files.extend(self.physical.reference.clone());
        }
        files
            .into_iter()
            .map(|p| {
                let meta = fs::metadata(&p).with_context(|| format!("Missing {}", p.display()))?;
                Ok((p, meta.len(), meta.modified()?))
            })
            .collect()
    }
    fn refresh_preview(&mut self, ctx: &egui::Context) {
        let Some(watch) = self.watched.as_ref() else {
            return;
        };
        let interval = std::time::Duration::from_secs(2);
        ctx.request_repaint_after(interval);
        if self.last_check.elapsed() >= interval {
            self.last_check = std::time::Instant::now();
            let files = watch.clone();
            let generation = self.generation;
            self.tx.background(move || {
                let stale = files.iter().any(|(path, len, stamp)| {
                    fs::metadata(path).map_or(true, |m| {
                        m.len() != *len || m.modified().ok().as_ref() != Some(stamp)
                    })
                });
                Message::Changed(generation, stale)
            });
        }
    }
    fn start(&mut self, mode: Mode) -> Result<()> {
        ensure!(self.ready && !self.lock(), "Wait for the current task");
        let mut settings = self.settings.clone();
        settings.calibration = self.physical.options()?;
        settings.validate()?;
        let (photos, output) = if mode == Mode::Batch {
            ensure!(
                !self.output.trim().is_empty(),
                "Choose an output folder first"
            );
            ensure!(self.selected > 0, "Select photos first");
            let paths = self
                .folders
                .iter()
                .filter(|f| f.checked)
                .flat_map(|f| f.photos.iter().cloned())
                .collect();
            (paths, PathBuf::from(self.output.trim()))
        } else {
            (
                vec![self.current.clone().context("Select a photo")?],
                self.temp.path().to_path_buf(),
            )
        };
        if mode != Mode::Batch {
            self.watched = Some(self.watch_inputs()?);
        }
        let job = Job {
            settings,
            mode,
            photos,
            output,
            trace: false,
        };
        self.worker.as_ref().context("Worker offline")?.run(job)?;
        if mode != Mode::Batch {
            self.generation += 1;
        }
        self.active = Some(mode);
        self.preview_id = self.generation;
        self.error.clear();
        self.busy = true;
        self.stopping = false;
        self.progress = 0.;
        self.task = if mode == Mode::Batch {
            "Starting batch"
        } else {
            "Preparing preview"
        }
        .into();
        if mode != Mode::Batch {
            self.texture = None;
            self.show_plots = false;
            self.stage = Some(mode);
            self.plots = None;
            self.summary.clear();
        }
        Ok(())
    }
    fn messages(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                Message::Event(e) => match e {
                    Event::Ready => {
                        self.ready = true;
                        self.task = "Waiting".into();
                        self.log("Ready · Models load on first use.");
                    }
                    Event::Log(s) => {
                        if s.to_ascii_lowercase().contains("skipped")
                            || s.contains("warning")
                            || s.contains("No scale")
                            || s.contains("fallback to CPU")
                            || s.contains("failed")
                            || s.contains("switching to CPU")
                        {
                            self.error = s.clone();
                        }
                        self.log(s)
                    }
                    Event::Progress(done, total, label) => {
                        self.progress = done as f32 / total.max(1) as f32;
                        self.task = format!("{done} of {total}  ·  {label}");
                    }
                    Event::Preview {
                        path,
                        summary,
                        patches,
                    } => {
                        if self.preview_id != self.generation || self.stopping {
                            continue;
                        }
                        if self.watch_inputs().ok() != self.watched {
                            self.original();
                            self.fail("Photo, model or reference changed. Refresh the preview.");
                            continue;
                        }
                        self.picture(path);
                        self.preview_id = self.generation;
                        self.summary = summary.clone();
                        self.log(summary);
                        if patches.is_array() {
                            let id = self.generation;
                            self.tx.background(move || {
                                Message::Plots(id, crate::plots::render(&patches))
                            });
                        }
                    }
                    Event::Finished { ok, message } => {
                        let mode = self.active.take();
                        self.busy = false;
                        self.task = if ok {
                            "Complete"
                        } else if self.stopping {
                            "Stopped"
                        } else {
                            "Check Activity"
                        }
                        .into();
                        if ok {
                            self.progress = 1.;
                            self.log(message)
                        } else {
                            if mode != Some(Mode::Batch) && self.stage.is_some() {
                                self.original();
                            }
                            self.fail(message)
                        }
                        self.stopping = false;
                    }
                },
                Message::Changed(id, true) if id == self.generation => {
                    self.original();
                    self.fail("Photo, model or reference changed. Refresh the preview.");
                }
                Message::Lost(reason) => {
                    self.worker = None;
                    self.ready = false;
                    self.busy = false;
                    self.active = None;
                    self.stopping = false;
                    self.task = "Worker disconnected".into();
                    self.original();
                    self.fail(reason);
                    if !self.restarted && !self.exit {
                        self.restarted = true;
                        self.settings.device = "cpu".into();
                        self.log(
                            "Restarting on CPU. Review incomplete results before running again.",
                        );
                        match Process::start(self.tx.clone()) {
                            Ok(p) => self.worker = Some(p),
                            Err(e) => self.fail(e),
                        }
                    }
                }
                Message::Folder(result) => {
                    self.loading = false;
                    match result {
                        Ok(folders) => {
                            self.clear();
                            self.folders = folders;
                            self.selected = self.folders.iter().map(|f| f.photos.len()).sum();
                            self.folder = self
                                .folders
                                .iter()
                                .position(|f| !f.photos.is_empty())
                                .unwrap_or(0);
                            self.rebuild_folders();
                            self.select_folder(self.folder);
                            if self.output.trim().is_empty() {
                                let root = &self.folders[0].path;
                                self.output = root
                                    .with_file_name(format!("{}_HopBox-Infer", name(root)))
                                    .display()
                                    .to_string();
                            }
                            self.log(format!("Imported {} photos", self.selected))
                        }
                        Err(e) => self.fail(e),
                    }
                }
                Message::Plots(id, result) if id == self.generation => match result {
                    Ok((color, png)) => {
                        self.plots = Some((
                            self.tx
                                .ctx
                                .load_texture("plots", color, TextureOptions::LINEAR),
                            png,
                        ))
                    }
                    Err(e) => self.fail(e),
                },
                Message::Picture(id, result) if id == self.generation => match result {
                    Ok(image) => {
                        self.texture = Some(self.tx.ctx.load_texture(
                            "photo",
                            image,
                            TextureOptions::LINEAR,
                        ))
                    }
                    Err(e) => self.fail(e),
                },
                Message::Mapping(result) => {
                    self.loading = false;
                    match result {
                        Ok(m) => self.mapping = Some(m),
                        Err(e) => self.fail(e),
                    }
                }
                _ => {}
            }
        }
    }
    fn import(&mut self, paths: Vec<PathBuf>) {
        if paths.is_empty() || self.lock() {
            return;
        }
        self.error.clear();
        self.loading = true;
        self.tx
            .background(move || Message::Folder(workspace::scan(paths)));
    }
    fn stop(&mut self) {
        if let Some(w) = &self.worker {
            w.stop();
        }
        self.stopping = true;
        self.task = "Stopping after current operation…".into();
    }
    fn dialogs(&mut self, ctx: &egui::Context) {
        if let Some(map) = &mut self.mapping {
            let (mut save, mut cancel) = (false, false);
            Window::new("Detection classes")
                .collapsible(false)
                .resizable(true)
                .show(ctx, |ui| {
                    ui.label("Choose which objects to measure, identify or draw.");
                    ScrollArea::vertical().max_height(410.).show(ui, |ui| {
                        for (id, c) in map.classes.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(&c.source);
                                ui.add(TextEdit::singleline(&mut c.display).desired_width(126.));
                                ComboBox::from_id_salt(("role", id))
                                    .selected_text(format!("{:?}", c.role))
                                    .show_ui(ui, |ui| {
                                        for r in [
                                            Role::Measure,
                                            Role::Draw,
                                            Role::Qr,
                                            Role::Card,
                                            Role::Skip,
                                        ] {
                                            let label = format!("{r:?}");
                                            ui.selectable_value(&mut c.role, r, label);
                                        }
                                    });
                            });
                        }
                    });
                    let mut s = self.settings.clone();
                    s.classes = map.classes.clone();
                    let check = s.validate();
                    if let Err(e) = &check {
                        ui.colored_label(WARN, e.to_string());
                    }
                    ui.horizontal(|ui| {
                        cancel = ui.button("Cancel").clicked();
                        save = ui
                            .add_enabled(check.is_ok(), Button::new("Use this mapping"))
                            .clicked();
                    });
                });
            if save {
                let m = self.mapping.take().unwrap();
                self.settings.model = m.model;
                self.settings.classes = m.classes;
                self.original();
                let model = self.settings.graph();
                let classes = self.settings.classes.clone();
                std::thread::spawn(move || {
                    if let Ok(b) = bundle(&model) {
                        let _ = fs::create_dir_all(state());
                        let _ = fs::write(
                            state().join(format!("{}.json", b.sha256)),
                            serde_json::to_vec(&classes).unwrap(),
                        );
                    }
                });
            }
            if cancel {
                self.mapping = None;
            }
        }
        if let Some((tex, bytes)) = &self.plots {
            Window::new("Color plots")
                .open(&mut self.show_plots)
                .default_width(850.)
                .show(ctx, |ui| {
                    let scale = (ui.available_width() / 1120.)
                        .min(ctx.content_rect().height() * 0.8 / 784.);
                    ui.image((tex.id(), tex.size_vec2() * scale));
                    if ui.button("Export PNG").clicked() {
                        if let Some(p) = rfd::FileDialog::new()
                            .set_file_name("HopBox-color.png")
                            .save_file()
                        {
                            if let Err(e) = fs::write(p, bytes) {
                                self.error = e.to_string();
                            }
                        }
                    }
                });
        }
        Window::new("About HopBox Infer")
            .open(&mut self.about)
            .show(ctx, |ui| {
                ui.heading("HopBox Infer · Rust desktop");
                ui.label(concat!(
                    "Version ",
                    env!("CARGO_PKG_VERSION"),
                    " · Windows x64\nCollins Wakholi · AGPL-3.0-only"
                ));
                ui.label("Measurements estimate dimensions at the chart plane. Validate with a ruler before comparing physical traits.");
                ui.label("Green patch outlines are accepted. Orange outlines are excluded.");
            });
        if ctx.input(|i| i.viewport().close_requested()) && self.busy {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.exit = true;
        }
        if self.exit {
            if self.busy {
                if self.stopping {
                    return;
                }
                Window::new("Stop processing and exit?")
                    .collapsible(false)
                    .show(ctx, |ui| {
                        ui.label("The current folder will be left unfinished.");
                        ui.horizontal(|ui| {
                            if ui.button("Stay").clicked() {
                                self.exit = false
                            }
                            if ui.button("Stop and exit").clicked() {
                                self.stop();
                            }
                        });
                    });
            } else {
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }
    }
}
impl eframe::App for Studio {
    #[cfg(feature = "ui-check")]
    fn raw_input_hook(&mut self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        self.check.input(ctx, raw);
    }
    fn ui(&mut self, ui: &mut Ui, _frame: &mut eframe::Frame) {
        self.messages();
        if !self.lock() {
            let dropped: Vec<_> = ui.input(|i| {
                i.raw
                    .dropped_files
                    .iter()
                    .map(|f| f.path().to_owned())
                    .collect()
            });
            self.import(dropped);
        }
        self.refresh_preview(ui.ctx());
        self.layout_ui(ui);
        self.dialogs(ui.ctx());
        #[cfg(feature = "ui-check")]
        self.check_frame(ui.ctx());
    }
}
impl Drop for Studio {
    fn drop(&mut self) {
        if let Err(e) = self.layout.save() {
            eprintln!("Saving layout: {e}");
        }
    }
}
