use super::*;
#[derive(Default)]
pub(super) struct Trial {
    step: usize,
    started: Option<std::time::Instant>,
    frames: Vec<u128>,
    last: Option<std::time::Instant>,
}
impl Trial {
    pub(super) fn input(&self, ctx: &egui::Context, raw: &mut egui::RawInput) {
        use egui::Event as Input;
        if (2..=4).contains(&self.step) {
            match std::env::var("HOPBOX_TRIAL").as_deref() {
                Ok("dropdown") => {
                    let pos = pos2(ctx.content_rect().right() - 120., 186.);
                    raw.events.push(Input::PointerMoved(pos));
                    if self.step >= 3 {
                        raw.events.push(Input::PointerButton {
                            pos,
                            button: PointerButton::Primary,
                            pressed: self.step == 3,
                            modifiers: Modifiers::NONE,
                        });
                    }
                }
                Ok("keyboard") => raw.events.push(Input::Key {
                    key: Key::End,
                    physical_key: Some(Key::End),
                    pressed: self.step == 2,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }),
                _ => {}
            }
        }
    }
}
impl Studio {
    pub(super) fn check_frame(&mut self, ctx: &egui::Context) {
        let Some(path) = std::env::var_os("HOPBOX_CHECK_PNG") else {
            return;
        };
        let trial = std::env::var("HOPBOX_TRIAL").unwrap_or_default();
        self.check
            .started
            .get_or_insert_with(std::time::Instant::now);
        if let Some(last) = self.check.last.replace(std::time::Instant::now()) {
            self.check.frames.push(last.elapsed().as_micros());
        }
        if self.ready && self.check.step == 0 {
            self.check.step += 1;
            self.layout = LayoutState::default();
            if trial == "output" {
                self.layout.sections = [false, false, false, false, false, true];
            }
            self.focus = trial == "focus";
            if trial == "scaled" {
                ctx.set_zoom_factor(1.25);
            }
            if trial == "physical" || trial == "chart" {
                self.layout.sections = [false, false, true, false, false, false];
                self.physical.on = true;
                self.physical.rectangle = true;
                self.physical.width = "10".into();
                if trial == "chart" {
                    self.physical.height = "10".into();
                }
            }
            if trial == "empty" {
                self.check.step = 2;
                return;
            }
            self.import(vec![
                PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../Data/119CANON")
            ]);
        } else if self.ready
            && self.current.is_some()
            && self.texture.is_some()
            && self.check.step == 1
        {
            self.check.step += 1;
            if trial == "chart" || trial == "focus" {
                if let Err(e) = self.start(Mode::Chart) {
                    self.fail(e)
                }
            }
            if trial == "replace" {
                self.physical.on = true;
                self.physical.width = "10".into();
                self.physical.shared = true;
                let reference = self.temp.path().join("test-reference.jpg");
                fs::copy(self.current.as_ref().unwrap(), &reference).unwrap();
                self.physical.reference = Some(reference);
                self.start(Mode::Chart).unwrap();
            }
            if trial == "restart" {
                self.start(Mode::Chart).unwrap();
            }
            if trial == "plots" {
                self.start(Mode::Corrected).unwrap();
                self.show_plots = true;
            }
            if trial == "batch" {
                self.library.query = "IMG_0001.JPG".into();
                self.filter();
                assert_eq!(self.library.matches.len(), 1);
                assert_eq!(self.selected, 11);
                self.output = PathBuf::from(&path)
                    .with_extension("results")
                    .display()
                    .to_string();
                self.start(Mode::Batch).unwrap();
                self.focus = true;
            }
            if trial == "list" {
                let f = &mut self.folders[self.folder];
                f.photos.extend((12..=50_000).map(|n| {
                    f.path.join(format!(
                        "an_extremely_long_filename_for_tray_photo_number_{n}.JPG"
                    ))
                }));
                f.total = f.photos.len();
                f.count = f.total;
                self.selected = f.total;
                self.select_folder(self.folder);
            }
        } else if self.check.step >= 2
            && !self.busy
            && (trial == "empty" || self.texture.is_some())
            && (trial != "plots" || self.plots.is_some())
            || !self.error.is_empty()
        {
            if trial == "replace" && self.error.is_empty() {
                if self.check.step == 2 {
                    assert!(self.summary.contains("patches"));
                    fs::write(self.physical.reference.as_ref().unwrap(), b"invalid").unwrap();
                    self.check.step += 1;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
                return;
            }
            if trial == "restart" && self.check.step == 2 {
                if self.ready && self.restarted {
                    assert_eq!(self.settings.device, "cpu");
                    self.start(Mode::Chart).unwrap();
                    self.check.step += 1;
                }
                ctx.request_repaint_after(std::time::Duration::from_millis(50));
                return;
            }
            if trial == "keyboard" && self.check.step > 6 {
                assert_eq!(self.library.cursor, 10);
            }
            if trial == "batch" {
                self.focus = false;
                assert_eq!(self.selected, 11);
            }
            self.check.step += 1;
            if self.check.step > if trial == "list" { 90 } else { 10 } || !self.error.is_empty() {
                let info = serde_json::json!({"after_first_frame_ms":self.check.started.unwrap().elapsed().as_millis(),"frames_us":self.check.frames,"photos":self.selected,"summary":self.summary,"logs":self.logs,"error":self.error});
                fs::write(
                    PathBuf::from(&path).with_extension("json"),
                    serde_json::to_vec(&info).unwrap(),
                )
                .unwrap();
                eprintln!(
                    "UI {:?} {} {} {}",
                    self.check.started.unwrap().elapsed(),
                    self.selected,
                    self.summary,
                    self.error
                );
                std::env::remove_var("HOPBOX_CHECK_PNG");
                let c = ctx.clone();
                ctx.send_viewport_cmd(ViewportCommand::Screenshot(ScreenshotCallback::new(
                    move |img| {
                        image::save_buffer(
                            path,
                            img.as_raw(),
                            img.width() as _,
                            img.height() as _,
                            image::ColorType::Rgba8,
                        )
                        .unwrap();
                        c.send_viewport_cmd(ViewportCommand::Close);
                        c.request_repaint();
                    },
                )));
            }
        }
        ctx.request_repaint_after(std::time::Duration::from_millis(25));
    }
}
