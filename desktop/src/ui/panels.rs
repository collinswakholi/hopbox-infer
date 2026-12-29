use super::*;

pub(super) fn em(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("Semibold".into()))
}
pub(super) fn fonts(ctx: &egui::Context) {
    let root = PathBuf::from(std::env::var_os("WINDIR").unwrap_or_default()).join("Fonts");
    let mut defs = FontDefinitions::default();
    for (name, file) in [("Body", "segoeui.ttf"), ("Strong", "seguisb.ttf")] {
        let mut family = defs.families[&FontFamily::Proportional].clone();
        if let Ok(bytes) = fs::read(root.join(file)) {
            defs.font_data
                .insert(name.into(), FontData::from_owned(bytes).into());
            family.insert(0, name.to_owned());
        }
        defs.families.insert(
            if name == "Body" {
                FontFamily::Proportional
            } else {
                em(14.).family
            },
            family,
        );
    }
    ctx.set_fonts(defs);
}

pub(super) fn child(ui: &mut Ui, key: &str, r: Rect) -> Ui {
    let mut part = ui.new_child(
        UiBuilder::new()
            .id_salt(key)
            .max_rect(r)
            .layout(Layout::top_down(Align::Min)),
    );
    part.set_clip_rect(r.intersect(ui.clip_rect()));
    part
}
pub(super) fn splitter(ui: &Ui, id: &str, r: Rect, vertical: bool) -> f32 {
    let resp = ui
        .interact(r, ui.scope_id().with(id), Sense::drag())
        .on_hover_cursor(if vertical {
            CursorIcon::ResizeHorizontal
        } else {
            CursorIcon::ResizeVertical
        });
    let color = if resp.dragged() || resp.hovered() {
        MINT
    } else {
        LINE
    };
    let axis = if vertical {
        vec2(0., 14.)
    } else {
        vec2(14., 0.)
    };
    ui.painter().line_segment(
        [r.center() - axis, r.center() + axis],
        Stroke::new(3., color),
    );
    if vertical {
        resp.drag_delta().x
    } else {
        resp.drag_delta().y
    }
}
const TRAY: Color = Color::from_rgb(228, 233, 236);
const INK: Color = Color::from_rgb(25, 37, 44);

impl Studio {
    fn header(&mut self, ui: &mut Ui, r: Rect) {
        let c = r.center();
        let p = ui.painter();
        p.line_segment([r.left_bottom(), r.right_bottom()], Stroke::new(1., LINE));
        p.image(
            self.logo.id(),
            Rect::from_center_size(pos2(30., c.y), vec2(34., 34.)),
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color::WHITE,
        );
        p.text(
            pos2(56., c.y - 7.),
            Align2::LEFT_CENTER,
            "HopBox Infer",
            em(17.),
            TEXT,
        );
        p.text(
            pos2(56., c.y + 11.),
            Align2::LEFT_CENTER,
            env!("CARGO_PKG_VERSION"),
            em(11.),
            MUTED,
        );
        if ui
            .interact(
                Rect::from_min_max(r.min, pos2(170., r.bottom())),
                ui.scope_id().with("brand"),
                Sense::click(),
            )
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text("About HopBox Infer")
            .clicked()
        {
            self.about = true;
        }
        let state = if self.worker.is_none() {
            "Offline"
        } else if self.loading {
            "Loading"
        } else if !self.ready {
            "Starting"
        } else if self.busy {
            "Processing"
        } else {
            "Ready"
        };
        p.circle_filled(
            pos2(180., c.y),
            4.,
            if self.ready {
                Color::from_rgb(62, 200, 124)
            } else {
                WARN
            },
        );
        p.text(
            pos2(191., c.y),
            Align2::LEFT_CENTER,
            state,
            FontId::proportional(13.),
            TEXT,
        );
        let t = Rect::from_center_size(c, vec2(317., 39.));
        p.rect(t, 8, INK, Stroke::new(1., LINE), StrokeKind::Inside);
        let mut tabs = child(ui, "previews", t.shrink(3.));
        tabs.horizontal_centered(|ui| {
            ui.spacing_mut().item_spacing.x = 1.;
            for (title, mode) in [
                ("Chart", Some(Mode::Chart)),
                ("Corrected", Some(Mode::Corrected)),
                ("Color plots", None),
                ("Detections", Some(Mode::Detections)),
            ] {
                let active = mode.is_some() && self.stage == mode;
                let enabled = self.current.is_some() && self.ready && !self.lock();
                let btn = Button::new(RichText::new(title).font(em(13.5)))
                    .fill(if active { ACTIVE } else { Color::TRANSPARENT })
                    .stroke(Stroke::NONE)
                    .min_size(vec2(0., 31.));
                let click = ui
                    .add_enabled(enabled, btn)
                    .on_hover_text(if active {
                        "Show original"
                    } else if mode.is_none() {
                        "Compare measured and corrected colors"
                    } else {
                        "Preview selected photo"
                    })
                    .clicked();
                if click {
                    if active {
                        self.original();
                    } else if let Some(m) = mode {
                        if let Err(e) = self.start(m) {
                            self.fail(e)
                        }
                    } else {
                        if self.plots.is_none() {
                            if let Err(e) = self.start(Mode::Corrected) {
                                self.fail(e);
                                return;
                            }
                        }
                        self.show_plots = true;
                    }
                }
            }
        });
        let mut right = child(
            ui,
            "actions",
            Rect::from_min_max(
                t.right_top() + vec2(6., 0.),
                pos2(r.right() - 12., t.bottom()),
            ),
        );
        right.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if ui.button("Exit").clicked() {
                ui.ctx().send_viewport_cmd(ViewportCommand::Close);
            }
            if ui
                .button(if self.focus {
                    "Restore panels"
                } else {
                    "Focus view"
                })
                .clicked()
            {
                self.focus ^= true;
            }
            if r.width() > 1110. {
                ui.label(format!("{} selected", self.selected));
            }
        });
    }
    fn stage(&mut self, ui: &mut Ui, r: Rect) {
        let p = ui.painter_at(r);
        p.rect_filled(r, 10, TRAY);
        let Some(texture) = &self.texture else {
            p.image(
                self.logo.id(),
                Rect::from_center_size(r.center() - vec2(0., 32.), vec2(71., 71.)),
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                Color::WHITE,
            );
            let (title, hint) = if self.current.is_some() {
                ("Loading photo…", "")
            } else if self.folders.is_empty() {
                (
                    "Drop photos or folders here",
                    "Or choose Import folder to get started",
                )
            } else {
                (
                    "Select a photo",
                    "Choose a folder or clear the photo filter",
                )
            };
            p.text(
                r.center() + vec2(0., 24.),
                Align2::CENTER_CENTER,
                title,
                em(17.),
                INK,
            );
            p.text(
                r.center() + vec2(0., 49.),
                Align2::CENTER_CENTER,
                hint,
                FontId::proportional(14.),
                Color::from_rgb(76, 92, 100),
            );
            return;
        };
        let rect = r.shrink2(vec2(12., 43.));
        let response = ui
            .interact(rect, ui.scope_id().with("zoom"), Sense::drag())
            .on_hover_cursor(CursorIcon::Grab);
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            let ratio = (self.zoom * (scroll * 0.0025).exp()).clamp(1., 16.) / self.zoom;
            let center = response.hover_pos().unwrap_or(rect.center()) - rect.center();
            self.pan = self.pan * ratio + center * (1. - ratio);
            self.zoom *= ratio;
        }
        self.pan += response.drag_delta();
        let size = texture.size_vec2();
        let scaled = size * (rect.width() / size.x).min(rect.height() / size.y) * self.zoom;
        let limit = ((scaled - rect.size()) * 0.5).max(Vec2::ZERO);
        self.pan = self.pan.clamp(-limit, limit);
        ui.painter_at(rect).image(
            texture.id(),
            Rect::from_center_size(rect.center() + self.pan, scaled),
            Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
            Color::WHITE,
        );

        let button = Rect::from_min_size(pos2(r.right() - 110., r.top() + 7.), vec2(100., 29.));
        if ui
            .put(
                button,
                Button::new(RichText::new("Reset view").color(INK).font(em(13.)))
                    .fill(Color::from_rgb(243, 247, 249))
                    .stroke(Stroke::new(1., Color::from_rgb(183, 197, 204))),
            )
            .clicked()
        {
            self.zoom = 1.;
            self.pan = Vec2::ZERO;
        }
        let title = match self.stage {
            Some(Mode::Chart) => "Chart",
            Some(Mode::Corrected) => "Corrected",
            Some(Mode::Detections) => "Detections",
            _ => "Original",
        };
        let fname = self.current.as_deref().map(name).unwrap_or_default();
        let footer = r.left_bottom() + vec2(14., -21.);
        let title_rect = p.text(footer, Align2::LEFT_CENTER, title, em(13.), ACTIVE);
        let zoom = p.text(
            r.right_bottom() - vec2(14., 21.),
            Align2::RIGHT_CENTER,
            format!("{:.0}%", self.zoom * 100.),
            em(13.),
            INK,
        );
        let mut file = child(
            ui,
            "filename",
            Rect::from_min_max(
                title_rect.right_center() + vec2(12., -10.),
                zoom.left_center() + vec2(-10., 12.),
            ),
        );
        file.add(Label::new(RichText::new(&fname).color(INK).size(13.)).truncate())
            .on_hover_text(fname);
        if !self.summary.is_empty() {
            let mut summary = child(
                ui,
                "summary",
                Rect::from_min_max(r.min + vec2(13., 11.), button.left_bottom() - vec2(4., 0.)),
            );
            summary
                .add(Label::new(RichText::new(&self.summary).color(INK).size(13.)).truncate())
                .on_hover_text(&self.summary);
        }
    }
    fn sidebar(&mut self, ui: &mut Ui, r: Rect) {
        let mut head = child(
            ui,
            "settings-head",
            Rect::from_min_size(r.min + vec2(13., 4.), vec2(r.width() - 25., 35.)),
        );
        head.horizontal_centered(|ui| {
            ui.label(RichText::new("Run settings").font(em(15.)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let any = self.layout.sections.contains(&true);
                if ui
                    .add(
                        Button::new(
                            RichText::new(if any { "Collapse all" } else { "Expand all" })
                                .size(13.)
                                .color(MINT),
                        )
                        .frame(false),
                    )
                    .on_hover_cursor(CursorIcon::PointingHand)
                    .clicked()
                {
                    self.layout.sections.fill(!any);
                }
            });
        });
        let mut inner = child(
            ui,
            "settings",
            Rect::from_min_max(r.min + vec2(4., 42.), r.max - vec2(5., 56.)),
        );
        ScrollArea::vertical()
            .id_salt("settings-list")
            .auto_shrink([false, false])
            .show(&mut inner, |ui| self.options(ui, r.height() < 580.));
        let bottom = Rect::from_min_max(r.left_bottom() + vec2(0., -56.), r.max);
        ui.painter().line_segment(
            [bottom.left_top(), bottom.right_top()],
            Stroke::new(1., LINE),
        );
        self.run_controls(&mut child(ui, "controls", bottom.shrink2(vec2(11., 7.))));
    }
    fn activity(&mut self, ui: &mut Ui, r: Rect) {
        let mut status = child(
            ui,
            "progress",
            Rect::from_min_size(r.min + vec2(12., 2.), vec2(r.width() - 24., 40.)),
        );
        status.spacing_mut().item_spacing.y = 2.;
        status.horizontal(|ui| {
            let w = ui.available_width() - 60.;
            let label = if !self.error.is_empty() {
                RichText::new(&self.error).color(WARN)
            } else {
                RichText::new(&self.task)
            };
            ui.allocate_ui_with_layout(vec2(w, 23.), Layout::left_to_right(Align::Center), |ui| {
                ui.add(Label::new(label).truncate())
                    .on_hover_text(if self.error.is_empty() {
                        &self.task
                    } else {
                        &self.error
                    });
            });
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(format!("{:.0}%", self.progress * 100.));
            });
        });
        let track = Rect::from_min_size(r.min + vec2(13., 30.), vec2(r.width() - 26., 4.));
        ui.painter().rect_filled(track, 2, RAISED);
        if self.progress > 0. {
            let filled = vec2(track.width() * self.progress.min(1.), track.height());
            ui.painter()
                .rect_filled(Rect::from_min_size(track.min, filled), 2, MINT);
        }
        if self.focus {
            return;
        }
        let mut area = Rect::from_min_max(r.min + vec2(0., 43.), r.max);
        let dy = splitter(
            ui,
            "activity-resize",
            Rect::from_min_size(area.min - vec2(0., 5.), vec2(r.width(), 10.)),
            false,
        );
        if dy != 0. {
            self.layout.activity =
                Some((area.height() - dy).clamp(80., ui.max_rect().height() * 0.45));
        }
        ui.painter()
            .rect_filled(area, 0, Color::from_rgb(23, 27, 29));
        area = area.shrink2(vec2(14., 7.));
        let mut log = child(ui, "events", area);
        log.horizontal(|ui| {
            ui.label(RichText::new("Activity").font(em(14.)).color(MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .add(Button::new(RichText::new("Clear").size(13.).color(MUTED)).frame(false))
                    .on_hover_cursor(CursorIcon::PointingHand)
                    .clicked()
                {
                    self.logs.clear();
                    self.error.clear();
                }
            });
        });
        ScrollArea::vertical()
            .stick_to_bottom(true)
            .show(&mut log, |ui| {
                for s in &self.logs {
                    ui.label(RichText::new(s).size(13.).color(if *s == self.error {
                        WARN
                    } else {
                        TEXT
                    }));
                }
            });
    }
    pub(super) fn layout_ui(&mut self, root: &mut Ui) {
        CentralPanel::default()
            .frame(Frame::new().fill(BACK))
            .show(root, |ui| {
                let all = ui.max_rect();
                self.header(ui, Rect::from_min_size(all.min, vec2(all.width(), 58.)));
                // Reserve a useful preview at laptop widths and high DPI.
                // Size limits grow continuously instead of jumping at 1120 px.
                let extra = (all.width() - 950.).max(0.);
                let height = if self.focus {
                    43.
                } else {
                    let natural = (all.height() - 636.).clamp(84., 132.);
                    43. + self
                        .layout
                        .activity
                        .unwrap_or(natural)
                        .clamp(80., all.height() * 0.45)
                };
                let progress = Rect::from_min_max(all.left_bottom() - vec2(0., height), all.max);
                let r = Rect::from_min_max(
                    all.min + vec2(8., 67.),
                    progress.right_top() - vec2(8., 8.),
                );
                let mut x = r.left();
                let right = self
                    .layout
                    .right
                    .clamp(274., (288. + extra * 0.25).min(560.));
                if !self.focus {
                    let w = self
                        .layout
                        .left
                        .clamp(185., (192. + extra * 0.25).min(540.));
                    let left = Rect::from_min_size(r.min, vec2(w, r.height()));
                    ui.painter()
                        .rect(left, 10, SURFACE, Stroke::new(1., LINE), StrokeKind::Inside);
                    let mut files = child(ui, "library", left.shrink(10.));
                    if self.lock() {
                        files.disable();
                    }
                    self.files(&mut files);
                    let dx = splitter(
                        ui,
                        "library-width",
                        Rect::from_min_size(left.right_top(), vec2(8., r.height())),
                        true,
                    );
                    if dx != 0. {
                        self.layout.left = (w + dx).clamp(185., 540.);
                    }
                    x += w + 8.;
                }
                let settings = Rect::from_min_max(pos2(r.right() - right, r.top()), r.max);
                ui.painter().rect(
                    settings,
                    10,
                    SURFACE,
                    Stroke::new(1., LINE),
                    StrokeKind::Inside,
                );
                self.sidebar(ui, settings);
                let dx = splitter(
                    ui,
                    "settings-width",
                    Rect::from_min_size(settings.min - vec2(8., 0.), vec2(8., r.height())),
                    true,
                );
                if dx != 0. {
                    self.layout.right = (right - dx).clamp(274., 560.);
                }
                self.stage(
                    ui,
                    Rect::from_min_max(pos2(x, r.top()), settings.left_bottom() - vec2(8., 0.)),
                );
                self.activity(ui, progress);
            });
    }
}
