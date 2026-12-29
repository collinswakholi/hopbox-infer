use super::*;
fn label(ui: &mut Ui, s: &str) {
    ui.label(RichText::new(s).font(em(13.)).color(TEXT));
}
fn note(ui: &mut Ui, s: &str) {
    ui.label(RichText::new(s).size(13.).color(MUTED));
}
fn primary(text: &str, w: f32) -> Button<'_> {
    Button::new(RichText::new(text).color(Color::WHITE))
        .fill(ACTIVE)
        .stroke(Stroke::NONE)
        .min_size(vec2(w, 40.))
}
fn field(ui: &mut Ui, id: &str, value: &mut String, hint: &str) {
    ui.add_sized(
        [ui.available_width(), 33.],
        TextEdit::singleline(value)
            .id_salt(id)
            .margin(Margin::symmetric(9, 7))
            .hint_text(hint),
    );
}

fn chevron(p: &Painter, center: Pos2, open: bool) {
    let dy = if open { -2. } else { 2. };
    p.add(Shape::line(
        vec![
            center + vec2(-4.5, -dy),
            center + vec2(0., dy),
            center + vec2(4.5, -dy),
        ],
        Stroke::new(1.5, if open { MINT } else { MUTED }),
    ));
}

fn pick<T: Clone + PartialEq>(ui: &mut Ui, id: &str, value: &mut T, choices: &[(T, &str)]) {
    let current = choices
        .iter()
        .find(|(v, _)| v == value)
        .map_or("Select", |c| c.1);
    let w = ui.available_width();
    ComboBox::from_id_salt(id)
        .selected_text(current)
        .icon(|ui, rect, _, open| chevron(ui.painter(), rect.center(), open))
        .width(w)
        .truncate()
        .show_ui(ui, |ui| {
            ui.set_min_width(w - 16.);
            ui.spacing_mut().item_spacing.y = 3.;
            ui.spacing_mut().interact_size.y = 32.;
            for (v, label) in choices {
                ui.selectable_value(value, v.clone(), *label)
                    .on_hover_cursor(CursorIcon::PointingHand);
            }
        });
}
impl Studio {
    fn physical(&mut self, ui: &mut Ui) {
        let p = &mut self.physical;
        let toggle = ui.checkbox(
            &mut p.on,
            RichText::new("Measure in millimeters").font(em(14.)),
        );
        if !p.on {
            return;
        }
        label(ui, "Patch shape");
        pick(
            ui,
            "shape",
            &mut p.rectangle,
            &[(false, "Square"), (true, "Rectangular")],
        );
        note(
            ui,
            if p.rectangle {
                "Measure the colored face along chart columns and rows."
            } else {
                "Measure the colored square, excluding gaps."
            },
        );
        ui.columns(2, |cols| {
            label(
                &mut cols[0],
                if p.rectangle {
                    "Width (mm)"
                } else {
                    "Patch side (mm)"
                },
            );
            field(&mut cols[0], "width", &mut p.width, "Enter size");
            if p.rectangle {
                label(&mut cols[1], "Height (mm)");
                field(&mut cols[1], "height", &mut p.height, "Enter size");
            } else {
                label(&mut cols[1], "Minimum valid patches");
                field(&mut cols[1], "minimum", &mut p.minimum, "1 – 140");
            }
        });
        if p.rectangle {
            label(ui, "Minimum valid patches");
            field(ui, "min-rect", &mut p.minimum, "1 – 140");
        }
        label(ui, "Calibration scope");
        pick(
            ui,
            "scope",
            &mut p.shared,
            &[(false, "Each photo"), (true, "Reference photo")],
        );
        if p.shared {
            ui.columns(2, |cols| {
                let w = cols[0].available_width();
                if cols[0]
                    .add_enabled(
                        self.current.is_some(),
                        Button::new("Use current").min_size(vec2(w, 32.)),
                    )
                    .clicked()
                {
                    p.reference = self.current.clone();
                }
                if cols[1]
                    .add_sized([w, 32.], Button::new("Browse…"))
                    .clicked()
                {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Photo", &["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
                        .pick_file()
                    {
                        p.reference = Some(path);
                    }
                }
            });
            if let Some(path) = &p.reference {
                ui.colored_label(MINT, name(path))
                    .on_hover_text(path.display().to_string());
                note(
                    ui,
                    "Keep the same setup. Spacing changes above 3% withhold metrics.",
                );
            }
        }
        label(ui, "Scale method");
        pick(
            ui,
            "scale",
            &mut p.independent,
            &[(false, "Combined"), (true, "Independent axes")],
        );
        if let Err(e) = p.options() {
            ui.colored_label(WARN, e.to_string());
        } else {
            note(
                ui,
                "Chart preview marks valid patches in green and rejected patches in orange.",
            );
        }
        if toggle.changed() {
            toggle.scroll_to_me(Some(Align::Min));
        }
    }

    fn model_controls(&mut self, ui: &mut Ui) {
        ui.add(
            Label::new(
                self.settings
                    .model
                    .as_ref()
                    .map(|p| name(p))
                    .unwrap_or_else(|| "hops_fp32.onnx".into()),
            )
            .truncate(),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.button("Load model").clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Model", &["onnx", "pt"])
                    .pick_file()
                {
                    let size = self.settings.imgsz;
                    self.loading = true;
                    self.tx
                        .background(move || Message::Mapping(workspace::load_model(path, size)));
                }
            }
            if ui.button("Classes").clicked() {
                self.mapping = Some(Mapping {
                    model: self.settings.model.clone(),
                    classes: self.settings.classes.clone(),
                });
            }
            if ui.button("Reset").clicked() {
                self.settings.model = None;
                self.settings.classes = defaults();
            }
        });
    }
    fn detection(&mut self, ui: &mut Ui) {
        label(ui, "Compute device");
        let mut devices = vec![("auto".to_owned(), "Automatic")];
        devices.extend(
            self.adapters
                .iter()
                .map(|a| (a.id.clone(), a.name.as_str())),
        );
        if !devices.iter().any(|(id, _)| id == "cpu") {
            devices.push(("cpu".into(), "CPU only"));
        }
        pick(ui, "device", &mut self.settings.device, &devices);
        if self.settings.device == "auto" {
            if let Some(a) = self.adapters.first() {
                note(ui, &format!("{} · FP32", a.name));
            }
        }
        ui.columns(2, |cols| {
            label(&mut cols[0], "Batch size");
            pick(
                &mut cols[0],
                "batch",
                &mut self.settings.batch_size,
                &[
                    (1, "1 photo"),
                    (2, "2 photos"),
                    (4, "4 photos"),
                    (8, "8 photos"),
                ],
            );
            label(&mut cols[1], "Image size (px)");
            let w = cols[1].available_width();
            cols[1].add_sized(
                [w, 32.],
                DragValue::new(&mut self.settings.imgsz)
                    .range(640..=4096)
                    .speed(32),
            );
        });
        if !self.settings.imgsz.is_multiple_of(32) {
            ui.colored_label(WARN, "Size must be a multiple of 32.");
        }
        label(ui, "Confidence");
        let mut pct = (self.settings.confidence * 100.).round() as i32;
        ui.spacing_mut().slider_width = ui.available_width() - 55.;
        ui.style_mut().visuals.slider_trailing_fill = true;
        if ui.add(Slider::new(&mut pct, 1..=99).suffix("%")).changed() {
            self.settings.confidence = pct as f32 / 100.;
        }
        ui.checkbox(&mut self.settings.refine, "Refine edges with GrabCut")
            .on_hover_text(
                "Refines hop masks before measurement. Thread count adjusts automatically.",
            );
        if self.settings.refine {
            note(
                ui,
                "Changes measured contours. Threads scale automatically.",
            );
        }
    }
    fn settings_body(&mut self, ui: &mut Ui, index: usize) {
        match index {
            0 => self.detection(ui),
            1 => self.model_controls(ui),
            2 => self.physical(ui),
            3 => {
                label(ui, "Color method");
                pick(
                    ui,
                    "method",
                    &mut self.settings.method,
                    &[
                        ("ccm".into(), "CCM 3×3"),
                        ("rpcc2".into(), "RPCC2"),
                        ("rpcc3".into(), "RPCC3"),
                    ],
                );
                ui.checkbox(&mut self.settings.gamma, "Gamma correction");
                ui.checkbox(&mut self.settings.white_balance, "White balance");
            }
            4 => {
                pick(
                    ui,
                    "qr",
                    &mut self.settings.qr,
                    &[
                        ("qr_ocr".into(), "QR code, then printed text"),
                        ("qr".into(), "QR code only"),
                        ("off".into(), "Off"),
                    ],
                );
                if self.settings.qr == "qr_ocr" {
                    ui.checkbox(&mut self.settings.ocr_cpu, "Use CPU for OCR")
                        .on_hover_text(
                        "Reduces GPU memory use. Intel graphics already uses CPU text recognition.",
                    );
                }
            }
            _ => {
                label(ui, "Output folder");
                ui.horizontal(|ui| {
                    ui.add_sized(
                        [ui.available_width() - 83., 33.],
                        TextEdit::singleline(&mut self.output)
                            .margin(Margin::symmetric(8, 7))
                            .hint_text("Folder for results"),
                    )
                    .on_hover_text(&self.output);
                    if ui.add_sized([76., 33.], Button::new("Browse")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.output = path.display().to_string();
                        }
                    }
                });
                label(ui, "CSV column order");
                pick(
                    ui,
                    "csv",
                    &mut self.settings.csv_order,
                    &[
                        (CsvOrder::Grouped, "Grouped by category"),
                        (CsvOrder::Original, "Original order"),
                    ],
                );
                ui.checkbox(&mut self.settings.outlines, "Save hop outlines");
            }
        }
    }
    pub(super) fn options(&mut self, ui: &mut Ui, compact: bool) {
        let snapshot = (self.settings.clone(), self.physical.clone());
        let s = &self.settings;
        let summaries = [
            format!("{} px · {:.0}%", s.imgsz, s.confidence * 100.),
            name(&s.graph()),
            if self.physical.on { "On" } else { "Off" }.to_owned(),
            s.method.to_uppercase(),
            match &*s.qr {
                "qr_ocr" => "QR + OCR",
                "qr" => "QR",
                _ => "Off",
            }
            .into(),
            if s.csv_order == CsvOrder::Grouped {
                "Grouped CSV"
            } else {
                "Original CSV"
            }
            .into(),
        ];
        ui.spacing_mut().item_spacing.y = 0.;
        for (i, title) in [
            "Detection",
            "Detection model",
            "Physical measurements",
            "Color correction",
            "Label reading",
            "Output",
        ]
        .into_iter()
        .enumerate()
        {
            let (r, resp) = ui.allocate_exact_size(
                vec2(ui.available_width(), if compact { 32. } else { 39. }),
                Sense::click(),
            );
            if resp.clicked() {
                self.layout.sections[i] ^= true;
            }
            let open = self.layout.sections[i];
            if open && resp.clicked() {
                resp.scroll_to_me(Some(Align::Min));
            }
            if resp.hovered() || resp.has_focus() {
                ui.painter().rect_filled(r, 5, RAISED);
            }
            resp.on_hover_cursor(CursorIcon::PointingHand);
            let p = ui.painter();
            let y = r.center().y;
            let a = r.left() + 10.;
            let b = r.right() - 11.;
            p.line_segment(
                [r.left_top(), r.right_top()],
                Stroke::new(1., LINE.gamma_multiply(0.7)),
            );
            chevron(p, pos2(b - 3., y), open);
            let start = p
                .text(
                    pos2(a, y),
                    Align2::LEFT_CENTER,
                    title,
                    em(14.),
                    if open { MINT } else { TEXT },
                )
                .right()
                + 6.;
            if !open && b - start > 42. {
                let width = b - start - 20.;
                let text =
                    p.layout_no_wrap(summaries[i].clone(), FontId::proportional(12.5), MUTED);
                if text.size().x <= width {
                    p.galley(
                        pos2(b - 20. - text.size().x, y - text.size().y / 2.),
                        text,
                        MUTED,
                    );
                }
            }
            if open {
                Frame::new()
                    .inner_margin(Margin {
                        left: 10,
                        right: 9,
                        top: 0,
                        bottom: if compact { 7 } else { 13 },
                    })
                    .show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.spacing_mut().item_spacing.y = if compact { 3. } else { 5. };
                        ui.spacing_mut().interact_size.y = if compact { 28. } else { 31. };
                        ui.add_enabled_ui(!self.lock(), |ui| self.settings_body(ui, i));
                    });
            }
        }
        if snapshot.0 != self.settings || snapshot.1 != self.physical {
            self.error.clear();
            if self.stage.is_some() {
                self.original()
            }
        }
    }
    pub(super) fn run_controls(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let width = ui.available_width() - 78.;
            if ui
                .add_enabled(
                    self.ready && !self.lock() && self.selected > 0,
                    primary("Run folders", width),
                )
                .clicked()
            {
                if self.output.trim().is_empty() {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        self.output = path.display().to_string()
                    } else {
                        return;
                    }
                }
                if let Err(e) = self.start(Mode::Batch) {
                    self.fail(e)
                }
            }
            if ui
                .add_enabled(
                    self.busy && !self.stopping,
                    Button::new("Stop").min_size(vec2(70., 40.)),
                )
                .clicked()
            {
                self.stop()
            }
        });
    }
}
