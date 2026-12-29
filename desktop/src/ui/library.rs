use super::*;

impl Studio {
    pub(super) fn rebuild_folders(&mut self) {
        self.library.visible.clear();
        let mut idx = 0;
        while let Some(f) = self.folders.get(idx) {
            self.library.visible.push(idx);
            idx = if f.collapsed { f.end } else { idx + 1 };
        }
    }
    pub(super) fn filter(&mut self) {
        let q = self.library.query.to_lowercase();
        self.library.matches = self.folders[self.folder]
            .photos
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (q.is_empty() || name(p).to_lowercase().contains(&q)).then_some(i))
            .collect();
        self.select_photo(0);
    }
    pub(super) fn select_folder(&mut self, idx: usize) {
        self.folder = idx;
        self.library.query.clear();
        self.filter();
    }
    fn select_photo(&mut self, idx: usize) {
        self.library.cursor = idx;
        self.library.jump = true;
        let path = self
            .library
            .matches
            .get(idx)
            .map(|&j| self.folders[self.folder].photos[j].clone());
        if self.current != path {
            self.current = path;
            self.original();
        }
    }
    fn tree(&mut self, ui: &mut Ui) {
        let mut change = None;
        let mut toggle = None;
        let mut folder = None;
        ScrollArea::vertical()
            .id_salt("folders")
            .auto_shrink([false, false])
            .show_rows(ui, 29., self.library.visible.len(), |ui, range| {
                for i in range {
                    let idx = self.library.visible[i];
                    let f = &self.folders[idx];
                    let (rect, row) =
                        ui.allocate_exact_size(vec2(ui.available_width(), 29.), Sense::click());
                    if idx == self.folder || row.hovered() {
                        ui.painter().rect_filled(
                            rect,
                            6,
                            if idx == self.folder {
                                ACTIVE.gamma_multiply(0.58)
                            } else {
                                RAISED
                            },
                        );
                    }
                    let x = rect.left() + 6. + (f.depth as f32 * 13.).min(rect.width() * 0.3);
                    let y = rect.center().y;
                    let pos = pos2(x + 8., y);
                    let mut on = f.count == f.total;
                    let check = ui.put(
                        Rect::from_center_size(pos, vec2(18., 20.)),
                        Checkbox::without_text(&mut on)
                            .indeterminate(f.count > 0 && f.count != f.total),
                    );
                    if check.changed() {
                        change = Some((idx, on));
                    }
                    if f.end > idx + 1 {
                        let b = ui.put(
                            Rect::from_center_size(pos + vec2(23., 0.), vec2(21., 22.)),
                            Button::new(if f.collapsed { "▸" } else { "▾" }).frame(false),
                        );
                        if b.clicked() {
                            toggle = Some(idx);
                        }
                    } else {
                        let r = Rect::from_center_size(pos + vec2(23., 1.), vec2(13., 10.));
                        ui.painter()
                            .rect_stroke(r, 1, Stroke::new(1., MINT), StrokeKind::Inside);
                        ui.painter().line_segment(
                            [r.left_top() + vec2(0., -1.), r.left_top() + vec2(5., -1.)],
                            Stroke::new(2., MINT),
                        );
                    }
                    let count = ui.painter().text(
                        pos2(rect.right() - 6., y),
                        Align2::RIGHT_CENTER,
                        f.total,
                        FontId::proportional(12.),
                        MINT,
                    );
                    let p = ui.painter_at(Rect::from_min_max(
                        rect.min,
                        pos2(count.left() - 4., rect.bottom()),
                    ));
                    p.text(
                        pos2(x + 45., y),
                        Align2::LEFT_CENTER,
                        name(&f.path),
                        em(13.),
                        TEXT,
                    );
                    if row.clicked() {
                        folder = Some(idx);
                    }
                    row.on_hover_cursor(CursorIcon::PointingHand)
                        .on_hover_text(f.path.display().to_string());
                }
            });
        if let Some((idx, on)) = change {
            workspace::check(&mut self.folders, idx, on);
            self.selected = self
                .folders
                .iter()
                .filter(|f| f.depth == 0)
                .map(|f| f.count)
                .sum();
        }
        if let Some(idx) = toggle {
            self.folders[idx].collapsed ^= true;
            self.rebuild_folders();
        }
        if let Some(idx) = folder {
            self.select_folder(idx);
        }
    }
    fn list(&mut self, ui: &mut Ui) {
        let n = self.library.matches.len();
        let h = 30.;
        let step = h + ui.spacing().item_spacing.y;
        let mut scroll = ScrollArea::vertical()
            .id_salt("photos")
            .auto_shrink([false, false]);
        if self.library.jump {
            scroll = scroll.vertical_scroll_offset(
                (step * (self.library.cursor as f32 + 0.5) - ui.available_height() * 0.5).max(0.),
            );
            self.library.jump = false;
        }
        let mut select = None;
        scroll.show_rows(ui, h, n, |ui, range| {
            for i in range {
                let p = &self.folders[self.folder].photos[self.library.matches[i]];
                let active = self.current.as_ref() == Some(p);
                let (r, row) =
                    ui.allocate_exact_size(vec2(ui.available_width(), h), Sense::click());
                if row.clicked() {
                    select = Some(i);
                }
                let draw = ui.painter_at(r.shrink2(vec2(4., 0.)));
                if active || row.hovered() || row.has_focus() {
                    ui.painter().rect_filled(
                        r,
                        5,
                        if active {
                            ACTIVE.gamma_multiply(0.47)
                        } else {
                            RAISED
                        },
                    );
                    if active {
                        ui.painter()
                            .rect_filled(Rect::from_min_size(r.min, vec2(3., h)), 2, MINT);
                    }
                }
                let c = if active { MINT } else { MUTED };
                let pos = r.left_center() + vec2(16., 0.);
                draw.rect_stroke(
                    Rect::from_center_size(pos, vec2(12., 11.)),
                    2,
                    Stroke::new(1., c),
                    StrokeKind::Inside,
                );
                draw.add(Shape::line(
                    vec![
                        pos + vec2(-5., 3.),
                        pos + vec2(-1., -1.),
                        pos + vec2(4., 4.),
                    ],
                    Stroke::new(1., c),
                ));
                draw.circle_filled(pos + vec2(2., -2.), 1., c);
                let font = if active {
                    em(13.5)
                } else {
                    FontId::proportional(13.5)
                };
                let mut job = egui::text::LayoutJob::simple_singleline(name(p), font, TEXT);
                job.wrap = egui::text::TextWrapping::truncate_at_width(r.width() - 37.);
                let text = draw.layout_job(job);
                draw.galley(pos + vec2(14., -text.size().y / 2.), text, TEXT);
                row.on_hover_cursor(CursorIcon::PointingHand)
                    .on_hover_text(p.display().to_string());
            }
        });
        if let Some(i) = select {
            self.select_photo(i);
        }
    }
    pub(super) fn files(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            let width = ui.available_width() - 41.;
            if ui
                .add_sized(
                    [width, 35.],
                    Button::new("Import folder")
                        .fill(ACTIVE)
                        .stroke(Stroke::NONE),
                )
                .on_hover_text(
                    "Choose folders or drop photos here. Shift-click to choose individual files.",
                )
                .clicked()
            {
                let picker = rfd::FileDialog::new();
                let paths = if ui.input(|i| i.modifiers.shift) {
                    picker
                        .add_filter("Photos", &["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
                        .pick_files()
                } else {
                    picker.pick_folders()
                };
                self.import(paths.unwrap_or_default());
            }
            if ui
                .add_sized([34., 35.], Button::new("×"))
                .on_hover_text("Clear library")
                .clicked()
            {
                self.clear();
            }
        });
        if self.folders.is_empty() {
            ui.add_space(12.);
            ui.colored_label(
                MUTED,
                if self.loading {
                    "Scanning folders…"
                } else {
                    "Shift-click Import folder to choose individual photos."
                },
            );
            return;
        }
        ui.add_space(4.);
        ui.label(RichText::new("Folders").font(em(14.)));
        let tree_content = self.library.visible.len() as f32 * (29. + ui.spacing().item_spacing.y);
        let h = self
            .layout
            .folders
            .min(tree_content + 2.)
            .clamp(35., (ui.available_height() - 129.).max(35.));
        let r = ui.available_rect_before_wrap();
        let top = r.top();
        let mut tree = child(ui, "tree", Rect::from_min_size(r.min, vec2(r.width(), h)));
        self.tree(&mut tree);
        let split = Rect::from_min_size(pos2(r.left(), top + h), vec2(r.width(), 10.));
        let dy = splitter(ui, "folder-divider", split, false);
        if dy != 0. {
            self.layout.folders = (h + dy).clamp(35., (r.height() - 129.).max(35.));
        }
        let mut ui = child(
            ui,
            "browser",
            Rect::from_min_max(split.left_bottom(), r.max),
        );
        ui.horizontal(|ui| {
            ui.label(RichText::new("Photos").font(em(14.)));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(
                    Label::new(
                        RichText::new(format!(
                            "{} · {}",
                            name(&self.folders[self.folder].path),
                            self.library.matches.len()
                        ))
                        .size(12.)
                        .color(MUTED),
                    )
                    .truncate(),
                );
            });
        });
        let search = ui.add_sized(
            [ui.available_width(), 32.],
            TextEdit::singleline(&mut self.library.query)
                .margin(Margin::symmetric(9, 6))
                .hint_text("Filter photos"),
        );
        if search.changed() {
            self.filter();
        }
        let transfer = search.has_focus() && ui.input(|i| i.key_pressed(Key::ArrowDown));
        if transfer {
            search.surrender_focus();
        }
        if ui.is_enabled()
            && !transfer
            && !ui.ctx().egui_wants_keyboard_input()
            && !self.library.matches.is_empty()
        {
            let end = self.library.matches.len() - 1;
            let i = self.library.cursor;
            let target = ui.input(|keys| {
                if keys.key_pressed(Key::ArrowUp) {
                    Some(i.saturating_sub(1))
                } else if keys.key_pressed(Key::ArrowDown) {
                    Some((i + 1).min(end))
                } else if keys.key_pressed(Key::Home) {
                    Some(0)
                } else if keys.key_pressed(Key::End) {
                    Some(end)
                } else {
                    None
                }
            });
            if let Some(idx) = target {
                self.select_photo(idx);
            }
        }
        if self.library.matches.is_empty() {
            ui.colored_label(MUTED, "No matching photos");
        } else {
            self.list(&mut ui);
        }
    }
}
