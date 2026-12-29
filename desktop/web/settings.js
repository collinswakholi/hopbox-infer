// Keep the shared controls, IDs and event handlers. Only the layout state is saved.
function setupSettings() {
  const pane = inspectorEl.querySelector(".inspector-body");
  const all = document.createElement("button");
  all.id = "toggle-settings";
  all.type = "button";
  all.setAttribute("aria-controls", "settings-sections");
  pane.id = "settings-sections";
  inspectorEl.querySelector("h2").append(all);

  const sections = [];
  function category(id, title, icon, describe, ...controls) {
    const groups = controls.map(control => field(control).closest(".group"));
    const existing = groups[0].matches("details");
    const section = existing ? groups[0] : document.createElement("details");
    if (!existing) section.append(...groups);
    section.classList.add("settings-section");
    section.dataset.section = id;
    const header = section.querySelector("summary") || document.createElement("summary");
    // Only fixed artwork goes into the SVG. Filenames and values are plain text.
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    const path = document.createElementNS(svg.namespaceURI, "path");
    path.setAttribute("d", icon);
    svg.append(path);
    const value = document.createElement("span");
    value.className = "settings-value";
    const label = document.createElement("span");
    label.textContent = title;
    header.replaceChildren(svg, label, value);
    section.prepend(header);
    pane.append(section);
    const key = "hopbox.section." + id;
    const saved = stored(key);
    section.open = saved === null ? id === "detection" || id === "output" : saved === "open";
    const refresh = () => {
      const text = describe();
      value.textContent = text;
      value.title = text;
    };
    sections.push(section);
    // Only a user opening one category should move the settings viewport.
    header.addEventListener("click", () => {
      if (!section.open) requestAnimationFrame(() => {
        if (!section.open) return;
        const view = pane.getBoundingClientRect();
        const box = section.getBoundingClientRect();
        if (box.bottom > view.bottom) pane.scrollTop += Math.min(box.top - view.top, box.bottom - view.bottom);
      });
    });
    section.addEventListener("toggle", () => {
      store(key, section.open ? "open" : "closed");
      if (section.open && id === "output") showPathEnd();
      refresh();
      updateAction();
    });
    refresh();
    return refresh;
  }

  const selected = id => field(id).selectedOptions[0]?.textContent.trim() || "";
  category("detection", "Detection", "M8 4H4v4m12-4h4v4M4 16v4h4m12-4v4h-4", () => {
    const size = field("imgsz").value;
    const conf = field("conf").value;
    if (!size || !conf) return "Check settings";
    return size + " px · " + conf + "%" + (field("refine").checked ? " · GrabCut" : "");
  }, "compute", "refine");
  const modelChanged = category("model", "Detection model", "M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10",
    () => state.needsMap ? "Set classes" : field("model-name").textContent, "model-name");
  category("physical", "Physical measurements", "M3 16 16 3l5 5L8 21zM7 12l2 2m1-5 2 2m1-5 2 2", () => {
    const c = physicalOptions();
    if (!c) return "Off";
    if (field("calibration-help").classList.contains("invalid")) return "Check settings";
    return c.width_mm + (c.height_mm == null ? "" : " × " + c.height_mm) + " mm";
  }, "physical");
  category("color", "Color correction", "M12 2C9 7 5 10 5 14a7 7 0 0 0 14 0c0-4-4-7-7-12ZM9 14a3 3 0 0 0 3 3",
    () => selected("method"), "method");
  category("labels", "Label reading", "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h3v3h4m-7 4h3m4-8v1m0 7h-.1",
    () => field("qr").value === "qr_ocr" ? (field("ocr-cpu").checked ? "QR + CPU OCR" : "QR + OCR") : selected("qr"), "qr");
  const outputChanged = category("output", "Output", "M3 6a1 1 0 0 1 1-1h6l2 2h8a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1z",
    () => field("output").value.trim().split(/[\\/]/).filter(Boolean).pop() || "Choose folder", "output");

  const anyOpen = () => sections.some(section => section.open);
  function updateAction() {
    all.textContent = anyOpen() ? "Collapse all" : "Expand all";
  }
  all.addEventListener("click", () => {
    const expand = !anyOpen();
    for (const section of sections) section.open = expand;
    updateAction();
    pane.scrollTop = 0;
  });
  // Native folder selection and model changes can happen while a section is closed.
  new MutationObserver(outputChanged).observe(field("output"), {attributeFilter:["title"]});
  new MutationObserver(modelChanged).observe(field("model-name"), {childList:true});
  // Reveal hidden fields behind the existing validation messages.
  function revealIssue(event) {
    const missingOutput = event.currentTarget === field("run") && !field("output").value.trim();
    const target = missingOutput ? field("output") : field("physical").querySelector('[aria-invalid="true"]');
    if (!target) return;
    target.closest("details").open = true;
    target.focus();
  }
  field("run").addEventListener("click", revealIssue, true);
  document.querySelector(".preview-group").addEventListener("click", revealIssue, true);
  updateAction();
}
setupSettings();
