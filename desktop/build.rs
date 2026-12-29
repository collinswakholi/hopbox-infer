use std::{env, fs, path::PathBuf};

// Bind the existing interface at compile time. Missing or ambiguous integration
// points are build errors, so changes to the shared UI cannot silently detach it.
fn source(path: &str) -> String {
    println!("cargo:rerun-if-changed={path}");
    fs::read_to_string(path).unwrap().replace("\r\n", "\n")
}
fn splice(s: &mut String, anchor: &str, replacement: &str) {
    assert_eq!(
        s.matches(anchor).count(),
        1,
        "Shared UI changed at {anchor}"
    );
    *s = s.replacen(anchor, replacement, 1);
}
fn main() {
    // OpenCV exposes its GrabCut graph only through a C++ header.
    println!("cargo:rerun-if-changed=src/refine/graph.cpp");
    println!("cargo:rerun-if-env-changed=OPENCV_INCLUDE_PATHS");
    cc::Build::new()
        .cpp(true)
        .file("src/refine/graph.cpp")
        .include(env::var_os("OPENCV_INCLUDE_PATHS").expect("Load desktop/env.ps1 first"))
        .flag("/std:c++17")
        .flag("/EHsc")
        .compile("hopbox_graph");
    let icon = "../app/hopbox/static/branding/hopbox.ico";
    println!("cargo:rerun-if-changed={icon}");
    tauri_winres::WindowsResource::new()
        .set("ProductName", "HopBox Infer")
        .set("FileDescription", "HopBox Infer")
        .set("OriginalFilename", "HopBox-Infer.exe")
        .set_icon(icon)
        .compile()
        .expect("Embed application icon and Cargo version");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut html = source("../app/hopbox/static/index.html");
    splice(
        &mut html,
        r#"id="clear-images" type="button" disabled>Clear images"#,
        r#"id="clear-images" type="button" aria-label="Clear images" title="Clear imported images" disabled>Clear"#,
    );
    let photos = r#"<ul id="photos""#;
    splice(
        &mut html,
        photos,
        &format!(
            r#"<label id="photo-filter-row" hidden>
            <input id="photo-filter" type="search" spellcheck="false" autocomplete="off"
                   placeholder="Filter photos" aria-label="Filter photos by filename" aria-controls="photos"
                   title="Filter the visible list. All checked folders still run.">
          </label>
          {photos}"#
        ),
    );
    splice(
        &mut html,
        r#"id="batch-size""#,
        r#"id="batch-size" aria-describedby="batch-help" title="Lower the batch size to use less memory.""#,
    );
    splice(
        &mut html,
        r#"<p class="hint">Larger batches use more memory. Reduce this if processing slows down.</p>"#,
        r#"<p id="batch-help" class="hint">Lower the batch size to use less memory.</p>"#,
    );
    let color = "<div class=\"group\">\n        <label class=\"stack\" for=\"method\">";
    splice(
        &mut html,
        color,
        &format!("{}\n      {color}", source("web/physical.html")),
    );
    splice(
        &mut html,
        "closes every running HopBox Infer, and closes this window",
        "and closes this window",
    );
    let qr = "QR code, then printed text</option></select>\n        </label>";
    splice(
        &mut html,
        qr,
        &format!(
            r#"{qr}
        <label class="check" id="ocr-cpu-row"><input type="checkbox" id="ocr-cpu"> Use CPU for OCR to save GPU memory</label>"#
        ),
    );
    let outlines = r#"<label class="check"><input id="hops""#;
    splice(
        &mut html,
        outlines,
        &format!(
            r#"<label class="stack">CSV column order
          <select id="csv-order">
            <option value="grouped">Grouped by trait</option>
            <option value="original">Original order</option>
          </select>
        </label>
        {outlines}"#
        ),
    );
    fs::write(out.join("index.html"), html).unwrap();
    let mut js = source("../app/hopbox/static/app.js");
    // The desktop worker reports counts even on success. Classify its summary
    // before the shared logger matches the word "errors" in "0 errors".
    splice(
        &mut js,
        "function logTone(line) {",
        r#"function logTone(line) {
  if (/^\d+ rows · .* · 0 errors · /.test(line))
    return /\b[1-9]\d* (withheld|missing chart)\b/.test(line) ? "is-warn" : "is-ok";"#,
    );
    splice(
        &mut js,
        "JSON.stringify({...options(), folders})",
        r#"JSON.stringify({...options(), folders, csv_order: field("csv-order").value})"#,
    );
    splice(
        &mut js,
        r##""#hops", "#output""##,
        r##""#hops", "#output", "#csv-order", "#refine""##,
    );
    // Native progress is pushed by the worker. No recurring job requests.
    splice(
        &mut js,
        "const choice = select.value || \"auto\";",
        "const choice = window.startCpu ? 'cpu' : (select.value || 'auto'); window.startCpu=false;",
    );
    splice(
        &mut js,
        "\nloadVram();",
        "\n// The first ready event fills the device list.",
    );
    let start = js.find("async function poll(").unwrap();
    let end = js.find("function markPreview(").unwrap();
    js.replace_range(start..end, &source("web/worker.js"));
    splice(
        &mut js,
        "function options() {\n  return {",
        "function options() {\n  return {\n    calibration: physicalOptions(),\n    refine: field(\"refine\").checked,\n    ocr_cpu: field(\"ocr-cpu\").checked,",
    );
    splice(
        &mut js,
        "const hold = busy || state.configuring;",
        r#"const hold = busy || state.configuring;
  document.querySelector('#physical').disabled = hold;
  document.querySelector('#ocr-cpu').disabled = hold;"#,
    );
    // Use a single row renderer for the whole list and the virtual window.
    let start = js.find("function renderPhotos() {").unwrap();
    let end = js.find("function photoButton(event)").unwrap();
    js.replace_range(start..end, &source("web/photos.js"));
    splice(
        &mut js,
        r##"const photo = [...document.querySelectorAll("#photos button")].find((item) => item.textContent === file);
  photo?.click();"##,
        "photoAt(visiblePhotos.findIndex(image => image.name === file))?.click();",
    );
    splice(
        &mut js,
        r#"button.textContent = entry.kind === "image" ? entry.name : entry.name;"#,
        "item.dataset.kind = entry.kind; button.textContent = button.title = entry.name;",
    );
    splice(
        &mut js,
        "function applyModelState(body) {",
        r#"function applyModelState(body) {
  if (state.modelPath && state.selectedImage) invalidateMeasurement();"#,
    );
    splice(
        &mut js,
        "watchReady();\nloadModelLabel();",
        &format!(
            "{}\n{}\nwatchReady();\nloadModelLabel();",
            source("web/physical.js"),
            source("web/settings.js")
        ),
    );
    if env::var_os("CARGO_FEATURE_UI_CHECK").is_some() {
        js.push_str(&source("web/ui-check.js"));
    }
    fs::write(out.join("app.js"), js).unwrap();
}
