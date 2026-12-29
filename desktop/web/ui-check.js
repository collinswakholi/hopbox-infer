
if (window.checkFolder) (async () => {
  const note = msg => window.ipc.postMessage(msg);
  const wait = async test => {
    const deadline = performance.now() + 25000;
    while (!test()) {
      if (performance.now() > deadline) throw Error("Timeout " + logEl.innerText);
      await new Promise(resolve => setTimeout(resolve, 60));
    }
  };
  async function snapshot(name) {
    await new Promise(resolve => setTimeout(resolve, 220));
    const pane = inspectorEl.querySelector(".inspector-body");
    note(name + " settings height " + pane.clientHeight + " of " + pane.scrollHeight);
    if ([pane, photosEl, railEl, workspaceEl, document.querySelector(".import-row")]
        .some(el => el.scrollWidth > el.clientWidth + 1))
      throw Error("Horizontal overflow in " + name);
    await new Promise(resolve => {
      window.addEventListener("captured", resolve, {once:true});
      note(name);
    });
  }
  try {
    note("WebView2 loaded at " + performance.now());
    await wait(() => state.readyBody?.ok && batchApplied);
    if (options().model !== "rpcc2" || field("csv-order").value !== "grouped" || options().refine !== false)
      throw Error("Unexpected desktop defaults");
    note("Default method " + options().model + ", columns " + field("csv-order").value);
    const categories = [...inspectorEl.querySelectorAll("details.settings-section")];
    const category = id => field(id).closest("details");
    const toggle = id => category(id).querySelector("summary").click();
    const action = field("toggle-settings");
    if (categories.length !== 6) throw Error("Unexpected section count");
    for (const section of categories) {
      const id = section.dataset.section;
      const saved = stored("hopbox.section." + id);
      const initial = ["detection", "output"].includes(id);
      if (section.open !== (saved === null ? initial : saved === "open"))
        throw Error("Unexpected startup layout for " + id);
      section.open = initial;
    }
    note("Startup layout verified");
    note("Picker style " + getComputedStyle(field("method")).appearance);
    await snapshot("home");
    await importFolder(window.checkFolder);
    note("Photos " + state.tree.total + ", device " + options().device);
    const realPhotos = state.currentImages;
    state.currentImages = Array.from({length: 50000}, (_, i) => ({
      name: "sample-" + i + ".jpg", path: String(i)
    }));
    const before = performance.now();
    renderPhotos();
    photosEl.scrollTop = photosEl.scrollHeight;
    await wait(() => photosEl.querySelector('button[data-path="49999"]'));
    note("50000 photos, jumped to last in " + (performance.now()-before).toFixed(1)
         + " ms with " + photosEl.querySelectorAll("button").length + " rows");
    const selection = JSON.stringify(checkedFolders());
    const filter = value => {
      photoFilter.value = value;
      photoFilter.dispatchEvent(new Event("input", {bubbles:true}));
    };
    filter("SAMPLE-4999");
    if (visiblePhotos.length !== 11 || photosEl.scrollTop !== 0) throw Error("Filtered photos");
    filter("no match");
    if (photosEl.querySelector("button")) throw Error("Expected an empty result");
    filter("");
    const first = photoAt(0);
    first.focus();
    first.dispatchEvent(new KeyboardEvent("keydown", {key:"End",bubbles:true}));
    if (document.activeElement.dataset.index !== "49999") throw Error("Keyboard navigation");
    if (photosEl.querySelectorAll('button[tabindex="0"]').length !== 1 || document.activeElement.tabIndex !== 0)
      throw Error("Expected one photo tab stop");
    if (JSON.stringify(checkedFolders()) !== selection) throw Error("Batch changed");
    note("Filter, clear, batch integrity, tab stop and End key passed");
    state.currentImages = realPhotos;
    renderPhotos();
    filter(realPhotos[0].name);
    photoFilter.dispatchEvent(new KeyboardEvent("keydown", {key:"Enter",bubbles:true}));
    if (state.selectedImage !== realPhotos[0].path) throw Error("Filtered selection");
    filter("");
    await wait(() => document.querySelector("#stage-grid img")?.naturalWidth);
    await snapshot("library");
    const prior = JSON.stringify(options());
    action.click();
    if (categories.some(section => section.open) || action.textContent !== "Expand all")
      throw Error("Collapse all failed");
    await snapshot("collapsed");
    const outputPath = field("output").value;
    field("output").value = "";
    field("run").click();
    if (!category("output").open || document.activeElement !== field("output"))
      throw Error("Missing folder hidden in collapsed category");
    field("output").value = outputPath;
    toggle("output");
    action.click();
    if (!categories.every(section => section.open)) throw Error("Expand all failed");
    action.click();
    toggle("method");
    toggle("qr");
    if (!category("method").open || !category("qr").open || JSON.stringify(options()) !== prior)
      throw Error("Settings changed while toggling sections");
    note("Six categories, expand/collapse and preserved settings passed");
    try {
      field("method").showPicker();
    } catch (error) {
      note("Picker activation " + error.name);
    }
    if (field("method").matches(":open")) {
      await snapshot("choices");
      note("escape");
      await wait(() => !field("method").matches(":open"));
      if (options().model !== "rpcc2") throw Error("Escape changed the color method");
    }
    field("ocr-cpu").click();
    note("CPU OCR selected " + options().ocr_cpu);
    toggle("method");
    toggle("qr");
    toggle("physical");
    field("physical-enabled").click();
    if (field("patch-width").getAttribute("aria-invalid") !== "true")
      throw Error("Missing patch size not indicated");
    field("patch-width").value = "10";
    updateMeasurement();
    toggle("physical");
    await wait(() => category("physical").querySelector(".settings-value").textContent === "10 mm");
    toggle("physical");
    await snapshot("calibration");
    applyInspector(280);
    applyRail(200);
    field("patch-shape").value = "rectangle";
    field("scope").value = "shared";
    updateMeasurement();
    field("physical").scrollIntoView({block:"start"});
    await snapshot("narrow");
    note("compact");
    await wait(() => innerWidth <= 952 && innerHeight <= 652);
    inspectorEl.querySelector(".inspector-body").scrollTop = 0;
    await snapshot("minimum");
    note("restore");
    await wait(() => innerWidth >= 1398);
    field("patch-shape").value = "square";
    field("scope").value = "each";
    toggle("compute");
    updateMeasurement();
    workspaceEl.style.removeProperty("--inspector");
    workspaceEl.style.removeProperty("--rail");
    await startPreview("detections");
    await wait(() => !state.job);
    if (!(await lookupCache("detections"))) throw Error("Missing detection preview");
    field("refine").click();
    inspectorEl.querySelector(".inspector-body").scrollTop = 0;
    if (!options().refine || await lookupCache("detections")) throw Error("Stale GrabCut preview");
    await startPreview("detections");
    await wait(() => !state.job);
    if (!field("stage-grid").innerText.includes("GrabCut")) throw Error("Missing GrabCut preview");
    await snapshot("refined");
    await startPreview("corrected");
    await wait(() => !state.job);
    note("Plot patches " + state.plots?.patches?.length);
    note("Corrected cache hit " + Boolean(await lookupCache("corrected")));
    field("patch-min").value = "24";
    updateMeasurement();
    note("Stale hit " + Boolean(await lookupCache("corrected")));
    await startPreview("chart");
    await wait(() => !state.job);
    note(field("stage-grid").innerText);
    field("patch-min").value = "12";
    updateMeasurement();
    await startPreview("chart");
    await wait(() => !state.job && document.querySelector("#stage-grid img")?.naturalWidth);
    toggle("output");
    field("output").value = window.checkOutput;
    showPathEnd();
    field("tree").querySelector("input").dataset.files = JSON.stringify([state.selectedImage]);
    await startRun();
    await wait(() => !state.job);
    for (const section of categories) {
      if (stored("hopbox.section." + section.dataset.section) !== (section.open ? "open" : "closed"))
        throw Error("Layout not saved");
    }
    note("Category layout saved");
    if (!logEl.innerText.includes("GrabCut")) throw Error("GrabCut not logged");
    if (!logEl.lastElementChild.classList.contains("is-ok") ||
        logTone("1 rows · 1 withheld · 0 errors · 1s") !== "is-warn" ||
        logTone("1 rows · 0 withheld · 10 errors · 1s") !== "is-error")
      throw Error("Unexpected Activity summary");
    field("csv-order").scrollIntoView({block:"center"});
    note(logEl.innerText);
    await new Promise(resolve => setTimeout(resolve, 500));
  } catch(e){note(String(e));}
  note("capture");
})();
