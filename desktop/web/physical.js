const field = id => document.getElementById(id);
field("method").value = window.defaultMethod;
field("refine").addEventListener("change", () => {
  ++previewEpoch;
  onPreviewSetting("detect");
});
let referencePhoto = "";
field("qr").addEventListener("change", () => {
  field("ocr-cpu-row").hidden = field("qr").value !== "qr_ocr";
});
function physicalOptions() {
  if (!field("physical-enabled").checked) return null;
  return {
    width_mm: Number(field("patch-width").value),
    height_mm: field("patch-shape").value === "rectangle" ? Number(field("patch-height").value) : null,
    minimum: Number(field("patch-min").value),
    reference: field("scope").value === "shared" ? referencePhoto : null,
    independent: field("scale-method").value === "independent"
  };
}
function invalidateMeasurement() {
  ++previewEpoch;
  onPreviewSetting("compute");
}
function updateMeasurement() {
  const c = physicalOptions();
  field("physical-fields").hidden = !c;
  field("height-row").hidden = c?.height_mm == null;
  field("patch-label").textContent = c?.height_mm == null ? "Patch side (mm)" : "Width (mm)";
  field("patch-help").textContent = c?.height_mm == null
    ? "Measure the colored square only. Exclude the gaps."
    : "Measure the colored face along chart columns (width) and rows (height).";
  field("reference-row").hidden = c?.reference == null;
  field("reference-name").textContent = referencePhoto;
  const hint = field("calibration-help");
  field("physical").querySelector("[aria-invalid]")?.removeAttribute("aria-invalid");
  let issue = "";
  if (c) {
    const invalid = x => !Number.isFinite(x) || x <= 0;
    if (invalid(c.width_mm) || invalid(c.height_mm ?? c.width_mm)) {
      issue = "Enter positive patch dimensions in millimeters.";
      field(invalid(c.width_mm) ? "patch-width" : "patch-height").setAttribute("aria-invalid", "true");
    } else if (!Number.isInteger(c.minimum) || c.minimum < 1 || c.minimum > 140) {
      issue = "Minimum valid patches must be a whole number from 1 to 140.";
      field("patch-min").setAttribute("aria-invalid", "true");
    } else if (c.reference === "") {
      issue = "Choose a reference photo.";
      field("pick-reference").setAttribute("aria-invalid", "true");
    }
  }
  hint.classList.toggle("invalid", Boolean(issue));
  hint.textContent = issue || "Chart preview shows accepted patches in green and rejected patches in orange.";
  invalidateMeasurement();
}
field("physical").addEventListener("input", updateMeasurement);
field("use-reference").addEventListener("click", () => {
  if (!state.selectedImage) return log("Select a reference photo in the list first.");
  referencePhoto = state.selectedImage;
  updateMeasurement();
});
field("pick-reference").addEventListener("click", async () => {
  const picked = await choosePath("reference");
  if (picked?.path) {
    referencePhoto = picked.path;
    updateMeasurement();
  }
});
