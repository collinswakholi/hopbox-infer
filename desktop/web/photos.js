// Filtering is strictly a view operation. The folder checkboxes own the batch.
const photoFilter = document.querySelector("#photo-filter");
const photoFolder = document.querySelector("#photo-folder");
const photoHeight = parseFloat(getComputedStyle(photosEl).getPropertyValue("--photo-height"));
const overscan = 10;
let visiblePhotos = [];
let photoStart = 0, photoEnd = 0;

function renderPhotos() {
  photoFilter.value = "";
  photoFilter.parentElement.hidden = !state.currentImages.length;
  filterPhotos();
}

function filterPhotos() {
  const query = photoFilter.value.trim().toLowerCase();
  const all = state.currentImages;
  visiblePhotos = query ? all.filter(photo => photo.name.toLowerCase().includes(query)) : all;
  if (all.length) {
    photoFolder.textContent = query
      ? visiblePhotos.length + " of " + all.length + " shown"
      : photoFolder.title + " · " + all.length;
  }
  photosEl.scrollTop = 0;
  photoStart = photoEnd = 0;
  if (!visiblePhotos.length) {
    photosEl.replaceChildren(emptyPhotoNote(query ? "No matching filenames."
      : state.tree ? "Select a subfolder to view its photos." : "Choose a folder."));
    return;
  }
  paintPhotos();
}

function paintPhotos() {
  const total = visiblePhotos.length;
  if (!total) return;
  const first = Math.floor(photosEl.scrollTop / photoHeight);
  const last = Math.min(total, Math.ceil((photosEl.scrollTop + photosEl.clientHeight) / photoHeight));
  if (photoEnd && (photoStart === 0 || first >= photoStart + 3)
      && (photoEnd === total || last <= photoEnd - 3)) return;

  photoStart = total > 300 ? Math.max(0, first - overscan) : 0;
  photoEnd = total > 300 ? Math.min(total, last + overscan) : total;
  const focus = photosEl.contains(document.activeElement) && document.activeElement.dataset.index;
  const fragment = document.createDocumentFragment();
  function space(rows) {
    if (!rows) return;
    const li = document.createElement("li");
    li.className = "spacer";
    li.setAttribute("aria-hidden", "true");
    li.style.height = rows * photoHeight + "px";
    fragment.append(li);
  }
  space(photoStart);
  for (let i = photoStart; i < photoEnd; i++) {
    const image = visiblePhotos[i];
    const row = document.createElement("li");
    row.setAttribute("aria-posinset", i + 1);
    row.setAttribute("aria-setsize", total);
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.path = image.path;
    button.dataset.index = i;
    button.textContent = button.title = image.name;
    button.tabIndex = -1;
    if (image.path === state.selectedImage) button.setAttribute("aria-current", "true");
    row.append(button);
    fragment.append(row);
  }
  space(total - photoEnd);
  photosEl.replaceChildren(fragment);
  const focused = focus && photosEl.querySelector('[data-index="' + focus + '"]');
  const entry = focused || photosEl.querySelector('button[aria-current]') ||
                photosEl.querySelector('[data-index="' + first + '"]') || photosEl.querySelector("button");
  entry.tabIndex = 0;
  if (focused) focused.focus({preventScroll:true});
}

function photoAt(index) {
  if (index < 0 || index >= visiblePhotos.length) return null;
  const top = index * photoHeight;
  if (top < photosEl.scrollTop) photosEl.scrollTop = top;
  else if (top + photoHeight > photosEl.scrollTop + photosEl.clientHeight)
    photosEl.scrollTop = top + photoHeight - photosEl.clientHeight;
  paintPhotos();
  return photosEl.querySelector('[data-index="' + index + '"]');
}

photoFilter.addEventListener("input", filterPhotos);
photoFilter.addEventListener("keydown", event => {
  if (event.key === "ArrowDown" || event.key === "Enter") {
    event.preventDefault();
    const first = photoAt(0);
    first?.focus({preventScroll:true});
    if (event.key === "Enter") first?.click();
  }
});
// One Tab stop for the photo list, even in a folder with thousands of images.
photosEl.addEventListener("focusin", event => {
  const button = photoButton(event);
  if (!button || button.tabIndex === 0) return;
  const previous = photosEl.querySelector('[tabindex="0"]');
  if (previous) previous.tabIndex = -1;
  button.tabIndex = 0;
});
photosEl.addEventListener("keydown", event => {
  const button = photoButton(event);
  if (!button || event.altKey || event.ctrlKey || event.metaKey) return;
  const i = Number(button.dataset.index);
  const target = {ArrowUp:i - 1, ArrowDown:i + 1, Home:0, End:visiblePhotos.length - 1}[event.key];
  if (typeof target === "number") {
    event.preventDefault();
    photoAt(target)?.focus({preventScroll:true});
  }
});
photosEl.addEventListener("scroll", paintPhotos, {passive:true});
new ResizeObserver(paintPhotos).observe(photosEl);
