// A worker can finish before the WebView receives its job ID.
const earlyEvents = new Map();
let currentRequest;
function poll(id, plotKey = "", imagePath = "", epoch = 0, mode = "") {
  state.job = id;
  state.jobKind = imagePath ? "preview" : "batch";
  currentRequest = {imagePath, plotKey, epoch, mode};
  setBusy(true);
  showProgress({done: 0, total: 1, label: "Starting"});
  const queued = earlyEvents.get(id) || [];
  earlyEvents.clear();
  queued.forEach(event => workerEvent(id, event));
}
function workerEvent(id, event) {
  if (id !== state.job) {
    if (earlyEvents.size > 4) earlyEvents.clear();
    if (!earlyEvents.has(id)) earlyEvents.set(id, []);
    earlyEvents.get(id).push(event);
    return;
  }
  const {imagePath, plotKey, mode, epoch} = currentRequest;
  const stale = imagePath && (state.selectedImage !== imagePath
    || (epoch && epoch !== previewEpoch) || selectedPreview() !== mode);
  if (event.Log) log(event.Log);
  if (event.Progress && !stale) {
    const [done, total, label] = event.Progress;
    currentRequest.total = total;
    showProgress({done, total, label});
  }
  if (event.Preview && !stale) {
    const {summary, patches} = event.Preview;
    showStage([{url: "/api/preview.jpg?id=" + id, title: summary}]);
    log(summary);
    if (patches?.length) {
      state.plots = {image: imagePath, patches};
      state.plotKey = plotKey || correctionKey();
      state.plotsFresh = true;
      state.plotsOpenedKey = "";
    }
  }
  if (event.Finished) {
    const {ok, message} = event.Finished;
    state.job = null;
    state.jobKind = "";
    setBusy(false);
    if (stale) return;
    log(message);
    const total = currentRequest.total || 1;
    showProgress({done: ok ? total : 0, total, label: ok ? "Finished" : message === "Stopped" ? "Stopped" : "Run failed"});
    if (!ok && imagePath) dismissPreview(mode, imagePath);
  }
}
