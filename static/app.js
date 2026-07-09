let state = null;
let current = { imageIndex: 0, maskIndex: 0 };
let currentPayload = null;
let decisionInFlight = false;

const el = {
  datasetSummary: document.getElementById("datasetSummary"),
  actionHelp: document.getElementById("actionHelp"),
  saveButton: document.getElementById("saveButton"),
  downloadJsonButton: document.getElementById("downloadJsonButton"),
  exportButton: document.getElementById("exportButton"),
  prevImageButton: document.getElementById("prevImageButton"),
  nextImageButton: document.getElementById("nextImageButton"),
  prevMaskButton: document.getElementById("prevMaskButton"),
  nextMaskButton: document.getElementById("nextMaskButton"),
  acceptButton: document.getElementById("acceptButton"),
  deleteButton: document.getElementById("deleteButton"),
  photo: document.getElementById("photo"),
  overlay: document.getElementById("overlay"),
  missingImage: document.getElementById("missingImage"),
  imageCounter: document.getElementById("imageCounter"),
  maskCounter: document.getElementById("maskCounter"),
  decisionStatus: document.getElementById("decisionStatus"),
  fileName: document.getElementById("fileName"),
  imageId: document.getElementById("imageId"),
  label: document.getElementById("label"),
  species: document.getElementById("species"),
  commonName: document.getElementById("commonName"),
  score: document.getElementById("score"),
  bbox: document.getElementById("bbox"),
  rowIndex: document.getElementById("rowIndex"),
  imageStatus: document.getElementById("imageStatus"),
  toast: document.getElementById("toast"),
};

function text(value) {
  if (value === null || value === undefined || value === "") return "-";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function toast(message) {
  el.toast.textContent = message;
  el.toast.style.display = "block";
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => {
    el.toast.style.display = "none";
  }, 2400);
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    let message = response.statusText;
    try {
      const body = await response.json();
      message = body.detail || message;
    } catch (_) {
      // Keep the response status text.
    }
    throw new Error(message);
  }
  return response.json();
}

async function loadState() {
  state = await api("/api/state");
  current.imageIndex = Number(state.cursor?.image_index || 0);
  current.maskIndex = Number(state.cursor?.mask_index || 0);
  renderSummary();
  await loadMask(current.imageIndex, current.maskIndex);
}

function renderSummary() {
  if (state.mode === "diff" && state.diff_counts) {
    const counts = state.diff_counts;
    el.datasetSummary.textContent =
      `${state.images} images, ${state.rows} masks, ` +
      `${counts.kept} kept, ${counts.removed} removed, ${counts.added} added`;
  } else if (state.read_only) {
    el.datasetSummary.textContent = `${state.images} images, ${state.rows} masks, read-only dataset viewer`;
  } else {
    const counts = state.decision_counts;
    el.datasetSummary.textContent =
      `${state.images} images, ${state.rows} masks, ` +
      `${counts.accepted} accepted, ${counts.deleted} deleted, ${counts.undecided} undecided`;
  }
  renderModeControls();
}

function renderModeControls() {
  const hidden = state.read_only ? "none" : "";
  el.acceptButton.style.display = hidden;
  el.deleteButton.style.display = hidden;
  el.saveButton.style.display = hidden;
  el.downloadJsonButton.style.display = hidden;
  el.exportButton.style.display = hidden;
  if (state.mode === "diff") {
    el.actionHelp.textContent =
      "Diff mode is read-only. Removed and added masks are shown first, then kept masks; edit, save, and export controls are disabled.";
  } else if (state.read_only) {
    el.actionHelp.textContent = "Read-only mode: flip through images and masks; edit, save, and export controls are disabled.";
  } else {
    el.actionHelp.textContent =
      "Save JSON writes a checkpoint. Download JSON saves then downloads only the JSON. Export + Download Bundle saves JSON, writes the updated parquet, then downloads both files together.";
  }
}

async function loadMask(imageIndex, maskIndex) {
  const payload = await api(`/api/mask?image_index=${imageIndex}&mask_index=${maskIndex}`);
  currentPayload = payload;
  current.imageIndex = payload.image.image_index;
  current.maskIndex = payload.mask.mask_index;
  renderPayload(payload);
}

function renderPayload(payload) {
  const image = payload.image;
  const mask = payload.mask;
  const cacheBust = `t=${Date.now()}`;

  el.photo.style.display = image.image_url ? "block" : "none";
  if (image.image_url) {
    el.photo.src = `${image.image_url}?${cacheBust}`;
  } else {
    el.photo.removeAttribute("src");
  }
  el.overlay.src = `${mask.overlay_url}?${cacheBust}`;

  if (image.image_url) {
    el.missingImage.style.display = "none";
    el.missingImage.textContent = "";
  } else {
    el.missingImage.style.display = "block";
    el.missingImage.textContent = image.image_message || "Image unavailable; showing mask only.";
  }

  el.imageCounter.textContent = `Image ${image.image_index + 1} / ${image.image_count}`;
  el.maskCounter.textContent = `Mask ${mask.mask_index + 1} / ${image.mask_count}`;
  el.prevImageButton.disabled = image.image_index <= 0;
  el.nextImageButton.disabled = image.image_index >= image.image_count - 1;
  el.prevMaskButton.disabled = mask.mask_index <= 0;
  el.nextMaskButton.disabled = mask.mask_index >= image.mask_count - 1;

  el.fileName.textContent = text(image.file_name);
  el.imageId.textContent = text(image.image_id);
  el.label.textContent = text(mask.label || mask.category || mask.prompt_class);
  el.species.textContent = text(mask.species);
  el.commonName.textContent = text(mask.common_name);
  el.score.textContent = text(mask.mask_score);
  el.bbox.textContent = text(mask.bbox);
  el.rowIndex.textContent = text(mask.row_index);
  el.imageStatus.textContent = image.image_status + (image.image_message ? `: ${image.image_message}` : "");

  renderDecision(mask.diff_status || mask.decision?.decision, mask.diff_source);
}

function renderDecision(decision, diffSource = null) {
  el.decisionStatus.className = "decisionStatus";
  if (decision === "kept") {
    el.decisionStatus.textContent = "Kept in exported parquet";
    el.decisionStatus.classList.add("accepted");
  } else if (decision === "removed") {
    el.decisionStatus.textContent = "Removed from exported parquet";
    el.decisionStatus.classList.add("deleted");
  } else if (decision === "added") {
    el.decisionStatus.textContent = "Added in exported parquet";
    el.decisionStatus.classList.add("added");
  } else if (state?.read_only) {
    el.decisionStatus.textContent = diffSource ? text(diffSource) : "Read-only viewer";
  } else if (decision === "accepted") {
    el.decisionStatus.textContent = "Accepted";
    el.decisionStatus.classList.add("accepted");
  } else if (decision === "deleted") {
    el.decisionStatus.textContent = "Deleted";
    el.decisionStatus.classList.add("deleted");
  } else {
    el.decisionStatus.textContent = "Undecided";
  }
}

async function moveImage(delta) {
  const nextImage = current.imageIndex + delta;
  if (nextImage < 0 || nextImage >= state.images) return;
  await loadMask(nextImage, 0);
}

async function moveMask(delta) {
  if (!currentPayload) return;
  const nextMask = current.maskIndex + delta;
  const count = currentPayload.image.mask_count;
  if (nextMask < 0 || nextMask >= count) return;
  await loadMask(current.imageIndex, nextMask);
}

async function moveToNextReviewItem() {
  if (!currentPayload) return;
  const nextMask = current.maskIndex + 1;
  if (nextMask < currentPayload.image.mask_count) {
    await loadMask(current.imageIndex, nextMask);
    return;
  }
  const nextImage = current.imageIndex + 1;
  if (nextImage < state.images) {
    await loadMask(nextImage, 0);
    return;
  }
  toast("No more masks to review.");
}

async function setDecision(decision, advance = false) {
  if (!currentPayload) return;
  if (state.read_only) {
    toast("This mode is read-only.");
    return;
  }
  if (decisionInFlight) return;
  decisionInFlight = true;
  try {
    const entry = await api("/api/decision", {
      method: "POST",
      body: JSON.stringify({
        key: currentPayload.mask.key,
        decision,
        image_index: current.imageIndex,
        mask_index: current.maskIndex,
      }),
    });
    currentPayload.mask.decision = entry;
    renderDecision(entry.decision);
    state = await api("/api/state");
    renderSummary();
    if (advance) await moveToNextReviewItem();
  } finally {
    decisionInFlight = false;
  }
}

async function saveJson() {
  if (state.read_only) {
    toast("This mode does not save decisions JSON.");
    return;
  }
  const result = await api("/api/save", {
    method: "POST",
    body: JSON.stringify({
      image_index: current.imageIndex,
      mask_index: current.maskIndex,
    }),
  });
  state = result.state;
  renderSummary();
  toast(`Saved ${result.path}`);
}

async function downloadJson() {
  if (state.read_only) {
    toast("This mode does not download decisions JSON.");
    return;
  }
  const result = await api("/api/save", {
    method: "POST",
    body: JSON.stringify({
      image_index: current.imageIndex,
      mask_index: current.maskIndex,
    }),
  });
  state = result.state;
  renderSummary();
  toast(`Saved ${result.path}`);
  window.location.href = "/api/download/json";
}

async function exportParquet() {
  if (state.read_only) {
    toast("This mode does not export a new parquet.");
    return;
  }
  const result = await api("/api/export", {
    method: "POST",
    body: JSON.stringify({
      image_index: current.imageIndex,
      mask_index: current.maskIndex,
    }),
  });
  state = result.state;
  renderSummary();
  toast(`Saved JSON and exported bundle to ${result.bundle_path}`);
  window.location.href = result.download_url;
}

el.prevImageButton.addEventListener("click", () => moveImage(-1));
el.nextImageButton.addEventListener("click", () => moveImage(1));
el.prevMaskButton.addEventListener("click", () => moveMask(-1));
el.nextMaskButton.addEventListener("click", () => moveMask(1));
el.acceptButton.addEventListener("click", () => setDecision("accepted"));
el.deleteButton.addEventListener("click", () => setDecision("deleted"));
el.saveButton.addEventListener("click", saveJson);
el.downloadJsonButton.addEventListener("click", downloadJson);
el.exportButton.addEventListener("click", exportParquet);

window.addEventListener("keydown", (event) => {
  if (event.repeat) return;
  if (event.target instanceof HTMLElement && ["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName)) {
    return;
  }
  if (event.key === "ArrowLeft") moveMask(-1);
  if (event.key === "ArrowRight") moveMask(1);
  if (event.key === "1") {
    event.preventDefault();
    setDecision("accepted", true);
  }
  if (event.key === "2") {
    event.preventDefault();
    setDecision("deleted", true);
  }
});

loadState().catch((error) => {
  el.datasetSummary.textContent = error.message;
  toast(error.message);
});
