(() => {
  const state = {
    selectedFile: null,
    jobId: null,
    job: null,
    waveform: null,
    pollTimer: null,
    rafId: null,
    lastPreviewVersion: -1,
  };

  // DOM refs
  const healthPills = document.getElementById("health-pills");
  const maxMbSpan = document.getElementById("max-mb");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("audio-file");
  const fileLabel = document.getElementById("file-label");
  const fileMeta = document.getElementById("file-meta");
  const inputBpm = document.getElementById("input-bpm");
  const inputTrackDrums = document.getElementById("input-track-drums");
  const btnAnalyze = document.getElementById("btn-analyze");
  const analyzeForm = document.getElementById("analyze-form");
  const errorBanner = document.getElementById("error-banner");

  const progressPanel = document.getElementById("progress-panel");
  const progressStage = document.getElementById("progress-stage");
  const progressPct = document.getElementById("progress-pct");
  const progressFill = document.getElementById("progress-fill");

  const editorSection = document.getElementById("editor-section");
  const editorTrackTitle = document.getElementById("editor-track-title");
  const statMedian = document.getElementById("stat-median");
  const editorBpm = document.getElementById("editor-bpm");
  const statBars = document.getElementById("stat-bars");
  const statFlagged = document.getElementById("stat-flagged");
  const statPreroll = document.getElementById("stat-preroll");
  const barsTbody = document.getElementById("bars-tbody");
  const btnSavePreview = document.getElementById("btn-save-preview");
  const btnRender = document.getElementById("btn-render");

  const btnPlay = document.getElementById("btn-play");
  const timeReadout = document.getElementById("time-readout");
  const canvas = document.getElementById("waveform-canvas");
  const ctx = canvas.getContext("2d");
  const audioEl = document.getElementById("preview-audio");

  const downloadSection = document.getElementById("download-section");
  const renderSummary = document.getElementById("render-summary");
  const btnDownloadZip = document.getElementById("btn-download-zip");
  const stemsGrid = document.getElementById("stems-grid");

  function showError(msg) {
    if (!msg) {
      errorBanner.classList.add("hidden");
      errorBanner.textContent = "";
      return;
    }
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
    const m = Math.floor(sec / 60);
    const s = (sec % 60).toFixed(1).padStart(4, "0");
    return `${m}:${s}`;
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      maxMbSpan.textContent = data.max_upload_mb ?? 60;

      const pills = [];
      const devClass = data.device === "cuda" ? "pill-ok" : "pill-muted";
      pills.push(`<span class="pill ${devClass}">Device: ${data.device.toUpperCase()}</span>`);
      pills.push(
        `<span class="pill ${data.ffmpeg ? "pill-ok" : "pill-warn"}">FFmpeg: ${data.ffmpeg ? "OK" : "Missing"}</span>`
      );
      pills.push(
        `<span class="pill ${data.rubberband ? "pill-ok" : "pill-warn"}">Rubber Band: ${data.rubberband ? "OK" : "Missing"}</span>`
      );
      healthPills.innerHTML = pills.join("");
    } catch {
      healthPills.innerHTML = `<span class="pill pill-warn">Backend unreachable</span>`;
    }
  }

  function selectFile(file) {
    if (!file) return;
    state.selectedFile = file;
    fileLabel.textContent = file.name;
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    fileMeta.textContent = `${mb} MB • Ready to analyze`;
    btnAnalyze.disabled = false;
    showError(null);
  }

  // Dropzone events
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) selectFile(e.target.files[0]);
  });
  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      selectFile(e.dataTransfer.files[0]);
    }
  });

  // Submit analyze
  analyzeForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.selectedFile) return;

    showError(null);
    btnAnalyze.disabled = true;
    editorSection.classList.add("hidden");
    downloadSection.classList.add("hidden");
    setProgress(5, "Uploading audio...");

    const formData = new FormData();
    formData.append("file", state.selectedFile);
    if (inputBpm.value.trim() !== "") {
      formData.append("bpm", inputBpm.value.trim());
    }
    formData.append("track_drums", inputTrackDrums.checked ? "true" : "false");

    try {
      const res = await fetch("/api/jobs/analyze", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Upload failed");
      }
      state.jobId = data.job_id;
      state.lastPreviewVersion = -1;
      startPolling();
    } catch (err) {
      progressPanel.classList.add("hidden");
      btnAnalyze.disabled = false;
      showError(err.message);
    }
  });

  function setProgress(pct, stageText) {
    progressPanel.classList.remove("hidden");
    progressStage.textContent = stageText;
    progressPct.textContent = `${pct}%`;
    progressFill.style.width = `${pct}%`;
  }

  function startPolling() {
    stopPolling();
    pollJob();
    state.pollTimer = setInterval(pollJob, 1500);
  }

  function stopPolling() {
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
  }

  async function pollJob() {
    if (!state.jobId) return;
    try {
      const res = await fetch(`/api/jobs/${state.jobId}`);
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || "Failed to fetch job status");
      }
      state.job = data;
      handleJobUpdate(data);
    } catch (err) {
      stopPolling();
      showError(err.message);
      btnAnalyze.disabled = false;
    }
  }

  async function handleJobUpdate(job) {
    const busyStates = new Set(["queued", "analyzing", "updating_preview", "rendering"]);

    if (busyStates.has(job.status)) {
      setProgress(job.progress || 10, job.stage || "Working...");
      btnSavePreview.disabled = true;
      btnRender.disabled = true;
      return;
    }

    stopPolling();
    btnAnalyze.disabled = false;
    btnSavePreview.disabled = false;
    btnRender.disabled = false;

    if (job.status === "error") {
      progressPanel.classList.add("hidden");
      showError(job.error || "Processing failed.");
      return;
    }

    progressPanel.classList.add("hidden");
    showError(null);

    if (job.beatmap) {
      renderEditor(job);
      if (job.preview_url && job.preview_version !== state.lastPreviewVersion) {
        state.lastPreviewVersion = job.preview_version;
        audioEl.src = job.preview_url;
        audioEl.load();
        btnPlay.textContent = "\u25B6";
        await loadWaveform(job.waveform_url);
      }
    }

    if (job.rendered_stems && job.rendered_stems.length > 0 && job.zip_url) {
      renderDownloads(job);
    }
  }

  function renderEditor(job) {
    const bm = job.beatmap;
    editorSection.classList.remove("hidden");
    editorTrackTitle.textContent = `Audit & Beatmap — ${job.track_name}`;
    statMedian.textContent = `${bm.detected_median_bpm.toFixed(2)} BPM`;
    editorBpm.value = bm.target_bpm;
    statBars.textContent = String(bm.bars.length);
    const flagged = bm.bars.filter((b) => b.flagged).length;
    statFlagged.textContent = String(flagged);
    const preroll = bm.bars.length > 0 ? bm.bars[0].start_sec : 0;
    statPreroll.textContent = `${preroll.toFixed(2)}s`;

    barsTbody.innerHTML = "";
    const targetStarts = job.bar_target_starts || [];

    bm.bars.forEach((bar, idx) => {
      const tr = document.createElement("tr");
      if (bar.flagged || !bar.warp) tr.classList.add("flagged-row");

      const statusBadge = bar.flagged
        ? `<span class="badge badge-rubato">Rubato</span>`
        : `<span class="badge badge-ok">Steady</span>`;

      tr.innerHTML = `
        <td><strong>${idx + 1}</strong></td>
        <td><input type="number" class="table-input start-input" step="0.01" min="0" value="${bar.start_sec.toFixed(3)}" /></td>
        <td><input type="number" class="table-input beats-input" step="1" min="1" max="16" value="${bar.beats}" /></td>
        <td>${bar.local_bpm.toFixed(1)}</td>
        <td>${statusBadge}</td>
        <td><input type="checkbox" class="warp-toggle" ${bar.warp ? "checked" : ""} /></td>
      `;

      // Clicking the row seeks preview playback to that bar's warped start time
      tr.addEventListener("click", (e) => {
        if (e.target.tagName === "INPUT") return;
        const seekSec = targetStarts[idx];
        if (Number.isFinite(seekSec) && audioEl.readyState >= 1) {
          audioEl.currentTime = seekSec;
          if (audioEl.paused) {
            audioEl.play().catch(() => {});
          }
          drawWaveform();
        }
      });

      barsTbody.appendChild(tr);
    });
  }

  function collectEditedBeatmap() {
    const bm = state.job.beatmap;
    const rows = Array.from(barsTbody.querySelectorAll("tr"));
    const bars = rows.map((row, idx) => {
      const orig = bm.bars[idx];
      const startSec = parseFloat(row.querySelector(".start-input").value);
      const beats = parseInt(row.querySelector(".beats-input").value, 10);
      const warp = row.querySelector(".warp-toggle").checked;
      return {
        index: idx,
        start_sec: Number.isFinite(startSec) ? startSec : orig.start_sec,
        beats: Number.isFinite(beats) && beats >= 1 ? beats : orig.beats,
        local_bpm: orig.local_bpm,
        warp,
        flagged: orig.flagged,
      };
    });
    const targetBpm = parseFloat(editorBpm.value);
    return {
      target_bpm: Number.isFinite(targetBpm) && targetBpm > 0 ? targetBpm : bm.target_bpm,
      bars,
    };
  }

  btnSavePreview.addEventListener("click", async () => {
    if (!state.jobId || !state.job?.beatmap) return;
    showError(null);
    const payload = { ...collectEditedBeatmap(), regenerate_preview: true };
    setProgress(40, "Saving beatmap & updating click preview...");
    btnSavePreview.disabled = true;
    btnRender.disabled = true;

    try {
      const res = await fetch(`/api/jobs/${state.jobId}/beatmap`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Failed to update beatmap");
      startPolling();
    } catch (err) {
      progressPanel.classList.add("hidden");
      btnSavePreview.disabled = false;
      btnRender.disabled = false;
      showError(err.message);
    }
  });

  btnRender.addEventListener("click", async () => {
    if (!state.jobId || !state.job?.beatmap) return;
    showError(null);
    const edited = collectEditedBeatmap();

    setProgress(15, "Saving edits and starting Rubber Band R3 render...");
    btnSavePreview.disabled = true;
    btnRender.disabled = true;

    try {
      // Save any edits without regenerating preview first
      const saveRes = await fetch(`/api/jobs/${state.jobId}/beatmap`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...edited, regenerate_preview: false }),
      });
      if (!saveRes.ok) {
        const errData = await saveRes.json();
        throw new Error(errData.detail || "Failed to save beatmap before render");
      }

      const renderRes = await fetch(`/api/jobs/${state.jobId}/render`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bpm: edited.target_bpm }),
      });
      const data = await renderRes.json();
      if (!renderRes.ok) throw new Error(data.detail || "Render failed to start");
      startPolling();
    } catch (err) {
      progressPanel.classList.add("hidden");
      btnSavePreview.disabled = false;
      btnRender.disabled = false;
      showError(err.message);
    }
  });

  function renderDownloads(job) {
    downloadSection.classList.remove("hidden");
    const bpmText = job.rendered_bpm ? `${job.rendered_bpm} BPM` : "target BPM";
    renderSummary.textContent = `All 4 stems warped to ${bpmText} with identical sample lengths (24-bit stereo WAV).`;
    btnDownloadZip.href = job.zip_url;

    stemsGrid.innerHTML = "";
    job.rendered_stems.forEach((item) => {
      const card = document.createElement("div");
      card.className = "stem-card";

      const info = document.createElement("div");
      const nameEl = document.createElement("div");
      nameEl.className = "stem-name";
      nameEl.textContent = item.stem;
      const fileEl = document.createElement("div");
      fileEl.className = "stem-file";
      fileEl.textContent = item.filename;
      info.append(nameEl, fileEl);

      const link = document.createElement("a");
      link.className = "btn btn-secondary";
      link.href = item.download_url;
      link.setAttribute("download", "");
      link.textContent = "WAV";

      card.append(info, link);
      stemsGrid.appendChild(card);
    });
  }

  // Waveform rendering & audio transport
  async function loadWaveform(url) {
    if (!url) return;
    try {
      const res = await fetch(url);
      if (!res.ok) return;
      state.waveform = await res.json();
      drawWaveform();
    } catch {
      // Non-fatal
    }
  }

  function drawWaveform() {
    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth || 800;
    const height = canvas.clientHeight || 120;
    if (canvas.width !== Math.floor(width * dpr) || canvas.height !== Math.floor(height * dpr)) {
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
    }

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, width, height);

    const wf = state.waveform;
    const dur = wf?.duration_sec || audioEl.duration || 0;
    const midY = height / 2;

    // Center line
    ctx.strokeStyle = "#262e40";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(width, midY);
    ctx.stroke();

    // Waveform peaks
    if (wf && wf.peaks && wf.peaks.length > 0) {
      const peaks = wf.peaks;
      const barW = width / peaks.length;
      const playFrac = dur > 0 ? audioEl.currentTime / dur : 0;

      for (let i = 0; i < peaks.length; i++) {
        const amp = Math.max(2, peaks[i] * (height * 0.44));
        const x = i * barW;
        const frac = i / peaks.length;
        ctx.fillStyle = frac <= playFrac ? "#38bdf8" : "#3b465e";
        ctx.fillRect(x, midY - amp, Math.max(1, barW - 0.5), amp * 2);
      }
    }

    // Bar downbeat markers
    const bm = state.job?.beatmap;
    const targetStarts = state.job?.bar_target_starts || [];
    if (bm && dur > 0) {
      targetStarts.forEach((sec, idx) => {
        const bar = bm.bars[idx];
        const x = (sec / dur) * width;
        ctx.strokeStyle = bar && !bar.warp ? "rgba(245, 158, 11, 0.75)" : "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
        ctx.stroke();
      });
    }

    // Playhead
    if (dur > 0) {
      const px = (audioEl.currentTime / dur) * width;
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, height);
      ctx.stroke();
    }

    ctx.restore();
    timeReadout.textContent = `${formatTime(audioEl.currentTime)} / ${formatTime(dur)}`;
  }

  function animatePlayhead() {
    drawWaveform();
    if (!audioEl.paused) {
      state.rafId = requestAnimationFrame(animatePlayhead);
    }
  }

  btnPlay.addEventListener("click", () => {
    if (!audioEl.src) return;
    if (audioEl.paused) {
      audioEl.play().catch(() => {});
    } else {
      audioEl.pause();
    }
  });

  audioEl.addEventListener("play", () => {
    btnPlay.textContent = "\u275A\u275A";
    animatePlayhead();
  });
  audioEl.addEventListener("pause", () => {
    btnPlay.textContent = "\u25B6";
    if (state.rafId) cancelAnimationFrame(state.rafId);
    drawWaveform();
  });
  audioEl.addEventListener("ended", () => {
    btnPlay.textContent = "\u25B6";
    drawWaveform();
  });
  audioEl.addEventListener("loadedmetadata", () => drawWaveform());

  canvas.addEventListener("click", (e) => {
    const dur = state.waveform?.duration_sec || audioEl.duration || 0;
    if (dur <= 0) return;
    const rect = canvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    audioEl.currentTime = frac * dur;
    drawWaveform();
  });

  window.addEventListener("resize", () => drawWaveform());

  loadHealth();
})();
