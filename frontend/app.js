/* VoxDub Studio — Frontend Application Logic */
(() => {
  'use strict';

  const STAGE_ORDER = [
    'extracting',
    'transcribing',
    'translating',
    'profiling_voice',
    'synthesizing',
    'muxing',
  ];

  const state = {
    config: null,
    languages: [],
    selectedFile: null,
    selectedRefFile: null,
    voiceMode: 'clone',
    currentProject: null,
    trackMode: 'dubbed', // 'dubbed' | 'original'
    ccEnabled: true,
    pollTimer: null,
    activeSegId: -1,
    isScrubbing: false,
    cacheBust: Date.now(),
  };

  // DOM shorthand
  const $ = (id) => document.getElementById(id);

  // Toast helper
  let toastTimer = null;
  function showToast(msg, duration = 3000) {
    const el = $('toast');
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add('hidden'), duration);
  }

  function formatTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) sec = 0;
    const mins = Math.floor(sec / 60);
    const s = sec - mins * 60;
    return `${String(mins).padStart(2, '0')}:${s.toFixed(2).padStart(5, '0')}`;
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function getLang(code) {
    return state.languages.find((l) => l.code === code) || state.languages[0];
  }

  function getActiveMediaEl() {
    if (!state.currentProject) return $('studio-video');
    return state.currentProject.output_is_video ? $('studio-video') : $('studio-audio');
  }

  // ---------- View Navigation ----------
  function switchView(viewName) {
    document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
    document.querySelectorAll('.nav-tab').forEach((b) => b.classList.remove('active'));

    const targetView = $(`view-${viewName}`);
    const targetTab = $(`nav-${viewName}`);
    if (targetView) targetView.classList.add('active');
    if (targetTab) targetTab.classList.add('active');

    const exportGroup = $('topbar-export-group');
    if (viewName === 'studio' && state.currentProject) {
      exportGroup.classList.remove('hidden');
      requestAnimationFrame(() => drawTimeline());
    } else {
      exportGroup.classList.add('hidden');
    }

    if (viewName === 'library') {
      loadLibrary();
    }
  }

  // ---------- Config & Language Selectors ----------
  async function loadConfig() {
    try {
      const res = await fetch('/api/config');
      const data = await res.json();
      state.config = data;
      state.languages = data.languages || [];

      const srcSel = $('source-lang');
      const tgtSel = $('target-lang');
      srcSel.innerHTML = '<option value="auto">Auto-detect</option>';
      tgtSel.innerHTML = '';

      state.languages.forEach((lang) => {
        const label = lang.native_label && lang.native_label !== lang.label
          ? `${lang.label} — ${lang.native_label}`
          : lang.label;
        const optS = new Option(label, lang.code);
        const optT = new Option(label, lang.code);
        srcSel.appendChild(optS);
        tgtSel.appendChild(optT);
      });

      // Default target to Khmer if present
      tgtSel.value = state.languages.some((l) => l.code === 'km') ? 'km' : state.languages[0]?.code;
      populatePresetVoices();
      updateEngineStatusUI();
    } catch (err) {
      $('engine-dot').classList.add('warn');
      $('engine-label').textContent = 'Backend offline';
      showToast('Could not connect to VoxDub backend API');
    }
  }

  function updateEngineStatusUI() {
    if (!state.config) return;
    const eng = state.config.engines;
    const ok = eng.ffmpeg && eng.whisper && eng.edge_tts;
    $('engine-dot').classList.toggle('warn', !ok);
    $('engine-label').textContent = ok
      ? (eng.xtts_v2 ? 'Engines + XTTS-v2 Ready' : 'Engines Ready')
      : 'Check Engines';

    if (eng.xtts_v2) {
      $('xtts-toggle-row').classList.remove('hidden');
    }

    const rows = [
      ['FFmpeg Media Engine', eng.ffmpeg ? 'Ready' : 'Missing', eng.ffmpeg],
      ['Whisper ASR (faster-whisper CPU)', eng.whisper ? 'Ready' : 'Missing', eng.whisper],
      ['Translation (Google GTX + deep-translator)', 'Ready (Free)', true],
      ['Neural TTS (Edge TTS · incl. Khmer)', eng.edge_tts ? 'Ready' : 'Missing', eng.edge_tts],
      ['Acoustic Voice Matcher (CPU)', 'Active', true],
      ['XTTS-v2 Zero-Shot Neural Clone', eng.xtts_v2 ? 'Installed' : 'Optional (GPU)', eng.xtts_v2],
    ];
    $('engines-list').innerHTML = rows
      .map(
        ([name, status, isOk]) =>
          `<div class="engine-row"><span>${name}</span><span class="engine-badge ${isOk ? 'ok' : 'opt'}">${status}</span></div>`
      )
      .join('');
  }

  function populatePresetVoices() {
    const lang = getLang($('target-lang').value);
    const sel = $('preset-voice-select');
    sel.innerHTML = '';
    if (!lang) return;
    lang.voices.forEach((v) => {
      sel.appendChild(new Option(`${v.name} (${v.gender}) — ${v.locale}`, v.id));
    });
    updatePresetVoiceDesc();
    updateCloneNote();
  }

  function updatePresetVoiceDesc() {
    const lang = getLang($('target-lang').value);
    const vId = $('preset-voice-select').value;
    const v = lang?.voices.find((x) => x.id === vId);
    $('preset-voice-desc').textContent = v ? v.description : '';
  }

  function updateCloneNote() {
    const lang = getLang($('target-lang').value);
    if (!lang) return;
    const xttsTag = lang.xtts_supported
      ? (state.config?.engines.xtts_v2 ? 'XTTS-v2 neural cloning supported.' : 'Compatible with optional XTTS-v2 on GPU.')
      : 'Acoustic pitch & timbre match active (Edge TTS neural voice).';
    $('clone-engine-note').innerHTML = `Matches the original speaker’s pitch (F0) and warmth to <strong>${lang.label}</strong> neural speech. ${xttsTag}`;
  }

  function setVoiceMode(mode) {
    state.voiceMode = mode;
    $('mode-clone-btn').classList.toggle('active', mode === 'clone');
    $('mode-preset-btn').classList.toggle('active', mode === 'preset');
    $('clone-options').classList.toggle('hidden', mode !== 'clone');
    $('preset-options').classList.toggle('hidden', mode !== 'preset');
  }

  // ---------- File Selection ----------
  function setSelectedFile(file) {
    state.selectedFile = file;
    $('form-error').classList.add('hidden');
    if (!file) {
      $('dropzone-empty').classList.remove('hidden');
      $('dropzone-selected').classList.add('hidden');
      $('start-dub-btn').disabled = true;
      return;
    }
    const ext = (file.name.split('.').pop() || 'FILE').toUpperCase().slice(0, 4);
    $('selected-file-badge').textContent = ext;
    $('selected-file-name').textContent = file.name;
    $('selected-file-meta').textContent = `${formatBytes(file.size)} · Ready to dub`;
    $('dropzone-empty').classList.add('hidden');
    $('dropzone-selected').classList.remove('hidden');
    $('start-dub-btn').disabled = false;
  }

  function setRefFile(file) {
    state.selectedRefFile = file;
    if (!file) {
      $('ref-voice-name').textContent = 'Auto-extracted from video';
      $('ref-voice-clear').classList.add('hidden');
    } else {
      $('ref-voice-name').textContent = file.name;
      $('ref-voice-clear').classList.remove('hidden');
    }
  }

  // ---------- Voice Preview ----------
  async function previewSelectedVoice() {
    const voiceId = $('preset-voice-select').value;
    const langCode = $('target-lang').value;
    if (!voiceId) return;
    const btn = $('preview-voice-btn');
    btn.disabled = true;
    btn.textContent = 'Loading…';
    try {
      const fd = new FormData();
      fd.append('voice_id', voiceId);
      fd.append('lang_code', langCode);
      const res = await fetch('/api/voice-preview', { method: 'POST', body: fd });
      if (!res.ok) throw new Error('Could not synthesize preview');
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = $('helper-audio');
      audio.src = url;
      await audio.play();
    } catch (err) {
      showToast(err.message || 'Voice preview failed');
    } finally {
      btn.disabled = false;
      btn.innerHTML = '<svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><polygon points="6 4 20 12 6 20 6 4"/></svg> Listen';
    }
  }

  // ---------- Job Submission & Polling ----------
  function showProgressModal(title = 'Dubbing in progress…') {
    $('progress-title').textContent = title;
    $('progress-message').textContent = 'Preparing pipeline…';
    $('progress-pct').textContent = '2%';
    $('progress-fill').style.width = '2%';
    $('progress-error-box').classList.add('hidden');
    $('progress-actions').classList.add('hidden');
    document.querySelectorAll('#stage-list li').forEach((li) => {
      li.classList.remove('active', 'done');
    });
    $('progress-modal').classList.remove('hidden');
  }

  function updateProgressUI(job) {
    const pct = Math.max(0, Math.min(100, job.progress || 0));
    $('progress-pct').textContent = `${pct}%`;
    $('progress-fill').style.width = `${pct}%`;
    $('progress-message').textContent = job.message || '';

    const activeIdx = STAGE_ORDER.indexOf(job.stage);
    document.querySelectorAll('#stage-list li').forEach((li) => {
      const idx = STAGE_ORDER.indexOf(li.dataset.stage);
      li.classList.remove('active', 'done');
      if (job.status === 'done' || (activeIdx >= 0 && idx < activeIdx)) {
        li.classList.add('done');
      } else if (idx === activeIdx && job.status !== 'error') {
        li.classList.add('active');
      }
    });

    if (job.status === 'error') {
      $('progress-title').textContent = 'Dubbing failed';
      $('progress-error-box').textContent = job.error || job.message || 'Unknown error';
      $('progress-error-box').classList.remove('hidden');
      $('progress-actions').classList.remove('hidden');
    }
  }

  function pollJob(jobId) {
    clearInterval(state.pollTimer);
    state.pollTimer = setInterval(async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`);
        if (!res.ok) throw new Error('Lost track of dubbing job');
        const job = await res.json();
        updateProgressUI(job);

        if (job.status === 'done') {
          clearInterval(state.pollTimer);
          setTimeout(async () => {
            $('progress-modal').classList.add('hidden');
            await openProject(job.project_id);
            await loadLibrary();
            showToast('Dubbing complete! Review or edit any line below.');
          }, 420);
        } else if (job.status === 'error') {
          clearInterval(state.pollTimer);
        }
      } catch (err) {
        clearInterval(state.pollTimer);
        updateProgressUI({ status: 'error', progress: 0, error: err.message });
      }
    }, 900);
  }

  async function submitDub(e) {
    e.preventDefault();
    if (!state.selectedFile) return;

    const fd = new FormData();
    fd.append('media', state.selectedFile);
    if (state.selectedRefFile) {
      fd.append('reference_voice', state.selectedRefFile);
    }
    fd.append('source_lang', $('source-lang').value);
    fd.append('target_lang', $('target-lang').value);
    fd.append('voice_mode', state.voiceMode);
    fd.append('voice_id', $('preset-voice-select').value || '');
    fd.append('whisper_model', $('whisper-model').value);
    fd.append('sync_mode', $('sync-mode').value);
    fd.append('bg_volume', String(Number($('bg-volume').value) / 100));
    fd.append('preserve_background', String($('preserve-bg').checked));
    fd.append('use_xtts', String($('use-xtts').checked));

    showProgressModal(`Dubbing “${state.selectedFile.name}”…`);
    try {
      const res = await fetch('/api/dub', { method: 'POST', body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed');
      pollJob(data.job_id);
    } catch (err) {
      updateProgressUI({ status: 'error', progress: 0, error: err.message });
    }
  }

  async function startSampleDemo() {
    const tgtLang = $('target-lang').value || 'km';
    const tgtLabel = getLang(tgtLang)?.label || tgtLang;
    showProgressModal(`Creating demo & dubbing to ${tgtLabel}…`);
    try {
      const res = await fetch('/api/dub/sample', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_lang: tgtLang,
          voice_mode: state.voiceMode,
          voice_id: $('preset-voice-select').value || '',
          whisper_model: $('whisper-model').value,
          sync_mode: $('sync-mode').value,
          bg_volume: Number($('bg-volume').value) / 100,
          preserve_background: $('preserve-bg').checked,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Could not start demo');
      pollJob(data.job_id);
    } catch (err) {
      updateProgressUI({ status: 'error', progress: 0, error: err.message });
    }
  }

  // ---------- Studio Workspace ----------
  async function openProject(projectId) {
    try {
      const res = await fetch(`/api/projects/${projectId}`);
      if (!res.ok) throw new Error('Project not found');
      const project = await res.json();
      state.currentProject = project;
      state.cacheBust = Date.now();
      state.trackMode = 'dubbed';
      state.activeSegId = -1;

      $('nav-studio').disabled = false;
      renderStudio();
      switchView('studio');
    } catch (err) {
      showToast(err.message || 'Could not load project');
    }
  }

  function renderStudio() {
    const p = state.currentProject;
    if (!p) return;

    $('studio-title').textContent = p.title;
    const srcCode = (p.detected_lang || 'auto').toUpperCase();
    const tgtCode = (p.settings.target_lang || 'km').toUpperCase();
    $('studio-lang-badge').textContent = `${srcCode} → ${tgtCode}`;
    $('studio-duration').textContent = formatTime(p.media_info.duration);
    $('studio-seg-count').textContent = `${p.segments.length} lines`;
    $('tc-total').textContent = formatTime(p.media_info.duration);

    $('studio-voice-summary').textContent = p.voice_profile?.summary || 'Standard Neural Voice';
    const bgPct = Math.round((p.settings.bg_volume ?? 0.14) * 100);
    $('studio-bg-slider').value = String(bgPct);
    $('studio-bg-val').textContent = `${bgPct}%`;

    // Media URLs
    const base = `/api/projects/${p.id}/media`;
    $('dl-dubbed-media').href = `${base}/dubbed?v=${state.cacheBust}`;
    $('dl-dubbed-media').textContent = p.output_is_video ? 'Download Dubbed Video' : 'Download Dubbed MP3';
    $('dl-dubbed-media').setAttribute('download', `${p.title}_${p.settings.target_lang}.${p.output_is_video ? 'mp4' : 'mp3'}`);
    $('topbar-download-main').href = $('dl-dubbed-media').href;
    $('topbar-download-main').setAttribute('download', $('dl-dubbed-media').getAttribute('download'));

    $('dl-dubbed-audio').href = `${base}/dubbed_audio?v=${state.cacheBust}`;
    $('dl-dubbed-audio').setAttribute('download', `${p.title}_${p.settings.target_lang}.wav`);
    $('dl-dubbed-srt').href = `${base}/dubbed_srt?v=${state.cacheBust}`;
    $('dl-source-srt').href = `${base}/source_srt?v=${state.cacheBust}`;

    // Configure video vs audio element
    const videoEl = $('studio-video');
    const audioEl = $('studio-audio');
    const audioCard = $('audio-visual-card');

    if (p.output_is_video) {
      videoEl.classList.remove('hidden');
      audioCard.classList.add('hidden');
      audioEl.pause();
    } else {
      videoEl.classList.add('hidden');
      videoEl.pause();
      audioCard.classList.remove('hidden');
      $('audio-card-label').textContent = `${p.title} (${state.trackMode === 'dubbed' ? 'Dubbed' : 'Original'})`;
    }

    applyTrackSource(0, false);
    renderSegmentsList();
    requestAnimationFrame(() => drawTimeline());
  }

  function applyTrackSource(seekTime = 0, shouldPlay = false) {
    const p = state.currentProject;
    if (!p) return;
    const el = getActiveMediaEl();
    const kind = state.trackMode === 'dubbed' ? 'dubbed' : 'original';
    const nextUrl = `/api/projects/${p.id}/media/${kind}?v=${state.cacheBust}`;

    $('ab-dubbed').classList.toggle('active', state.trackMode === 'dubbed');
    $('ab-original').classList.toggle('active', state.trackMode === 'original');
    if (!p.output_is_video) {
      $('audio-card-label').textContent = `${p.title} (${state.trackMode === 'dubbed' ? 'Dubbed' : 'Original'})`;
    }

    el.src = nextUrl;
    const onLoaded = () => {
      if (seekTime > 0 && seekTime < el.duration) {
        el.currentTime = seekTime;
      }
      if (shouldPlay) el.play().catch(() => {});
      updatePlayheadUI();
    };
    el.addEventListener('loadedmetadata', onLoaded, { once: true });
    el.load();
  }

  function switchTrackMode(mode) {
    if (state.trackMode === mode || !state.currentProject) return;
    const el = getActiveMediaEl();
    const cur = el.currentTime || 0;
    const wasPlaying = !el.paused;
    state.trackMode = mode;
    applyTrackSource(cur, wasPlaying);
    updateSubtitleOverlay(cur);
  }

  function togglePlayPause() {
    if (!state.currentProject) return;
    const el = getActiveMediaEl();
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
  }

  function syncPlayButtons() {
    const el = getActiveMediaEl();
    const playing = el && !el.paused;
    $('play-icon').classList.toggle('hidden', playing);
    $('pause-icon').classList.toggle('hidden', !playing);
  }

  function updateSubtitleOverlay(curTime) {
    const p = state.currentProject;
    const overlay = $('subtitle-overlay');
    if (!p || !state.ccEnabled) {
      overlay.classList.add('hidden');
      return;
    }
    const seg = p.segments.find((s) => curTime >= s.start && curTime <= s.end + 0.15);
    if (!seg) {
      overlay.classList.add('hidden');
      return;
    }
    const txt = state.trackMode === 'dubbed'
      ? (seg.translated_text || seg.original_text)
      : seg.original_text;
    overlay.textContent = txt;
    overlay.classList.remove('hidden');

    if (seg.id !== state.activeSegId) {
      state.activeSegId = seg.id;
      document.querySelectorAll('.seg-card').forEach((c) => {
        c.classList.toggle('active', Number(c.dataset.segId) === seg.id);
      });
    }
  }

  function updatePlayheadUI() {
    const p = state.currentProject;
    if (!p) return;
    const el = getActiveMediaEl();
    const cur = el.currentTime || 0;
    const dur = el.duration || p.media_info.duration || 1;
    $('tc-current').textContent = formatTime(cur);
    $('tc-total').textContent = formatTime(dur);
    const pct = Math.max(0, Math.min(100, (cur / dur) * 100));
    $('timeline-playhead').style.left = `${pct}%`;
    updateSubtitleOverlay(cur);
  }

  function drawTimeline() {
    const p = state.currentProject;
    const canvas = $('timeline-canvas');
    const wrap = $('timeline-wrap');
    if (!p || !canvas || !wrap) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = wrap.getBoundingClientRect();
    if (rect.width <= 0) return;

    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);

    const W = rect.width;
    const H = rect.height;
    ctx.clearRect(0, 0, W, H);

    // Center divider
    ctx.strokeStyle = 'rgba(255,255,255,0.07)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();

    // Segment highlight bands on dubbed lane
    const dur = Math.max(0.1, p.media_info.duration || 1);
    p.segments.forEach((seg) => {
      const x1 = (seg.start / dur) * W;
      const x2 = (Math.min(dur, seg.end) / dur) * W;
      ctx.fillStyle = 'rgba(229, 143, 42, 0.08)';
      ctx.fillRect(x1, H / 2 + 2, Math.max(2, x2 - x1), H / 2 - 4);
      ctx.fillStyle = 'rgba(229, 143, 42, 0.35)';
      ctx.fillRect(x1, H / 2 + 2, 1.5, H / 2 - 4);
    });

    const origPeaks = p.orig_peaks || [];
    const dubPeaks = p.dub_peaks || [];
    const bars = Math.max(origPeaks.length, dubPeaks.length, 1);
    const step = W / bars;
    const barW = Math.max(1.5, step * 0.62);

    // Original waveform (top lane)
    const topCenter = H * 0.26;
    const maxAmp = H * 0.19;
    ctx.fillStyle = 'rgba(138, 145, 160, 0.62)';
    origPeaks.forEach((amp, i) => {
      const h = Math.max(2, amp * maxAmp);
      ctx.fillRect(i * step, topCenter - h, barW, h * 2);
    });

    // Dubbed waveform (bottom lane)
    const botCenter = H * 0.74;
    ctx.fillStyle = 'rgba(229, 143, 42, 0.88)';
    dubPeaks.forEach((amp, i) => {
      const h = Math.max(2, amp * maxAmp);
      ctx.fillRect(i * step, botCenter - h, barW, h * 2);
    });
  }

  function scrubAtClientX(clientX) {
    const p = state.currentProject;
    if (!p) return;
    const rect = $('timeline-wrap').getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const el = getActiveMediaEl();
    const dur = el.duration || p.media_info.duration || 0;
    if (dur > 0) {
      el.currentTime = ratio * dur;
      updatePlayheadUI();
    }
  }

  // ---------- Segment Editor ----------
  function renderSegmentsList() {
    const p = state.currentProject;
    const container = $('segments-list');
    container.innerHTML = '';
    if (!p) return;

    const tgtLang = getLang(p.settings.target_lang);
    const voices = tgtLang ? tgtLang.voices : [];

    p.segments.forEach((seg, idx) => {
      const card = document.createElement('article');
      card.className = 'seg-card';
      card.dataset.segId = String(seg.id);

      const speed = Number(seg.speed_factor || 1.0);
      const speedClass = speed > 1.08 ? 'speed-pill fast' : 'speed-pill';
      const voiceOpts = voices
        .map(
          (v) =>
            `<option value="${v.id}" ${seg.voice_id === v.id ? 'selected' : ''}>${v.name} (${v.gender})</option>`
        )
        .join('');

      card.innerHTML = `
        <div class="seg-card-top">
          <button type="button" class="seg-time-btn" data-seek="${seg.start}">
            #${idx + 1} · ${formatTime(seg.start)} → ${formatTime(seg.end)}
          </button>
          <div class="seg-badges">
            <span class="${speedClass}" title="Time-fit tempo multiplier">${speed.toFixed(2)}×</span>
          </div>
        </div>
        <p class="seg-orig">${escapeHtml(seg.original_text)}</p>
        <textarea class="seg-textarea" rows="2" data-seg-text="${seg.id}" placeholder="Translated line…">${escapeHtml(seg.translated_text)}</textarea>
        <div class="seg-actions">
          <select class="select seg-voice-select" data-seg-voice="${seg.id}" aria-label="Segment voice">
            ${voiceOpts}
          </select>
          <button type="button" class="btn btn-ghost btn-sm" data-play-seg="${seg.id}" title="Play dubbed segment">Play</button>
          <button type="button" class="btn btn-secondary btn-sm" data-resynth-seg="${seg.id}">Re-dub</button>
        </div>
      `;

      card.querySelector('[data-seek]').addEventListener('click', () => {
        const el = getActiveMediaEl();
        el.currentTime = seg.start;
        updatePlayheadUI();
        el.play().catch(() => {});
      });

      card.querySelector('[data-play-seg]').addEventListener('click', () => {
        const audio = $('helper-audio');
        audio.src = `/api/projects/${p.id}/segment/${seg.id}/audio?v=${Date.now()}`;
        audio.play().catch(() => showToast('Could not play segment audio'));
      });

      card.querySelector('[data-resynth-seg]').addEventListener('click', async (ev) => {
        const btn = ev.currentTarget;
        const text = card.querySelector(`[data-seg-text="${seg.id}"]`).value.trim();
        const voiceId = card.querySelector(`[data-seg-voice="${seg.id}"]`).value;
        btn.disabled = true;
        btn.textContent = '…';
        try {
          const res = await fetch(`/api/projects/${p.id}/segments/${seg.id}/resynth`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ translated_text: text, voice_id: voiceId }),
          });
          if (!res.ok) throw new Error('Failed to re-dub line');
          const data = await res.json();
          const i = p.segments.findIndex((s) => s.id === seg.id);
          if (i >= 0) p.segments[i] = data.segment;
          const speedEl = card.querySelector('.speed-pill');
          if (speedEl) {
            const sp = Number(data.segment.speed_factor || 1);
            speedEl.textContent = `${sp.toFixed(2)}×`;
            speedEl.className = sp > 1.08 ? 'speed-pill fast' : 'speed-pill';
          }
          showToast('Line updated! Click “Re-mix & Export” to rebuild the full video.');
        } catch (err) {
          showToast(err.message);
        } finally {
          btn.disabled = false;
          btn.textContent = 'Re-dub';
        }
      });

      container.appendChild(card);
    });
  }

  function escapeHtml(str) {
    return String(str || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  async function rerenderCurrentProject() {
    const p = state.currentProject;
    if (!p) return;
    const btn = $('rerender-btn');
    btn.disabled = true;
    btn.textContent = 'Re-mixing…';
    try {
      const bgVol = Number($('studio-bg-slider').value) / 100;
      const res = await fetch(`/api/projects/${p.id}/rerender`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          bg_volume: bgVol,
          preserve_background: bgVol > 0.005,
        }),
      });
      if (!res.ok) throw new Error('Re-mix failed');
      state.currentProject = await res.json();
      state.cacheBust = Date.now();
      renderStudio();
      showToast('Re-mixed & exported updated dubbed track!');
    } catch (err) {
      showToast(err.message);
    } finally {
      btn.disabled = false;
      btn.textContent = 'Re-mix & Export';
    }
  }

  // ---------- Library ----------
  async function loadLibrary() {
    try {
      const res = await fetch('/api/projects');
      const data = await res.json();
      const projects = data.projects || [];
      $('library-count').textContent = String(projects.length);

      const grid = $('library-grid');
      if (!projects.length) {
        grid.innerHTML = `<div class="empty-state"><p>No dubbing projects yet.</p><p style="font-size:12.5px;color:var(--text-dim);">Upload a video or click Try Sample Demo on New Dub to create your first dubbed track.</p></div>`;
        return;
      }

      grid.innerHTML = projects
        .map(
          (item) => `
          <article class="lib-card">
            <div class="lib-card-top">
              <h3 class="lib-card-title">${escapeHtml(item.title)}</h3>
              <span class="lang-badge">${escapeHtml(item.source_lang.toUpperCase())} → ${escapeHtml(item.target_lang.toUpperCase())}</span>
            </div>
            <div class="lib-meta">
              ${formatTime(item.duration)} · ${item.segment_count} lines · ${item.output_is_video ? 'Video' : 'Audio'} · ${item.voice_mode === 'clone' ? 'Voice Match' : 'Neural Preset'}
            </div>
            <div class="lib-actions">
              <button class="btn btn-secondary btn-sm" type="button" data-open-id="${item.id}">Open Studio</button>
              <button class="btn btn-danger-ghost btn-sm" type="button" data-del-id="${item.id}">Delete</button>
            </div>
          </article>`
        )
        .join('');

      grid.querySelectorAll('[data-open-id]').forEach((b) => {
        b.addEventListener('click', () => openProject(b.dataset.openId));
      });
      grid.querySelectorAll('[data-del-id]').forEach((b) => {
        b.addEventListener('click', async () => {
          const id = b.dataset.delId;
          await fetch(`/api/projects/${id}`, { method: 'DELETE' });
          if (state.currentProject?.id === id) {
            state.currentProject = null;
            $('nav-studio').disabled = true;
          }
          showToast('Project deleted');
          loadLibrary();
        });
      });
    } catch {
      /* ignore transient fetch errors */
    }
  }

  // ---------- Event Bindings ----------
  function initEvents() {
    $('brand-home-btn').addEventListener('click', () => switchView('new'));
    document.querySelectorAll('.nav-tab').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (!btn.disabled) switchView(btn.dataset.view);
      });
    });

    $('studio-back-btn').addEventListener('click', () => switchView('new'));
    $('library-new-btn').addEventListener('click', () => switchView('new'));

    // Engines modal
    $('engines-btn').addEventListener('click', () => $('engines-modal').classList.remove('hidden'));
    $('close-engines-btn').addEventListener('click', () => $('engines-modal').classList.add('hidden'));
    $('engines-modal').addEventListener('click', (e) => {
      if (e.target === $('engines-modal')) $('engines-modal').classList.add('hidden');
    });

    $('progress-close-btn').addEventListener('click', () => $('progress-modal').classList.add('hidden'));

    // Dropzone
    const dropzone = $('dropzone');
    const mediaInput = $('media-input');
    dropzone.addEventListener('click', (e) => {
      if (e.target.closest('#clear-media-btn')) return;
      mediaInput.click();
    });
    dropzone.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        mediaInput.click();
      }
    });
    $('browse-media-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      mediaInput.click();
    });
    mediaInput.addEventListener('change', () => {
      if (mediaInput.files?.[0]) setSelectedFile(mediaInput.files[0]);
    });
    $('clear-media-btn').addEventListener('click', (e) => {
      e.stopPropagation();
      mediaInput.value = '';
      setSelectedFile(null);
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
      });
    });
    ['dragleave', 'drop'].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
      });
    });
    dropzone.addEventListener('drop', (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) setSelectedFile(f);
    });

    // Reference voice sample upload
    $('ref-voice-btn').addEventListener('click', () => $('ref-voice-input').click());
    $('ref-voice-input').addEventListener('change', () => {
      if ($('ref-voice-input').files?.[0]) setRefFile($('ref-voice-input').files[0]);
    });
    $('ref-voice-clear').addEventListener('click', () => {
      $('ref-voice-input').value = '';
      setRefFile(null);
    });

    // Config controls
    $('target-lang').addEventListener('change', populatePresetVoices);
    $('preset-voice-select').addEventListener('change', updatePresetVoiceDesc);
    $('preview-voice-btn').addEventListener('click', previewSelectedVoice);
    $('mode-clone-btn').addEventListener('click', () => setVoiceMode('clone'));
    $('mode-preset-btn').addEventListener('click', () => setVoiceMode('preset'));
    $('bg-volume').addEventListener('input', () => {
      $('bg-vol-label').textContent = `${$('bg-volume').value}%`;
    });
    $('dub-form').addEventListener('submit', submitDub);
    $('try-sample-btn').addEventListener('click', startSampleDemo);

    // Studio player controls
    $('ab-dubbed').addEventListener('click', () => switchTrackMode('dubbed'));
    $('ab-original').addEventListener('click', () => switchTrackMode('original'));
    $('transport-play').addEventListener('click', togglePlayPause);
    $('toggle-cc-btn').addEventListener('click', () => {
      state.ccEnabled = !state.ccEnabled;
      $('toggle-cc-btn').classList.toggle('active-toggle', state.ccEnabled);
      updateSubtitleOverlay(getActiveMediaEl().currentTime || 0);
    });
    $('ref-play-btn').addEventListener('click', () => {
      if (!state.currentProject) return;
      const audio = $('helper-audio');
      audio.src = `/api/projects/${state.currentProject.id}/media/reference?v=${state.cacheBust}`;
      audio.play().catch(() => showToast('Speaker reference clip not available'));
    });

    [$('studio-video'), $('studio-audio')].forEach((el) => {
      el.addEventListener('timeupdate', updatePlayheadUI);
      el.addEventListener('play', syncPlayButtons);
      el.addEventListener('pause', syncPlayButtons);
      el.addEventListener('ended', syncPlayButtons);
    });

    // Timeline scrubbing
    const wrap = $('timeline-wrap');
    wrap.addEventListener('pointerdown', (e) => {
      state.isScrubbing = true;
      wrap.setPointerCapture(e.pointerId);
      scrubAtClientX(e.clientX);
    });
    wrap.addEventListener('pointermove', (e) => {
      if (state.isScrubbing) scrubAtClientX(e.clientX);
    });
    wrap.addEventListener('pointerup', () => {
      state.isScrubbing = false;
    });

    $('studio-bg-slider').addEventListener('input', () => {
      $('studio-bg-val').textContent = `${$('studio-bg-slider').value}%`;
    });
    $('rerender-btn').addEventListener('click', rerenderCurrentProject);

    window.addEventListener('resize', () => {
      if ($('view-studio').classList.contains('active')) drawTimeline();
    });

    // Spacebar toggles play/pause inside studio when not typing
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && $('view-studio').classList.contains('active')) {
        const tag = (e.target.tagName || '').toLowerCase();
        if (['input', 'textarea', 'select', 'button'].includes(tag)) return;
        e.preventDefault();
        togglePlayPause();
      }
    });
  }

  // Boot
  initEvents();
  loadConfig();
  loadLibrary();

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js').catch(() => {});
    });
  }
})();
