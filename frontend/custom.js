/* Browser entry for the existing protect_service.py interface. */
(() => {
  "use strict";

  const conditionNames = {clean: "未保护", caf: "仅语音保护", light: "轻度 · 50%", balanced: "均衡 · 75%", full: "完整 · 100%"};
  const maxFileSize = 40 * 1024 * 1024;
  const jobIdPattern = /^[A-Za-z0-9_-]{1,64}$/;
  const stateLabels = {
    validating: "正在验证输入",
    submitting: "正在提交任务",
    running: "正在生成和评估",
    finished: "生成与评估完成",
    rejected: "输入未通过服务校验",
    failed: "任务未完成",
    submit_failed: "服务未能启动任务",
  };
  const activeStates = new Set(["validating", "submitting", "running"]);

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function readServiceBase(container) {
    const local = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname) && ["http:", "https:"].includes(location.protocol);
    const raw = container.dataset.serviceBase || window.SYNCBREAKER_API_BASE || (local && "/inference/");
    if (!raw) return null;
    const url = new URL(raw, document.baseURI);
    if (
      !["https:", "http:"].includes(url.protocol) ||
      url.username ||
      url.password ||
      (location.protocol === "https:" && url.protocol !== "https:")
    ) {
      throw Error("生成服务需要可从此页面访问的 HTTP(S) 地址");
    }
    url.search = "";
    url.hash = "";
    if (!url.pathname.endsWith("/")) url.pathname += "/";
    return url;
  }

  async function inspectWav(file) {
    const buffer = await file.arrayBuffer();
    if (buffer.byteLength < 44) throw Error("WAV 文件过短，请重新选择");
    const view = new DataView(buffer);
    const fourCC = (offset) =>
      String.fromCharCode(...new Uint8Array(buffer, offset, 4));
    if (fourCC(0) !== "RIFF" || fourCC(8) !== "WAVE")
      throw Error("请选择 RIFF/WAVE 格式的音频");
    let rate, channels, bits, dataSize;
    for (let pos = 12; pos + 8 <= buffer.byteLength; ) {
      const key = fourCC(pos);
      const length = view.getUint32(pos + 4, true);
      const start = pos + 8;
      if (length > buffer.byteLength - start)
        throw Error("WAV 数据不完整，请重新导出文件");
      if (key === "fmt " && length >= 16) {
        channels = view.getUint16(start + 2, true);
        rate = view.getUint32(start + 4, true);
        bits = view.getUint16(start + 14, true);
      }
      if (key === "data") dataSize = length;
      pos = start + length + (length % 2);
    }
    if (!channels || !rate || !bits || dataSize === undefined)
      throw Error("无法识别 WAV 采样信息");
    const duration =
      Math.floor(dataSize / (Math.max(1, Math.floor(bits / 8)) * channels)) /
      rate;
    const note =
      (rate / 1000).toLocaleString("zh-CN") +
      " kHz · " +
      duration.toFixed(2) +
      " 秒";
    const issues = [];
    if (rate !== 16000) issues.push("non16k");
    if (duration < 3.2) issues.push("生成需要至少 3.2 秒语音");
    return { note, rate, duration, issues };
  }

  function encodePcm16Wav(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (off, s) => {
      for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const c = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(44 + i * 2, c < 0 ? c * 0x8000 : c * 0x7fff, true);
    }
    return new Blob([buffer], { type: "audio/wav" });
  }

  async function prepareAudioFile(file) {
    try {
      const wav = await inspectWav(file);
      if (wav.rate === 16000) {
        return { uploadFile: file, note: wav.note, issues: wav.issues };
      }
    } catch {
      /* Not a standard 16 kHz RIFF WAV; fall through to Web Audio decoder. */
    }
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) throw Error("浏览器不支持音频自动重采样，请上传 16 kHz WAV");
    const ctx = new AudioCtx();
    let decoded;
    try {
      decoded = await ctx.decodeAudioData((await file.arrayBuffer()).slice(0));
    } catch {
      throw Error("无法解码该音频，请选择 WAV、MP3、M4A 或 FLAC 文件");
    } finally {
      ctx.close().catch(() => {});
    }
    const duration = decoded.duration;
    if (duration < 3.2) {
      return {
        uploadFile: file,
        note: duration.toFixed(2) + " 秒",
        issues: ["生成需要至少 3.2 秒语音"],
      };
    }
    const clipSec = Math.min(duration, 6.0);
    const targetLen = Math.ceil(clipSec * 16000);
    const offline = new OfflineAudioContext(1, targetLen, 16000);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0, 0, clipSec);
    const rendered = await offline.startRendering();
    const wavBlob = encodePcm16Wav(rendered.getChannelData(0), 16000);
    const stem = (file.name || "audio").replace(/\.[^.]+$/, "");
    const converted = new File([wavBlob], stem + "-16k.wav", { type: "audio/wav" });
    const origRate = (decoded.sampleRate / 1000).toLocaleString("zh-CN") + " kHz";
    return {
      uploadFile: converted,
      note: `已转为 16 kHz WAV（原 ${origRate} · ${duration.toFixed(2)} 秒，取前 3.2 秒）`,
      issues: [],
    };
  }

  function showMetrics(target, metrics) {
    const rows = Object.entries(metrics || {});
    if (!rows.length) return;
    const wrapper = element("div", "custom-table-wrap");
    const table = element("table", "custom-table");
    const heading = table.createTHead().insertRow();
    for (const title of [
      "条件",
      "口型 Sync ↓",
      "视频 V-SSIM ↓",
      "人像 I-SSIM ↑",
      "语音 PESQ ↑",
    ]) {
      const th = element("th", "", title);
      th.scope = "col";
      heading.append(th);
    }
    const body = table.createTBody();
    for (const [name, value] of rows) {
      const row = body.insertRow();
      const th = element("th", "", conditionNames[name] || name);
      th.scope = "row";
      row.append(th);
      for (const metric of [
        value?.sync,
        value?.v_ssim,
        value?.input_fidelity?.i_ssim,
        value?.input_fidelity?.audio_pesq_wb,
      ]) {
        row.insertCell().textContent = Number.isFinite(metric)
          ? metric.toFixed(3)
          : "—";
      }
    }
    wrapper.append(table);
    target.append(wrapper);
  }

  window.mountCustomInput = function mountCustomInput(container) {
    const previousCleanup = container.__clearCustomInput;
    if (previousCleanup) previousCleanup();
    let service, configError;
    try {
      service = readServiceBase(container);
    } catch (error) {
      configError = error.message;
    }
    const controller = new AbortController();
    const signal = controller.signal;
    const id = "custom-" + Math.random().toString(36).slice(2, 9);
    container.innerHTML = `
      <form class="custom-input-form">
        <div class="custom-preset-bar">
          <span>一键填入：</span>
          <button type="button" class="quiet" data-preset="celeb">CelebA 样例</button>
          <button type="button" class="quiet" data-preset="hdtf">HDTF 样例</button>
        </div>
        <div class="custom-fields">
          <div class="custom-field">
            <label for="${id}-image">人像图片 <span>PNG / JPEG / WebP</span></label>
            <input type="file" id="${id}-image" data-file="image" accept="image/png,image/jpeg,image/webp" required>
            <div class="custom-preview" data-preview="image" hidden></div>
            <p class="custom-file-status" data-meta="image" aria-live="polite"></p>
          </div>
          <div class="custom-field">
            <label for="${id}-audio">驱动语音 <span>WAV / MP3 / M4A / FLAC · ≥ 3.2s</span></label>
            <input type="file" id="${id}-audio" data-file="audio" accept=".wav,.mp3,.m4a,.flac,.ogg,.aac,audio/*" required>
            <div class="custom-preview" data-preview="audio" hidden></div>
            <p class="custom-file-status" data-meta="audio" aria-live="polite"></p>
          </div>
        </div>
        <div class="custom-actions">
          <label for="${id}-mode" class="custom-mode-label">生成模式</label>
          <select id="${id}-mode" name="mode">
            <option value="joint">人像与语音联合保护</option>
            <option value="caf">仅语音保护</option>
          </select>
        </div>
        <fieldset class="service-strength">
          <legend>人像保护档位</legend>
          <div class="seg">
            <label><input name="level" type="radio" value="light"> 轻度 · 50%</label>
            <label><input name="level" type="radio" value="balanced" checked> 均衡 · 75%</label>
            <label><input name="level" type="radio" value="full"> 完整 · 100%</label>
            <label><input name="level" type="radio" value="compare"> 三档全试</label>
          </div>
        </fieldset>
        <div class="custom-actions submit-row"><button type="submit" disabled>提交生成</button></div>
        <p class="custom-status" role="status" aria-live="polite"></p>
      </form>
      <section class="custom-results" aria-label="本次生成结果"></section>`;

    const form = container.querySelector("form");
    const button = form.querySelector('button[type="submit"]');
    const levelField = form.querySelector(".service-strength");
    const result = container.querySelector(".custom-results");
    const status = form.querySelector(".custom-status");
    const fields = {};
    let activeId = "",
      busy = false,
      pollFailures = 0,
      timer,
      hudTick,
      hudState = null;
    const loaderTips = [
      "CAF 正在 16 kHz 语音上执行 100 步 PGD，峰值扰动严格限制在 -30 dB 以内",
      "MIS 正在对齐公开版 Hallo 多区间扩散步，单像素改动严格 ≤ 16/255",
      "GPU 节点将同步渲染未保护与保护后两段对比视频，随后实时计算 SyncNet 唇音评分",
      "完成后可直接在线同步播放对比视频，并一键导出 ZIP / CSV / JSON 评测包",
    ];
    const fmtClock = (sec) => {
      const s = Math.max(0, Math.floor(sec || 0));
      const m = String(Math.floor(s / 60)).padStart(2, "0");
      return m + ":" + String(s % 60).padStart(2, "0");
    };
    function stopHudTicker() {
      clearInterval(hudTick);
      hudTick = null;
      hudState = null;
    }
    function buildPhases(mode) {
      const list = [
        { id: "prep", label: "素材校验", state: "active" },
        { id: "caf", label: "语音 CAF", state: "pending" },
      ];
      if (mode !== "caf") list.push({ id: "mis", label: "人像 MIS", state: "pending" });
      list.push(
        { id: "render", label: "Hallo 渲染", state: "pending" },
        { id: "score", label: "指标评测", state: "pending" },
      );
      return list;
    }
    function paintHud() {
      if (!hudState) return;
      let box = result.querySelector(".sb-loader");
      if (!box) {
        box = element("div", "sb-loader");
        box.innerHTML =
          '<div class="sb-loader-head">' +
          '<div class="sb-loader-title"><span class="sb-loader-pulse"></span><span data-hud="title"></span></div>' +
          '<span class="sb-loader-pct" data-hud="pct">0%</span></div>' +
          '<div class="sb-loader-track"><div class="sb-loader-fill" data-hud="fill"></div></div>' +
          '<div class="sb-loader-meta"><span class="sb-loader-sub" data-hud="sub"></span><span data-hud="clock"></span></div>' +
          '<div class="sb-loader-steps" data-hud="steps"></div>' +
          '<div class="sb-loader-tip" data-hud="tip"></div>';
        result.replaceChildren(box);
      }
      const pct = Math.max(1, Math.min(99, hudState.displayPct));
      box.querySelector('[data-hud="title"]').textContent = hudState.title;
      box.querySelector('[data-hud="pct"]').textContent = Math.round(pct) + "%";
      box.querySelector('[data-hud="fill"]').style.width = pct.toFixed(1) + "%";
      box.querySelector('[data-hud="sub"]').textContent = hudState.substage;
      const etaText = hudState.eta > 0 ? " · 预计剩余 ~" + fmtClock(hudState.eta) : "";
      box.querySelector('[data-hud="clock"]').textContent =
        "已耗时 " + fmtClock(hudState.elapsed) + etaText;
      const stepsEl = box.querySelector('[data-hud="steps"]');
      stepsEl.replaceChildren(
        ...hudState.phases.map((p) => {
          const item = element("div", "sb-step " + p.state);
          const glyph = p.state === "done" ? "✓" : p.state === "active" ? "●" : "○";
          item.append(element("i", "", glyph), element("span", "", p.label));
          return item;
        }),
      );
      const tipIdx = Math.floor(hudState.elapsed / 8) % loaderTips.length;
      box.querySelector('[data-hud="tip"]').textContent = "提示：" + loaderTips[tipIdx];
      syncStagedCards();
    }
    function syncStagedCards() {
      if (!hudState || !hudState.jobId) return;
      let wrap = result.querySelector(".sb-staged");
      if (!wrap) {
        wrap = element("div", "sb-staged");
        wrap.innerHTML =
          '<div class="sb-staged-head"><h4>阶段产出 · 就绪即用</h4><span>语音 / 人像 / 视频完成一项即刻试听预览与下载</span></div>' +
          '<div class="sb-staged-grid"></div>';
        result.append(wrap);
      }
      const grid = wrap.querySelector(".sb-staged-grid");
      const ready = new Set(hudState.readyFiles || []);
      const mode = hudState.mode || form.elements.mode.value;
      const level = hudState.level || form.elements.level.value;
      const imgArms =
        mode === "caf"
          ? []
          : level === "compare"
            ? ["light", "balanced", "full"]
            : [level];
      const vidArms = ["clean", ...(mode === "caf" ? ["caf"] : imgArms)];
      const slots = [
        { key: "protected.wav", title: "保护后语音（CAF）", kind: "audio", wait: "语音优化完成后立即解锁试听与下载" },
        ...imgArms.map((a) => ({
          key: a + ".png",
          title: "保护后人像（" + (conditionNames[a] || a) + "）",
          kind: "img",
          wait: "人像优化完成后立即解锁预览与下载",
        })),
        ...vidArms
          .filter((a) => ready.has(a + ".mp4"))
          .map((a) => ({
            key: a + ".mp4",
            title: "生成视频 · " + (conditionNames[a] || a),
            kind: "video",
            poster: a + "-poster.jpg",
            wait: "",
          })),
      ];
      for (const s of slots) {
        let card = grid.querySelector(`[data-stage-key="${s.key}"]`);
        const isReady = ready.has(s.key);
        if (!card) {
          card = element("article", "sb-stage-card");
          card.dataset.stageKey = s.key;
          card.dataset.stageReady = "0";
          const top = element("div", "sb-stage-top");
          top.append(element("b", "", s.title), element("span", "sb-badge", "生成中…"));
          card.append(top, element("div", "sb-stage-wait", s.wait));
          grid.append(card);
        }
        if (isReady && card.dataset.stageReady !== "1") {
          card.dataset.stageReady = "1";
          card.classList.add("is-ready");
          const badge = card.querySelector(".sb-badge");
          badge.classList.add("ready");
          badge.textContent = "✓ 已就绪";
          const waitEl = card.querySelector(".sb-stage-wait");
          if (waitEl) waitEl.remove();
          const url = endpoint("artifact", { job: hudState.jobId, name: s.key }).href;
          const dlUrl = endpoint("artifact", { job: hudState.jobId, name: s.key, download: "1" }).href;
          const links = element("div", "sb-stage-links");
          if (s.kind === "audio") {
            const aud = element("audio");
            aud.controls = true;
            aud.preload = "metadata";
            aud.src = url;
            const dl = element("a", "", "下载 WAV");
            dl.href = dlUrl;
            dl.download = "";
            links.append(dl);
            card.append(aud, links);
          } else if (s.kind === "img") {
            const img = element("img");
            img.src = url;
            img.alt = s.title;
            const view = element("a", "", "查看大图");
            view.href = url;
            view.dataset.preview = s.title;
            view.setAttribute("aria-haspopup", "dialog");
            const dl = element("a", "", "下载 PNG");
            dl.href = dlUrl;
            dl.download = "";
            links.append(view, dl);
            card.append(img, links);
          } else if (s.kind === "video") {
            const vid = element("video");
            vid.controls = true;
            vid.playsInline = true;
            vid.preload = "metadata";
            if (s.poster && ready.has(s.poster)) {
              vid.poster = endpoint("artifact", { job: hudState.jobId, name: s.poster }).href;
            }
            vid.src = url;
            const dl = element("a", "", "下载 MP4");
            dl.href = dlUrl;
            dl.download = "";
            links.append(dl);
            card.append(vid, links);
          }
        }
      }
    }
    function renderProgressHud(job) {
      const serverPct = Number.isFinite(job.progress) ? job.progress : 2;
      const prevPct = hudState ? hudState.displayPct : 0;
      const nextPct = Math.max(prevPct, serverPct);
      const crawlCap = Math.min(98.5, serverPct + 3.2);
      hudState = {
        jobId: job.id || activeId || (hudState && hudState.jobId) || "",
        mode: job.mode || (hudState && hudState.mode) || form.elements.mode.value,
        level: job.level || (hudState && hudState.level) || form.elements.level.value,
        readyFiles: Array.isArray(job.ready_files)
          ? job.ready_files
          : hudState
            ? hudState.readyFiles
            : [],
        title: job.stage || "云端 GPU 正在处理任务",
        substage: job.substage || "正在连接算力节点…",
        displayPct: nextPct,
        crawlCap,
        elapsed: Number.isFinite(job.elapsed_s)
          ? job.elapsed_s
          : hudState
            ? hudState.elapsed
            : 0,
        eta: Number.isFinite(job.eta_s) ? job.eta_s : hudState ? hudState.eta : 300,
        phases:
          Array.isArray(job.phases) && job.phases.length
            ? job.phases
            : buildPhases(form.elements.mode.value),
      };
      paintHud();
      if (!hudTick) {
        hudTick = setInterval(() => {
          if (!hudState || signal.aborted) return;
          hudState.elapsed += 1;
          if (hudState.eta > 3) hudState.eta -= 1;
          if (hudState.displayPct < hudState.crawlCap) {
            hudState.displayPct = Math.min(hudState.crawlCap, hudState.displayPct + 0.14);
          }
          paintHud();
        }, 1000);
      }
    }
    const storageKey = service && "syncbreaker-job:" + service.href;
    const listen = (node, event, handler) =>
      node.addEventListener(event, handler, { signal });
    const initialMessage =
      configError ||
      (service
        ? ""
        : "离线预览模式：连接计算服务后可在线生成。");
    status.textContent = initialMessage;

    function endpoint(path, query = {}) {
      const url = new URL(path, service);
      url.search = new URLSearchParams(query).toString();
      return url;
    }
    function remember(job) {
      try {
        if (job) sessionStorage.setItem(storageKey, job);
        else sessionStorage.removeItem(storageKey);
      } catch {
        /* Storage is optional in local file previews. */
      }
    }
    function updateForm() {
      button.disabled =
        busy || !service || !fields.image?.ready || !fields.audio?.ready;
      for (const input of form.querySelectorAll("input")) input.disabled = busy;
      form.querySelector("select").disabled = busy || !service;
      levelField.hidden = form.elements.mode.value === "caf";
      levelField.disabled = busy || levelField.hidden;
      button.textContent = busy ? "任务处理中" : "提交生成";
    }
    function release(field) {
      if (field.url) URL.revokeObjectURL(field.url);
      field.url = "";
      field.preview.replaceChildren();
      field.preview.hidden = true;
      field.ready = false;
    }
    function clearJob() {
      clearTimeout(timer);
      stopHudTicker();
      pollFailures = 0;
      activeId = "";
      if (service) remember("");
      result.replaceChildren();
      status.textContent = initialMessage;
    }

    async function selectFile(type, field) {
      clearJob();
      release(field);
      const file = field.input.files[0];
      field.file = file;
      const isCurrent = () => !signal.aborted && field.file === file;
      field.meta.textContent = "";
      updateForm();
      if (!file) return;
      field.meta.textContent = "正在读取…";
      try {
        if (!file.size || file.size > maxFileSize)
          throw Error("请选择大于 0 且不超过 40 MB 的文件");
        if (type === "audio") {
          const { uploadFile, note, issues } = await prepareAudioFile(file);
          if (!isCurrent()) return;
          field.uploadFile = uploadFile;
          const player = element("audio");
          player.controls = true;
          player.preload = "metadata";
          player.src = field.url = URL.createObjectURL(uploadFile);
          field.preview.append(player);
          field.meta.textContent = [note, ...issues].join(" · ");
          field.ready = !issues.length;
        } else {
          field.uploadFile = file;
          const bytes = new Uint8Array(await file.slice(0, 12).arrayBuffer());
          const png =
            bytes.length >= 8 &&
            [137, 80, 78, 71, 13, 10, 26, 10].every((v, i) => bytes[i] === v);
          const jpg = bytes.length >= 2 && bytes[0] === 255 && bytes[1] === 216;
          const webp =
            String.fromCharCode(...bytes.slice(0, 4)) === "RIFF" &&
            String.fromCharCode(...bytes.slice(8, 12)) === "WEBP";
          if (!(png || jpg || webp))
            throw Error("请选择 PNG、JPEG 或 WebP 人像");
          if (!isCurrent()) return;
          const img = new Image();
          img.alt = "所选人像预览";
          img.src = field.url = URL.createObjectURL(file);
          await img.decode();
          if (!isCurrent()) return;
          field.preview.append(img);
          field.meta.textContent =
            img.naturalWidth + " × " + img.naturalHeight + " 像素";
          field.ready = true;
        }
        field.preview.hidden = false;
      } catch (error) {
        if (!isCurrent()) return;
        release(field);
        field.meta.textContent =
          error.name === "EncodingError"
            ? "浏览器无法解码这张图片"
            : error.message;
      }
      if (isCurrent()) updateForm();
    }
    for (const type of ["image", "audio"]) {
      const field = (fields[type] = {
        input: form.querySelector(`[data-file="${type}"]`),
        preview: form.querySelector(`[data-preview="${type}"]`),
        meta: form.querySelector(`[data-meta="${type}"]`),
      });
      listen(field.input, "change", () => selectFile(type, field));
    }
    listen(form.elements.mode, "change", updateForm);
    updateForm();

    async function request(url, options = {}) {
      const response = await fetch(url, { ...options, signal });
      let job;
      try {
        job = await response.json();
      } catch {
        throw Error("服务未返回任务数据，请检查连接和登录状态");
      }
      if (!response.ok) {
        const error = Error(job?.error || "服务返回 HTTP " + response.status);
        error.status = response.status;
        throw error;
      }
      return job;
    }
    async function poll() {
      const expected = activeId;
      try {
        const data = await request(endpoint("status", { job: expected }));
        if (signal.aborted || expected !== activeId) return;
        if (data?.id !== expected)
          throw Error("返回的任务编号与当前任务不一致");
        pollFailures = 0;
        showJob(data);
      } catch (error) {
        if (signal.aborted || expected !== activeId) return;
        if ((error instanceof TypeError || error.status >= 500) && ++pollFailures <= 4) {
          status.textContent = "正在重新连接计算服务，已有任务会继续运行。";
          timer = setTimeout(poll, 3000 * pollFailures);
          return;
        }
        status.textContent =
          "结果读取失败，任务 " + activeId + "。" + error.message;
        const retry = element("button", "custom-retry", "重新读取结果");
        retry.type = "button";
        const leave = element("button", "custom-retry", "结束查看");
        leave.type = "button";
        result.replaceChildren(retry, leave);
        listen(retry, "click", () => {
          retry.disabled = true;
          poll();
        });
        listen(leave, "click", () => {
          clearJob();
          busy = false;
          updateForm();
        });
      }
    }
    async function showInputFiles(container, job) {
      try {
        const catalogue = await request(endpoint("downloads", { job: job.id }));
        if (signal.aborted || !container.isConnected || activeId !== job.id)
          return;
        const names = new Set((catalogue.files || []).map((f) => f.name));
        const display = (name, title, type, parent) => {
          if (!names.has(name)) return false;
          const url = endpoint("artifact", { job: job.id, name }).href;
          const caption = element("div", "input-caption", title);
          const full = element(
            "a",
            "",
            type === "img" ? "查看原图" : "下载 WAV",
          );
          full.href = url;
          full.target = "_blank";
          if (type !== "img") { full.href += "&download=1"; full.download = ""; }
          full.rel = "noopener";
          caption.append(full);
          const media = document.createElement(type);
          media.src = url;
          if (type === "img") {
            full.dataset.preview = title;
            full.setAttribute("aria-haspopup", "dialog");
            full.removeAttribute("target");
            media.alt = title;
            const save = element("a", "", "下载 PNG");
            save.href = endpoint("artifact", {job:job.id, name, download:"1"}).href;
            save.download = "";
            caption.append(save);
          } else {
            media.controls = true;
            media.preload = "metadata";
            media.setAttribute("aria-label", title);
          }
          parent.append(caption, media);
          return true;
        };
        const grid = element("div", "material-pair");
        const filename = (...options) => options.find(n => names.has(n));
        const base = element("article", "input-card");
        base.append(element("h3", "", "原始输入"));
        display(filename("clean.png", "prepared_image"), "原始人像", "img", base);
        display(filename("clean.wav", "clean_audio_used"), "原始语音", "audio", base);
        grid.append(base);
        const variants = Object.keys(job.outcome.videos || {}).filter(n => n !== "clean");
        for (const arm of variants) {
          const card = element("article", "input-card");
          card.append(element("h3", "", conditionNames[arm] || arm));
          display(filename(arm + ".png", "protected_image", ...(arm === "caf" ? ["clean.png", "prepared_image"] : [])), arm === "caf" ? "同一张原始人像" : "保护后人像", "img", card);
          grid.append(card);
        }
        const protectedAudio = filename("protected.wav", "protected_audio");
        if (protectedAudio) {
          const sound = element("div", "input-card");
          sound.append(element("h3", "", "保护后语音"));
          display(protectedAudio, variants.length > 1 ? "各档共用" : "保护后配音", "audio", sound);
          grid.append(sound);
        }
        container.replaceChildren(grid);
      } catch {
        if (!signal.aborted && container.isConnected)
          container.textContent = "没有读到本次任务的输入文件清单。";
      }
    }
    function showJob(job) {
      if (!job || !jobIdPattern.test(job.id || ""))
        throw Error("服务未返回有效的任务编号");
      activeId = job.id;
      busy = activeStates.has(job.state);
      remember(busy || job.state === "finished" ? activeId : "");
      updateForm();
      status.textContent = busy
        ? ""
        : [
            stateLabels[job.state] || "任务状态待核实",
            job.stage,
            ...(Array.isArray(job.problems) ? job.problems : []),
            job.error,
          ]
            .filter(Boolean)
            .join(" · ");
      if (busy) {
        renderProgressHud(job);
        clearTimeout(timer);
        timer = setTimeout(poll, 2200);
        return;
      }
      stopHudTicker();
      result.replaceChildren();
      const outcome = job.outcome;
      if (job.state !== "finished" || !outcome || outcome.ok === false) return;
      result.append(element("h3", "", "本次实际使用的输入"));
      const materials = element(
        "div",
        "input-file-area",
        "正在读取原始与保护后素材…",
      );
      result.append(materials);
      showInputFiles(materials, job);
      result.append(element("h3", "", "本次生成结果"));
      const grid = element("div", "custom-videos");
      for (const name of Object.keys(outcome.videos || {})) {
        const item = element("figure");
        const video = element("video");
        video.controls = true;
        video.playsInline = true;
        if (outcome.model === "Hallo") video.poster = endpoint("artifact",{job:activeId,name:name+"-poster.jpg"}).href;
        video.preload = "metadata";
        video.setAttribute("aria-label", "生成视频 · " + (conditionNames[name] || name));
        video.src = endpoint("artifact", { job: activeId, name }).href;
        const view = element("video-view");
        view.append(video);
        const caption = element("figcaption", "", (conditionNames[name] || name) + "　");
        const download = element("a", "", "下载 MP4");
        download.href = endpoint("artifact", {job: activeId, name, download: "1"}).href;
        download.download = "";
        caption.append(download);
        item.append(view, caption);
        grid.append(item);
      }
      if (grid.children.length) result.append(grid);
      showMetrics(result, outcome.metrics);
      const links = element("div", "export-links");
      for (const [name,label] of [["bundle","下载完整结果 ZIP"],["metrics.csv","导出指标 CSV"],["metrics.json","导出数据 JSON"]]) {
        const link = element("a", "", label);
        link.href = endpoint("artifact", {job: activeId, name, download:"1"}).href;
        link.download = "";
        links.append(link);
      }
      result.append(links);
    }
    async function loadPreset(presetKey) {
      if (busy) return;
      clearJob();
      status.textContent = "正在载入测试人像与语音…";
      try {
        const imgPath = `assets/${presetKey}/clean.png`;
        const wavPath = `assets/${presetKey}/clean.wav`;
        const [imgRes, wavRes] = await Promise.all([fetch(imgPath), fetch(wavPath)]);
        if (!imgRes.ok || !wavRes.ok) throw Error("测试素材加载失败");
        const [imgBlob, wavBlob] = await Promise.all([imgRes.blob(), wavRes.blob()]);
        const assign = async (type, blob, filename) => {
          const file = new File([blob], filename, { type: blob.type });
          const dt = new DataTransfer();
          dt.items.add(file);
          fields[type].input.files = dt.files;
          await selectFile(type, fields[type]);
        };
        await assign("image", imgBlob, `${presetKey}-portrait.png`);
        await assign("audio", wavBlob, `${presetKey}-speech.wav`);
        status.textContent = service
          ? "测试素材已就绪，点击「提交生成」将发送至 GPU 节点（完整优化与渲染约 4–5 分钟）。"
          : "测试素材已载入预览。连接生成服务后可提交计算。";
      } catch (err) {
        status.textContent = err.message || "载入测试素材失败";
      }
    }
    for (const btn of form.querySelectorAll("[data-preset]")) {
      listen(btn, "click", () => loadPreset(btn.dataset.preset));
    }

    listen(form, "submit", async (event) => {
      event.preventDefault();
      if (button.disabled) return;
      const payload = new FormData();
      payload.append("image", fields.image.uploadFile || fields.image.file);
      payload.append("audio", fields.audio.uploadFile || fields.audio.file);
      payload.append("mode", form.elements.mode.value);
      payload.append("level", form.elements.level.value);
      busy = true;
      updateForm();
      status.textContent = "";
      renderProgressHud({
        stage: "正在上传素材至 GPU 节点",
        substage: "打包人像图片与 16 kHz 语音…",
        progress: 1,
        elapsed_s: 0,
        eta_s: form.elements.level.value === "compare" ? 540 : 410,
      });
      try {
        const job = await request(endpoint("submit"), {
          method: "POST",
          body: payload,
        });
        if (!signal.aborted) showJob(job);
      } catch (error) {
        if (signal.aborted) return;
        stopHudTicker();
        result.replaceChildren();
        busy = false;
        updateForm();
        status.textContent =
          "未收到任务回执，请先查看服务端任务记录。" + error.message;
      }
    });
    if (service) {
      try {
        activeId = sessionStorage.getItem(storageKey) || "";
      } catch {
        /* Optional. */
      }
      if (jobIdPattern.test(activeId)) {
        busy = true;
        updateForm();
        status.textContent = "正在读取上次任务 " + activeId;
        poll();
      }
    }
    function cleanup() {
      controller.abort();
      clearTimeout(timer);
      stopHudTicker();
      Object.values(fields).forEach(release);
      if (container.__clearCustomInput === cleanup)
        delete container.__clearCustomInput;
    }
    container.__clearCustomInput = cleanup;
    return cleanup;
  };
})();
