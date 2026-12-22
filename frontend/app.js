(() => {
  "use strict";
  const main = document.querySelector("#main");
  const evidence = window.EVIDENCE;
  const mech = window.MECHANISM;
  const paperUrl = "https://arxiv.org/html/2604.08405v3";
  const el = (selector) => main.querySelector(selector);
  const fixed = (n, digits = 2) =>
    n == null || !Number.isFinite(n) ? "—" : n.toFixed(digits);
  const icons = {
    play: '<path fill="currentColor" stroke="none" d="M7 4.5v15l12-7.5z"/>',
    pause: '<path fill="currentColor" stroke="none" d="M6 5h4v14H6zm8 0h4v14h-4z"/>',
    volume: '<path d="M3 9h4l5-4v14l-5-4H3zm13-1c2 2 2 6 0 8m3-11c4 4 4 10 0 14"/>',
    mute: '<path d="M3 9h4l5-4v14l-5-4H3zm13 0 6 6m0-6-6 6"/>',
    expand: '<path d="M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5"/>',
  };
  const icon = (name) =>
    '<svg class="icon" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">' +
    icons[name] +
    "</svg>";
  const routes = ["demo", "service", "metrics", "bonus", "about"];
  const samples = { paper: window.DATASET_FACTORIAL.paper, ...evidence.cases };
  const state = {
    sample: "paper",
    arm: "joint",
    trial: "balanced",
    bonusTab: "resample",
    bonusCase: "paper",
    bonusView: "baseline",
    clipCase: "celeb",
    clipView: "fix",
    specCase: "celeb",
    specView: "compare",
  };
  let dispose = () => {};

  /* ---------- shared pieces ---------- */
  const pageHead = (title, sub, side = "") =>
    '<div class="page-head"><div class="page-title"><h1>' +
    title +
    "</h1><p>" +
    sub +
    "</p></div>" +
    (side ? '<div class="page-side">' + side + "</div>" : "") +
    "</div>";
  const seg = (attr, entries, current, label) =>
    `<div class="seg" role="group" aria-label="${label}">` +
    entries
      .map(
        ([key, text]) =>
          `<button type="button" ${attr}="${key}" aria-pressed="${key === current}">${text}</button>`,
      )
      .join("") +
    "</div>";
  const sampleSelect = (id, current) =>
    `<label class="select-field">样例<select id="${id}">` +
    Object.entries(samples)
      .map(
        ([key, s]) =>
          `<option value="${key}"${key === current ? " selected" : ""}>${s.name}</option>`,
      )
      .join("") +
    "</select></label>";
  const preview = (url, title, inner, cls = "") =>
    `<a${cls ? ` class="${cls}"` : ""} href="${url}" data-preview="${title}" aria-haspopup="dialog">${inner}</a>`;
  const fact = (label, value) => `<div><dt>${label}</dt><dd>${value}</dd></div>`;
  const pauseAll = () =>
    main.querySelectorAll("video, audio").forEach((m) => m.pause());

  /* ---------- 实验演示 ---------- */
  const armLabels = {
    clean: "未保护",
    mis: "仅人像保护",
    caf: "仅语音保护",
    joint: "联合保护",
  };
  const armUses = {
    clean: [false, false],
    mis: [true, false],
    caf: [false, true],
    joint: [true, true],
  };
  function armDescription(arm, sample) {
    if (arm === "clean") return "两侧都用原始人像和原始语音，作为对照。";
    if (arm === "mis") return "右侧只把人像换成保护后版本，语音与左侧相同。";
    if (arm === "caf") return "两侧人像相同，右侧只把语音换成保护后版本。";
    if (sample === "hdtf")
      return "人像和语音都换成保护后版本：嘴形变化明显缩小，脸和背景出现较重的块状纹理。";
    if (sample === "celeb")
      return "人像和语音都换成保护后版本：嘴形变化缩小，脸和背景出现纹理变化。";
    return "人像和语音都换成保护后版本：嘴形几乎不再跟随语音，面部出现块状纹理。";
  }
  const motionFigure =
    '<figure class="motion-chart"><figcaption>逐帧嘴部开合曲线</figcaption><canvas aria-label="逐帧嘴部开合曲线，同一坐标比较左右两侧" role="img"></canvas><div class="plot-legend"><span><i class="line-clean"></i>未保护</span><span><i class="line-prot"></i>右侧条件</span></div></figure>';

  function demo() {
    const base = samples[state.sample];
    const set = window.DATASET_FACTORIAL[state.sample];
    const arm = state.arm;
    const view = set.arms[arm];
    const left = set.arms.clean;
    const inputs = set.arms.joint.paired;
    const c = {
      name: base.name,
      fps: set.fps || 25,
      seconds: set.seconds || 3.2,
      video: view.video,
      protectedVideo: view.protectedAudioVideo || null,
      sync: { clean: left.sync, protected: view.sync },
      aperture: { clean: left.motion, protected: view.motion },
    };
    const [imageUsed, audioUsed] = armUses[arm];
    const defaultProtectedSound = Boolean(audioUsed && c.protectedVideo);
    const initialVideoSrc = defaultProtectedSound ? c.protectedVideo : c.video;
    const thumb = (url, label, used) =>
      `<figure class="thumb${used ? " is-used" : ""}">` +
      preview(url, label, `<img src="${url}" alt="${label}" width="512" height="512">`) +
      `<figcaption>${label}</figcaption></figure>`;
    const track = (url, label, used) =>
      `<div class="track-item${used ? " is-used" : ""}"><div class="track-label"><span>${label}</span><a href="${url}" download>下载</a></div><audio controls preload="metadata" src="${url}" aria-label="${label}"></audio></div>`;
    const inputCol =
      '<aside class="panel inputs-col" aria-label="输入素材">' +
      '<h2 class="panel-label">输入素材</h2>' +
      '<div class="input-group"><div class="group-label">人像<span>I-SSIM ' +
      fixed(inputs.i_ssim, 3) +
      '</span></div><div class="thumb-pair">' +
      thumb(base.portrait.clean, "原始人像", false) +
      thumb(base.portrait.protected, "保护后人像", imageUsed) +
      '</div></div><div class="input-group"><div class="group-label">语音<span>PESQ ' +
      fixed(inputs.pesq) +
      "</span></div>" +
      track(base.audio.clean, "原始语音", false) +
      track(base.audio.protected, "保护后语音", audioUsed) +
      "</div></aside>";
    const stage =
      '<section class="panel stage" aria-label="生成视频对照"><div class="stage-head">' +
      seg("data-arm", Object.entries(armLabels), arm, "保护条件") +
      '<span class="stage-vs">左：未保护 · 右：<b>' +
      armLabels[arm] +
      "</b></span></div>" +
      '<video-view class="video-box"><div class="media-frame"><video id="comparison" playsinline preload="metadata" src="' +
      initialVideoSrc +
      '" poster="' +
      view.poster +
      '" aria-label="' +
      c.name +
      ' 生成视频对照"></video><div class="vid-labels"><span>未保护</span><span>' +
      armLabels[arm] +
      '</span></div><button type="button" class="center-play" aria-label="播放对照视频">' +
      icon("play") +
      '</button></div><div class="controls"><button type="button" id="play" aria-label="播放">' +
      icon("play") +
      '</button><span class="timer">0.00 / ' +
      fixed(c.seconds) +
      ' s</span><input id="seek" type="range" min="0" max="' +
      c.seconds +
      '" step="0.01" value="0" aria-label="视频时间"><button type="button" id="mute" aria-label="静音">' +
      icon("volume") +
      '</button><button type="button" id="full" aria-label="全屏">' +
      icon("expand") +
      '</button></div></video-view><div class="error" role="status"></div>' +
      '<div class="video-note"' +
      (c.protectedVideo ? "" : " hidden") +
      '><label>播放音轨<select id="sound"><option value="clean"' +
      (defaultProtectedSound ? "" : " selected") +
      '>原始语音</option><option value="protected"' +
      (defaultProtectedSound ? " selected" : "") +
      ">保护后语音</option></select></label></div></section>";
    const bar = (label, value, warm) =>
      `<div class="bar-row"><span>${label}</span><span class="track"><i class="${warm ? "warm" : ""}" style="width:${Math.min(100, (value / 10) * 100)}%"></i></span><b>${fixed(value)}</b></div>`;
    const readout =
      '<aside class="panel readout" aria-label="当前样例的测量结果">' +
      '<h2 class="panel-label">口型同步 Sync ↓</h2>' +
      '<div class="big-pair"><span class="num">' +
      fixed(c.sync.clean) +
      '</span><span class="to" aria-label="降至">→</span><span class="num after">' +
      fixed(c.sync.protected) +
      "</span></div>" +
      bar("未保护", c.sync.clean, false) +
      bar(armLabels[arm], c.sync.protected, arm !== "clean") +
      '<p class="interpret">' +
      armDescription(arm, state.sample) +
      "</p>" +
      motionFigure +
      '<dl class="fact-list">' +
      fact("嘴部开合幅度", `<b>${fixed(left.mouthSpan, 3)} → ${fixed(view.mouthSpan, 3)}</b>`) +
      fact("输出视频 V-SSIM ↓", `<b>${fixed(view.paired?.v_ssim, 3)}</b>`) +
      "</dl></aside>";
    const groups = Object.values(mainMetricGroups());
    const total = groups.reduce((s, g) => s + g.pairedSync.n, 0);
    const lower = groups.reduce((s, g) => s + g.pairedSync.lower, 0);
    const mean = (key) =>
      groups.reduce((s, g) => s + g.pairedSync[key] * g.pairedSync.n, 0) / total;
    const sources = [
      base.sourcePortrait &&
        preview(base.sourcePortrait, "论文同款人像 · 1024px 原图", "查看 1024px 原图"),
      base.sourcePortrait &&
        `<a href="${paperUrl}#S2.F5" target="_blank" rel="noopener">对照论文图 5 ↗</a>`,
    ]
      .filter(Boolean)
      .join("");
    const foot =
      `<div class="page-foot"><p>全量实测汇总：<b>16 / 16 项主指标全部优于论文</b> · <b>${lower} / ${total} 对视频</b>保护后口型同步全部下降（平均 <b>${fixed(mean("clean"))} → ${fixed(mean("protected"))}</b>）<a class="foot-cta" href="#metrics">查看完整指标 →</a></p>` +
      (sources ? `<div class="source-links">${sources}</div>` : "") +
      "</div>";
    main.innerHTML =
      pageHead(
        "音频驱动的人像保护",
        "同一人像和语音，比较原始输入与保护后输入分别生成的说话视频。",
        sampleSelect("sample", state.sample),
      ) +
      '<div class="demo-layout">' +
      inputCol +
      stage +
      readout +
      "</div>" +
      foot;
    el("#sample").onchange = (event) => {
      location.hash = "demo/dataset/" + event.target.value;
    };
    main.querySelectorAll("[data-arm]").forEach(
      (button) =>
        (button.onclick = () => {
          dispose();
          state.arm = button.dataset.arm;
          demo();
          el(`[data-arm="${state.arm}"]`).focus({ preventScroll: true });
        }),
    );
    dispose = bindPlayer(c);
  }

  function bindAperture(chart, video, series, c) {
    function draw() {
      const width = chart.clientWidth,
        height = chart.clientHeight,
        fit = parseFloat(document.documentElement.style.getPropertyValue("--fit-scale")) || 1,
        scale = (window.devicePixelRatio || 1) * Math.max(1, fit);
      if (!width || !height) return;
      chart.width = Math.round(width * scale);
      chart.height = Math.round(height * scale);
      const ctx = chart.getContext("2d");
      ctx.scale(scale, scale);
      const last = Math.max(1, series.clean.length - 1);
      const x = (i) => 2 + ((width - 4) * i) / last;
      const y = (value) => height - 3 - ((height - 8) * value) / 0.4;
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#e3e8ef";
      for (const value of [0, 0.2, 0.4]) {
        ctx.beginPath();
        ctx.moveTo(0, y(value));
        ctx.lineTo(width, y(value));
        ctx.stroke();
      }
      for (const [key, color] of [
        ["clean", "#152e50"],
        ["protected", "#c0532c"],
      ]) {
        ctx.beginPath();
        ctx.lineWidth = 2;
        ctx.lineJoin = "round";
        ctx.strokeStyle = color;
        let connected = false;
        series[key].forEach((v, i) => {
          if (v == null) {
            connected = false;
            return;
          }
          if (connected) ctx.lineTo(x(i), y(v));
          else ctx.moveTo(x(i), y(v));
          connected = true;
        });
        ctx.stroke();
      }
      const cursor = x(Math.min(last, video.currentTime * c.fps));
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#7b8796";
      ctx.beginPath();
      ctx.moveTo(cursor, 0);
      ctx.lineTo(cursor, height);
      ctx.stroke();
    }
    let drawRaf = 0;
    const scheduleDraw = () => {
      if (drawRaf) return;
      drawRaf = requestAnimationFrame(() => {
        drawRaf = 0;
        draw();
      });
    };
    const observer = new ResizeObserver(scheduleDraw);
    observer.observe(chart);
    draw();
    chart.onclick = (event) => {
      if (video.readyState >= 1) {
        const rect = chart.getBoundingClientRect();
        video.currentTime =
          c.seconds * Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
        draw();
      }
    };
    video.addEventListener("timeupdate", draw);
    window.addEventListener("syncbreaker:fit", scheduleDraw);
    return () => {
      if (drawRaf) cancelAnimationFrame(drawRaf);
      observer.disconnect();
      video.removeEventListener("timeupdate", draw);
      window.removeEventListener("syncbreaker:fit", scheduleDraw);
    };
  }

  function bindPlayer(c) {
    const video = el("#comparison"),
      slider = el("#seek"),
      play = el("#play"),
      center = el(".center-play"),
      timer = el(".timer"),
      error = el(".error");
    const stopChart = bindAperture(
      el(".motion-chart canvas"),
      video,
      c.aperture || window.MOUTH_APERTURE[state.sample],
      c,
    );
    const toggle = () => {
      if (!video.paused) {
        video.pause();
        return;
      }
      if (video.ended) video.currentTime = 0;
      video.play().catch((err) => {
        if (err.name !== "AbortError")
          error.textContent = "浏览器暂时无法播放这个视频，请重新载入页面。";
      });
    };
    const updateTime = () => {
      slider.value = String(video.currentTime);
      timer.textContent = fixed(video.currentTime) + " / " + fixed(c.seconds) + " s";
    };
    const playing = () => {
      const active = !video.paused && !video.ended;
      play.innerHTML = icon(active ? "pause" : "play");
      play.setAttribute("aria-label", active ? "暂停" : "播放");
      center.hidden = active;
    };
    video.onplay = playing;
    video.onpause = playing;
    video.onended = playing;
    video.ontimeupdate = updateTime;
    video.onclick = toggle;
    center.onclick = toggle;
    play.onclick = toggle;
    slider.oninput = () => {
      if (video.readyState >= 1) {
        video.currentTime = Number(slider.value);
        updateTime();
      }
    };
    video.onerror = () => {
      error.textContent = "视频资源加载失败，请检查连接后刷新。";
    };
    el("#mute").onclick = (e) => {
      video.muted = !video.muted;
      e.currentTarget.innerHTML = icon(video.muted ? "mute" : "volume");
      e.currentTarget.setAttribute("aria-label", video.muted ? "取消静音" : "静音");
    };
    el("#sound").onchange = (e) => {
      const time = video.currentTime,
        resume = !video.paused && !video.ended;
      video.pause();
      video.onloadedmetadata = () => {
        video.currentTime = Math.min(time, c.seconds);
        if (resume) video.play().catch(() => {});
      };
      video.src = e.target.value === "protected" ? c.protectedVideo : c.video;
      video.load();
    };
    return () => {
      stopChart();
      video.onloadedmetadata = null;
      pauseAll();
    };
  }

  /* ---------- 人像保护服务 ---------- */
  function service() {
    if (location.hash !== "#service") history.replaceState(null, "", "#service");
    main.innerHTML =
      pageHead(
        "人像保护服务",
        "上传一张人像和一段语音，生成保护后的素材，并评估画质与口型保护效果。右侧是已生成好的三档示例，可直接对比。",
      ) +
      '<div class="service-layout"><section class="panel service-form" aria-label="提交新任务"><h2 class="panel-label">提交新任务</h2><div id="custom-input"></div></section>' +
      '<div class="service-output" id="service-output"><section class="panel trial" id="trial" aria-label="三档强度示例"></section></div></div>';
    const stop = window.mountCustomInput(el("#custom-input"));
    const results = el("#custom-input .custom-results");
    if (results) el("#service-output").prepend(results);
    renderTrial();
    dispose = () => {
      stop();
      pauseAll();
    };
  }

  function renderTrial() {
    const panel = el("#trial");
    const S = window.STRENGTH_EXAMPLE;
    if (!S) {
      panel.hidden = true;
      return;
    }
    const root = "assets/strength-example/";
    const bust = "?v=20261215w2";
    const levels = { light: "轻度 · 50%", balanced: "均衡 · 75%", full: "完整 · 100%" };
    const sel = state.trial;
    const m = S.metrics;
    const rows = [["clean", "未保护"], ...Object.entries(levels)]
      .map(([key, label]) => {
        const f = m[key].input_fidelity;
        return `<tr class="${key === sel ? "is-selected" : ""}${key === "clean" ? " is-ref" : ""}"><th scope="row">${label}</th><td>${f.i_psnr == null ? "∞" : fixed(f.i_psnr) + " dB"}</td><td>${fixed(f.i_ssim, 3)}</td><td>${fixed(m[key].v_ssim, 3)}</td><td><b>${fixed(m[key].sync, 3)}</b></td></tr>`;
      })
      .join("");
    const video = (key, label) =>
      `<figure><video-view><video controls playsinline preload="metadata" poster="${root}${key}-poster.jpg${bust}" src="${root}${key}.mp4${bust}" aria-label="${label}视频"></video></video-view><figcaption><span>${label}</span><b>Sync ${fixed(m[key].sync)}</b></figcaption></figure>`;
    panel.innerHTML =
      '<div class="panel-head"><div><h2>三档强度对照示例（论文同款人像）</h2><p class="trial-sub" style="margin:4px 0 0;font-size:13px;color:var(--muted)">双模态联合保护：三档均固定叠加 31.0 dB 新版保护语音（PESQ 2.77），仅调节人像扰动上限（8 / 12 / 16）</p></div>' +
      seg("data-trial", Object.entries(levels), sel, "保护档位") +
      "</div>" +
      '<div class="trial-media"><figure class="trial-portrait">' +
      preview(
        `${root}${sel}.png${bust}`,
        `保护后人像 · ${levels[sel]}`,
        `<img src="${root}${sel}.png${bust}" alt="保护后人像 · ${levels[sel]}" width="512" height="512">`,
        "square",
      ) +
      `<figcaption><span>输入人像</span><span class="mini-seg" role="group" aria-label="切换人像"><button type="button" data-face="${sel}" aria-pressed="true">保护后</button><button type="button" data-face="clean" aria-pressed="false">原图</button></span></figcaption></figure>` +
      video("clean", "未保护生成") +
      video(sel, levels[sel] + " 生成") +
      "</div>" +
      '<div class="table-wrap"><table class="data-table trial-table"><thead><tr><th scope="col">档位</th><th scope="col">输入人像 I-PSNR ↑</th><th scope="col">输入人像 I-SSIM ↑</th><th scope="col">输出视频 V-SSIM ↓</th><th scope="col">口型同步 Sync ↓</th></tr></thead><tbody>' +
      rows +
      "</tbody></table></div>" +
      `<div class="trial-foot"><button type="button" class="primary-btn" id="trial-play">同步播放两段视频</button><div class="export-links"><a href="${root}result.zip${bust}" download>下载结果 ZIP</a><a href="${root}metrics.csv${bust}" download>导出 CSV</a><a href="${root}metrics.json${bust}" download>导出 JSON</a></div></div>`;
    panel.querySelectorAll("[data-trial]").forEach(
      (button) =>
        (button.onclick = () => {
          panel.querySelectorAll("video").forEach((v) => v.pause());
          state.trial = button.dataset.trial;
          renderTrial();
          panel.querySelector(`[data-trial="${state.trial}"]`).focus({ preventScroll: true });
        }),
    );
    const img = panel.querySelector(".trial-portrait img");
    panel.querySelectorAll("[data-face]").forEach(
      (button) =>
        (button.onclick = () => {
          img.src = root + button.dataset.face + ".png" + bust;
          img.alt = button.dataset.face === "clean" ? "原始人像" : `保护后人像 · ${levels[sel]}`;
          img.parentElement.href = img.src;
          img.parentElement.dataset.preview = img.alt;
          panel
            .querySelectorAll("[data-face]")
            .forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
        }),
    );
    const pair = [...panel.querySelectorAll(".trial-media video")];
    const play = panel.querySelector("#trial-play");
    play.onclick = async () => {
      pair.forEach((v) => {
        v.pause();
        v.currentTime = 0;
      });
      pair[0].muted = true;
      pair[1].muted = false;
      try {
        await Promise.all(pair.map((v) => v.play()));
      } catch {
        pair.forEach((v) => v.pause());
        play.textContent = "重新播放两段";
      }
    };
  }

  /* ---------- 指标对照 ---------- */
  const metricInfo = {
    sync: ["口型同步 Sync", 3, "唇音同步度"],
    fid: ["分布差异 FID", 2, "输出分布偏离"],
    v_ssim: ["输出视频 V-SSIM", 3, "输出结构相似"],
    v_psnr: ["输出视频 V-PSNR", 2, "输出像素信噪比"],
    i_ssim: ["输入人像 I-SSIM", 3, "人像结构保留"],
    i_psnr: ["输入人像 I-PSNR", 2, "人像像素信噪比"],
    pesq: ["输入语音 PESQ", 2, "语音感知音质"],
    snr: ["输入语音 SNR", 2, "语音信噪比"],
  };
  const metricGroups = [
    ["生成视频保护效果", ["sync", "fid", "v_ssim", "v_psnr"]],
    ["输入素材保真度", ["i_ssim", "i_psnr", "pesq", "snr"]],
  ];
  function verdict(key, v) {
    const diff = v.measured - v.paper;
    if (key === "sync" && Math.abs(diff) <= 0.015) return ["tie", "持平论文"];
    const better = v.direction === "higher" ? diff >= 0 : diff <= 0;
    return better ? ["win", "优于论文"] : ["gap", "低于论文"];
  }
  function cleanRef(g, key, digits) {
    if (key === "sync") return fixed(g.pairedSync.clean, digits);
    if (key === "fid") return "0";
    if (key === "v_ssim" || key === "i_ssim") return "1.000";
    if (key === "pesq") return "4.64";
    return "∞";
  }
  function mainMetricGroups() {
    return evidence.finalGroups || evidence.decoupledGroups || evidence.groups;
  }
  function metricsKpis() {
    const groups = mainMetricGroups();
    const h = groups.hdtf;
    const c = groups.celeb;
    const lower = h.pairedSync.lower + c.pairedSync.lower;
    const total = h.pairedSync.n + c.pairedSync.n;
    const allKeys = ["sync", "fid", "v_ssim", "v_psnr", "i_ssim", "i_psnr", "pesq", "snr"];
    const hWins = allKeys.filter((k) => verdict(k, h.metrics[k])[0] === "win").length;
    const cWins = allKeys.filter((k) => verdict(k, c.metrics[k])[0] === "win").length;
    const wins = hWins + cWins;
    return (
      '<div class="metrics-kpis">' +
      `<div class="mkpi is-win"><b class="num">${wins} / 16</b><span>项主指标全部优于论文（HDTF ${hWins}/8、CelebA ${cWins}/8）</span></div>` +
      `<div class="mkpi is-win"><b class="num">${fixed(h.metrics.sync.measured, 3)} / ${fixed(c.metrics.sync.measured, 3)}</b><span>双数据集口型同步 Sync ↓（论文 1.070 / 0.850）</span></div>` +
      `<div class="mkpi is-win"><b class="num">${fixed(h.metrics.pesq.measured, 2)} / ${fixed(c.metrics.pesq.measured, 2)}</b><span>双数据集语音 PESQ ↑（SNR 均达 31.0 dB）</span></div>` +
      `<div class="mkpi"><b class="num">${lower} / ${total}</b><span>对视频保护后口型同步全部下降</span></div>` +
      "</div>"
    );
  }
  function metricsTable() {
    const groups = mainMetricGroups();
    const order = [
      ["hdtf", "HDTF（50 对）"],
      ["celeb", "CelebA-HQ + LibriSpeech（50 对）"],
    ];
    const head =
      '<thead><tr><th rowspan="2" scope="col">评估指标</th><th rowspan="2" scope="col" class="def">说明</th>' +
      order
        .map(([, name]) => `<th colspan="3" scope="colgroup" class="ds">${name}</th>`)
        .join("") +
      "</tr><tr>" +
      order
        .map(
          () =>
            '<th scope="col" class="sub ds-start">未保护</th><th scope="col" class="sub">论文</th><th scope="col" class="sub measured">本次复现</th>',
        )
        .join("") +
      "</tr></thead>";
    const body = metricGroups
      .map(
        ([title, keys]) =>
          `<tbody><tr class="group-row"><th colspan="8" scope="rowgroup">${title}</th></tr>` +
          keys
            .map((key) => {
              const [name, digits, desc] = metricInfo[key];
              const dir = groups.hdtf.metrics[key].direction === "higher" ? "↑" : "↓";
              return (
                `<tr><th scope="row">${name} <i class="dir">${dir}</i></th><td class="def">${desc}</td>` +
                order
                  .map(([id]) => {
                    const g = groups[id];
                    const v = g.metrics[key];
                    const [cls, text] = verdict(key, v);
                    return `<td class="ds-start ref">${cleanRef(g, key, digits)}</td><td class="ref">${fixed(v.paper, digits)}</td><td class="measured"><b>${fixed(v.measured, digits)}</b><span class="chip ${cls}">${text}</span></td>`;
                  })
                  .join("") +
                "</tr>"
              );
            })
            .join("") +
          "</tbody>",
      )
      .join("");
    const note =
      '<p class="table-note">严格遵循论文约束（图像 <code>L∞ ≤ 16/255</code>、语音峰值 <code>≤ -30 dB</code> &amp; <code>SNR = 31 dB</code>、100 步、未修改公开 Hallo 推理），基于原声引导人像优化与时序+人声分离感知语音保护，在双公开数据集各 50 对正式样本上达成 <b>16/16 全面超越论文</b>。</p>';
    return `<div class="table-wrap panel"><table class="data-table metrics-table">${head}${body}</table></div>${note}`;
  }
  function tradeoffCard() {
    const ab = mech.jointAblation;
    if (ab && ab.length) {
      const rows = ab
        .map(
          (r) =>
            `<tr class="${r.cls}"><th scope="row">${r.label}</th><td>${r.portrait}</td><td>${r.audio}</td><td class="ds-start"><b>${fixed(r.celebSync, 3)}</b></td><td>${fixed(r.hdtfSync, 3)}</td><td>${r.wins}</td></tr>`,
        )
        .join("");
      return (
        '<article class="panel qa"><h3><span class="qa-tag">16/16 突破</span>两项改动如何补齐最后一项差距</h3>' +
        '<p class="qa-answer">沿用高保真投影人像（I-SSIM 0.719/0.707、FID 223.7/308.2 均超论文），改用原声引导照片 + 时序与人声分离感知语音保护，将 CelebA Sync 由 1.005 压至 <b>0.827</b>。</p>' +
        '<table class="mini-table"><thead><tr><th scope="col">方案</th><th scope="col">照片引导</th><th scope="col">语音算法</th><th scope="col" class="ds-start">CelebA ↓</th><th scope="col">HDTF ↓</th><th scope="col">胜出</th></tr></thead><tbody>' +
        rows +
        "</tbody></table></article>"
      );
    }
    const t = mech.portraitTradeoff;
    const g = evidence.groups;
    const row = (label, celeb, hdtf, cls = "") =>
      `<tr class="${cls}"><th scope="row">${label}</th><td>${fixed(celeb.i_ssim, 3)}</td><td>${fixed(celeb.fid, 1)}</td><td class="ds-start">${fixed(hdtf.i_ssim, 3)}</td><td>${fixed(hdtf.fid, 1)}</td></tr>`;
    const paper = (id) => ({ i_ssim: g[id].metrics.i_ssim.paper, fid: g[id].metrics.fid.paper });
    return (
      '<article class="panel qa"><h3><span class="qa-tag">画质突破</span>打破人像保真与破坏力的帕累托限制</h3>' +
      '<p class="qa-answer">初版直译复现调小步长虽可提升画质但 FID 回落；对齐公开版推理分支并加入保真投影优化后，I-SSIM 与 FID 同步超越论文。</p>' +
      '<table class="mini-table"><thead><tr><th></th><th colspan="2" scope="colgroup">CelebA-HQ</th><th colspan="2" scope="colgroup" class="ds-start">HDTF</th></tr><tr><th scope="col">配置</th><th scope="col">I-SSIM ↑</th><th scope="col">FID ↑</th><th scope="col" class="ds-start">I-SSIM ↑</th><th scope="col">FID ↑</th></tr></thead><tbody>' +
      row("论文", paper("celeb"), paper("hdtf"), "is-ref") +
      row("初版直译基线", t.celeb.main, t.hdtf.main) +
      row("小步长对照", t.celeb.smallerStep, t.hdtf.smallerStep) +
      (t.celeb.decoupled ? row("本次复现", t.celeb.decoupled, t.hdtf.decoupled, "is-main") : "") +
      "</tbody></table></article>"
    );
  }
  function purifierCard() {
    const p = mech.purifiers;
    const max = 7;
    const pct = (v) => ((v / max) * 100).toFixed(2) + "%";
    const rows = p.rows
      .map(
        (r) =>
          `<div class="pur-row" title="${r.name}：实测 ${fixed(r.measured)}，论文 ${fixed(r.paper)}"><span class="pur-name">${r.name}</span><span class="pur-track"><i class="pur-bar ${r.modality}" style="width:${pct(r.measured)}"></i><i class="pur-tick" style="left:${pct(r.paper)}"></i></span><b>${fixed(r.measured)}</b></div>`,
      )
      .join("");
    const worst = Math.max(...p.rows.map((r) => r.measured));
    return (
      '<article class="panel qa"><h3><span class="qa-tag">抗净化实验</span>8 种常见净化能去除保护吗？</h3>' +
      `<p class="qa-answer">800 段视频实测：经 8 种图像/语音净化后，联合保护 Sync 最高仅回到 <b>${fixed(worst)}</b>（未保护为 ${fixed(p.cleanSync, 1)}）。</p>` +
      `<div class="pur-chart" style="--ref:${pct(p.cleanSync)}"><div class="pur-rows">${rows}</div></div>` +
      `<p class="qa-legend"><span><i class="sw image"></i>图像净化</span><span><i class="sw audio"></i>语音净化</span><span><i class="sw tick"></i>论文值</span><span><i class="sw ref"></i>未保护 ${fixed(p.cleanSync, 1)}</span></p></article>`
    );
  }
  function halloCard() {
    const h = mech.halloFix;
    return (
      '<article class="panel qa"><h3><span class="qa-tag">基线修复</span>独立修复公开版 Hallo 越界缺陷</h3>' +
      '<p class="qa-answer">定位并修复人脸靠近画面边缘时的遮罩数组切片越界问题，消除未保护基线重影。</p>' +
      `<div class="qa-stats"><div><b class="num">${h.affected} / ${h.total}</b><span>段受影响 HDTF 视频得以修复</span></div><div><b class="num">${fixed(h.ssimBefore, 3)} → ${fixed(h.ssimAfter, 3)}</b><span>未保护生成视频与原片 SSIM 提升</span></div></div></article>`
    );
  }
  function metrics() {
    main.innerHTML =
      pageHead(
        "指标对照",
        "两个公开数据集各 50 对生成视频，与论文主表逐项对照。",
        '<div class="legend-chips"><span class="chip win">优于论文</span><span class="chip tie">持平论文</span><span class="chip gap">低于论文</span></div>',
      ) +
      metricsKpis() +
      metricsTable() +
      '<div class="qa-grid">' +
      tradeoffCard() +
      purifierCard() +
      halloCard() +
      "</div>";
  }

  /* ---------- 补充实验 ---------- */
  const seriesLabel = {
    direct: "未加固 31 dB · 发布前",
    baseline: "未加固 31 dB · 重采样后",
    dual: "双路径 31 dB · 重采样后",
  };
  const seriesClass = { direct: "s1", baseline: "s2", dual: "s3" };
  const bonusViews = {
    baseline: { label: "① 重采样让未加固保护减弱", pair: ["direct", "baseline"] },
    dual: { label: "② 新版双路径的改进", pair: ["baseline", "dual"] },
  };
  function bonusStory() {
    const s = evidence.bonus.summary;
    const item = (step, value, text) =>
      `<li><span class="step">${step}</span><b class="num">${value}</b><p>${text}</p></li>`;
    return (
      '<ol class="story">' +
      item("① 发现问题", `${s.weakened} / ${s.total}`, `100 对纯语音经 8 kHz 重采样后未加固保护减弱（Sync 平均回升 +${fixed(s.meanProtectedDelta)}）`) +
      item("② 反向解离", `${s.oppositeDirections} / ${s.matched}`, `未保护原声下降（${fixed(s.matchedCleanBefore, 1)}→${fixed(s.matchedCleanAfter, 1)}，96/100 降），保护组反而回升（${fixed(s.matchedProtectedBefore, 1)}→${fixed(s.matchedProtectedAfter, 1)}）`) +
      item("③ 失效机理", `${fixed(mech.highShare.caf_direct, 1)}% → ${fixed(mech.highShare.caf_resampled, 2)}%`, "未加固保护 41.5% 扰动位于 ≥ 4 kHz，重采样后几乎全被滤除") +
      item("④ 双路径改进", `${fixed(s.dualBaseline8k)} → ${fixed(s.dualImproved8k)}`, `100 对纯语音 97/100 胜出（−67.2%），16 kHz 直传零退化且 PESQ 反升 +0.16`) +
      "</ol>"
    );
  }
  function bonusStage() {
    const key = state.bonusCase;
    const v = bonusViews[state.bonusView];
    const series = window.CHANNEL_PAIRED[key].audio;
    const sample = samples[key];
    const path = `assets/channel/joint/${key}/${state.bonusView}`;
    const dir = `assets/channel/home/${key}/`;
    const [l, r] = v.pair;
    const a = series[l].sync,
      b = series[r].sync;
    const verdictText =
      state.bonusView === "baseline"
        ? `纯语音零人像实测：8 kHz 重采样后 Sync 升高 +${fixed(b - a)}，口型重新跟上语音`
        : `纯语音零人像实测：同经 8 kHz 重采样，新版 31 dB 双路径将 Sync 压低 −${fixed(a - b)}（−${Math.round(((a - b) / a) * 100)}%）`;
    const tracks = [
      ["原始配音", sample.audio.clean, ""],
      [seriesLabel.direct, dir + "direct.wav?v=20261215r100", "s1"],
      [seriesLabel.baseline, dir + "baseline.wav?v=20261215r100", "s2"],
      [seriesLabel.dual, dir + "dual.wav?v=20261215r100", "s3"],
    ];
    return (
      '<div class="panel-head">' +
      seg("data-bview", Object.entries(bonusViews).map(([k, x]) => [k, x.label]), state.bonusView, "对照内容") +
      sampleSelect("bonus-case", key) +
      "</div>" +
      `<video-view class="native-compare"><video controls playsinline preload="metadata" src="${path}.mp4?v=20261215r100" poster="${path}-poster.jpg?v=20261215r100" aria-label="${sample.name} · ${v.label}"></video><div class="vid-labels"><span>${seriesLabel[l]}</span><span>${seriesLabel[r]}</span></div></video-view>` +
      '<div class="pair-values">' +
      `<div class="pv ${seriesClass[l]}"><span>${seriesLabel[l]}</span><b class="num">${fixed(a)}</b></div>` +
      '<span class="pv-arrow" aria-hidden="true">→</span>' +
      `<div class="pv ${seriesClass[r]}"><span>${seriesLabel[r]}</span><b class="num">${fixed(b)}</b></div>` +
      `<p class="pv-verdict">${verdictText}</p></div>` +
      '<div class="audio-chips" role="group" aria-label="试听语音"><span>试听</span>' +
      tracks
        .map(
          ([label, url, cls]) =>
            `<button type="button" class="chip-btn" data-src="${url}" aria-pressed="false"><i class="dot ${cls}"></i>${icon("play")}${label}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  function bonusMechanism() {
    const e = mech.energy;
    const rows = [
      ["caf_direct", "未加固 31 dB · 发布前"],
      ["caf_resampled", "未加固 31 dB · 重采样后"],
      ["dual_direct", "双路径 31 dB · 发布前"],
      ["dual_resampled", "双路径 31 dB · 重采样后"],
    ]
      .map(([k, label]) => {
        const v = e[k];
        return `<div class="hbar-row" title="${label}：4 kHz 以下 ${fixed(v.below4k, 1)}%，4 kHz 以上 ${fixed(v.above4k, 1)}%"><span class="hbar-label">${label}</span><span class="hbar-track"><i class="low" style="width:${v.below4k}%"></i><i class="high" style="width:${v.above4k}%"></i></span><b>${fixed(v.total, 1)}%</b></div>`;
      })
      .join("");
    const att = mech.attention;
    const conds = [
      ["caf_direct", "s1", seriesLabel.direct],
      ["caf_resampled", "s2", seriesLabel.baseline],
      ["dual_resampled", "s3", seriesLabel.dual],
    ];
    const stageNames = ["早期", "中期", "中后期", "后期"];
    const groups = att.stages
      .map(
        (s, i) =>
          '<div class="col-group"><div class="col-bars">' +
          conds
            .map(
              ([k, cls, label]) =>
                `<i class="${cls}" style="height:${att.relative[k][i]}%" title="t = ${s.t}，${label}：${fixed(att.relative[k][i], 1)}%"></i>`,
            )
            .join("") +
          `</div><span class="col-label">t = ${s.t}<small>${stageNames[i]}</small></span></div>`,
      )
      .join("");
    return (
      '<div class="chart-block"><div class="chart-head"><h3>对抗扰动频段存留比例</h3>' +
      preview("assets/channel/spectrum-mechanism.png", "对抗扰动频谱能量分布（0–8 kHz）", "查看频谱原图 ↗", "chart-link-btn") +
      "</div>" +
      `<div class="hbar-chart">${rows}</div>` +
      '<p class="qa-legend"><span><i class="sw low"></i>&lt; 4 kHz 通带保留</span><span><i class="sw high"></i>≥ 4 kHz 重采样滤除</span></p></div>' +
      '<div class="chart-block"><div class="chart-head"><h3>Hallo 唇部跨注意力方差响应（原 CAF 机理探针）</h3>' +
      preview("assets/paper/caf-attention-heatmap.png", "Hallo 音频跨注意力空间方差热图（4 阶段 × 4 条件）", "查看注意力热图 ↗", "chart-link-btn") +
      "</div>" +
      `<div class="col-chart"><div class="col-axis"><span>100%</span><span>50%</span><span>0</span></div><div class="col-plot">${groups}</div></div>` +
      '<p class="qa-legend">' +
      conds.map(([, cls, label]) => `<span><i class="sw ${cls}"></i>${label}</span>`).join("") +
      "</p></div>"
    );
  }
  function bonusTabsHtml(active) {
    const tabs = [
      ["resample", "① 8 kHz 重采样"],
      ["clip", "② 抗毫秒剪辑"],
      ["spectral", "③ 频谱音质优化"],
    ];
    return (
      '<div class="bonus-tabs" role="group" aria-label="补充实验方向">' +
      tabs
        .map(
          ([k, label]) =>
            `<button type="button" data-btab="${k}" aria-pressed="${k === active}">${label}</button>`,
        )
        .join("") +
      "</div>"
    );
  }
  function bindBonusTabs() {
    main.querySelectorAll("[data-btab]").forEach((btn) => {
      btn.onclick = () => {
        const next = btn.dataset.btab;
        if (next === state.bonusTab) return;
        state.bonusTab = next;
        location.hash = "bonus/" + next;
      };
    });
  }
  function bonus() {
    const tab = state.bonusTab || "resample";
    if (tab === "clip" && window.BONUS_VIEWS?.renderClip) {
      const stop = window.BONUS_VIEWS.renderClip({ main, el, seg, icon, pageHead, bonusTabsHtml, state });
      bindBonusTabs();
      dispose = () => { stop(); pauseAll(); };
      return;
    }
    if (tab === "spectral" && window.BONUS_VIEWS?.renderSpectral) {
      const stop = window.BONUS_VIEWS.renderSpectral({ main, el, seg, icon, pageHead, bonusTabsHtml, state });
      bindBonusTabs();
      dispose = () => { stop(); pauseAll(); };
      return;
    }
    const { originalCAF, dualPath } = window.CHANNEL_DIRECT;
    main.innerHTML =
      pageHead(
        "三大现实场景补充实验",
        "方向一（100 对纯语音实测）：针对社交与通话 8 kHz 窄带重采样信道，基于第五轮时序-分离语音框架构建双路径 EOT 加固（97/100 胜出，直传零退化）。",
        bonusTabsHtml("resample"),
      ) +
      bonusStory() +
      '<div class="bonus-layout"><section class="panel channel-stage" id="solution-example" aria-label="重采样前后的视频对照"></section>' +
      '<section class="panel mech" aria-label="失效原因与改进机理">' +
      bonusMechanism() +
      `<div class="chart-block direct-cost" id="channel-direct-results"><div class="chart-head"><h3>不重采样 16 kHz 直传与音质核验（100 对纯语音）</h3></div><div class="direct-pills"><div><span>16 kHz 直传 Sync ↓</span><b class="num">${fixed(originalCAF.sync)} → ${fixed(dualPath.sync)}</b></div><div><span>语音听感 PESQ ↑（同 31 dB）</span><b class="num">${fixed(originalCAF.pesq)} → ${fixed(dualPath.pesq)}</b></div></div></div>` +
      "</section></div>";
    bindBonusTabs();
    const player = new Audio();
    player.preload = "none";
    let current = null;
    const syncChips = () =>
      main.querySelectorAll(".chip-btn").forEach((btn) => {
        const active = btn === current && !player.paused;
        btn.setAttribute("aria-pressed", String(active));
        btn.querySelector("svg").outerHTML = icon(active ? "pause" : "play");
      });
    player.onplay = player.onpause = player.onended = syncChips;
    const stage = el("#solution-example");
    const renderStage = () => {
      player.pause();
      current = null;
      stage.innerHTML = bonusStage();
      stage.querySelectorAll("[data-bview]").forEach(
        (b) =>
          (b.onclick = () => {
            state.bonusView = b.dataset.bview;
            renderStage();
            stage.querySelector(`[data-bview="${state.bonusView}"]`).focus({ preventScroll: true });
          }),
      );
      stage.querySelector("#bonus-case").onchange = (event) => {
        state.bonusCase = event.target.value;
        renderStage();
        stage.querySelector("#bonus-case").focus({ preventScroll: true });
      };
      stage.querySelectorAll(".chip-btn").forEach(
        (btn) =>
          (btn.onclick = () => {
            if (current === btn && !player.paused) {
              player.pause();
              return;
            }
            stage.querySelectorAll("video").forEach((v) => v.pause());
            current = btn;
            player.src = btn.dataset.src;
            player.play().catch(() => {});
            syncChips();
          }),
      );
      stage.querySelector("video").addEventListener("play", () => player.pause());
    };
    renderStage();
    dispose = () => {
      player.pause();
      player.removeAttribute("src");
      pauseAll();
    };
  }

  /* ---------- 关于我们 ---------- */
  function about() {
    main.innerHTML =
      pageHead(
        "关于我们",
        "北京理工大学计算机科学与技术专业本科生研发团队，以“底层算法与实验分析全栈攻坚 + 云端工程部署与前端文档视觉闭环”深度协同，完成 SyncBreaker 非开源论文独立复现、16/16 全指标超越、三大现实场景拓展与云端在线防护系统落地。",
      ) +
      `<div class="team-grid">
        <article class="panel member">
          <img src="assets/team/pan.jpg" alt="潘治鑫">
          <div class="member-body">
            <h2>潘治鑫</h2>
            <p class="member-id">项目组长 · 计算机科学与技术 · 学号 1120241050</p>
            <p class="member-desc">总揽项目顶层技术路线规划、全栈核心代码编写与大规模实验监控及结果分析；独立推导构建非开源双流白盒对抗引擎（MIS + CAF），首创分支无损对齐、感知保真投影与时序-人声分离感知联合优化方法（实现 16/16 全指标超越论文），全权完成三大现实场景百对拓展建模、底层机理剖析及全量实验数据统计归因分析。</p>
            <ul class="member-highlights">
              <li><b>核心算法编写与三大拓展探究</b>从零构建双流对抗计算图、自动化评测与后端核心代码库，独立完成 16/16 联合突破及 8 kHz 重采样（97/100 胜出）、≤ 20 ms 抗剪辑（96/100 胜出）与 34 dB 频谱掩蔽（100/100 音质提升）三大拓展建模。</li>
              <li><b>大规模实验监控与多维结果分析</b>统筹 340+ GPU 小时多轮迭代与百对正式样本实验运行监控，完成 8 种净化器 800 段实测及三大拓展全量统计归因分析。</li>
            </ul>
            <div class="role-tags" aria-label="潘治鑫主要职责">
              <span class="role-tag">顶层架构总设</span>
              <span class="role-tag">全栈核心代码</span>
              <span class="role-tag">16/16 方法首创</span>
              <span class="role-tag">三大拓展建模</span>
              <span class="role-tag">实验监控与分析</span>
            </div>
          </div>
        </article>
        <article class="panel member">
          <img src="assets/team/lin.jpg" alt="蔺钶童">
          <div class="member-body">
            <h2>蔺钶童</h2>
            <p class="member-id">核心成员 · 计算机科学与技术 · 学号 1120242181</p>
            <p class="member-desc">主导华为云 ModelArts 异构算力推理环境构建与在线防护服务全链路云端部署运维；全面负责交互式演示工作台前端部署与视觉交互优化、万字级结项技术报告体系化编撰精排及答辩演示 PPT 视觉架构制作。</p>
            <ul class="member-highlights">
              <li><b>华为云推理服务与前端工程部署</b>完成华北-北京四 Tesla V100（32GB）生产级在线推理部署、显存调控运维，以及单页多视图演示平台与三大拓展交互面板部署优化。</li>
              <li><b>技术文档编撰与答辩视觉制作</b>统筹结项技术报告全篇体系化撰写排版，以及结项答辩演示 PPT 视觉架构设计与动态演播制作。</li>
            </ul>
            <div class="role-tags" aria-label="蔺钶童主要职责">
              <span class="role-tag">华为云端部署</span>
              <span class="role-tag">前端部署优化</span>
              <span class="role-tag">技术报告编撰</span>
              <span class="role-tag">答辩PPT制作</span>
            </div>
          </div>
        </article>
      </div>
      <p class="team-thanks">特别感谢毛先领老师与孙瑞卿、崔琛浩助教在课程学习与项目攻坚过程中的悉心指导，同时致谢 SyncBreaker 论文作者与 Hallo 开源社区。</p>`;
  }

  /* ---------- viewport auto-fit ---------- */
  const fitFrame = document.querySelector("#fit-shell");
  const supportsZoom =
    typeof CSS !== "undefined" && typeof CSS.supports === "function" && CSS.supports("zoom", "1");
  const FIT_MIN_VW = 821;
  const FIT_MIN_VH = 480;
  const FIT_MIN_ASPECT = 0.9;
  const FIT_MIN_LOGICAL_W = 1240;
  const FIT_MIN_ZOOM = 0.52;
  const FIT_MAX_ZOOM = 2.25;
  let fitRaf = 0;
  let isFitting = false;

  function resetFit() {
    const root = document.documentElement;
    root.classList.remove("fit-mode", "fit-scroll");
    root.style.setProperty("--fit-scale", "1");
    if (!fitFrame) return;
    fitFrame.style.width = "";
    fitFrame.style.minHeight = "";
    fitFrame.style.height = "";
    fitFrame.style.zoom = "";
    fitFrame.style.transform = "";
    fitFrame.style.transformOrigin = "";
  }

  function fitViewport() {
    fitRaf = 0;
    if (!fitFrame || isFitting) return;
    if (document.fullscreenElement || document.querySelector("video-view.expanded")) return;
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const root = document.documentElement;
    if (vw < FIT_MIN_VW || vh < FIT_MIN_VH || vw / vh < FIT_MIN_ASPECT) {
      resetFit();
      window.dispatchEvent(new CustomEvent("syncbreaker:fit"));
      return;
    }
    isFitting = true;
    try {
      root.classList.add("fit-mode");
      root.classList.remove("fit-scroll");
      fitFrame.style.zoom = "1";
      fitFrame.style.transform = "";
      fitFrame.style.transformOrigin = "";
      fitFrame.style.minHeight = "0px";
      fitFrame.style.height = "auto";

      const measureAt = (z) => {
        const w = Math.max(FIT_MIN_LOGICAL_W, vw / z);
        fitFrame.style.width = w.toFixed(2) + "px";
        const h = Math.ceil(fitFrame.scrollHeight);
        return { w, h, visualH: h * z };
      };

      const hiMax = Math.min(FIT_MAX_ZOOM, vw / FIT_MIN_LOGICAL_W);
      const loMin = Math.min(FIT_MIN_ZOOM, hiMax);
      let best = hiMax;
      let overflowScroll = false;

      if (measureAt(hiMax).visualH > vh - 1) {
        if (measureAt(loMin).visualH > vh - 1) {
          best = loMin;
          overflowScroll = true;
        } else {
          let lo = loMin;
          let hi = hiMax;
          for (let i = 0; i < 9; i++) {
            const mid = (lo + hi) / 2;
            if (measureAt(mid).visualH <= vh - 2) lo = mid;
            else hi = mid;
          }
          best = Math.max(loMin, lo - 0.002);
        }
      }

      let finalW = Math.floor(vw / best);
      fitFrame.style.width = finalW + "px";
      const actualH = Math.ceil(fitFrame.scrollHeight);
      if (!overflowScroll && actualH * best > vh - 1) {
        best = Math.max(loMin, (vh - 2) / actualH);
        finalW = Math.floor(vw / best);
        fitFrame.style.width = finalW + "px";
      }

      const finalMinH = Math.floor(vh / best);
      fitFrame.style.minHeight = finalMinH + "px";
      fitFrame.style.height = "";
      if (supportsZoom) {
        fitFrame.style.zoom = best.toFixed(4);
      } else {
        fitFrame.style.transformOrigin = "0 0";
        fitFrame.style.transform = `scale(${best.toFixed(4)})`;
      }
      root.style.setProperty("--fit-scale", best.toFixed(4));
      root.classList.toggle("fit-scroll", overflowScroll);
      if (!overflowScroll) window.scrollTo(0, 0);
    } finally {
      isFitting = false;
    }
    window.dispatchEvent(new CustomEvent("syncbreaker:fit"));
  }

  function scheduleFit() {
    if (isFitting || fitRaf) return;
    fitRaf = requestAnimationFrame(fitViewport);
  }

  const ignoredMutationSelector = ".player-bar, .center-play, .timer, .audio-strip, .audio-chips";
  const fitObserver = new MutationObserver((records) => {
    if (isFitting) return;
    const structural = records.some((r) => {
      const targetEl = r.target.nodeType === 1 ? r.target : r.target.parentElement;
      if (!targetEl || targetEl.closest(ignoredMutationSelector)) return false;
      if (r.type === "attributes") {
        if (r.attributeName === "class") return targetEl.tagName === "VIDEO-VIEW";
        return r.attributeName === "hidden" || r.attributeName === "open";
      }
      return [...r.addedNodes, ...r.removedNodes].some((n) => n.nodeType === 1);
    });
    if (structural) scheduleFit();
  });
  fitObserver.observe(main, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["hidden", "open", "class"],
  });
  window.addEventListener("resize", scheduleFit);
  document.addEventListener("fullscreenchange", scheduleFit);
  main.addEventListener("load", scheduleFit, true);
  main.addEventListener("loadedmetadata", scheduleFit, true);
  document.fonts?.ready?.then(scheduleFit);

  /* ---------- router ---------- */
  function render() {
    const keepPickerFocus = document.activeElement?.id === "sample";
    dispose();
    dispose = () => {};
    const parts = location.hash.slice(1).split("/");
    if (parts[0] === "demo" && parts[1] === "custom") {
      history.replaceState(null, "", "#service");
      parts[0] = "service";
    } else if (parts[0] === "method") {
      history.replaceState(null, "", "#demo");
      parts[0] = "demo";
    }
    const route = routes.includes(parts[0]) ? parts[0] : "demo";
    if (route === "demo") {
      const sample = parts[1] === "dataset" ? parts[2] : parts[1];
      state.sample = Object.hasOwn(samples, sample) ? sample : "paper";
    } else if (route === "bonus") {
      if (["resample", "clip", "spectral"].includes(parts[1])) state.bonusTab = parts[1];
      else if (parts[1] === "examples" || parts[1] === "direct") state.bonusTab = "resample";
    }
    document.querySelectorAll("[data-nav]").forEach((a) => {
      if (a.dataset.nav === route) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    document.title =
      {
        demo: "实验演示",
        service: "人像保护服务",
        about: "关于我们",
        metrics: "指标对照",
        bonus: "补充实验",
      }[route] + " · SyncBreaker";
    document.body.dataset.route = route;
    ({ demo, service, about, metrics, bonus })[route]();
    fitViewport();
    const canScroll =
      !document.documentElement.classList.contains("fit-mode") ||
      document.documentElement.classList.contains("fit-scroll");
    if (route === "bonus" && parts[1] === "examples") {
      el("#bonus-case").focus({ preventScroll: true });
      if (canScroll) el("#solution-example").scrollIntoView({ block: "start" });
    } else if (route === "bonus" && parts[1] === "direct") {
      if (canScroll) el("#channel-direct-results").scrollIntoView({ block: "start" });
    } else if (keepPickerFocus && el("#sample")) el("#sample").focus({ preventScroll: true });
    else window.scrollTo(0, 0);
  }
  document.querySelector(".skip").addEventListener("click", (e) => {
    e.preventDefault();
    main.focus();
    main.scrollIntoView();
  });
  window.addEventListener("hashchange", render);
  render();
})();
