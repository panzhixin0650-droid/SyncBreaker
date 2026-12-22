// Interactive renderers for Bonus Tab 2 (Anti-Clipping) and Bonus Tab 3 (Spectral Masking).
(() => {
  "use strict";
  const fixed = (n, d = 2) => (n == null || !Number.isFinite(n) ? "—" : Number(n).toFixed(d));
  const signed = (n, d = 2) => (n > 0 ? "+" : "") + fixed(n, d);

  function renderClip(ctx) {
    const ext = window.BONUS_EXTENSIONS.clip;
    const { main, el, seg, icon, pageHead, bonusTabsHtml, state } = ctx;
    const cs = ext.cutSummary;
    const story =
      '<ol class="story">' +
      `<li><span class="step">① 发现脆弱性</span><b class="num">${cs.cafDegraded} / ${cs.total}</b><p>仅剪辑或补零 ≤ 20 ms（不到半帧），旧版 CAF 在 100 对上保护全部减弱（均值 1.79→5.89 / 1.78→5.59），未保护原声两组均值变化 &lt; 0.01</p></li>` +
      `<li><span class="step">② 帧网格错位</span><b class="num">40 ms 窗口</b><p>Hallo 按 25 fps（40 ms）切分语音时间窗，亚帧级起点偏移导致静态扰动相位错位，口型驱动波动重新显现</p></li>` +
      `<li><span class="step">③ 随机多起点</span><b class="num">${cs.uniqueOffsets} 个起点</b><p>100 步每步保留原位 + 7 个随机抖动起点（等 28 dB 预算），最差偏移加权并约束 ASR 转写，最终仍只发布一份录音</p></li>` +
      `<li><span class="step">④ 等算力实测</span><b class="num">${cs.randomBeatsFixed} / ${cs.total}</b><p>同计算量同 28 dB 预算下相对固定 8 点改善 <b>39.4% / 43.7%</b>（4.21→2.55 / 3.98→2.24），${cs.randomBeatsCaf}/100 优于旧 CAF</p></li>` +
      "</ol>";

    const views = {
      break: { label: "① 剪辑使原保护减弱", left: ["caf_native", "旧 CAF · 剪辑前", "s1"], right: ["caf_moved", "旧 CAF · 剪辑后", "s2"] },
      fix: { label: "② 随机 8 点抗剪辑", left: ["caf_moved", "旧 CAF · 剪辑后", "s2"], right: ["random28_moved", "随机 8 点 · 剪辑后", "s3"] },
      fair: { label: "③ 固定 vs 随机 8 点", left: ["fixed28_moved", "固定 8 点 · 剪辑后", "s1"], right: ["random28_moved", "随机 8 点 · 剪辑后", "s3"] },
    };

    const gC = ext.groups.CelebA;
    const gH = ext.groups.HDTF;
    const mechHtml =
      '<div class="chart-block">' +
      '<div class="chart-head"><h3>100 步多起点采样覆盖（固定 8 点 vs 随机 8 点）</h3><span id="clip-rail-sum">100 步覆盖 8 vs 406 个起点</span></div>' +
      '<div class="rail-ctrl"><output id="clip-step-val">第 1 / 100 步</output><input id="clip-step" type="range" min="1" max="100" value="1" aria-label="选择优化步骤"><button type="button" class="mini-btn" id="clip-play">▶ 演示</button><button type="button" class="mini-btn" id="clip-next">下一步</button></div>' +
      '<div class="rail-strip" id="clip-axis"><div class="rail-track" id="clip-fixed"><b>固定 8 点</b></div><div class="rail-track is-rand" id="clip-rand"><b>随机 8 点</b></div></div>' +
      '</div>' +
      '<div class="chart-block">' +
      '<div class="chart-head"><h3>100 对实测均值（Sync ↓，后三列同为 28 dB 预算）</h3><div class="mini-seg" id="clip-mode-seg"><button type="button" class="mini-btn" data-cmode="means" aria-pressed="true">剪辑后</button><button type="button" class="mini-btn" data-cmode="original" aria-pressed="false">未剪辑代价</button></div></div>' +
      '<table class="ext-table"><thead><tr><th>数据集 (50对)</th><th>旧 CAF (原预算)</th><th>单起点</th><th>固定 8 点</th><th>随机 8 点</th><th>相对固定</th></tr></thead><tbody id="clip-tbody"></tbody></table>' +
      '</div>' +
      '<div class="chart-block">' +
      '<div class="chart-head"><h3>逐对剪辑差值（随机 − 固定，负值胜出）</h3><button type="button" class="mini-btn" id="clip-loss">定位未改善 4 对</button></div>' +
      '<div class="scatter-grid" id="clip-scatters"></div>' +
      '<div class="scatter-foot"><span id="clip-pick-info">点击散点查看单对偏移量与实测分数</span><span>绿点=随机更优 (96/100) · 橙块=固定更优 (4/100)</span></div>' +
      '</div>';

    main.innerHTML =
      pageHead(
        "三大现实场景补充实验",
        "新增方向一：针对剪掉或补零 ≤ 20 ms（1–320 采样点）导致原保护大幅减弱的问题，提出随机多起点优化。",
        bonusTabsHtml("clip"),
      ) +
      story +
      '<div class="bonus-layout"><section class="panel channel-stage" id="clip-stage" aria-label="抗剪辑实测视频与试听"></section>' +
      '<section class="panel mech" aria-label="抗剪辑机理与 100 对实测">' +
      mechHtml +
      "</section></div>";

    const player = new Audio();
    player.preload = "none";
    let curChip = null;
    const syncChips = () =>
      main.querySelectorAll(".chip-btn").forEach((b) => {
        const on = b === curChip && !player.paused;
        b.setAttribute("aria-pressed", String(on));
        b.querySelector("svg").outerHTML = icon(on ? "pause" : "play");
      });
    player.onplay = player.onpause = player.onended = syncChips;

    const stage = el("#clip-stage");
    const renderStage = () => {
      player.pause();
      curChip = null;
      const cid = state.clipCase || "celeb";
      const vid = state.clipView || "fix";
      const c = ext.cases[cid];
      const v = views[vid];
      const a = c.scores[v.left[0]];
      const b = c.scores[v.right[0]];
      const root = `assets/bonus-clip/${cid}/`;
      const cutTxt = `剪去 ${Math.abs(c.offsetMs).toFixed(1)} ms`;
      let verdict = "";
      if (vid === "break") verdict = `仅${cutTxt}，旧版 CAF Sync 由 ${fixed(a)} 飙升至 ${fixed(b)}（+${fixed(b - a)}），口型完全恢复同步`;
      else if (vid === "fix") verdict = `同样${cutTxt}，随机 8 点将 Sync 从旧版 CAF 的 ${fixed(a)} 压低至 ${fixed(b)}（${signed(((b - a) / a) * 100, 1)}%）`;
      else verdict = `同算力同 28 dB 预算下，随机 8 点较固定 8 点再降 ${fixed(a - b)}（${fixed(a)} → ${fixed(b)}）`;
      const tracks = [
        ["原声·剪后", root + "clean_moved.wav", ""],
        ["旧 CAF·剪前", root + "caf_native.wav", "s1"],
        ["旧 CAF·剪后", root + "caf_moved.wav", "s2"],
        ["固定 8 点", root + "fixed28_moved.wav", "s1"],
        ["随机 8 点", root + "random28_moved.wav", "s3"],
      ];
      const sel =
        '<label class="select-field">样例<select id="clip-case">' +
        Object.entries(ext.cases)
          .map(([k, x]) => `<option value="${k}"${k === cid ? " selected" : ""}>${x.name}</option>`)
          .join("") +
        "</select></label>";
      stage.innerHTML =
        '<div class="panel-head">' +
        seg("data-cview", Object.entries(views).map(([k, x]) => [k, x.label]), vid, "剪辑对照") +
        sel +
        "</div>" +
        `<video-view class="native-compare"><video controls playsinline preload="metadata" src="${root}${vid}.mp4" poster="${root}${vid}-poster.jpg" aria-label="${c.name} · ${v.label}"></video><div class="vid-labels"><span>${v.left[1]}</span><span>${v.right[1]}</span></div></video-view>` +
        '<div class="pair-values">' +
        `<div class="pv ${v.left[2]}"><span>${v.left[1]}</span><b class="num">${fixed(a)}</b></div>` +
        '<span class="pv-arrow" aria-hidden="true">→</span>' +
        `<div class="pv ${v.right[2]}"><span>${v.right[1]}</span><b class="num">${fixed(b)}</b></div>` +
        `<p class="pv-verdict">${verdict}</p></div>` +
        '<div class="audio-chips" role="group" aria-label="试听剪辑前后语音"><span>试听</span>' +
        tracks.map(([t, u, cls]) => `<button type="button" class="chip-btn" data-src="${u}" aria-pressed="false"><i class="dot ${cls}"></i>${icon("play")}${t}</button>`).join("") +
        "</div>";
      stage.querySelectorAll("[data-cview]").forEach((btn) => {
        btn.onclick = () => { state.clipView = btn.dataset.cview; renderStage(); };
      });
      stage.querySelector("#clip-case").onchange = (e) => { state.clipCase = e.target.value; renderStage(); };
      stage.querySelectorAll(".chip-btn").forEach((btn) => {
        btn.onclick = () => {
          if (curChip === btn && !player.paused) { player.pause(); return; }
          stage.querySelectorAll("video").forEach((m) => m.pause());
          curChip = btn; player.src = btn.dataset.src; player.play().catch(() => {}); syncChips();
        };
      });
      stage.querySelector("video").addEventListener("play", () => player.pause());
    };
    renderStage();

    // Rail simulator (-20 ms .. +20 ms)
    const axis = el("#clip-axis");
    for (let t = -20; t <= 20; t += 5) {
      const tick = document.createElement("div");
      tick.className = "rail-axis";
      tick.style.left = ((t + 20) / 0.4) + "%";
      tick.innerHTML = `<span>${t > 0 ? "+" : ""}${t}ms</span>`;
      axis.insertBefore(tick, el("#clip-fixed"));
    }
    const drawRail = (id, vals) => {
      const host = el(id);
      host.querySelectorAll("i").forEach((n) => n.remove());
      vals.forEach((v) => {
        const dot = document.createElement("i");
        dot.style.left = (100 * (v + 320)) / 640 + "%";
        dot.title = `${(v / 16).toFixed(2)} ms`;
        host.appendChild(dot);
      });
    };
    const stepInput = el("#clip-step");
    const refreshStep = () => {
      const idx = Number(stepInput.value);
      const pos = ext.positions;
      el("#clip-step-val").textContent = `第 ${idx} / 100 步`;
      drawRail("#clip-fixed", pos.fixed);
      drawRail("#clip-rand", pos.random[idx - 1]);
      const seen = new Set(pos.random.slice(0, idx).flat()).size;
      el("#clip-rail-sum").textContent = `累计覆盖：固定 8 点 vs 随机 ${seen} / 406 个起点`;
    };
    stepInput.oninput = refreshStep;
    el("#clip-next").onclick = () => { stepInput.value = (Number(stepInput.value) % 100) + 1; refreshStep(); };
    let timer = 0;
    const playBtn = el("#clip-play");
    const stopPlay = () => { if (timer) { clearInterval(timer); timer = 0; } playBtn.textContent = "▶ 演示"; };
    playBtn.onclick = () => {
      if (timer) { stopPlay(); return; }
      playBtn.textContent = "⏸ 暂停";
      timer = setInterval(() => { stepInput.value = (Number(stepInput.value) % 100) + 1; refreshStep(); }, 180);
    };
    refreshStep();

    // 100-pair summary table
    const renderTable = (mode) => {
      el("#clip-tbody").innerHTML = [["CelebA-HQ", gC], ["HDTF", gH]].map(([name, g]) => {
        const vals = g[mode];
        const delta = 100 * (vals[3] / vals[2] - 1);
        const cls = delta < 0 ? "is-best" : "";
        return `<tr><th>${name}</th><td class="${mode === "means" ? "is-bad" : ""}">${fixed(vals[0], 3)}</td><td>${fixed(vals[1], 3)}</td><td>${fixed(vals[2], 3)}</td><td class="${cls}">${fixed(vals[3], 3)}</td><td class="${cls}">${signed(delta, 1)}%</td></tr>`;
      }).join("");
      main.querySelectorAll("[data-cmode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.cmode === mode)));
    };
    main.querySelectorAll("[data-cmode]").forEach((b) => { b.onclick = () => renderTable(b.dataset.cmode); });
    renderTable("means");

    // 100-pair interactive SVG scatter plots
    const allPts = [];
    const scHost = el("#clip-scatters");
    const makeScatter = (label, g) => {
      const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
      svg.setAttribute("viewBox", "0 0 320 156");
      const put = (tag, attrs, txt, parent = svg) => {
        const n = document.createElementNS(svg.namespaceURI, tag);
        Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, String(v)));
        if (txt != null) n.textContent = txt;
        parent.appendChild(n);
        return n;
      };
      const x = (t) => 34 + 6.7 * (t + 20);
      const y = (v) => 40 - v * 15;
      put("rect", { x: x(-20), y: y(0), width: 268, height: 90, fill: "#eff8f4" });
      put("text", { x: 168, y: 14, fill: "#152e50", "text-anchor": "middle", "font-size": 12, "font-weight": 700 }, `${label} · ${g.win} / 50 胜出`);
      for (const i of [-20, -10, 0, 10, 20]) {
        put("line", { x1: x(i), x2: x(i), y1: y(1), y2: y(-6), stroke: "#dce3ed" });
        put("text", { x: x(i), y: 146, fill: "#56677f", "text-anchor": "middle", "font-size": 10 }, `${i > 0 ? "+" : ""}${i}ms`);
      }
      for (const j of [1, 0, -2, -4, -6]) {
        put("line", { x1: x(-20), x2: x(20), y1: y(j), y2: y(j), stroke: j ? "#dce3ed" : "#152e50" });
        put("text", { x: 20, y: y(j) + 3, fill: "#56677f", "text-anchor": "middle", "font-size": 10 }, j > 0 ? `+${j}` : `${j}`);
      }
      g.pairs.forEach(([t, a, b], idx) => {
        const d = b - a;
        const info = `${label} #${idx + 1}（${t > 0 ? "补零" : "剪去"} ${Math.abs(t)} ms）：固定 ${fixed(a, 2)} → 随机 ${fixed(b, 2)}（Δ ${signed(d, 2)}）`;
        const pt = d < 0
          ? put("circle", { cx: x(t), cy: y(d), r: 3.6, fill: "#1a9a74", opacity: 0.88 })
          : put("rect", { x: x(t) - 3.6, y: y(d) - 3.6, width: 7.2, height: 7.2, fill: "#d0632f" });
        pt.style.cursor = "pointer";
        put("title", {}, info, pt);
        const rec = { info, pt, lost: d >= 0 };
        pt.onclick = () => selectPt(rec);
        allPts.push(rec);
      });
      scHost.appendChild(svg);
    };
    const selectPt = (rec) => {
      allPts.forEach((r) => { r.pt.setAttribute("stroke", r === rec ? "#152e50" : "none"); r.pt.setAttribute("stroke-width", "1.8"); });
      el("#clip-pick-info").textContent = rec.info;
    };
    makeScatter("CelebA-HQ", gC);
    makeScatter("HDTF", gH);
    const losses = allPts.filter((r) => r.lost);
    let lossIdx = 0;
    el("#clip-loss").onclick = () => {
      if (!losses.length) return;
      selectPt(losses[lossIdx]);
      lossIdx = (lossIdx + 1) % losses.length;
    };

    return () => { stopPlay(); player.pause(); player.removeAttribute("src"); };
  }

  function renderSpectral(ctx) {
    const ext = window.BONUS_EXTENSIONS.spectral;
    const { main, el, seg, icon, pageHead, bonusTabsHtml, state } = ctx;
    const sm = ext.summary;
    const story =
      '<ol class="story">' +
      `<li><span class="step">① 音质痛点</span><b class="num">${fixed(sm.snrDb, 0)} dB 同预算</b><p>均匀分配的语音扰动易在元音停顿与静音间隙产生明显底噪，需在不增总扰动能量下提升语音自然度</p></li>` +
      `<li><span class="step">② STFT 掩蔽</span><b class="num">${sm.top10Plain}% → ${sm.top10Weighted}%</b><p>通过 32 ms 窗 / 8 ms 步移 STFT 动态按原声局部能量加权，将扰动集中到原声最强前 10% 时频格（提升 3.6×）</p></li>` +
      `<li><span class="step">③ 音质全胜</span><b class="num">${sm.pesqImproved} / ${sm.total}</b><p>等 34 dB 信噪比下 100 条录音 PESQ 全部提升，均值 <b>+${fixed(sm.meanPesqDelta, 3)}</b>（CelebA 3.41→3.84、HDTF 3.32→3.76）</p></li>` +
      `<li><span class="step">④ 均值持平</span><b class="num">Sync Δ ${signed(sm.syncDelta, 3)}</b><p>平均口型同步无统计显著变化（95% CI [${signed(sm.syncCi[0], 3)}, ${signed(sm.syncCi[1], 3)}] 跨零），显著提升听感自然度</p></li>` +
      "</ol>";

    const views = {
      clean: { label: "① 原声 vs 频谱加权 34 dB" },
      compare: { label: "② 等 34 dB：不加权 vs 加权" },
    };

    const gC = ext.groups.celeb;
    const gH = ext.groups.hdtf;
    const mechHtml =
      '<div class="chart-block">' +
      '<div class="chart-head"><h3>STFT 时频扰动能量集中度（100 条录音均值）</h3><span id="spec-top-desc">前 10% 强语音时频格：6.6% → 23.5%</span></div>' +
      '<div class="spec-ctrl"><output id="spec-k-val">前 10%</output><input id="spec-k" type="range" min="1" max="100" value="10" aria-label="原声较强的时频格比例"><button type="button" class="mini-btn" id="spec-reset">回到 10%</button></div>' +
      '<div class="hbar-chart">' +
      '<div class="hbar-row"><span class="hbar-label">不加权 34 dB</span><span class="hbar-track"><i id="spec-bar-p" class="low" style="width:6.6%"></i></span><b id="spec-num-p">6.6%</b></div>' +
      '<div class="hbar-row"><span class="hbar-label">频谱加权 34 dB</span><span class="hbar-track"><i id="spec-bar-w" style="background:var(--s3);width:23.5%"></i></span><b id="spec-num-w">23.5%</b></div>' +
      '</div></div>' +
      '<div class="chart-block">' +
      '<div class="chart-head"><h3>100 对音质与防护对照（不加权与加权同为 34 dB）</h3><span>旧 CAF 为原预算参照 · PESQ ↑ · Sync ↓</span></div>' +
      '<table class="ext-table"><thead><tr><th>数据集 (50对)</th><th>旧 CAF (原预算)</th><th>不加权 34 dB</th><th>频谱加权 34 dB ↑</th><th>不加权 Sync</th><th>加权 Sync ↓</th></tr></thead><tbody>' +
      [["CelebA-HQ", gC], ["HDTF", gH]].map(([n, g]) =>
        `<tr><th>${n}</th><td>${fixed(g.caf.pesq, 3)}</td><td>${fixed(g.plain.pesq, 3)}</td><td class="is-best">${fixed(g.weighted.pesq, 3)} (+${fixed(g.weighted.pesq - g.plain.pesq, 3)})</td><td>${fixed(g.plain.sync, 3)}</td><td>${fixed(g.weighted.sync, 3)}</td></tr>`,
      ).join("") +
      '</tbody></table></div>' +
      '<div class="chart-block"><div class="chart-head"><h3>100 / 100 条录音 PESQ 逐对跃升分布</h3><span id="spec-pt-info">全部 100 个点严格位于对角线上方（均值 +0.436）</span></div>' +
      '<div class="spec-grid"><div id="spec-cum-svg"></div><div id="spec-pesq-svg"></div></div></div>';

    main.innerHTML =
      pageHead(
        "三大现实场景补充实验",
        "新增方向二：在严格相同 34 dB 扰动预算下，利用 STFT 语音频谱掩蔽显著提升听感音质。",
        bonusTabsHtml("spectral"),
      ) +
      story +
      '<div class="bonus-layout"><section class="panel channel-stage" id="spec-stage" aria-label="频谱掩蔽视频与试听"></section>' +
      '<section class="panel mech" aria-label="频谱能量分配与 100 对实测">' +
      mechHtml +
      "</section></div>";

    const player = new Audio();
    player.preload = "none";
    let curChip = null;
    const syncChips = () =>
      main.querySelectorAll(".chip-btn").forEach((b) => {
        const on = b === curChip && !player.paused;
        b.setAttribute("aria-pressed", String(on));
        b.querySelector("svg").outerHTML = icon(on ? "pause" : "play");
      });
    player.onplay = player.onpause = player.onended = syncChips;

    const stage = el("#spec-stage");
    const renderStage = () => {
      player.pause();
      curChip = null;
      const cid = state.specCase || "celeb";
      const vid = state.specView || "compare";
      const c = ext.cases[cid];
      const root = `assets/bonus-spectral/${cid}/`;
      const isClean = vid === "clean";
      const src = isClean ? `${root}clean-vs-weighted.mp4` : `${root}plain-vs-weighted.mp4`;
      const poster = isClean ? `${root}clean-vs-weighted-poster.jpg` : `${root}plain-vs-weighted-poster.jpg`;
      const lblL = isClean ? "未保护原声生成" : "不加权 34 dB";
      const lblR = "频谱加权 34 dB";
      const pvHtml = isClean
        ? `<div class="pv s1"><span>未保护生成</span><b class="num">${fixed(c.cleanSync)}</b></div><span class="pv-arrow">→</span><div class="pv s3"><span>频谱加权 34 dB</span><b class="num">${fixed(c.weighted.sync)}</b></div><p class="pv-verdict">高音质保护（PESQ ${fixed(c.weighted.pesq)}、34 dB）下仍将 Sync 由 ${fixed(c.cleanSync)} 压低至 ${fixed(c.weighted.sync)}</p>`
        : `<div class="pv s1"><span>不加权 34 dB</span><b class="num is-pesq">${fixed(c.plain.pesq)}</b></div><span class="pv-arrow">→</span><div class="pv s3"><span>频谱加权 34 dB</span><b class="num is-pesq">${fixed(c.weighted.pesq)}</b></div><p class="pv-verdict">同为 34 dB，此条 PESQ 提升 +${fixed(c.weighted.pesq - c.plain.pesq)}（前 10% 强能格扰动 ${c.plain.top10}% → ${c.weighted.top10}%），点下方音轨对比听感</p>`;
      const tracks = [
        ["原始录音", root + "clean.wav", ""],
        [`不加权 34 dB (PESQ ${fixed(c.plain.pesq)})`, root + "plainlate34.wav", "s1"],
        [`频谱加权 34 dB (PESQ ${fixed(c.weighted.pesq)})`, root + "audible34.wav", "s3"],
      ];
      const sel =
        '<label class="select-field">样例<select id="spec-case">' +
        Object.entries(ext.cases).map(([k, x]) => `<option value="${k}"${k === cid ? " selected" : ""}>${x.name}</option>`).join("") +
        "</select></label>";
      stage.innerHTML =
        '<div class="panel-head">' +
        seg("data-sview", Object.entries(views).map(([k, x]) => [k, x.label]), vid, "音质对照") +
        sel +
        "</div>" +
        `<video-view class="native-compare"><video controls playsinline preload="metadata" src="${src}" poster="${poster}" aria-label="${c.name} · ${views[vid].label}"></video><div class="vid-labels"><span>${lblL}</span><span>${lblR}</span></div></video-view>` +
        `<div class="pair-values">${pvHtml}</div>` +
        '<div class="audio-chips" role="group" aria-label="试听不同保护音质"><span>试听</span>' +
        tracks.map(([t, u, cls]) => `<button type="button" class="chip-btn" data-src="${u}" aria-pressed="false"><i class="dot ${cls}"></i>${icon("play")}${t}</button>`).join("") +
        "</div>";
      stage.querySelectorAll("[data-sview]").forEach((b) => { b.onclick = () => { state.specView = b.dataset.sview; renderStage(); }; });
      stage.querySelector("#spec-case").onchange = (e) => { state.specCase = e.target.value; renderStage(); };
      stage.querySelectorAll(".chip-btn").forEach((b) => {
        b.onclick = () => {
          if (curChip === b && !player.paused) { player.pause(); return; }
          stage.querySelectorAll("video").forEach((m) => m.pause());
          curChip = b; player.src = b.dataset.src; player.play().catch(() => {}); syncChips();
        };
      });
      stage.querySelector("video").addEventListener("play", () => player.pause());
    };
    renderStage();

    // Interactive Top-K% slider + cumulative energy curve
    const kInput = el("#spec-k");
    const drawCum = (k) => {
      const p = ext.profile.plain, w = ext.profile.weighted;
      const sx = (i) => 30 + (i / 99) * 210, sy = (v) => 112 - (v / 100) * 94;
      const pts = (arr) => arr.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
      const kx = sx(k - 1);
      el("#spec-cum-svg").innerHTML =
        `<svg viewBox="0 0 256 134" aria-label="累积扰动能量分布曲线">` +
        `<line x1="30" y1="18" x2="240" y2="18" stroke="#eaeff5"/><line x1="30" y1="65" x2="240" y2="65" stroke="#eaeff5"/><line x1="30" y1="112" x2="240" y2="112" stroke="#8592a3"/>` +
        `<line x1="30" y1="112" x2="240" y2="18" stroke="#cbd5e1" stroke-dasharray="3 3"/>` +
        `<polyline fill="none" stroke="#2a6fc9" stroke-width="2" points="${pts(p)}"/>` +
        `<polyline fill="none" stroke="#1a9a74" stroke-width="2.4" points="${pts(w)}"/>` +
        `<line x1="${kx.toFixed(1)}" y1="16" x2="${kx.toFixed(1)}" y2="112" stroke="#152e50" stroke-dasharray="2 2"/>` +
        `<circle cx="${kx.toFixed(1)}" cy="${sy(p[k - 1]).toFixed(1)}" r="3.5" fill="#2a6fc9"/>` +
        `<circle cx="${kx.toFixed(1)}" cy="${sy(w[k - 1]).toFixed(1)}" r="4" fill="#1a9a74"/>` +
        `<text x="135" y="12" text-anchor="middle" font-size="10.5" font-weight="700" fill="#152e50">前 K% 原声最强时频格承载的扰动占比</text>` +
        `<text x="26" y="21" text-anchor="end" font-size="9.5" fill="#56677f">100%</text><text x="26" y="68" text-anchor="end" font-size="9.5" fill="#56677f">50%</text><text x="26" y="114" text-anchor="end" font-size="9.5" fill="#56677f">0</text>` +
        `<text x="30" y="126" font-size="9.5" fill="#56677f">1%</text><text x="135" y="126" text-anchor="middle" font-size="9.5" fill="#56677f">前 K% 时频格</text><text x="240" y="126" text-anchor="end" font-size="9.5" fill="#56677f">100%</text></svg>`;
    };
    const updateK = () => {
      const k = Number(kInput.value);
      const pv = ext.profile.plain[k - 1], wv = ext.profile.weighted[k - 1];
      const fmt1 = (x) => (Math.round(x * 10 + 1e-9) / 10).toFixed(1);
      el("#spec-k-val").textContent = `前 ${k}%`;
      el("#spec-bar-p").style.width = Math.min(100, pv) + "%";
      el("#spec-bar-w").style.width = Math.min(100, wv) + "%";
      el("#spec-num-p").textContent = fmt1(pv) + "%";
      el("#spec-num-w").textContent = fmt1(wv) + "%";
      el("#spec-top-desc").textContent = `前 ${k}% 强语音时频格：${fmt1(pv)}% → ${fmt1(wv)}%`;
      drawCum(k);
    };
    kInput.oninput = updateK;
    el("#spec-reset").onclick = () => { kInput.value = "10"; updateK(); };
    updateK();

    // 100-clip PESQ paired scatter SVG
    const px = (v) => 30 + ((v - 2.0) / 2.6) * 184;
    const py = (v) => 112 - ((v - 2.0) / 2.6) * 94;
    const dots = [...ext.pairs.celeb.map((r) => [r, "#2a6fc9", "CelebA"]), ...ext.pairs.hdtf.map((r) => [r, "#1a9a74", "HDTF"])]
      .map(([r, col, grp]) => `<circle cx="${px(r[1]).toFixed(1)}" cy="${py(r[2]).toFixed(1)}" r="2.8" fill="${col}" opacity="0.82"><title>${grp} ${r[0]}：PESQ ${r[1]} → ${r[2]} (+${(r[2] - r[1]).toFixed(3)})，Sync ${r[3]} → ${r[4]}</title></circle>`)
      .join("");
    el("#spec-pesq-svg").innerHTML =
      `<svg viewBox="0 0 236 134" aria-label="100条录音PESQ对比散点图">` +
      `<polygon points="${px(2)},${py(2)} ${px(4.6)},${py(4.6)} ${px(2)},${py(4.6)}" fill="#eff8f4"/>` +
      `<line x1="${px(2)}" y1="${py(2)}" x2="${px(4.6)}" y2="${py(4.6)}" stroke="#152e50" stroke-dasharray="3 3"/>` +
      dots +
      `<text x="122" y="12" text-anchor="middle" font-size="10.2" font-weight="700" fill="#152e50">100/100 PESQ 提升（蓝CelebA·绿HDTF）</text>` +
      `<text x="26" y="114" text-anchor="end" font-size="9.5" fill="#56677f">2.0</text><text x="26" y="22" text-anchor="end" font-size="9.5" fill="#56677f">4.6</text>` +
      `<text x="122" y="126" text-anchor="middle" font-size="9.5" fill="#56677f">横轴：不加权 PESQ · 纵轴：加权 PESQ ↑</text></svg>`;

    return () => { player.pause(); player.removeAttribute("src"); };
  }

  window.BONUS_VIEWS = { renderClip, renderSpectral };
})();
