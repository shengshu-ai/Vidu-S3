(function (root) {
  "use strict";
  const clone = value => JSON.parse(JSON.stringify(value));
  const size = value => JSON.stringify(value).length * 2;
  const printable = value => typeof value === "string" ? value : JSON.stringify(value, null, 2);
  const phases = {initial: "初始 / 基线", draft: "逐轮草稿", idle: "静置更新", wire: "最终发送", rejected: "拒发候选", error: "生成失败"};
  const statuses = {sent: "已发送，等待结果", "sent-unknown": "已写出，回执未知", applied: "引擎已确认", failed: "引擎拒绝", "not-sent": "未发送", candidate: "候选，非实际发送"};
  const englishPhases = {initial: "Initial / baseline", draft: "Turn draft", idle: "Idle update", wire: "Sent prompt", rejected: "Rejected draft", error: "Generation failed"};
  const englishStatuses = {sent: "Sent, awaiting acknowledgement", "sent-unknown": "Sent, acknowledgement unknown", applied: "Applied by engine", failed: "Rejected by engine", "not-sent": "Not sent", candidate: "Draft"};

  function caption(event) {
    if (event.type === "wire_prompt") return {kind: "wire", delivery: "sent",
      original: typeof event.encoded?.text === "string" ? event.encoded.text : printable(event.encoded || {})};
    if (event.type === "caption_rejected") return {kind: "rejected", delivery: "not-sent",
      original: `# Candidate\n${printable(event.candidate || {})}\n# Raw stages\n${printable(event.raw || {})}`};
    if (event.type === "error" && event.source === "recap") return {kind: "error", delivery: "not-sent", original: event.message || "Recap failed"};
    if (event.type !== "video_prompt") return null;
    const sections = [];
    for (const name of ["prompt", "subject_raw", "item", "performance", "emotion", "canonical_prompt"]) {
      if (event[name]) sections.push(`# ${name}\n${printable(event[name])}`);
    }
    return {kind: event.idle ? "idle" : event.canonical_prompt || event.turn_id != null ? "draft" : "initial",
      delivery: "candidate", original: sections.length > 1 ? sections.join("\n\n") : String(event.prompt || "")};
  }

  class Monitor {
    constructor({translate, auto = true, maxRecords = 500, maxBytes = 8 * 1024 * 1024,
      sanitize = clone, onChange = () => {}, history = null, autoKinds = null} = {}) {
      this.translate = translate;
      this.auto = auto;
      this.maxRecords = maxRecords;
      this.maxBytes = maxBytes;
      this.sanitize = sanitize;
      this.onChange = onChange;
      this.history = history;
      this.autoKinds = autoKinds;
      this.historyTail = Promise.resolve();
      this.historyStatus = {pending: 0, failed: 0};
      this.records = [];
      this.metadata = {};
      this.connection = 0;
      this.sequence = 0;
      this.sessionId = null;
      this.truncation = {evicted: 0, oversize: 0, unmatched_outcomes: 0};
      this.outcomes = new Map();
      this.jobs = new Map();
      this.cache = new Map();
      this.cacheBytes = 0;
      this.running = 0;
    }

    writeHistory(operation) {
      if (!this.history) return;
      this.historyStatus.pending++;
      this.historyTail = this.historyTail.then(operation).catch(() => {
        this.historyStatus.failed++;
      }).finally(() => { this.historyStatus.pending--; this.changed(); });
    }

    flushHistory() { return this.historyTail; }

    async exportAll(options = {}) {
      await this.flushHistory();
      if (!this.history || this.historyStatus.failed) throw Error("History incomplete; export retained cache instead");
      return this.history.exportBlob({metadata: this.metadata, ...options});
    }

    beginSession() {
      this.connection++;
      this.sessionId = null;
      this.truncation.unmatched_outcomes += this.outcomes.size;
      this.outcomes.clear();
    }

    receive(event) {
      if (event.type === "service_configuration") {
        const metadata = this.sanitize(event);
        this.metadata[event.type] = size(metadata) <= 65536 ? metadata
          : {status: "unknown", reason: "metadata exceeded 64 KiB limit"};
        return;
      }
      if (event.type === "session_created") { this.sessionId = event.session_id; return; }
      if (event.type === "prompt_outcome") {
        const connection = this.connection, safe = this.sanitize(event);
        const record = this.records.findLast(r => r.connection === this.connection && r.kind === "wire" && r.revision === event.revision);
        if (record) this.applyOutcome(record, safe);
        else {
          this.outcomes.set(event.revision, this.sanitize(event));
          if (this.outcomes.size > this.maxRecords) {
            this.outcomes.delete(this.outcomes.keys().next().value);
            this.truncation.unmatched_outcomes++;
          }
        }
        this.writeHistory(async () => {
          if (await this.history.outcome(connection, safe)) {
            if (connection === this.connection) this.outcomes.delete(event.revision);
          }
        });
        this.trim();
        this.changed();
        return;
      }
      if (!["video_prompt", "wire_prompt", "caption_rejected", "error"].includes(event.type)) return;
      const safe = this.sanitize(event);
      const content = caption(safe);
      if (!content) return;
      const record = {id: ++this.sequence, connection: this.connection, session_id: this.sessionId,
        timestamp: new Date().toISOString(), ...content, revision: safe.revision,
        turn_id: safe.turn_id ?? safe.trace?.turn_id, queue_revision: safe.queue_revision, source: safe.source,
        event: safe, translation_status: "off", translation: null};
      if (record.kind === "wire" && safe.trace?.acknowledgement === "unknown") record.delivery = "sent-unknown";
      if (record.kind === "wire" && safe.trace?.reference_outcome) {
        this.applyOutcome(record, safe.trace.reference_outcome);
      }
      if (record.kind === "wire" && this.outcomes.has(record.revision)) {
        this.applyOutcome(record, this.outcomes.get(record.revision));
        this.outcomes.delete(record.revision);
      }
      const archived = clone(record), metadata = clone(this.metadata);
      this.writeHistory(() => this.history.put(archived, metadata));
      if (size(record) > this.maxBytes) { this.truncation.oversize++; this.changed(); return; }
      this.records.push(record);
      this.trim();
      this.changed();
      if (this.auto && (!this.autoKinds || this.autoKinds.includes(record.kind))) this.translateRecord(record.id);
    }

    applyOutcome(record, event) {
      record.delivery = event.status;
      record.outcome = event;
      record.epoch = event.epoch;
    }

    trim() {
      let bytes = this.records.reduce((total, row) => total + size(row), 0);
      while (this.records.length && (this.records.length > this.maxRecords || bytes > this.maxBytes)) {
        bytes -= size(this.records.shift());
        this.truncation.evicted++;
      }
      const retained = new Set(this.records.map(record => record.id));
      for (const [text, job] of this.jobs) {
        for (const id of job.ids) if (!retained.has(id)) job.ids.delete(id);
        if (!job.started && !job.ids.size) this.jobs.delete(text);
      }
    }

    changed() { this.onChange(); }

    setAuto(enabled) {
      this.auto = enabled;
      if (enabled) for (const record of this.records) {
        if (record.translation_status === "off" && (!this.autoKinds || this.autoKinds.includes(record.kind))) this.translateRecord(record.id);
      }
      else for (const [text, job] of this.jobs) {
        if (!job.started) {
          this.jobs.delete(text);
          for (const id of job.ids) {
            const record = this.records.find(r => r.id === id);
            if (record) record.translation_status = "off";
          }
        }
      }
      this.changed();
    }

    translateRecord(id) {
      const record = this.records.find(r => r.id === id);
      if (!record || ["queued", "translating", "done"].includes(record.translation_status)) return;
      const text = record.original;
      if (!text || text.length > 60000) {
        record.translation_status = "failed";
        record.translation_error = "正文为空或超过翻译接口的 60000 字符上限；请查看原文。";
        this.changed();
        return;
      }
      const hit = this.cache.get(text);
      if (hit) { this.finish(record, hit); this.changed(); return; }
      record.translation_status = "queued";
      record.translation_error = null;
      let job = this.jobs.get(text);
      if (!job) { job = {ids: new Set(), started: false}; this.jobs.set(text, job); }
      job.ids.add(id);
      this.pump();
      this.changed();
    }

    finish(record, result) {
      record.translation = result.translation;
      record.translation_metadata = result;
      record.translation_status = "done";
      record.translation_error = null;
      const changes = clone({translation: record.translation, translation_metadata: record.translation_metadata,
        translation_status: "done", translation_error: null});
      this.writeHistory(() => this.history.patch(record.id, changes));
      this.trim();
    }

    pump() {
      for (const [text, job] of this.jobs) {
        if (job.started) continue;
        const live = this.records.filter(r => job.ids.has(r.id));
        if (!live.length) { this.jobs.delete(text); continue; }
        if (this.running >= 2) break;
        job.started = true;
        this.running++;
        live.forEach(record => { record.translation_status = "translating"; });
        Promise.resolve().then(() => this.translate(text)).then(raw => {
          const result = this.sanitize(raw);
          if (typeof result?.translation !== "string" || !result.translation.trim()) throw Error("empty translation");
          this.cache.set(text, result);
          this.cacheBytes += size([text, result]);
          while (this.cache.size > 128 || this.cacheBytes > 2 * 1024 * 1024) {
            const key = this.cache.keys().next().value;
            this.cacheBytes -= size([key, this.cache.get(key)]);
            this.cache.delete(key);
          }
          for (const record of [...this.records]) if (job.ids.has(record.id)) this.finish(record, result);
        }).catch(() => {
          for (const record of this.records) if (job.ids.has(record.id)) {
            record.translation_status = "failed";
            record.translation_error = "翻译未完成（服务忙或返回不完整），可重试；原文已保留。";
          }
        }).finally(() => {
          this.running--;
          this.jobs.delete(text);
          this.pump();
          this.changed();
        });
      }
    }

    snapshot() {
      return clone({schema: "vidu-s3.director.recap-monitor/v1", display_only: true,
        metadata: this.metadata,
        limits: {max_records: this.maxRecords, max_bytes: this.maxBytes},
        history: this.historyStatus, truncation: this.truncation, records: this.records});
    }
  }

  async function translate(text) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 70000);
    try {
      const response = await fetch("/api/v1/recap/translate", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text}), signal: controller.signal,
      });
      if (!response.ok) throw Error("Translation unavailable");
      return await response.json();
    } finally { clearTimeout(timer); }
  }

  function mount(container, {sanitize, download, filename = "recap.json", pageId} = {}) {
    if (!container) return null;
    const text = (zh, en) => document.documentElement.lang === "en" ? en : zh;
    const element = (tag, text, className) => {
      const node = document.createElement(tag);
      if (text) node.textContent = text;
      if (className) node.className = className;
      return node;
    };
    const history = root.StudioRecapHistory && pageId ? new root.StudioRecapHistory.History(pageId) : null;
    const toolbar = element("div", null, "recap-toolbar");
    const toggle = element("input"); toggle.type = "checkbox"; toggle.checked = false;
    const label = element("label", "自动翻译发送原文 "); label.append(toggle);
    const filter = element("select"); filter.setAttribute("aria-label", "Recap 阶段筛选");
    for (const [key, name] of Object.entries({...phases, wire: "Vidu 实际发送（所有来源）", all: "含草稿与拒发"})) {
      const option = element("option", name); option.value = key; filter.append(option);
    }
    filter.value = "wire";
    const sessions = element("select"); sessions.setAttribute("aria-label", "Recap 历史页面");
    const current = element("option", "当前页面（含重连）"); current.value = pageId || "current"; sessions.append(current);
    const exportButton = element("button", "下载完整发送记录"); exportButton.type = "button";
    const cacheButton = element("button", "下载当前内存记录"); cacheButton.type = "button";
    const expand = element("button", "展开本页全部"); expand.type = "button";
    toolbar.append(label, filter, sessions, exportButton, cacheButton, expand);
    const notice = element("p", "等待 Vidu 发送记录…", "hint"); notice.setAttribute("role", "status");
    const list = element("div", null, "recap-list");
    const pagination = element("div", null, "recap-toolbar");
    const newest = element("button", "回到最新"), earlier = element("button", "更早 20 条");
    newest.type = earlier.type = "button"; pagination.append(newest, earlier);
    container.append(toolbar, notice, list, pagination);
    const nodes = new Map(), knownPages = new Map();
    let before = Number.MAX_SAFE_INTEGER, scheduled = false, generation = 0, lastRows = [];
    let exportError = "";
    const monitor = new Monitor({translate, sanitize, history, auto: toggle.checked, autoKinds: ["wire"], onChange: schedule});
    function schedule() {
      if (scheduled) return;
      scheduled = true;
      setTimeout(() => { scheduled = false; render(); }, 100);
    }
    toggle.onchange = () => monitor.setAuto(toggle.checked);
    filter.onchange = sessions.onchange = () => { before = Number.MAX_SAFE_INTEGER; render(); };
    newest.onclick = () => { before = Number.MAX_SAFE_INTEGER; render(); };
    earlier.onclick = () => { if (lastRows.length) { before = lastRows.at(-1).id; render(); } };
    expand.onclick = () => { for (const card of nodes.values()) card.root.open = true; };
    cacheButton.onclick = () => download?.(new Blob([JSON.stringify(monitor.snapshot(), null, 2)], {type:"application/json"}), filename);
    exportButton.onclick = async () => {
      exportButton.disabled = true;
      try {
        const selected = sessions.value;
        const blob = await monitor.exportAll({pageId:selected, kind:filter.value,
          metadata:selected === pageId ? monitor.metadata : knownPages.get(selected)?.metadata || {}});
        download?.(blob, `${selected}-${filter.value}-recap.json`); exportError = "";
      } catch (_) { exportError = "完整导出失败；请保留此页，可先下载内存记录。"; }
      finally { exportButton.disabled = false; schedule(); }
    };

    async function render() {
      const request = ++generation, selectedPage = sessions.value, kind = filter.value;
      let rows, more, count, storageError = "";
      if (history) {
        try {
          await monitor.flushHistory();
          const [page, total, pages] = await Promise.all([
            history.page({pageId:selectedPage, kind, before}), history.count({pageId:selectedPage, kind}), history.pages(),
          ]);
          rows = page.rows; more = page.more; count = total;
          for (const saved of pages) if (saved.page_id !== pageId && !knownPages.has(saved.page_id)) {
            knownPages.set(saved.page_id, saved);
            const option = element("option", `${saved.updated.slice(0,19)} · ${saved.page_id.slice(-8)}`);
            option.value = saved.page_id; sessions.append(option);
          }
          if (selectedPage === pageId) rows = rows.map(row => monitor.records.find(r => r.id === row.id) || row);
        } catch (_) { storageError = "浏览器历史存储不可用；当前仅能查看内存记录。"; }
      }
      if (request !== generation) return;
      if (!rows) {
        const filtered = selectedPage === pageId ? monitor.records.filter(r => (kind === "all" || r.kind === kind) && r.id < before) : [];
        rows = filtered.slice(-20).reverse(); more = filtered.length > 20; count = filtered.length;
      }
      lastRows = rows;
      const selected = new Set(rows.map(r => `${selectedPage}/${r.id}`));
      for (const [id, card] of nodes) if (!selected.has(id)) { card.root.remove(); nodes.delete(id); }
      const pending = monitor.records.filter(r => ["queued", "translating"].includes(r.translation_status)).length;
      notice.textContent = text(
        `共 ${count} 条 · 本页 ${rows.length} 条 · 待翻译 ${pending} 条。每个 revision 单独保留；中文不送入引擎。`,
        `${count} entries · ${rows.length} on this page · ${pending} translations pending. Each revision is stored separately. Translations are for display.`,
      ) + (before < Number.MAX_SAFE_INTEGER ? text(" 正在查看历史，点击“回到最新”恢复跟随。", " Viewing history. Select Jump to latest to follow live entries.") : "") +
        (history ? text(` 历史写入待完成 ${monitor.historyStatus.pending} 条。`, ` ${monitor.historyStatus.pending} history writes pending.`) : text(" 未启用历史存储。", " History storage is off.")) +
        (monitor.historyStatus.failed ? text(` 历史写入失败 ${monitor.historyStatus.failed} 次，归档不完整；请下载内存记录。`, ` ${monitor.historyStatus.failed} history writes failed. Download the in-memory entries to keep them.`) : "") +
        (!history || storageError ? text(` 内存已移除 ${monitor.truncation.evicted} 条，超大记录 ${monitor.truncation.oversize} 条。`, ` ${monitor.truncation.evicted} entries evicted · ${monitor.truncation.oversize} oversized.`) : text(" 历史保存在此浏览器，刷新后可从历史页面选择。", " History is saved in this browser.")) +
        (storageError ? text(storageError, " Browser history storage is unavailable.") : "") +
        (exportError ? text(exportError, " Full export failed. You can still download the in-memory entries.") : "");
      for (const row of rows) {
        const key = `${selectedPage}/${row.id}`;
        let card = nodes.get(key);
        if (!card) {
          const box = element("details", null, "recap-card"); box.open = true;
          const title = element("summary");
          const columns = element("div", null, "recap-columns");
          const original = element("pre", row.original), chinese = element("pre");
          const left = element("div"); left.append(element("h3", row.kind === "wire" ? "Vidu 输入原文（完整）" : "阶段原文（未作为最终发送）"), original);
          const right = element("div"); right.append(element("h3", "中文（仅展示）"), chinese); columns.append(left, right);
          const retry = element("button", "翻译 / 重试"); retry.type = "button";
          retry.onclick = async () => {
            if (selectedPage === pageId && monitor.records.some(r => r.id === row.id)) { monitor.translateRecord(row.id); return; }
            retry.disabled = true;
            try {
              const result = await translate(row.original);
              const changes = {translation:result.translation, translation_status:"done", translation_metadata:result};
              Object.assign(row, changes); chinese.textContent = row.translation;
              await history?.patch(row.id, changes, selectedPage);
            }
            catch (_) { chinese.textContent = text("翻译失败；原文保留，可重试。", "Translation failed. The original is available and you can retry."); }
            finally { retry.disabled = false; }
          };
          const save = element("button", "下载本条原文"); save.type = "button";
          save.onclick = () => download?.(new Blob([row.original], {type:"text/plain;charset=utf-8"}), `connection-${row.connection}-revision-${row.revision ?? row.id}.txt`);
          const evidence = element("details"); evidence.append(element("summary", "参考图 / 回执 / 完整原始事件"));
          const raw = element("pre"); evidence.append(raw); box.append(title, columns, retry, save, evidence);
          card = {root:box, title, chinese, retry, raw, evidence}; nodes.set(key, card);
        }
        card.evidence.ontoggle = () => { if (card.evidence.open) card.raw.textContent = JSON.stringify({event:row.event, outcome:row.outcome}, null, 2); };
        const phase = text(phases[row.kind], englishPhases[row.kind]);
        const status = text(statuses[row.delivery], englishStatuses[row.delivery]) || row.delivery;
        card.title.textContent = `${new Date(row.timestamp).toLocaleTimeString()} · ${phase} · ${status} · ${text("连接", "Connection")} ${row.connection}` +
          [["turn",row.turn_id],["revision",row.revision],["queue",row.queue_revision],["epoch",row.epoch],["source",row.source],[text("生效 PTS(ms)", "Applied PTS (ms)"),row.outcome?.boundary_pts_ms]]
            .filter(([,v]) => v != null).map(([k,v]) => ` · ${k} ${v}`).join("");
        const translationStatus = {off: text("可点击翻译", "Select Translate"), queued: text("等待翻译…", "Waiting to translate…"), translating: text("翻译中…", "Translating…")};
        const translationError = row.translation_error && text(row.translation_error, "Translation unavailable. The original is available.");
        card.chinese.textContent = row.translation || translationError || translationStatus[row.translation_status] || "";
        card.retry.disabled = ["queued","translating","done"].includes(row.translation_status);
        if (card.evidence.open) card.raw.textContent = JSON.stringify({event:row.event, outcome:row.outcome}, null, 2);
      }
      rows.forEach((row,index) => {
        const node = nodes.get(`${selectedPage}/${row.id}`).root;
        if (list.children[index] !== node) list.insertBefore(node, list.children[index] || null);
      });
      earlier.disabled = !more; newest.disabled = before === Number.MAX_SAFE_INTEGER;
    }
    new MutationObserver(schedule).observe(document.documentElement, {attributes: true, attributeFilter: ["lang"]});
    render();
    return monitor;
  }

  const api = {Monitor, mount};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.StudioRecapMonitor = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
