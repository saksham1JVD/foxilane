(() => {
  const token = document.querySelector('meta[name="foxilane-token"]')?.content || "";
  const el = (id) => document.getElementById(id);

  const sidebar = el("sidebar");
  const backdrop = el("backdrop");
  const messagesEl = el("messages");
  const promptInput = el("promptInput");
  const sendBtn = el("sendBtn");
  const stopBtn = el("stopBtn");
  const sessionList = el("sessionList");
  const sessionTitle = el("sessionTitle");
  const cwdInput = el("cwdInput");
  const effortSelect = el("effortSelect");
  const approvalSelect = el("approvalSelect");
  const statusDot = el("statusDot");
  const backendStateText = el("backendStateText");
  const backendPid = el("backendPid");
  const backendModel = el("backendModel");
  const backendError = el("backendError");
  const backendToggleBtn = el("backendToggleBtn");
  const ctxLabel = el("ctxLabel");
  const ctxFill = el("ctxFill");
  const ctxSub = el("ctxSub");
  const noticeBanner = el("noticeBanner");
  const toastEl = el("toast");
  const verLabel = el("verLabel");

  let appState = null;
  let activeAbort = null;
  let pollTimer = null;
  let waitTimer = null;
  let toastTimer = null;
  let discoveredModels = [];
  let totalRamGib = 0;
  let selectedModelPath = "";
  let firstLaunchPrompted = false;
  let lastSessionsSig = "";
  let lastBackendSig = "";
  let scrollRaf = 0;
  let resizeRaf = 0;
  const appShell = document.querySelector(".app-shell");

  const modelModal = el("modelModal");
  const modelList = el("modelList");
  const modelSearch = el("modelSearch");
  const customModelInput = el("customModelInput");
  const specTypeSelect = el("specTypeSelect");
  const persistModelCheck = el("persistModelCheck");
  const modelModalSub = el("modelModalSub");

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove("show"), 2000);
  }

  function showBanner(msg) {
    if (!msg) {
      noticeBanner.hidden = true;
      noticeBanner.textContent = "";
      return;
    }
    noticeBanner.textContent = msg;
    noticeBanner.hidden = false;
  }

  function esc(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function inlineMd(text) {
    return esc(text)
      .replace(/`([^`\n]+)`/g, '<code class="inline">$1</code>')
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
  }

  function renderMarkdown(raw) {
    const src = String(raw || "").replace(/\r\n/g, "\n");
    const parts = src.split(/(```[\w-]*\n[\s\S]*?(?:```|$))/g);
    let html = "";
    for (const part of parts) {
      if (!part) continue;
      if (part.startsWith("```")) {
        const nl = part.indexOf("\n");
        const lang = nl >= 0 ? part.slice(3, nl).trim() : "";
        let code = nl >= 0 ? part.slice(nl + 1) : part.slice(3);
        if (code.endsWith("```")) code = code.slice(0, -3);
        code = code.replace(/\n$/, "");
        html += `<div class="code-block"><div class="code-head"><span>${esc(lang || "code")}</span><button class="code-copy" type="button">Copy</button></div><pre><code>${esc(code)}</code></pre></div>`;
        continue;
      }
      const blocks = part.split(/\n{2,}/);
      for (const blk of blocks) {
        const trimmed = blk.trim();
        if (!trimmed) continue;
        const lines = trimmed.split("\n");
        if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
          html += `<ul>${lines.map((l) => `<li>${inlineMd(l.trim().slice(2))}</li>`).join("")}</ul>`;
        } else if (lines.length === 1 && /^#{1,3}\s+/.test(trimmed)) {
          const level = trimmed.match(/^(#{1,3})\s+/)[1].length;
          html += `<h${level}>${inlineMd(trimmed.slice(level + 1))}</h${level}>`;
        } else {
          html += `<p>${lines.map(inlineMd).join("<br>")}</p>`;
        }
      }
    }
    return html || "";
  }

  // Event delegation for code copy buttons (avoids re-binding on every streamed token)
  messagesEl.addEventListener("click", async (e) => {
    const btn = e.target.closest(".code-copy");
    if (!btn) return;
    const code = btn.closest(".code-block")?.querySelector("code")?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "Copied";
      setTimeout(() => (btn.textContent = "Copy"), 1200);
    } catch {
      showToast("Copy failed");
    }
  });

  function bindCopyButtons(_root) {
    /* handled via event delegation on messagesEl */
  }

  async function api(path, opts = {}) {
    const headers = {
      "X-Foxilane-Token": token,
      ...(opts.headers || {}),
    };
    if (opts.body !== undefined && !headers["Content-Type"]) {
      headers["Content-Type"] = "application/json";
    }
    const res = await fetch(path, {
      ...opts,
      headers,
      body: opts.body !== undefined ? JSON.stringify(opts.body) : undefined,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  function isNearBottom() {
    return messagesEl.scrollHeight - messagesEl.scrollTop - messagesEl.clientHeight < 140;
  }

  function scrollBottom(force = false) {
    if (!force && !isNearBottom()) return;
    if (scrollRaf) return;
    scrollRaf = requestAnimationFrame(() => {
      scrollRaf = 0;
      messagesEl.scrollTop = messagesEl.scrollHeight;
    });
  }

  function setBusy(busy) {
    sendBtn.hidden = busy;
    sendBtn.disabled = busy;
    stopBtn.hidden = !busy;
    promptInput.disabled = false;
  }

  function renderBackend(b) {
    if (!b) return;
    const sig = `${b.state}|${b.load_elapsed || ""}|${b.pid || ""}|${b.alias || ""}|${b.model || ""}|${b.error || ""}|${b.running}|${b.starting}`;
    if (sig !== lastBackendSig) {
      lastBackendSig = sig;
      statusDot.className = `status-dot ${b.state || "offline"}`;
      const labels = {
        ready: "Ready",
        loading: b.load_elapsed ? `Loading… ${b.load_elapsed}s` : "Loading…",
        offline: "Offline",
        device_lost: "GPU lost",
        error: "Error",
      };
      backendStateText.textContent = labels[b.state] || b.state;
      backendPid.textContent = b.pid ? `PID ${b.pid}` : "";
      backendModel.textContent = `${b.alias || "qwen4"} · ${b.model || "local GGUF"}`;
      if (b.error) {
        backendError.textContent = b.error;
        backendError.hidden = false;
      } else {
        backendError.hidden = true;
      }
      if (b.running || b.starting) {
        backendToggleBtn.textContent = "Unload model";
        backendToggleBtn.className = "mini-btn danger";
      } else {
        backendToggleBtn.textContent = "Load model";
        backendToggleBtn.className = "mini-btn primary";
      }
    }
    clearTimeout(pollTimer);
    if (!document.hidden) {
      pollTimer = setTimeout(refreshStateQuietly, b.state === "loading" ? 2000 : 10000);
    }
  }

  function renderContext(ctx) {
    if (!ctx) return;
    const est = Number(ctx.estimated_prompt_tokens || 0);
    const maxCtx = Number(ctx.ctx_size || 32768);
    const pct = maxCtx > 0 ? Math.min(100, Math.round((est / maxCtx) * 100)) : 0;
    ctxLabel.textContent = `${pct}%`;
    ctxFill.style.width = `${Math.max(est > 0 ? 2 : 0, pct)}%`;
    ctxFill.style.background = pct >= 85 ? "var(--red)" : pct >= 65 ? "var(--yellow)" : "var(--cyan)";
    ctxSub.textContent = `~${est.toLocaleString()} / ${maxCtx.toLocaleString()} tok`;
  }

  function renderSessions(sessions, currentId) {
    const sig = `${currentId || ""}|` + (sessions || []).map((s) => `${s.id}:${s.title || ""}:${s.messages || 0}:${s.cwd || ""}`).join(";");
    if (sig === lastSessionsSig) return;
    lastSessionsSig = sig;
    sessionList.innerHTML = "";
    if (!sessions || !sessions.length) {
      sessionList.innerHTML = '<div class="si-meta" style="padding:8px">No sessions yet</div>';
      return;
    }
    for (const s of sessions) {
      const row = document.createElement("div");
      row.className = `session-item${s.id === currentId ? " active" : ""}`;
      row.innerHTML = `
        <div class="si-main">
          <div class="si-title">${esc(s.title || "(untitled)")}</div>
          <div class="si-meta">${s.messages || 0} msgs · ${esc((s.cwd || "").split("/").slice(-2).join("/") || "/")}</div>
        </div>
        <button class="si-del" type="button" title="Delete session" aria-label="Delete session">×</button>
      `;
      row.querySelector(".si-main").addEventListener("click", async () => {
        try {
          const st = await api("/api/sessions/select", { method: "POST", body: { id: s.id } });
          applyState(st);
          sidebar.classList.remove("open");
          backdrop.hidden = true;
        } catch (err) {
          showBanner(err.message);
        }
      });
      row.querySelector(".si-del").addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          const st = await api(`/api/sessions/${encodeURIComponent(s.id)}`, { method: "DELETE" });
          applyState(st);
          showToast("Session deleted");
        } catch (err) {
          showBanner(err.message);
        }
      });
      sessionList.appendChild(row);
    }
  }

  function renderEmptyState() {
    messagesEl.innerHTML = `
      <div class="empty-state">
        <svg viewBox="0 0 40 40" fill="none" aria-hidden="true">
          <rect width="40" height="40" rx="11" fill="#131c30" />
          <path d="M9.5 11.5L16.5 18H23.5L30.5 11.5L31.7 23.2L20 31.8L8.3 23.2L9.5 11.5Z" fill="#ff7a3d" />
          <path d="M14.5 19.8L20 24.4L25.5 19.8" stroke="#090d16" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" />
          <rect x="14" y="28.5" width="12" height="2.4" rx="1.2" fill="#4fd1e8" />
        </svg>
        <h1>Chat with Foxilane</h1>
        <p>Local Qwen4-35B-A3B coding agent with 7 real workspace tools. The model loads automatically on your first message and unloads when you stop the server.</p>
        <div class="starter-grid">
          <button class="starter-btn" type="button" data-prompt="Inspect the files in the current directory and summarize what this project does.">
            Summarize this folder
            <span>Uses find_files &amp; read_file</span>
          </button>
          <button class="starter-btn" type="button" data-prompt="Run git status and git log -n 5 using run_shell and summarize recent work.">
            Check git status
            <span>Uses run_shell</span>
          </button>
          <button class="starter-btn" type="button" data-prompt="Find any TODO or FIXME comments across this workspace.">
            Find TODOs &amp; FIXMEs
            <span>Uses grep</span>
          </button>
          <button class="starter-btn" type="button" data-prompt="Say hi and list which tools you have available.">
            Quick health ping
            <span>Verify streaming &amp; speed</span>
          </button>
        </div>
      </div>
    `;
    messagesEl.querySelectorAll(".starter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        promptInput.value = btn.dataset.prompt;
        sendMessage(btn.dataset.prompt);
      });
    });
  }

  function appendUserBubble(text) {
    const empty = messagesEl.querySelector(".empty-state");
    if (empty) empty.remove();
    const wrap = document.createElement("div");
    wrap.className = "msg msg-user";
    wrap.innerHTML = `<div class="user-bubble">${esc(text)}</div>`;
    messagesEl.appendChild(wrap);
    scrollBottom();
  }

  function createAssistantGroup() {
    const empty = messagesEl.querySelector(".empty-state");
    if (empty) empty.remove();
    const group = document.createElement("div");
    group.className = "msg msg-assistant";
    messagesEl.appendChild(group);
    return group;
  }

  function formatStats(s) {
    const parts = [];
    if (s.elapsed != null) parts.push(`${Number(s.elapsed).toFixed(1)}s`);
    if (s.completion_tokens != null) parts.push(`${s.completion_tokens} tok`);
    if (s.predicted_per_second != null) parts.push(`${Number(s.predicted_per_second).toFixed(1)} tok/s`);
    if (s.ttft != null && s.ttft > 0.05) parts.push(`ttft ${Number(s.ttft).toFixed(1)}s`);
    if (s.prompt_tokens != null) {
      let p = `prompt ${s.prompt_tokens}`;
      if (s.cached_tokens > 0) p += ` (cache ${s.cached_tokens})`;
      parts.push(p);
    }
    if (s.draft_n > 0) {
      const pct = Math.round(((s.draft_n_accepted || 0) / s.draft_n) * 100);
      parts.push(`MTP ${pct}% (${s.draft_n_accepted || 0}/${s.draft_n})`);
    }
    return parts.join(" · ");
  }

  function renderHistory(session) {
    const msgs = session?.messages || [];
    if (!msgs.length) {
      renderEmptyState();
      return;
    }
    messagesEl.innerHTML = "";
    const toolMap = new Map();
    for (let i = 0; i < msgs.length; i++) {
      const m = msgs[i];
      if (m.role === "user") {
        appendUserBubble(typeof m.content === "string" ? m.content : JSON.stringify(m.content));
      } else if (m.role === "assistant") {
        const group = createAssistantGroup();
        if (m.content) {
          const head = document.createElement("div");
          head.className = "assistant-head";
          head.textContent = "◆ foxilane";
          const body = document.createElement("div");
          body.className = "assistant-body";
          body.innerHTML = renderMarkdown(m.content);
          bindCopyButtons(body);
          group.appendChild(head);
          group.appendChild(body);
        }
        if (Array.isArray(m.tool_calls)) {
          for (const tc of m.tool_calls) {
            const fn = tc.function || {};
            const card = document.createElement("details");
            card.className = "tool-card";
            card.innerHTML = `
              <summary>
                <span class="tool-name">${esc(fn.name || "tool")}</span>
                <span class="tool-preview">${esc(String(fn.arguments || "").slice(0, 120))}</span>
                <span class="tool-badge ok">done</span>
              </summary>
              <pre class="tool-output"></pre>
            `;
            group.appendChild(card);
            if (tc.id) toolMap.set(tc.id, card);
          }
        }
      } else if (m.role === "tool") {
        const card = toolMap.get(m.tool_call_id);
        const out = typeof m.content === "string" ? m.content : JSON.stringify(m.content);
        if (card) {
          const isErr = out.startsWith("Error:") || /\[exit code: [1-9]/.test(out);
          const badge = card.querySelector(".tool-badge");
          badge.className = `tool-badge ${isErr ? "err" : "ok"}`;
          badge.textContent = isErr ? "ERR" : "OK";
          card.querySelector(".tool-output").textContent = out;
        }
      }
    }
    scrollBottom();
  }

  function applyState(state, preserveMessages = false) {
    appState = state;
    verLabel.textContent = `v${state.version || "0.1.0"}`;
    renderBackend(state.backend);
    renderContext(state.context);
    renderSessions(state.sessions, state.session?.id);
    sessionTitle.textContent = state.session?.title || "New session";
    if (document.activeElement !== cwdInput) {
      cwdInput.value = state.runtime?.cwd || "";
    }
    effortSelect.value = state.runtime?.effort || "low";
    approvalSelect.value = state.runtime?.approval || "auto";
    if (!preserveMessages) {
      renderHistory(state.session);
    }
  }

  async function refreshStateQuietly() {
    if (activeAbort) return;
    try {
      const st = await api("/api/state");
      applyState(st, true);
    } catch {
      /* ignore transient poll error */
    }
  }

  function appendNote(text, kind = "info") {
    const div = document.createElement("div");
    div.className = `sys-note ${kind === "warn" ? "warn" : kind === "error" ? "err" : ""}`;
    div.textContent = text;
    messagesEl.appendChild(div);
    scrollBottom();
  }

  async function sendMessage(text) {
    const prompt = String(text || "").trim();
    if (!prompt || activeAbort) return;
    showBanner("");
    promptInput.value = "";
    promptInput.style.height = "auto";
    appendUserBubble(prompt);
    const group = createAssistantGroup();

    let waitEl = document.createElement("div");
    waitEl.className = "waiting-line";
    const waitStarted = Date.now();
    waitEl.innerHTML = `<span class="spinner"></span><span>Waiting for Qwen4… 0.0s</span>`;
    group.appendChild(waitEl);
    scrollBottom();

    clearInterval(waitTimer);
    waitTimer = setInterval(() => {
      if (!waitEl) return;
      const s = ((Date.now() - waitStarted) / 1000).toFixed(1);
      waitEl.querySelector("span:last-child").textContent = `Waiting for Qwen4… ${s}s`;
    }, 100);

    function clearWait() {
      clearInterval(waitTimer);
      waitTimer = null;
      if (waitEl) {
        waitEl.remove();
        waitEl = null;
      }
    }

    let curThink = null;
    let thinkText = "";
    let curBody = null;
    let contentText = "";
    let toolQueue = [];
    let renderRaf = 0;
    let thinkDirty = false;
    let contentDirty = false;

    function flushStreamDom() {
      renderRaf = 0;
      if (thinkDirty && curThink) {
        thinkDirty = false;
        curThink.querySelector(".think-body").textContent = thinkText;
      }
      if (contentDirty && curBody) {
        contentDirty = false;
        curBody.innerHTML = renderMarkdown(contentText);
      }
      scrollBottom();
    }

    function scheduleStreamDom() {
      if (!renderRaf) renderRaf = requestAnimationFrame(flushStreamDom);
    }

    const controller = new AbortController();
    activeAbort = controller;
    setBusy(true);

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Foxilane-Token": token,
        },
        body: JSON.stringify({ prompt }),
        signal: controller.signal,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `HTTP ${res.status}`);
      }
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        let sep;
        while ((sep = buf.indexOf("\n\n")) !== -1) {
          const rawEv = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          let evName = "message";
          const dataLines = [];
          for (const line of rawEv.split("\n")) {
            if (line.startsWith("event:")) evName = line.slice(6).trim();
            else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
          }
          if (!dataLines.length) continue;
          let payload;
          try {
            payload = JSON.parse(dataLines.join("\n"));
          } catch {
            continue;
          }

          if (evName === "backend") {
            renderBackend(payload);
          } else if (evName === "notice") {
            clearWait();
            appendNote(payload.text, payload.kind);
          } else if (evName === "step_start") {
            curThink = null;
            thinkText = "";
            curBody = null;
            contentText = "";
          } else if (evName === "reasoning") {
            clearWait();
            if (!curThink) {
              curThink = document.createElement("details");
              curThink.className = "think-card";
              curThink.open = true;
              curThink.innerHTML = `<summary>Thinking</summary><div class="think-body"></div>`;
              group.appendChild(curThink);
            }
            thinkText += payload.text;
            thinkDirty = true;
            scheduleStreamDom();
          } else if (evName === "content") {
            clearWait();
            if (!curBody) {
              if (thinkDirty && curThink) {
                thinkDirty = false;
                curThink.querySelector(".think-body").textContent = thinkText;
              }
              if (curThink) curThink.open = false;
              const head = document.createElement("div");
              head.className = "assistant-head";
              head.textContent = "◆ foxilane";
              curBody = document.createElement("div");
              curBody.className = "assistant-body";
              group.appendChild(head);
              group.appendChild(curBody);
            }
            contentText += payload.text;
            contentDirty = true;
            scheduleStreamDom();
          } else if (evName === "tool_start") {
            if (renderRaf) {
              cancelAnimationFrame(renderRaf);
              flushStreamDom();
            }
            clearWait();
            const card = document.createElement("details");
            card.className = "tool-card";
            card.innerHTML = `
              <summary>
                <span class="tool-name">${esc(payload.name)}</span>
                <span class="tool-preview">${esc(payload.preview || "")}</span>
                <span class="tool-badge run">running</span>
              </summary>
              <pre class="tool-output">Running…</pre>
            `;
            group.appendChild(card);
            toolQueue.push(card);
            scrollBottom();
          } else if (evName === "tool_result") {
            clearWait();
            const card = toolQueue.shift();
            if (card) {
              const badge = card.querySelector(".tool-badge");
              badge.className = `tool-badge ${payload.ok ? "ok" : "err"}`;
              badge.textContent = payload.ok ? "OK" : "ERR";
              card.querySelector(".tool-output").textContent = payload.output || "(no output)";
            }
            scrollBottom();
          } else if (evName === "approval_request") {
            clearWait();
            const box = document.createElement("div");
            box.className = "approval-card";
            box.innerHTML = `
              <div>Allow <code>${esc(payload.name)}</code> (${esc(payload.preview)})?</div>
              <div class="approval-btns">
                <button class="mini-btn primary" type="button" data-allow="1">Allow</button>
                <button class="mini-btn danger" type="button" data-allow="0">Deny</button>
              </div>
            `;
            box.querySelectorAll("button").forEach((btn) => {
              btn.addEventListener("click", async () => {
                const allow = btn.dataset.allow === "1";
                box.querySelectorAll("button").forEach((b) => (b.disabled = true));
                await api("/api/approval", { method: "POST", body: { id: payload.id, allow } }).catch(() => {});
                box.innerHTML = `<div>${allow ? "✓ Allowed" : "✗ Denied"} <code>${esc(payload.name)}</code></div>`;
              });
            });
            group.appendChild(box);
            scrollBottom();
          } else if (evName === "step_end") {
            if (renderRaf) {
              cancelAnimationFrame(renderRaf);
              flushStreamDom();
            }
            const line = document.createElement("div");
            line.className = "stats-line";
            line.textContent = `step ${payload.step} · ${formatStats(payload)}`;
            group.appendChild(line);
            scrollBottom();
          } else if (evName === "cancelled") {
            clearWait();
            appendNote("Cancelled.", "warn");
            if (payload.state) applyState(payload.state, true);
          } else if (evName === "error") {
            clearWait();
            appendNote(payload.message || "Error", "error");
            if (payload.state) applyState(payload.state, true);
          } else if (evName === "done") {
            clearWait();
            if (payload.state) applyState(payload.state, true);
          }
        }
      }
    } catch (err) {
      clearWait();
      if (err.name === "AbortError") {
        appendNote("Cancelled.", "warn");
      } else {
        appendNote(err.message || "Request failed", "error");
      }
    } finally {
      if (renderRaf) {
        cancelAnimationFrame(renderRaf);
        flushStreamDom();
      }
      clearWait();
      activeAbort = null;
      setBusy(false);
      refreshStateQuietly();
    }
  }

  // Events
  el("composerForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(promptInput.value);
  });

  promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(promptInput.value);
    }
  });

  promptInput.addEventListener("input", () => {
    if (resizeRaf) return;
    resizeRaf = requestAnimationFrame(() => {
      resizeRaf = 0;
      promptInput.style.height = "auto";
      promptInput.style.height = `${Math.min(180, promptInput.scrollHeight)}px`;
    });
  });

  stopBtn.addEventListener("click", async () => {
    await api("/api/cancel", { method: "POST", body: {} }).catch(() => {});
    if (activeAbort) activeAbort.abort();
  });

  el("newChatBtn").addEventListener("click", async () => {
    try {
      const st = await api("/api/sessions", { method: "POST", body: { cwd: cwdInput.value } });
      applyState(st);
      sidebar.classList.remove("open");
      backdrop.hidden = true;
      promptInput.focus();
    } catch (err) {
      showBanner(err.message);
    }
  });

  backendToggleBtn.addEventListener("click", async () => {
    try {
      const running = appState?.backend?.running || appState?.backend?.starting;
      if (running) {
        const res = await api("/api/backend/stop", { method: "POST", body: {} });
        showToast(res.message || "Model unloaded");
      } else {
        await api("/api/backend/start", { method: "POST", body: {} });
        showToast("Loading Qwen4-35B-A3B…");
      }
      refreshStateQuietly();
    } catch (err) {
      showBanner(err.message);
    }
  });

  el("compactBtn").addEventListener("click", async () => {
    try {
      const res = await api("/api/compact", { method: "POST", body: {} });
      applyState(res.state, true);
      const c = res.compaction;
      showToast(c.changed ? `Compacted ${c.dropped} message(s)` : "Nothing to compact");
    } catch (err) {
      showBanner(err.message);
    }
  });

  effortSelect.addEventListener("change", async () => {
    try {
      const st = await api("/api/settings", { method: "POST", body: { effort: effortSelect.value } });
      applyState(st, true);
      showToast(`Effort: ${effortSelect.value}`);
    } catch (err) {
      showBanner(err.message);
    }
  });

  approvalSelect.addEventListener("change", async () => {
    try {
      const st = await api("/api/settings", { method: "POST", body: { approval: approvalSelect.value } });
      applyState(st, true);
      showToast(`Approval: ${approvalSelect.value}`);
    } catch (err) {
      showBanner(err.message);
    }
  });

  el("cwdForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const st = await api("/api/settings", { method: "POST", body: { cwd: cwdInput.value } });
      applyState(st, true);
      showToast("Working directory updated");
    } catch (err) {
      showBanner(err.message);
    }
  });

  cwdInput.addEventListener("blur", async () => {
    if (!appState || cwdInput.value === appState.runtime?.cwd) return;
    try {
      const st = await api("/api/settings", { method: "POST", body: { cwd: cwdInput.value } });
      applyState(st, true);
    } catch (err) {
      showBanner(err.message);
      cwdInput.value = appState.runtime?.cwd || "";
    }
  });

  const toggleSidebarBtn = el("toggleSidebarBtn");
  const isMobile = () => window.matchMedia("(max-width: 820px)").matches;
  try {
    if (localStorage.getItem("foxilane.sidebarCollapsed") === "1" && !isMobile()) {
      appShell.classList.add("sidebar-collapsed");
    }
  } catch { /* ignore */ }
  toggleSidebarBtn.addEventListener("click", () => {
    if (isMobile()) {
      const open = !sidebar.classList.contains("open");
      sidebar.classList.toggle("open", open);
      backdrop.hidden = !open;
    } else {
      const collapsed = appShell.classList.toggle("sidebar-collapsed");
      try { localStorage.setItem("foxilane.sidebarCollapsed", collapsed ? "1" : "0"); } catch { /* ignore */ }
    }
  });
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refreshStateQuietly();
  });
  el("closeSidebarBtn").addEventListener("click", () => {
    sidebar.classList.remove("open");
    backdrop.hidden = true;
  });
  backdrop.addEventListener("click", () => {
    sidebar.classList.remove("open");
    backdrop.hidden = true;
  });

  // Model picker
  function renderModelList() {
    const q = (modelSearch.value || "").trim().toLowerCase();
    const filtered = discoveredModels.filter(
      (m) =>
        !q ||
        (m.label || "").toLowerCase().includes(q) ||
        (m.name || "").toLowerCase().includes(q) ||
        (m.repo || "").toLowerCase().includes(q) ||
        (m.path || "").toLowerCase().includes(q)
    );
    if (!filtered.length) {
      modelList.innerHTML = '<div class="si-meta" style="padding:14px;text-align:center">No matching local .gguf models found. Enter a custom path below.</div>';
      return;
    }
    modelList.innerHTML = "";
    for (const m of filtered) {
      const row = document.createElement("label");
      const checked = !customModelInput.value.trim() && m.path === selectedModelPath;
      row.className = `model-opt${checked ? " selected" : ""}`;
      const tight = totalRamGib > 0 && m.size_gib > totalRamGib * 0.78;
      const badges = [`<span class="mo-badge">${Number(m.size_gib || 0).toFixed(2)} GiB</span>`];
      if (m.shards > 1) badges.push(`<span class="mo-badge">${m.shards} parts</span>`);
      if (m.supports_mtp) badges.push(`<span class="mo-badge mtp">MTP</span>`);
      if (tight) badges.push(`<span class="mo-badge tight">tight RAM</span>`);
      if (m.active) badges.push(`<span class="mo-badge active">active</span>`);
      row.innerHTML = `
        <input type="radio" name="modelChoice" value="${esc(m.path)}" ${checked ? "checked" : ""} />
        <div class="mo-main">
          <div class="mo-title">${esc(m.label || m.name)}</div>
          <div class="mo-path">${esc(m.path)}</div>
        </div>
        <div class="mo-badges">${badges.join("")}</div>
      `;
      row.querySelector("input").addEventListener("change", () => {
        selectedModelPath = m.path;
        customModelInput.value = "";
        renderModelList();
      });
      modelList.appendChild(row);
    }
  }

  async function openModelModal(isFirstLaunch = false) {
    modelModalSub.textContent = isFirstLaunch
      ? "First launch — pick which local GGUF model to run Foxilane with."
      : "Switch the active GGUF model. Running backends reload with your new choice.";
    modelSearch.value = "";
    customModelInput.value = "";
    specTypeSelect.value = "auto";
    modelList.innerHTML = '<div class="si-meta" style="padding:14px">Scanning local models…</div>';
    modelModal.hidden = false;
    try {
      const data = await api("/api/models");
      discoveredModels = data.models || [];
      totalRamGib = Number(data.total_ram_gib || 0);
      selectedModelPath = data.current_model || (discoveredModels[0]?.path || "");
      renderModelList();
    } catch (err) {
      modelList.innerHTML = `<div class="bc-error" style="padding:14px">${esc(err.message)}</div>`;
    }
  }

  function closeModelModal() {
    modelModal.hidden = true;
  }

  async function commitModelSelection(loadNow) {
    const chosen = customModelInput.value.trim() || selectedModelPath;
    if (!chosen) {
      showToast("Pick a model or enter a path");
      return;
    }
    try {
      const res = await api("/api/models/select", {
        method: "POST",
        body: {
          model: chosen,
          spec_type: specTypeSelect.value || "auto",
          persist: persistModelCheck.checked,
          load: Boolean(loadNow),
        },
      });
      closeModelModal();
      applyState(res.state, true);
      showToast(
        loadNow
          ? `Loading ${res.selected?.name || "model"}…`
          : `Selected ${res.selected?.name || "model"}`
      );
    } catch (err) {
      showBanner(err.message);
    }
  }

  el("switchModelBtn").addEventListener("click", () => openModelModal(false));
  el("closeModelModalBtn").addEventListener("click", closeModelModal);
  el("cancelModelBtn").addEventListener("click", closeModelModal);
  el("useModelBtn").addEventListener("click", () => commitModelSelection(false));
  el("useLoadModelBtn").addEventListener("click", () => commitModelSelection(true));
  modelSearch.addEventListener("input", renderModelList);
  customModelInput.addEventListener("input", renderModelList);
  modelModal.addEventListener("click", (e) => {
    if (e.target === modelModal) closeModelModal();
  });

  // Boot
  api("/api/state")
    .then((st) => {
      applyState(st);
      if (!firstLaunchPrompted && st.backend && !st.backend.config_exists && st.backend.state === "offline") {
        firstLaunchPrompted = true;
        openModelModal(true);
      }
    })
    .catch((err) => showBanner(`Failed to connect to Foxilane server: ${err.message}`));
})();
