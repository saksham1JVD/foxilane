(() => {
  const esc = (s) =>
    s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  const TERM_VIEWS = {
    agent: [
      `<span class="t-dim">╭─</span> <span class="t-bcyan">◆ foxilane</span> <span class="t-dim">v0.1.0 ─────────────────────────────────</span> <span class="t-green">● ready</span> <span class="t-dim">─╮</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">model  </span> qwen4 · wolle-one-checkpoint-Q3_K_XL.gguf             <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">session</span> 20261227-015155-8b9a                                  <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">cwd    </span> ~/project/inventory                                   <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">runtime</span> effort=<span class="t-dim">off</span>  approval=<span class="t-green">auto</span>  ctx=<span class="t-cyan">32k</span>                    <span class="t-dim">│</span>`,
      `<span class="t-dim">╰───────────────────────────────────────────────────────────────╯</span>`,
      `<span class="t-dim">  Type /help for commands · /exit or Ctrl+C×2 to quit &amp; unload</span>`,
      ``,
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>Fix inventory.py so all unit tests pass and summarize.`,
      `  <span class="t-cyan">▸</span> <span class="t-bcyan">read_file</span>  <span class="t-dim">inventory.py</span>`,
      `    <span class="t-green">✓ OK </span>  <span class="t-dim">1: class Inventory: ...</span>`,
      `  <span class="t-cyan">▸</span> <span class="t-bcyan">read_file</span>  <span class="t-dim">test_inventory.py</span>`,
      `    <span class="t-green">✓ OK </span>  <span class="t-dim">1: import unittest ...</span>`,
      `<span class="t-dim">  ─ step 1 · 1m01s · 69 tok · 5.2 tok/s · prompt 1375 · MTP 94%</span>`,
      `  <span class="t-cyan">▸</span> <span class="t-bcyan">edit_file</span>  <span class="t-dim">inventory.py</span>`,
      `    <span class="t-green">✓ OK </span>  <span class="t-dim">Edited inventory.py: replaced 1 occurrence</span>`,
      `<span class="t-dim">  ─ step 2 · 1m41s · 313 tok · 4.4 tok/s · cache 1444 · MTP 86%</span>`,
      `  <span class="t-cyan">▸</span> <span class="t-bcyan">run_shell</span>  <span class="t-dim">python3 -m unittest -v</span>`,
      `    <span class="t-green">✓ OK </span>  <span class="t-dim">Ran 3 tests in 0.001s — OK</span>`,
      `<span class="t-dim">  ─ step 3 · 13.1s · 44 tok · 4.7 tok/s · cache 2458 · MTP 93%</span>`,
      ``,
      `  <span class="t-bcyan">◆ foxilane</span>`,
      `  Fixed the weighted average price in <span class="t-cyan">add_item</span> and replaced`,
      `  <span class="t-cyan">+ 0.004</span> with <span class="t-cyan">+ 1e-9</span> in <span class="t-cyan">total_value</span>. All 3/3 tests pass.`,
      `<span class="t-dim">  ─ step 4 · 1m09s · 261 tok · 4.5 tok/s · cache 2532 · MTP 75%</span>`,
    ],
    help: [
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>/help`,
      `<span class="t-bold">Commands:</span>`,
      ``,
      `  <span class="t-dim">Session</span>`,
      `    <span class="t-bcyan">/new [title]</span>         Start a new session in this directory`,
      `    <span class="t-bcyan">/resume &lt;id|latest&gt;</span>  Switch to another saved session`,
      `    <span class="t-bcyan">/sessions</span>            List recent sessions`,
      `    <span class="t-bcyan">/title &lt;text&gt;</span>        Rename this session`,
      `    <span class="t-bcyan">/compact [tokens]</span>    Compact history to target tokens`,
      ``,
      `  <span class="t-dim">Runtime</span>`,
      `    <span class="t-bcyan">/effort [level]</span>      Show or set reasoning (off|low|high|xhigh)`,
      `    <span class="t-bcyan">/approval [mode]</span>     Show or set approvals (auto|ask|never)`,
      `    <span class="t-bcyan">/verbose [on|off]</span>    Toggle full tool output`,
      `    <span class="t-bcyan">/tools</span>               List tools and approval policies`,
      `    <span class="t-bcyan">/status</span>              Show session, context and backend status`,
      ``,
      `  <span class="t-dim">Control</span>`,
      `    <span class="t-bcyan">/help</span>                Show this help`,
      `    <span class="t-bcyan">/exit, /quit</span>         Leave the REPL and unload the model`,
      ``,
      `  <span class="t-dim">Anything else is sent to the agent as a prompt.</span>`,
    ],
    status: [
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>/status`,
      `<span class="t-dim">╭─</span> <span class="t-bcyan">◆ Status</span> <span class="t-dim">────────────────────────────────────────────────────╮</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Session:    </span> 20261227-015155-8b9a  "fix inventory tests"      <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Working dir:</span> ~/project/inventory                              <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Context:    </span> <span class="t-cyan">████</span><span class="t-dim">░░░░░░░░░░</span> 26%  ~8,629 / 32,768 (max 4,096)  <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Messages:   </span> 11  compactions=0  note_chars=0                  <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Stats:      </span> calls=4 tools=4 in=8,629 out=687 cache=6,434     <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Runtime:    </span> effort=off approval=auto verbose=False           <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Backend:    </span> <span class="t-green">●</span> running &amp; healthy at http://127.0.0.1:18080    <span class="t-dim">│</span>`,
      `<span class="t-dim">│</span> <span class="t-dim">Store:      </span> ~/.local/share/foxilane/sessions                 <span class="t-dim">│</span>`,
      `<span class="t-dim">╰───────────────────────────────────────────────────────────────╯</span>`,
      ``,
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>/exit`,
      `<span class="t-dim">  › Unloading model from RAM...</span>`,
      `<span class="t-dim">  › Session 20261227-015155-8b9a saved · model unloaded</span>`,
    ],
    tools: [
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>/tools`,
      `  <span class="t-bcyan">run_shell  </span> <span class="t-green">allow</span>  Run a bash command in the working directory`,
      `  <span class="t-bcyan">read_file  </span> <span class="t-green">allow</span>  Read a text file with line numbers`,
      `  <span class="t-bcyan">write_file </span> <span class="t-green">allow</span>  Create or overwrite a file with exact text`,
      `  <span class="t-bcyan">edit_file  </span> <span class="t-green">allow</span>  Replace an exact string in a file`,
      `  <span class="t-bcyan">find_files </span> <span class="t-green">allow</span>  Find files and directories by glob pattern`,
      `  <span class="t-bcyan">grep       </span> <span class="t-green">allow</span>  Search file contents with a regex`,
      `  <span class="t-bcyan">web_fetch  </span> <span class="t-green">allow</span>  Fetch an http(s) URL and return its text`,
      ``,
      `<span class="t-bcyan">foxilane</span><span class="t-dim"> › </span>/approval ask`,
      `<span class="t-green">✓</span> approval set to ask for this session`,
      `  <span class="t-yellow">?</span> Allow <span class="t-bold">write_file</span> <span class="t-dim">(inventory.py (412 chars))</span>? <span class="t-dim">[y/N]</span>`,
    ],
  };

  const termBody = document.getElementById("termBody");
  const termTabs = document.querySelectorAll(".term-tab");
  const replayBtn = document.getElementById("replayBtn");
  let activeTerm = "agent";
  let replayTimer = null;

  function stopReplay() {
    if (replayTimer) {
      clearInterval(replayTimer);
      replayTimer = null;
    }
  }

  function renderTerm(view, animate = false) {
    stopReplay();
    const lines = TERM_VIEWS[view] || TERM_VIEWS.agent;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (!animate || reduced) {
      termBody.innerHTML = lines.join("\n");
      return;
    }
    let idx = 0;
    termBody.innerHTML = "";
    const step = () => {
      idx += 1;
      termBody.innerHTML = lines.slice(0, idx).join("\n");
      if (idx >= lines.length) stopReplay();
    };
    step();
    replayTimer = setInterval(step, 90);
  }

  termTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      activeTerm = tab.dataset.term;
      termTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", String(on));
      });
      renderTerm(activeTerm, activeTerm === "agent");
    });
  });

  replayBtn.addEventListener("click", () => renderTerm(activeTerm, true));
  renderTerm("agent", false);

  // Benchmarks (100% real data from PERFORMANCE.md)
  const benchPanel = document.getElementById("benchPanel");
  const benchMeta = document.getElementById("benchMeta");
  const benchTabs = document.querySelectorAll(".seg-tab");

  function renderBench(key) {
    if (key === "mtp") {
      benchMeta.textContent = "Live server A/B (Long run, pre-serialization) · draft-mtp / n=2 vs none";
      const rows = [
        { name: "count", sub: "110 tok · 100% accept", mtp: 9.92, base: 2.98 },
        { name: "code", sub: "80/160 tok · 79% accept", mtp: 6.42, base: 5.51 },
        { name: "explain", sub: "80/160 tok · 52% accept", mtp: 6.29, base: 2.87 },
        { name: "toolcall", sub: "27 tok · 80% accept", mtp: 6.37, base: 2.65 },
      ];
      const maxVal = 10.5;
      benchPanel.innerHTML = `
        <div class="chart-legend">
          <span class="legend-item"><span class="swatch sw-ember"></span>draft-mtp / n=2 (default)</span>
          <span class="legend-item"><span class="swatch sw-muted"></span>Speculative decoding off</span>
        </div>
        <div class="bar-rows">
          ${rows
            .map(
              (r) => `
            <div class="bar-row">
              <div class="bar-label"><strong>${esc(r.name)}</strong><span>${esc(r.sub)}</span></div>
              <div class="bar-tracks">
                <div class="bar-track"><div class="bar-fill ember" style="width:${(r.mtp / maxVal) * 100}%"></div></div>
                <div class="bar-track"><div class="bar-fill muted" style="width:${(r.base / maxVal) * 100}%"></div></div>
              </div>
              <div class="bar-nums">
                <div class="hi">${r.mtp.toFixed(2)} t/s</div>
                <div class="lo">${r.base.toFixed(2)} t/s</div>
              </div>
            </div>`
            )
            .join("")}
        </div>
      `;
      return;
    }

    if (key === "task") {
      benchMeta.textContent = "Session 20261227-015155-8b9a · total 4m06s · 3/3 unittest passed";
      const rows = [
        { name: "Step 1", sub: "read_file ×2 · 1m01s", newTok: 1375, cached: 0, meta: "MTP 94%" },
        { name: "Step 2", sub: "edit_file · 1m41s", newTok: 702, cached: 1444, meta: "MTP 86%" },
        { name: "Step 3", sub: "run_shell · 13.1s", newTok: 31, cached: 2458, meta: "MTP 93%" },
        { name: "Step 4", sub: "summary · 1m09s", newTok: 87, cached: 2532, meta: "MTP 75%" },
      ];
      const maxPrompt = 2700;
      benchPanel.innerHTML = `
        <div class="chart-legend">
          <span class="legend-item"><span class="swatch sw-cyan"></span>Cached KV prompt tokens</span>
          <span class="legend-item"><span class="swatch sw-ember"></span>Freshly prefilled tokens</span>
        </div>
        <div class="bar-rows">
          ${rows
            .map(
              (r) => `
            <div class="bar-row">
              <div class="bar-label"><strong>${esc(r.name)}</strong><span>${esc(r.sub)}</span></div>
              <div class="bar-tracks">
                <div class="bar-track" style="display:flex;gap:2px;">
                  <div class="bar-fill cyan" style="width:${(r.cached / maxPrompt) * 100}%"></div>
                  <div class="bar-fill ember" style="width:${(r.newTok / maxPrompt) * 100}%"></div>
                </div>
              </div>
              <div class="bar-nums">
                <div class="hi">${r.cached + r.newTok} tok</div>
                <div class="lo">${esc(r.meta)}</div>
              </div>
            </div>`
            )
            .join("")}
        </div>
      `;
      return;
    }

    benchMeta.textContent = "Kernel journal i915 20 s watchdog observations · Arc iGPU (ANV)";
    benchPanel.innerHTML = `
      <div class="data-table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Backend Config</th>
              <th>Outcome</th>
              <th>Fence Expirations</th>
              <th>Notes</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td><code>b=2048, ub=1024</code> async</td>
              <td><span class="badge badge-bad">GPU hung</span></td>
              <td>Reset</td>
              <td>Failed during prefill benchmark</td>
            </tr>
            <tr>
              <td><code>b=1024, ub=512</code> async</td>
              <td><span class="badge badge-warn">Reset</span></td>
              <td>7 + 6</td>
              <td>Hung on 1356-tok live prompt</td>
            </tr>
            <tr>
              <td><code>b=512, ub=256</code> DISABLE_ASYNC=1</td>
              <td><span class="badge badge-ok">Stable</span></td>
              <td>0</td>
              <td>Prefill dropped to 12.3 tok/s</td>
            </tr>
            <tr class="is-default">
              <td><strong><code>b=1024, ub=512</code> SERIALIZE=1</strong></td>
              <td><span class="badge badge-ok">Default</span></td>
              <td><strong>0</strong></td>
              <td>Prefill 28.4 tok/s · 0 resets in 12m</td>
            </tr>
          </tbody>
        </table>
      </div>
    `;
  }

  benchTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      benchTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", String(on));
      });
      renderBench(tab.dataset.bench);
    });
  });
  renderBench("mtp");

  // Quick start tabs
  const QS_SNIPPETS = {
    install: [
      `git clone https://github.com/saksham1JVD/foxilane.git`,
      `cd foxilane`,
      ``,
      `# link the launcher onto your PATH (zero pip installs needed)`,
      `ln -s "$PWD/bin/foxilane" ~/.local/bin/foxilane`,
      ``,
      `# verify binary, model, RAM, Vulkan device and config`,
      `foxilane doctor`,
    ].join("\n"),
    chat: [
      `# start interactive REPL (owned child; unloads on exit/crash/kill -9)`,
      `foxilane`,
      ``,
      `# launch local browser chat UI at http://127.0.0.1:4173`,
      `foxilane web`,
      ``,
      `# discover, pick, or switch local GGUF models`,
      `foxilane models`,
      `foxilane -m <model-name-or-path>`,
      ``,
      `# one-shot prompt (auto-unloads when done)`,
      `foxilane run "Summarize the repo layout and run tests"`,
      ``,
      `# resume last session for this directory with approvals`,
      `foxilane run -c --approval ask "Add a test for edge cases"`,
    ].join("\n"),
    backend: [
      `foxilane server             # foreground server (Ctrl+C unloads RAM)`,
      `foxilane backend start      # detached server (clients auto-attach)`,
      `foxilane backend status     # check PID, mode, health & Vulkan status`,
      `foxilane backend logs -n 80 # inspect llama-server output`,
      `foxilane backend restart    # reload model or apply config edits`,
      `foxilane backend stop       # unload the model and free RAM`,
    ].join("\n"),
    diag: [
      `foxilane status --json`,
      `foxilane config init        # write ~/.config/foxilane/config.toml`,
      `foxilane config edit        # open in $EDITOR and validate`,
      `foxilane sessions list`,
      `foxilane bench --runs 2`,
      `python3 -m unittest discover -s tests -v`,
    ].join("\n"),
  };

  const qsCode = document.getElementById("qsCode");
  const qsTabs = document.querySelectorAll(".qs-tab");
  const qsCopyBtn = document.getElementById("qsCopyBtn");

  function renderQs(key) {
    qsCode.textContent = QS_SNIPPETS[key] || QS_SNIPPETS.install;
  }

  qsTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      qsTabs.forEach((t) => {
        const on = t === tab;
        t.classList.toggle("active", on);
        t.setAttribute("aria-selected", String(on));
      });
      renderQs(tab.dataset.qs);
    });
  });
  renderQs("install");

  // Toast & clipboard
  const toast = document.getElementById("toast");
  let toastTimer = null;

  function showToast(msg) {
    toast.textContent = msg;
    toast.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove("show"), 1800);
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    showToast("Copied to clipboard");
  }

  qsCopyBtn.addEventListener("click", () => copyText(qsCode.textContent));
  document.querySelectorAll("[data-copy]").forEach((el) => {
    el.addEventListener("click", () => copyText(el.dataset.copy));
  });

  // Collapsible docs sidebar (desktop collapse + mobile drawer)
  const siteLayout = document.getElementById("siteLayout");
  const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
  const sidebarCloseBtn = document.getElementById("sidebarCloseBtn");
  const sidebarBackdrop = document.getElementById("sidebarBackdrop");
  const sidebarLinks = Array.from(document.querySelectorAll(".doc-sb-link[data-section]"));
  const mobileQuery = window.matchMedia("(max-width: 980px)");
  const SIDEBAR_KEY = "foxilane.docsSidebarCollapsed";

  const readCollapsedPref = () => {
    try {
      return localStorage.getItem(SIDEBAR_KEY) === "1";
    } catch {
      return false;
    }
  };
  const saveCollapsedPref = (collapsed) => {
    try {
      localStorage.setItem(SIDEBAR_KEY, collapsed ? "1" : "0");
    } catch {
      // ignore storage failures
    }
  };
  const syncSidebarAria = () => {
    if (!siteLayout || !sidebarToggleBtn) return;
    const expanded = mobileQuery.matches
      ? siteLayout.classList.contains("sidebar-open")
      : !siteLayout.classList.contains("sidebar-collapsed");
    sidebarToggleBtn.setAttribute("aria-expanded", String(expanded));
  };
  const closeMobileSidebar = () => {
    if (!siteLayout) return;
    siteLayout.classList.remove("sidebar-open");
    syncSidebarAria();
  };
  const toggleSidebar = () => {
    if (!siteLayout) return;
    if (mobileQuery.matches) {
      siteLayout.classList.toggle("sidebar-open");
    } else {
      const collapsed = siteLayout.classList.toggle("sidebar-collapsed");
      saveCollapsedPref(collapsed);
    }
    syncSidebarAria();
  };

  if (siteLayout && readCollapsedPref()) {
    siteLayout.classList.add("sidebar-collapsed");
  }
  syncSidebarAria();
  if (sidebarToggleBtn) sidebarToggleBtn.addEventListener("click", toggleSidebar);
  if (sidebarCloseBtn) sidebarCloseBtn.addEventListener("click", toggleSidebar);
  if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeMobileSidebar);
  mobileQuery.addEventListener?.("change", () => {
    closeMobileSidebar();
    syncSidebarAria();
  });
  sidebarLinks.forEach((link) => {
    link.addEventListener("click", () => {
      if (mobileQuery.matches) closeMobileSidebar();
    });
  });

  // Scroll-spy for sidebar section links
  const sectionIds = sidebarLinks.map((a) => a.dataset.section).filter(Boolean);
  const sectionEls = sectionIds
    .map((id) => document.getElementById(id))
    .filter(Boolean);
  let spyRaf = 0;
  const updateActiveSection = () => {
    spyRaf = 0;
    let current = "top";
    const y = window.scrollY + 140;
    for (const el of sectionEls) {
      if (el.id === "top") continue;
      if (el.getBoundingClientRect().top + window.scrollY <= y) {
        current = el.id;
      }
    }
    for (const link of sidebarLinks) {
      const on = link.dataset.section === current;
      link.classList.toggle("active", on);
      if (on) link.setAttribute("aria-current", "location");
      else link.removeAttribute("aria-current");
    }
  };
  const scheduleSpy = () => {
    if (!spyRaf) spyRaf = requestAnimationFrame(updateActiveSection);
  };
  updateActiveSection();
  window.addEventListener("scroll", scheduleSpy, { passive: true });
  window.addEventListener("hashchange", scheduleSpy);

  // Scroll reveal (progressive enhancement so sections can never stay hidden)
  document.documentElement.classList.add("js-reveal");
  const reveals = Array.from(document.querySelectorAll(".reveal"));
  const showVisibleOrAbove = () => {
    const fold = window.innerHeight + 80;
    for (const el of reveals) {
      if (el.getBoundingClientRect().top <= fold) {
        el.classList.add("visible");
      }
    }
  };
  showVisibleOrAbove();
  const io = new IntersectionObserver(
    (entries) => {
      for (const e of entries) {
        if (e.isIntersecting) {
          e.target.classList.add("visible");
          io.unobserve(e.target);
        }
      }
    },
    { threshold: 0.05 }
  );
  reveals.forEach((el) => {
    if (!el.classList.contains("visible")) io.observe(el);
  });
  window.addEventListener("scroll", showVisibleOrAbove, { passive: true });
  window.addEventListener("hashchange", () => setTimeout(showVisibleOrAbove, 80));
  setTimeout(() => reveals.forEach((el) => el.classList.add("visible")), 2500);
})();
