/* "What's new" dialog: after an upgrade, shows the release notes since the version this
   browser last saw (once), from a changelog.json bundled at release time.
   <script src="whats-new.js" data-src="changelog.json" data-key="app.seenVersion" defer></script>
   Any element with [data-whats-new] opens it; window.WhatsNew.open() does too. */
(function () {
  "use strict";
  var me = document.currentScript || {};
  var SRC = (me.dataset && me.dataset.src) || "changelog.json";
  var KEY = (me.dataset && me.dataset.key) || "whatsNew.seenVersion";
  // data-css="whats-new.css": load the styles from a file (for pages whose Content Security
  // Policy blocks inline styles); otherwise they are injected
  var CSS_FILE = me.dataset && me.dataset.css;
  var data = null, dlg = null;

  function vkey(v) { return String(v || "").replace(/^v/, "").split("-")[0].split(".").map(function (n) { return parseInt(n, 10) || 0; }); }
  function older(a, b) { var x = vkey(a), y = vkey(b); for (var i = 0; i < 3; i++) if ((x[i] || 0) !== (y[i] || 0)) return (x[i] || 0) < (y[i] || 0); return false; }
  // Changelog fields are data, not markup. Keep all links on GitHub and only
  // accept an owner/repository slug, not an arbitrary URL or path.
  function repository(value) {
    return typeof value === "string" && /^[A-Za-z0-9-]+\/[A-Za-z0-9_.-]+$/.test(value) &&
      !/\/(?:\.|\.\.)$/.test(value) ? value : "";
  }
  function element(tag, cls, text) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text != null) el.textContent = String(text);
    return el;
  }
  function link(path, text) {
    var a = element("a", "", text);
    a.href = "https://github.com/" + path;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  }
  function item(text, repo) {
    var li = element("li"), value = String(text == null ? "" : text);
    if (!repo) { li.textContent = value; return li; }
    var pattern = /\(#(\d+)\)/g, match, end = 0;
    while ((match = pattern.exec(value)) !== null) {
      li.append(value.slice(end, match.index) + "(", link(repo + "/pull/" + match[1], "#" + match[1]), ")");
      end = pattern.lastIndex;
    }
    li.append(value.slice(end));
    return li;
  }
  var WN_CSS =
      "#wn-dlg{position:fixed;inset:0;margin:auto;height:fit-content;box-sizing:border-box;color-scheme:light dark;width:min(640px,calc(100vw - 24px));max-height:80vh;padding:18px 20px;border:1px solid var(--wn-line,#8884);border-radius:12px;background:var(--wn-bg,Canvas);color:var(--wn-text,CanvasText);font:14px/1.5 system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;box-shadow:0 10px 40px #0005}" +
      "#wn-dlg::backdrop{background:#0006}#wn-dlg .wn-hd{display:flex;justify-content:space-between;align-items:center;gap:12px}" +
      "#wn-dlg .wn-hd b{font-size:16px}#wn-dlg button{font:inherit;cursor:pointer;border-radius:8px;border:1px solid var(--wn-line,#8884);padding:6px 14px;background:transparent;color:inherit}" +
      "#wn-dlg .wn-x{border:0;padding:2px 8px;opacity:.7}#wn-dlg .wn-ok{background:var(--wn-accent,#2563eb);border-color:transparent;color:#fff;font-weight:600}" +
      "#wn-dlg .wn-body{overflow:auto;max-height:60vh;margin:10px 0 14px;padding-right:6px}" +
      "#wn-dlg .wn-rel{border-left:3px solid var(--wn-accent,#2563eb);padding:2px 0 2px 12px;margin:0 0 16px}" +
      "#wn-dlg h3{margin:0;font-size:15px}#wn-dlg h3 span{font-weight:400;opacity:.65;margin-left:6px;font-size:13px}" +
      "#wn-dlg h4{margin:8px 0 2px;font-size:12px;text-transform:uppercase;letter-spacing:.04em;opacity:.65}#wn-dlg h4.wn-break{color:#dc2626;opacity:1}" +
      "#wn-dlg ul{margin:2px 0;padding-left:18px}#wn-dlg li{font-size:13px}#wn-dlg a{color:var(--wn-accent,#2563eb)}" +
      "#wn-dlg .wn-int,#wn-dlg .wn-none{font-size:12px;opacity:.65;margin-top:4px}#wn-dlg .wn-ft{display:flex;align-items:center;gap:12px}" + "#wn-dlg .wn-sp{flex:1}";
  function css() {
    if (document.getElementById("wn-style")) return;
    if (CSS_FILE) {
      var l = document.createElement("link"); l.id = "wn-style"; l.rel = "stylesheet"; l.href = CSS_FILE;
      document.head.appendChild(l); return;
    }
    var s = document.createElement("style"); s.id = "wn-style";
    s.textContent = WN_CSS;
    document.head.appendChild(s);
  }
  function show(since) {
    css();
    if (!dlg) {
      dlg = document.createElement("dialog"); dlg.id = "wn-dlg"; dlg.setAttribute("aria-labelledby", "wn-title");
      dlg.addEventListener("click", function (e) { if (e.target === dlg) dlg.close(); });
      document.body.appendChild(dlg);
    }
    var repo = repository(data && data.repository);
    var all = ((data && data.releases) || []).filter(function (r) { return !since || older(since, r.version); });
    // releases with only internal changes are listed in one line at the end
    var rels = all.filter(function (r) { return (r.sections || []).length; });
    var quiet = all.filter(function (r) { return !(r.sections || []).length; });
    if (!since) { rels = rels.slice(0, 5); quiet = []; }

    var heading = element("div", "wn-hd");
    var title = element("b", "", since ? "What's new since v" + String(since).replace(/^v/, "") : "What's new");
    title.id = "wn-title";
    var close = element("button", "wn-x", "✕");
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    heading.append(title, close);

    var body = element("div", "wn-body");
    rels.forEach(function (r) {
      var release = element("div", "wn-rel");
      var version = element("h3", "", "v" + r.version);
      if (r.date) version.append(element("span", "", r.date));
      release.append(version);
      (r.sections || []).forEach(function (s) {
        var list = element("ul");
        s.items.forEach(function (i) { list.append(item(i.text, repo)); });
        release.append(element("h4", s.type === "breaking" ? "wn-break" : "", s.title), list);
      });
      if (r.internal) release.append(element("div", "wn-int",
        "+ " + r.internal + " internal change" + (r.internal === 1 ? "" : "s") + " (build, tests, docs)"));
      body.append(release);
    });
    if (quiet.length) body.append(element("p", "wn-int", "Also " + quiet.map(function (r) { return "v" + r.version; }).join(", ") +
      ": internal changes only (build, tests, docs)."));
    if (!body.childNodes.length) body.append(element("p", "wn-none", data ? "No release notes yet." : "Release notes aren't included in this build."));

    var footer = element("div", "wn-ft");
    if (repo) footer.append(link(repo + "/releases", "All releases on GitHub"));
    var ok = element("button", "wn-ok", "Got it");
    ok.type = "button";
    footer.append(element("span", "wn-sp"), ok);
    close.onclick = ok.onclick = function () { dlg.close(); };
    dlg.replaceChildren(heading, body, footer);
    if (typeof dlg.showModal === "function") dlg.showModal(); else dlg.setAttribute("open", "");
  }
  function start() {
    fetch(SRC, { cache: "no-cache" }).then(function (r) { return r.ok ? r.json() : null; }).catch(function () { return null; }).then(function (d) {
      data = d && d.current ? d : null;
      if (!data) return;
      // triggers marked hidden stay out of sight until there are notes to show
      Array.prototype.forEach.call(document.querySelectorAll("[data-whats-new][hidden]"), function (el) { el.hidden = false; });
      var seen = null;
      try { seen = localStorage.getItem(KEY); localStorage.setItem(KEY, data.current); } catch (e) { return; }
      // first visit: nothing to compare with; after an upgrade: what changed since then
      // ...but only when something users would notice changed
      if (seen && older(seen, data.current) && (data.releases || []).some(function (r) {
        return older(seen, r.version) && (r.sections || []).length;
      })) show(seen);
    });
  }
  document.addEventListener("click", function (e) {
    var t = e.target && e.target.closest && e.target.closest("[data-whats-new]");
    if (t) { e.preventDefault(); show(null); }
  });
  // non-button triggers (e.g. a version badge with role="button") also open on Enter/Space
  document.addEventListener("keydown", function (e) {
    var t = e.target && e.target.closest && e.target.closest("[data-whats-new]");
    if (t && t.tagName !== "BUTTON" && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); show(null); }
  });
  window.WhatsNew = { open: function () { show(null); } };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
})();
