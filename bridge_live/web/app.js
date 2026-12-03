"use strict";
const $ = (id) => document.getElementById(id);
const show = (v, digits, unit) => (v === null || v === undefined ? "--" : v.toFixed(digits) + unit);
const signed = (v) => (v === null || v === undefined ? "--" : (Math.abs(v) < 0.05 ? "0.0" : (v > 0 ? "+" : "") + v.toFixed(1)) + "°");
const history = [];
let lastGood = 0;

// The headline completes the sentence "The bridge is ...". Other titles stand alone.
const SENTENCE = { "Behaving normally": "behaving normally", "Overloaded": "overloaded", "Near the load limit": "near its load limit", "Settling": "settling" };

function row(tag, parts) {
  const li = document.createElement(tag);
  for (const [name, text, cls] of parts) {
    const e = document.createElement(name);
    e.textContent = text;
    if (cls) e.className = cls;
    li.append(e);
  }
  return li;
}

function headline(title) {
  document.querySelector(".plain").hidden = !(title in SENTENCE);
  $("title").textContent = SENTENCE[title] || title;
}

function setText(id, text) {
  if ($(id).textContent !== text) $(id).textContent = text; // no repeat announcements by screen readers
}

function drawDeck(s) {
  const L = Math.min(Math.abs(s.row.tilt_l_deg || 0) / 4, 1.2);
  const R = Math.min(Math.abs(s.row.tilt_r_deg || 0) / 4, 1.2);
  const y = (u) => 110 + 130 * (L * (1 - u) + R * u) * 4 * u * (1 - u);
  let d = "";
  for (let i = 0; i <= 60; i++) d += (i ? "L" : "M") + (60 + (880 * i) / 60).toFixed(1) + " " + y(i / 60).toFixed(1);
  $("curve").setAttribute("d", d);
  for (const [id, u] of [["mpu_l", 0.25], ["mpu_r", 0.75]]) {
    const dot = $("dot-" + id);
    dot.setAttribute("cy", y(u).toFixed(1));
    dot.classList.toggle("off", !s.sensors.some((q) => q.id === id && q.status === "ok"));
  }
  const g = s.row.load_g;
  $("weight").toggleAttribute("hidden", !(g > 25));
  if (g > 25) {
    const size = 34 + Math.min(g / 2200, 1) * 50;
    const box = $("weightbox");
    box.setAttribute("width", size);
    box.setAttribute("height", size);
    box.setAttribute("x", 500 - size / 2);
    box.setAttribute("y", y(0.5) - size - 4);
  }
}

function drawChart() {
  const tilt = (h) => (h.tilt_l_deg === null || h.tilt_r_deg === null ? null : (Math.abs(h.tilt_l_deg) + Math.abs(h.tilt_r_deg)) / 2);
  const path = (get, floor) => {
    const top = Math.max(floor, ...history.map((h) => get(h) || 0)) * 1.1;
    let d = "", pen = "M";
    history.forEach((h, i) => {
      const v = get(h);
      if (v === null || v === undefined) { pen = "M"; return; } // a gap in the data stays a gap
      d += pen + (1000 - (history.length - 1 - i) * (1000 / 299)).toFixed(1) + " " + (310 - (300 * Math.max(v, 0)) / top).toFixed(1);
      pen = "L";
    });
    return d;
  };
  $("c-load").setAttribute("d", path((h) => h.load_g, 500));
  $("c-tilt").setAttribute("d", path(tilt, 1));
  const last = history[history.length - 1];
  if (last) {
    $("k-load").textContent = show(last.load_g, 0, " g");
    $("k-tilt").textContent = show(tilt(last), 1, "°");
  }
}

function drawVote(s) {
  const list = $("models");
  if (!s.verdict) {
    list.replaceChildren(row("li", [["span", s.trained ? "No vote this second: a reading is missing." : "No vote yet. The models still have to learn the healthy bridge."]]));
  } else {
    list.replaceChildren(...Object.values(s.verdict.models).map((m) => {
      const li = document.createElement("li");
      if (m.unusual) li.className = "odd";
      li.append(row("div", [["b", m.name], ["span", m.unusual ? "Unusual" : "Looks healthy"]]));
      li.firstChild.className = "line";
      const meter = document.createElement("div");
      meter.className = "meter";
      const bar = document.createElement("i");
      bar.style.width = Math.min(m.level * 50, 100) + "%"; // the mark at 50% is the model's limit
      meter.append(bar);
      li.append(meter);
      return li;
    }));
  }
  const t = s.trained;
  setText("trained", t ? `Learned from ${t.seconds} seconds of healthy data at ${t.loads_g.join(", ")} g. On healthy seconds the models had not seen, the vote was wrong ${(100 * t.false_vote_rate).toFixed(1)}% of the time.` : "");
}

function render(s) {
  document.body.dataset.level = s.level;
  $("sim").hidden = !s.simulated;
  let title = s.title, reason = s.reason;
  if (s.recording) {
    title = `Learning ${s.recording.load_g} g`;
    reason = `Recording the healthy bridge. About ${Math.ceil(s.recording.left_s / 60)} min left.`;
    document.body.dataset.level = "unknown";
  } else if (s.next_load_g !== null && s.next_load_g !== undefined) {
    title = "Ready to learn";
    reason = `Waiting for ${s.next_load_g} g on the centre mark.`;
    document.body.dataset.level = "unknown";
  }
  if ($("title").textContent !== (SENTENCE[title] || title)) headline(title);
  setText("reason", reason);
  if (!s.ready) return;
  const r = s.row, f = s.frequency;
  $("load").textContent = show(r.load_g, 0, " g");
  $("tl").textContent = signed(r.tilt_l_deg);
  $("tr").textContent = signed(r.tilt_r_deg);
  $("freq").textContent = f ? f.hz.toFixed(1) + " Hz" : "--";
  $("air").textContent = r.temp_c === null ? "--" : `${r.temp_c.toFixed(0)}°C, ${r.rh_pct === null ? "--" : r.rh_pct.toFixed(0)}%`;
  $("gate").textContent = s.gate[0].toUpperCase() + s.gate.slice(1);
  drawDeck(s);
  drawVote(s);
  $("sensors").replaceChildren(...s.sensors.map((q) => row("li", [["span", q.name], ["span", q.status === "ok" ? "Working" : q.status === "offline" ? "No signal" : "Not set up", q.status === "ok" ? "" : "bad"]])));
  if (s.events.length) $("events").replaceChildren(...s.events.map((e) => row("li", [["time", e.time], ["span", e.text]])));
  history.push({ load_g: r.load_g, tilt_l_deg: r.tilt_l_deg, tilt_r_deg: r.tilt_r_deg });
  if (history.length > 300) history.shift();
  drawChart();
}

async function get(url) {
  const c = new AbortController();
  const t = setTimeout(() => c.abort(), 4000);
  try {
    const res = await fetch(url, { signal: c.signal });
    if (!res.ok) throw new Error(res.status);
    return await res.json();
  } finally {
    clearTimeout(t);
  }
}

async function loadHistory() {
  const h = await get("/api/history");
  history.splice(0, history.length, ...h.slice(-299));
}

async function loop() {
  try {
    if (!lastGood) await loadHistory();
    render(await get("/api/state"));
    lastGood = Date.now();
    setText("link", "Live");
  } catch (e) {
    if (Date.now() - lastGood > 4000) {
      document.body.dataset.level = "unknown"; // old readings must not look current
      headline("Connection lost");
      setText("reason", "This page cannot reach the Raspberry Pi. Check that your phone is on the bridge's Wi-Fi. It reconnects by itself.");
      setText("link", "Offline");
      lastGood = 0;
    }
  }
  setTimeout(loop, 1000);
}
loop();
