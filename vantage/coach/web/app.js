// The calibration coach's page: the state from the server (server-sent events), the live view, the controls.
'use strict';

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const store = {
  get(k, d) { try { const v = localStorage.getItem('coach.' + k); return v == null ? d : v; } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem('coach.' + k, v); } catch (e) { /* private mode */ } },
};

let S = null;               // the last state
let cur = store.get('cam', '');
let tab = 'coach';
let es = null;
let streamTag = '';
let lastKept = {};
let wake = null;

// ------------------------------------------------------------------ API
async function api(path, body) {
  const opt = body === undefined ? { credentials: 'same-origin' } :
    { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  let d = {};
  try { d = await r.json(); } catch (e) { /* not JSON */ }
  if (r.status === 401) { showPair(); throw new Error(d.error || 'not paired'); }
  if (!r.ok) throw new Error(d.error || ('HTTP ' + r.status));
  if (d.state) apply(d.state);
  return d;
}
async function act(path, body, ok) {
  try { const d = await api(path, body); if (ok) toast(typeof ok === 'function' ? ok(d) : ok); return d; }
  catch (e) { toast(e.message, true); return null; }
}

// ------------------------------------------------------------------ connection
async function connect() {
  setConn(false, 'connecting');
  try {
    const d = await api('/api/state');
    document.body.classList.remove('pairing');
    $('pane-pair').hidden = true;
    apply(d);
    showTab(tab);
    openEvents();
  } catch (e) {
    if (!document.body.classList.contains('pairing')) { setConn(false, 'offline'); setTimeout(connect, 2500); }
  }
}
function openEvents() {
  if (es) es.close();
  es = new EventSource('/api/events');
  es.onopen = () => setConn(true, 'live');
  es.onmessage = (ev) => { try { apply(JSON.parse(ev.data)); } catch (e) { /* a partial message */ } };
  es.onerror = () => {
    setConn(false, 'reconnecting');
    if (es.readyState === EventSource.CLOSED) { es = null; setTimeout(connect, 2000); }
  };
}
function setConn(live, text) { $('conn').classList.toggle('live', live); $('conn-text').textContent = text; }
function showPair() {
  document.body.classList.add('pairing');
  for (const p of document.querySelectorAll('.pane')) p.hidden = true;
  $('pane-pair').hidden = false;
  setConn(false, 'not paired');
  $('proj').textContent = 'Not paired';
}

// ------------------------------------------------------------------ state
function camOf(tag) { return S && S.cameras.find((c) => c.tag === tag); }
function stateKey(s) { return s === 'needs attention' ? 'needs' : (s || 'todo').replace(' ', ''); }
function stateText(c) {
  const r = c.row;
  if (r && r.state && r.state !== 'to do') return r.state;
  if (c.calibrated) return 'calibrated';
  return c.plan.source ? 'ready' : 'no source';
}

function apply(st) {
  S = st;
  if (!cur || !camOf(cur)) cur = (S.cameras.find((c) => c.plan.source) || S.cameras[0] || {}).tag || '';
  const p = S.project;
  $('proj').textContent = `${p.name} · ${p.variant}` + (p.file ? ` · ${p.file}` : ' · in memory');
  renderCams();
  renderCoach();
  renderActions();
  if (tab === 'results') renderResults();
  else stopStitch();
  if (tab === 'settings') renderAbout();
  $('pip').hidden = !(S.summary && S.summary.accepted && S.summary.accepted.length && S.cameras.some((c) => c.row && c.row.state === 'solved'));
  if (S.message && S.message !== apply.lastMsg) { apply.lastMsg = S.message; if (S.message) toast(S.message); }
  keepAwake(S.run.running);
}

// ------------------------------------------------------------------ cameras strip
function renderCams() {
  const box = $('cams');
  const have = new Map([...box.children].map((n) => [n.dataset.tag, n]));
  S.cameras.forEach((c, i) => {
    let n = have.get(c.tag);
    if (!n) {
      n = el('button', 'cam');
      n.dataset.tag = c.tag;
      n.append(el('span', 'sw'), Object.assign(el('div'), { className: 'tt' }));
      n.lastChild.append(el('div', 't', c.tag), el('div', 's'));
      const ring = el('div', 'ring'); ring.append(el('i')); n.append(ring);
      n.onclick = () => select(c.tag);
    }
    if (box.children[i] !== n) box.insertBefore(n, box.children[i] || null);
    have.delete(c.tag);
    n.querySelector('.sw').style.background = c.colour;
    const s = stateText(c);
    n.querySelector('.s').textContent = s;
    n.className = 'cam st-' + stateKey(c.row ? c.row.state : '') + (c.tag === cur ? ' on' : '');
    const run = c.row && (c.row.state === 'collecting' || c.row.state === 'solving');
    n.querySelector('.ring i').style.width = run ? Math.round((c.row.frac || 0) * 100) + '%' : '0';
  });
  for (const n of have.values()) n.remove();
}
function select(tag) {
  cur = tag; store.set('cam', tag);
  renderCams(); renderCoach(true); renderActions();
  const n = document.querySelector(`.cam[data-tag="${CSS.escape(tag)}"]`);
  if (n) n.scrollIntoView({ inline: 'center', block: 'nearest', behavior: 'smooth' });
}

// ------------------------------------------------------------------ coach pane
function renderCoach(force) {
  const c = camOf(cur);
  if (!c) return;
  const r = c.row || {};
  const live = r.live || {};
  const state = r.state || 'to do';
  // the live view
  const want = c.tag;
  if (streamTag !== want) {
    streamTag = want;
    $('viewer').classList.remove('has-frame');
    $('live').src = '/api/stream/' + encodeURIComponent(want) + '?v=' + Date.now();
  }
  $('empty-tag').textContent = c.tag;
  $('empty-text').textContent = !c.plan.source ? 'No source for this camera' :
    S.preview === c.tag || (c.row && c.row.state === 'collecting') ? 'Starting the view…' : 'No view yet';
  $('btn-peek').hidden = !c.plan.source || S.run.running || S.preview === c.tag;
  // badges
  const b = $('badge'); b.replaceChildren();
  const tagChip = el('span', 'chip', c.tag); tagChip.style.boxShadow = `inset 3px 0 0 ${c.colour}`; b.append(tagChip);
  if (state === 'collecting') { const k = el('span', 'chip'); k.append(el('span', 'rec'), document.createTextNode('COLLECTING')); b.append(k); }
  else if (state === 'solving') b.append(el('span', 'chip accent', 'SOLVING'));
  else if (state === 'solved' || state === 'applied') b.append(el('span', 'chip good', state.toUpperCase()));
  else if (state === 'needs attention') b.append(el('span', 'chip bad', 'NEEDS ATTENTION'));
  else if (S.preview === c.tag) b.append(el('span', 'chip', 'PREVIEW'));
  if (r.method_used && r.method_used !== 'none') b.append(el('span', 'chip', r.method_used === 'board' ? 'BOARD' : r.method_used === 'pan' ? 'PAN' : r.method_used.toUpperCase()));
  // kept: a flash and a buzz for whoever holds the board
  const kept = live.kept || 0;
  if (lastKept[c.tag] != null && kept > lastKept[c.tag] && state === 'collecting') {
    const f = $('flash'); f.classList.remove('go'); void f.offsetWidth; f.classList.add('go');
    if (navigator.vibrate) navigator.vibrate(18);
  }
  lastKept[c.tag] = kept;
  drawGrid(live, c);
  // next
  const nx = $('next');
  nx.classList.toggle('done', state === 'solved' || state === 'applied');
  nx.classList.toggle('bad', state === 'needs attention');
  let text = 'Pick a source for this camera, then start.', why = '';
  if (state === 'collecting') { text = cap(live.next || 'collecting…'); why = live.last && live.last.reason ? 'Last frame: ' + live.last.reason : ''; }
  else if (state === 'solving') { text = 'Solving…'; why = `${live.kept || 0} ${r.method_used === 'pan' ? 'frames' : 'views'} kept`; }
  else if (state === 'solved') { text = 'Solved. Every gate passed: apply it to the project.'; why = figLine(r.figures); }
  else if (state === 'applied') { text = 'Applied to the project.'; why = figLine(r.figures); }
  else if (state === 'needs attention') { text = cap(r.reason || 'needs attention'); why = (r.advice || [])[0] || ''; }
  else if (state === 'skipped') { text = 'Skipped.'; why = r.reason || ''; }
  else if (c.plan.source) {
    text = c.plan.method === 'pan' ? 'Point the camera at far scenery (20 m or more), then start and turn it slowly.' :
      c.plan.method === 'board' ? 'Hold the board in the middle of the image, then start.' :
        'Start: the coach decides from the first frames (a board in view, or a slow pan).';
    why = c.calibrated ? `Calibrated ${c.calibrated.date || ''} · ${c.calibrated.source || ''}` : 'Not calibrated yet.';
  }
  $('next-text').textContent = text;
  $('next-why').textContent = why;
  // meters
  const m = [];
  const isPan = r.method_used === 'pan' || live.pan_deg != null;
  // each meter: its value and a small unit, built as nodes (the figures are the server's, but never parsed as HTML)
  const num = (v) => (v == null || !Number.isFinite(+v) ? null : +v);
  m.push(['Kept', [String(Math.round(num(live.kept) || 0))], live.enough]);
  m.push(['Coverage', num(live.coverage_frac) != null ? [String(Math.round(num(live.coverage_frac) * 100)), '%'] : ['—'], live.coverage_frac >= 0.7]);
  m.push(['Corners', num(live.corners) != null ? [String(num(live.corners)), '/4'] : ['—'], live.corners >= 4]);
  if (isPan) m.push(['Pan · tilt', num(live.pan_deg) != null ? [`${Math.round(num(live.pan_deg))}°`, '·', `${Math.round(num(live.tilt_deg) || 0)}°`] : ['—'], live.pan_deg >= 30 && live.tilt_deg >= 20]);
  else m.push(['Lens pinned', num(live.worst_deg) != null ? [num(live.worst_deg).toFixed(2), '°'] : ['—'], !!live.locked]);
  const mt = $('meters'); mt.replaceChildren();
  for (const [k, v, ok] of m) {
    const d = el('div', 'meter' + (ok ? ' ok' : '')); d.append(el('div', 'k', k));
    const vv = el('div', 'v'); v.forEach((t, i) => vv.append(i % 2 ? el('small', '', t) : document.createTextNode(t)));
    d.append(vv); mt.append(d);
  }
  $('bar').style.width = Math.round((r.frac || 0) * 100) + '%';
  // the plan form (left alone while it is being edited)
  const busy = S.run.running;
  const src = $('f-source');
  if (force || document.activeElement !== src) {
    src.replaceChildren(el('option', '', '— none —'));
    src.firstChild.value = '';
    for (const s of S.sources) {
      if (s.id === 'stream' && !c.stream) continue;
      const o = el('option', '', s.id === 'stream' ? `Live stream · ${c.stream}` : s.text); o.value = s.id; src.append(o);
    }
    if (c.plan.source && ![...src.options].some((o) => o.value === c.plan.source)) { const o = el('option', '', c.plan.source); o.value = c.plan.source; src.append(o); }
    src.value = c.plan.source || '';
  }
  src.disabled = busy;
  const seg = $('f-method');
  if (!seg.children.length) {
    for (const mm of S.methods) {
      const bb = el('button', '', { auto: 'Auto', board: 'Board', pan: 'Pan', skip: 'Skip' }[mm.id] || mm.id);
      bb.dataset.v = mm.id; bb.title = mm.text;
      bb.onclick = () => act('/api/plan', { tag: cur, method: mm.id });
      seg.append(bb);
    }
  }
  for (const bb of seg.children) { bb.classList.toggle('on', bb.dataset.v === c.plan.method); bb.disabled = busy; }
  const unit = $('f-unit');
  if (force || document.activeElement !== unit) unit.value = c.plan.unit_id || '';
  unit.disabled = busy;
  const cn = $('cal-now'); cn.replaceChildren();
  cn.append(document.createTextNode(`${c.module} · ${c.lens} · ${c.size[0]} × ${c.size[1]}`));
  cn.append(el('br'));
  if (c.calibrated) {
    cn.append(document.createTextNode('Calibrated: '));
    cn.append(el('b', '', [c.calibrated.date, c.calibrated.unit_id && 'unit ' + c.calibrated.unit_id,
      c.calibrated.rms_px != null && `${(+c.calibrated.rms_px).toFixed(2)} px RMS`].filter(Boolean).join(' · ') || 'yes'));
  } else cn.append(document.createTextNode('Not calibrated: the library lens is used.'));
}
function cap(s) { s = String(s || ''); return s.charAt(0).toUpperCase() + s.slice(1); }
function fmt(v, d, unit) { return v == null || Number.isNaN(+v) ? '—' : (+v).toFixed(d) + (unit || ''); }
function figLine(f) {
  if (!f) return '';
  const h = f.held_out || {};
  return [f.rms_px != null && `RMS ${fmt(f.rms_px, 2)} px`, h.rms_px != null && `held-out ${fmt(h.rms_px, 2)} px`,
    f.focal_dev_pct != null && `focal ${f.focal_dev_pct > 0 ? '+' : ''}${fmt(f.focal_dev_pct, 2)} %`].filter(Boolean).join(' · ');
}

// the coverage the coach wants, over the live view: filled cells in the accent, empty ones outlined
function drawGrid(live, c) {
  const cv = $('grid'), img = $('live');
  const W = cv.clientWidth, H = cv.clientHeight, dpr = window.devicePixelRatio || 1;
  if (!W || !H) return;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  const cov = live.coverage;
  if (!Array.isArray(cov) || !cov.length || !Array.isArray(cov[0])) return;
  // the picture's box inside the viewer (object-fit: contain)
  const iw = img.naturalWidth || c.size[0], ih = img.naturalHeight || c.size[1];
  const s = Math.min(W / iw, H / ih), bw = iw * s, bh = ih * s, x0 = (W - bw) / 2, y0 = (H - bh) / 2;
  const gy = cov.length, gx = cov[0].length, cw = bw / gx, ch = bh / gy;
  const seq = getComputedStyle(document.documentElement).getPropertyValue('--seq').trim() || '57, 135, 229';
  let mx = 1;
  for (const row of cov) for (const v of row) mx = Math.max(mx, v);
  for (let y = 0; y < gy; y++) for (let x = 0; x < gx; x++) {
    const v = cov[y][x];
    if (v > 0) {
      g.fillStyle = `rgba(${seq}, ${0.16 + 0.30 * Math.min(1, v / mx)})`;
      g.fillRect(x0 + x * cw + 1, y0 + y * ch + 1, cw - 2, ch - 2);
    } else {
      g.strokeStyle = 'rgba(250, 178, 25, 0.55)';
      g.setLineDash([4, 4]); g.lineWidth = 1;
      g.strokeRect(x0 + x * cw + 2.5, y0 + y * ch + 2.5, cw - 5, ch - 5);
      g.setLineDash([]);
    }
  }
  g.strokeStyle = 'rgba(255, 255, 255, 0.10)'; g.lineWidth = 1;
  for (let x = 0; x <= gx; x++) { g.beginPath(); g.moveTo(x0 + x * cw + .5, y0); g.lineTo(x0 + x * cw + .5, y0 + bh); g.stroke(); }
  for (let y = 0; y <= gy; y++) { g.beginPath(); g.moveTo(x0, y0 + y * ch + .5); g.lineTo(x0 + bw, y0 + y * ch + .5); g.stroke(); }
}

// ------------------------------------------------------------------ actions
function renderActions() {
  const c = camOf(cur);
  const run = S.run.running;
  const st = c && c.row ? c.row.state : '';
  const solvedHere = st === 'solved';
  const mineRunning = run && S.run.tags.includes(cur);
  const start = $('a-start'), stop = $('a-stop'), cancel = $('a-cancel'), applyB = $('a-apply');
  const onCoach = tab === 'coach', onRes = tab === 'results';
  $('actions').hidden = !(onCoach || onRes);
  start.hidden = run || !onCoach || solvedHere;
  start.disabled = !c || !c.plan.source || c.plan.method === 'skip';
  start.textContent = c && c.row && ['solved', 'needs attention', 'applied'].includes(st) ? `Again · ${cur}` : `Start · ${cur || ''}`;
  stop.hidden = !run || !onCoach;
  stop.disabled = !mineRunning || st !== 'collecting';
  stop.textContent = mineRunning && st === 'collecting' ? 'Enough: solve now' : 'Stop collecting';
  cancel.hidden = !run;
  const solved = S.cameras.filter((x) => x.row && x.row.state === 'solved' && x.row.accepted);
  applyB.hidden = run || !((onCoach && solvedHere) || (onRes && solved.length));
  applyB.textContent = onRes ? `Apply ${solved.length === 1 ? solved[0].tag : 'all ' + solved.length}` : `Apply · ${cur}`;
  applyB.dataset.tags = JSON.stringify(onRes ? solved.map((x) => x.tag) : [cur]);
}
$('a-start').onclick = () => act('/api/start', { tags: [cur] });
$('a-stop').onclick = () => act('/api/stop', { tag: cur });
$('a-cancel').onclick = () => act('/api/cancel', {});
$('a-apply').onclick = () => act('/api/apply', { tags: JSON.parse($('a-apply').dataset.tags || '[]') },
  (d) => 'Applied: ' + (d.applied || []).join('; '));
$('btn-peek').onclick = () => act('/api/preview', { tag: cur });
$('f-source').onchange = (e) => act('/api/plan', { tag: cur, source: e.target.value });
$('f-unit').onchange = (e) => act('/api/plan', { tag: cur, unit_id: e.target.value });
$('live').onload = () => { $('viewer').classList.add('has-frame'); };
// a view that broke (the network dropped, the server restarted) is opened again a few seconds later
let viewRetry = 0;
$('live').onerror = () => {
  $('viewer').classList.remove('has-frame');
  const t = streamTag;
  clearTimeout(viewRetry);
  viewRetry = setTimeout(() => { if (t && streamTag === t && document.visibilityState === 'visible') { streamTag = ''; renderCoach(); } }, 3000);
};
window.addEventListener('resize', () => { const c = camOf(cur); if (c) drawGrid((c.row || {}).live || {}, c); });

// ------------------------------------------------------------------ results pane
function renderResults() {
  const box = $('results'); box.replaceChildren();
  const rows = S.cameras.filter((c) => c.row && c.row.state && c.row.state !== 'to do');
  if (!rows.length) { box.append(el('div', 'none', 'No results yet. Run a camera from the Coach tab.')); }
  for (const c of rows) {
    const r = c.row, f = r.figures || {};
    const card = el('div', 'res');
    const head = el('div', 'res-head');
    const sw = el('span', 'sw'); sw.style.background = c.colour;
    const g = el('div', 'grow'); g.append(el('div', 't', c.tag), el('div', 'm', `${r.method_used || r.method} · ${r.source_shown || ''}` + (r.unit_id ? ` · unit ${r.unit_id}` : '')));
    head.append(sw, g, el('span', 'state ' + stateKey(r.state), r.state));
    card.append(head);
    if (Object.keys(f).length) {
      const figs = el('div', 'figs');
      const h = f.held_out || {};
      for (const [k, v] of [['RMS', fmt(f.rms_px, 3, ' px')], ['Held-out', fmt(h.rms_px, 3, ' px')], ['Focal vs datasheet', f.focal_dev_pct != null ? (f.focal_dev_pct > 0 ? '+' : '') + fmt(f.focal_dev_pct, 2, ' %') : '—']]) {
        const d = el('div'); d.append(el('div', 'k', k), el('div', 'v', v)); figs.append(d);
      }
      card.append(figs);
    }
    if (r.gates && r.gates.length) {
      const ul = el('ul', 'gates');
      for (const gt of r.gates) {
        const li = el('li', gt.ok ? '' : 'bad'); const ic = el('span', 'ic', gt.ok ? '✓' : '✕');
        const t = el('span'); t.append(el('b', '', cap(gt.gate) + ': '), document.createTextNode(gt.text)); li.append(ic, t); ul.append(li);
      }
      card.append(ul);
    }
    if (r.state === 'needs attention' && r.reason) card.append(el('div', 'res-reason', cap(r.reason)));
    const acts = el('div', 'res-actions');
    const view = el('button', 'btn small', 'View'); view.onclick = () => { select(c.tag); showTab('coach'); }; acts.append(view);
    if (!S.run.running && r.state !== 'collecting' && r.state !== 'solving') {
      const dis = el('button', 'btn small ghost', 'Discard'); dis.onclick = () => act('/api/discard', { tag: c.tag }); acts.append(dis);
    }
    card.append(acts);
    box.append(card);
  }
  // the applied lines, undo, the files
  const ab = $('applied-box'); const ul = $('applied'); ul.replaceChildren();
  ab.hidden = !(S.applied.length || S.undo);
  for (const t of S.applied) ul.append(el('li', '', t));
  let row = ab.querySelector('.row');
  if (!row) { row = el('div', 'row'); ab.append(row); }
  row.replaceChildren();
  if (S.undo) { const u = el('button', 'btn small', 'Undo'); u.title = S.undo; u.onclick = () => act('/api/undo', {}, (d) => cap(d.undone)); row.append(u); }
  if (S.summary) {
    const a = el('a', 'btn small ghost', 'Download files'); a.href = '/api/results.zip'; a.setAttribute('download', '');
    if (!S.applied.length && !S.undo) { ab.hidden = false; ul.replaceChildren(el('li', '', 'Nothing applied yet.')); }
    row.append(a);
  }
  renderStitch();
}

// ------------------------------------------------------------------ the stitched view (on the results pane)
// The live streams stitched into one view by the server (/api/stitch/VIEW.mjpg). It is opened only while this card
// shows and no calibration runs (both read the same cameras); the server stops it a few seconds after nobody watches.
let stitchSrc = '';
let stitchRetry = 0;
function stitchView() {
  const st = S && S.stitch;
  const ids = st ? st.views.map((v) => v.id) : [];
  const v = store.get('stitchView', 'pano');
  return ids.includes(v) ? v : (ids[0] || '');
}
function stopStitch() {
  if (!stitchSrc) return;
  stitchSrc = '';
  clearTimeout(stitchRetry);
  $('st-img').removeAttribute('src');
  $('st-viewer').classList.remove('has-frame');
}
function renderStitch() {
  const st = S.stitch, box = $('stitch-box');
  box.hidden = !(st && st.available);
  if (box.hidden) { stopStitch(); return; }
  const sel = $('st-view');
  if (sel.options.length !== st.views.length) {
    sel.replaceChildren();
    for (const v of st.views) sel.append(Object.assign(el('option', '', v.text), { value: v.id }));
  }
  const view = stitchView();
  if (document.activeElement !== sel) sel.value = view;
  $('st-note').textContent = st.note || '';
  const empty = $('st-empty');
  if (S.run.running) {
    stopStitch();
    empty.textContent = 'Paused while a calibration runs: it reads the same cameras.';
  } else {
    if (!stitchSrc && !$('st-viewer').classList.contains('has-frame')) empty.textContent = 'Starting the stitched view…';
    const want = '/api/stitch/' + encodeURIComponent(view) + '.mjpg';
    if (stitchSrc !== want && document.visibilityState === 'visible') {
      stitchSrc = want;
      $('st-viewer').classList.remove('has-frame');
      $('st-img').src = want + '?v=' + Date.now();
    }
  }
  // the figures: the rate, the stitch time, the tables' build time, the streams missing (greyed in the view)
  const f = $('st-figs'); f.replaceChildren();
  const num = (x) => (x == null || !Number.isFinite(+x) ? null : +x);
  const parts = [];
  if (st.view === view && num(st.fps) != null) parts.push(`${num(st.fps).toFixed(1)} fps of ${st.hz} at most`);
  if (st.view === view && num(st.ms) != null) parts.push(`stitch ${Math.round(num(st.ms))} ms`);
  if (num(st.build_s) != null) parts.push(`tables built in ${num(st.build_s).toFixed(1)} s`);
  if (st.size && st.view === view) parts.push(`${st.size[0]} × ${st.size[1]} px`);
  if (parts.length) f.append(el('div', '', parts.join(' · ')));
  f.append(el('div', '', 'Live streams: ' + (st.live || []).join(', ')));
  if (st.view === view && st.missing && st.missing.length) f.append(el('div', 'warn', 'No frame from ' + st.missing.join(', ') + ' (greyed)'));
  if (st.error) f.append(el('div', 'warn', st.error));
}
$('st-view').onchange = (e) => { store.set('stitchView', e.target.value); stopStitch(); renderStitch(); };
$('st-img').onload = () => { $('st-viewer').classList.add('has-frame'); };
$('st-img').onerror = () => {
  // refused (a run started, the streams are gone) or the network dropped: try again a few seconds later
  $('st-viewer').classList.remove('has-frame');
  const t = stitchSrc;
  stitchSrc = '';
  clearTimeout(stitchRetry);
  stitchRetry = setTimeout(() => { if (tab === 'results' && S && !stitchSrc && document.visibilityState === 'visible') renderStitch(); }, 3000);
  if (t) $('st-empty').textContent = 'The stitched view is not available now: trying again…';
};

// ------------------------------------------------------------------ board pane
let boardInfo = null;
function boardQuery(full) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(screen.width * dpr), h = Math.round(screen.height * dpr);
  const W = Math.max(w, h), H = Math.min(w, h);              // the board is drawn landscape
  const q = new URLSearchParams({ w: W, h: H });
  const diag = parseFloat($('b-diag').value), meas = parseFloat($('b-measured').value);
  if (diag > 0) q.set('diagonal_in', diag);
  if (meas > 0) q.set('measured_mm', meas);
  if ($('b-cam').value) q.set('tag', $('b-cam').value);
  return { q, W, H };
}
async function renderBoard() {
  const sel = $('b-cam');
  if (!sel.options.length) {
    sel.append(Object.assign(el('option', '', '— any —'), { value: '' }));
    for (const c of S.cameras) sel.append(Object.assign(el('option', '', `${c.tag} · ${c.lens}`), { value: c.tag }));
    sel.value = store.get('boardCam', cur);
  }
  if (!$('b-diag').value) $('b-diag').value = store.get('diag', '');
  const facts = $('b-facts'); facts.replaceChildren();
  if (!(parseFloat($('b-diag').value) > 0)) {
    facts.append(el('div', '', 'Give the screen\'s diagonal (its specification, in inches): the square size follows from it.'));
    $('b-img').removeAttribute('src'); boardInfo = null; return;
  }
  const { q } = boardQuery();
  try {
    const r = await fetch('/api/board.json?' + q, { credentials: 'same-origin' });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'HTTP ' + r.status);
    boardInfo = d;
    $('b-img').src = '/api/board.png?' + q;
    facts.append(el('div', '', `${d.board.replace('charuco:', 'ChArUco ')} · squares ${d.square_mm.toFixed(2)} mm (${d.square_px} px) · ${d.pitch_source}`));
    facts.append(el('div', '', d.ruler.text));
    if (d.distance) facts.append(el('div', '', d.distance));
    for (const w of d.warnings || []) facts.append(el('div', 'warn', w));
  } catch (e) { boardInfo = null; facts.append(el('div', 'warn', e.message)); }
}
$('b-diag').onchange = () => { store.set('diag', $('b-diag').value); renderBoard(); };
$('b-measured').onchange = renderBoard;
$('b-cam').onchange = () => { store.set('boardCam', $('b-cam').value); renderBoard(); };
$('b-use').onclick = () => {
  if (!boardInfo) { toast('Give the screen\'s diagonal first', true); return; }
  act('/api/settings', { board: boardInfo.board, square_mm: boardInfo.square_mm, marker_mm: boardInfo.marker_mm },
    `Calibrations now look for this board (${boardInfo.square_mm.toFixed(2)} mm squares)`);
};
$('b-show').onclick = async () => {
  if (!boardInfo) { toast('Give the screen\'s diagonal first', true); return; }
  const full = $('board-full'); full.hidden = false;
  try { await full.requestFullscreen({ navigationUI: 'hide' }); } catch (e) { /* not offered */ }
  try { await screen.orientation.lock('landscape'); } catch (e) { /* not offered */ }
  keepAwake(true, true);
  const { q, W, H } = boardQuery();
  const img = new Image();
  img.onload = () => {
    // one board pixel on one device pixel: the canvas is sized in device pixels, its CSS size divided back
    const dpr = window.devicePixelRatio || 1, cv = $('board-canvas');
    const landscape = innerWidth >= innerHeight;
    cv.width = landscape ? W : H; cv.height = landscape ? H : W;
    cv.style.width = cv.width / dpr + 'px'; cv.style.height = cv.height / dpr + 'px';
    const g = cv.getContext('2d'); g.imageSmoothingEnabled = false;
    if (landscape) g.drawImage(img, 0, 0);
    else { g.translate(H, 0); g.rotate(Math.PI / 2); g.drawImage(img, 0, 0); }
  };
  img.src = '/api/board.png?' + q;
};
let tapT = 0;
$('board-full').addEventListener('click', async () => {
  const now = Date.now();
  if (now - tapT < 400) {
    $('board-full').hidden = true;
    try { if (document.fullscreenElement) await document.exitFullscreen(); } catch (e) { /* ignore */ }
    try { screen.orientation.unlock(); } catch (e) { /* ignore */ }
    keepAwake(S && S.run.running);
  }
  tapT = now;
});

// ------------------------------------------------------------------ settings pane
const SET_KEYS = ['board', 'square_mm', 'seconds', 'max_views', 'workers', 'focal_tol_pct', 'centre_frac', 'rms_max_px'];
function renderSettings() {
  for (const k of SET_KEYS) { const i = $('s-' + k); if (document.activeElement !== i) i.value = S.settings[k]; }
  $('s-holdout').checked = !!S.settings.holdout;
  const t = store.get('theme', 'auto');
  for (const b of $('theme-seg').children) b.classList.toggle('on', b.dataset.v === t);
  renderAbout();
}
function renderAbout() {
  $('about').textContent = `Vantage ${S.version || ''} · ${S.schema}` + (S.pace ? ` · files played at ${S.pace} fps` : '') +
    (window.isSecureContext ? '' : ' · plain HTTP: the page works, but installs as an app only over HTTPS');
}
$('s-save').onclick = () => {
  const d = {};
  for (const k of SET_KEYS) { const v = $('s-' + k).value.trim(); d[k] = k === 'board' ? v : parseFloat(v); }
  d.holdout = $('s-holdout').checked;
  act('/api/settings', d, 'Settings saved');
};
for (const b of $('theme-seg').children) b.onclick = () => { store.set('theme', b.dataset.v); setTheme(); renderSettings(); };
function setTheme() {
  const t = store.get('theme', 'auto');
  if (t === 'auto') document.documentElement.removeAttribute('data-theme'); else document.documentElement.dataset.theme = t;
  const dark = t === 'dark' || (t === 'auto' && !matchMedia('(prefers-color-scheme: light)').matches);
  document.querySelector('meta[name="theme-color"]').content = dark ? '#1a1a19' : '#fcfcfb';
}

// ------------------------------------------------------------------ tabs
function showTab(t) {
  tab = t;
  for (const b of $('tabs').children) b.classList.toggle('on', b.dataset.tab === t);
  for (const p of ['coach', 'results', 'board', 'settings']) $('pane-' + p).hidden = p !== t;
  if (t !== 'results') stopStitch();
  $('cams').hidden = !(t === 'coach' || t === 'results');
  if (!S) return;
  if (t === 'results') renderResults();
  if (t === 'board') renderBoard();
  if (t === 'settings') renderSettings();
  if (t === 'coach') renderCoach(true);
  renderActions();
  window.scrollTo({ top: 0 });
}
for (const b of $('tabs').children) b.onclick = () => showTab(b.dataset.tab);

// ------------------------------------------------------------------ small things
let toastT = 0;
function toast(msg, bad) {
  const t = $('toast'); t.textContent = msg; t.classList.toggle('bad', !!bad); t.classList.add('on');
  clearTimeout(toastT); toastT = setTimeout(() => t.classList.remove('on'), bad ? 4200 : 2600);
}
async function keepAwake(on, force) {
  if (!('wakeLock' in navigator)) return;
  try {
    if ((on || force) && !wake) { wake = await navigator.wakeLock.request('screen'); wake.addEventListener('release', () => { wake = null; }); }
    else if (!on && !force && wake && $('board-full').hidden) { await wake.release(); wake = null; }
  } catch (e) { /* not allowed now */ }
}
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') {
    keepAwake(S && S.run.running);
    if (streamTag) { const t = streamTag; streamTag = ''; const c = camOf(t); if (c) renderCoach(true); }   // reopen the view
    if (tab === 'results' && S) renderStitch();
  } else stopStitch();
});
$('pair-retry').onclick = () => { document.body.classList.remove('pairing'); $('pane-pair').hidden = true; connect(); };
// a pasted pairing link (or its token alone): only the token is used, against this page's own server, and it is
// checked before the page goes to /pair, so an old or another coach's link says so here
function pairToken(text) {
  const s = (text || '').trim();
  const m = s.match(/[?&]t=([A-Za-z0-9_-]{16,128})/);
  if (m) return m[1];
  return /^[A-Za-z0-9_-]{16,128}$/.test(s) ? s : '';
}
function pairMsg(text) { $('pair-msg').textContent = text; $('pair-msg').hidden = !text; }
$('pair-form').onsubmit = async (ev) => {
  ev.preventDefault();
  const t = pairToken($('pair-link').value);
  if (!t) { pairMsg('That is not a pairing link: it ends in /pair?t= and a code.'); return; }
  $('pair-go').disabled = true;
  pairMsg('');
  try {
    const r = await fetch('/api/state', { headers: { Authorization: 'Bearer ' + t }, cache: 'no-store' });
    if (r.status === 401) {
      pairMsg('This coach does not know that link: it is an old one (the coach makes a new link each time it ' +
              'starts, unless it keeps one with --token-file) or another coach\'s.');
      return;
    }
    if (!r.ok) { pairMsg('The coach answered HTTP ' + r.status + ': try again.'); return; }
    location.replace('/pair?t=' + encodeURIComponent(t));
  } catch (e) {
    pairMsg('Cannot reach the coach: check the phone is on its network (or Tailscale is on).');
  } finally {
    $('pair-go').disabled = false;
  }
};

if ('serviceWorker' in navigator && window.isSecureContext) navigator.serviceWorker.register('/sw.js').catch(() => {});
setTheme();
showTab('coach');
connect();
