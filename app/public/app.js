// Draws the screens built by screens.py. Every screen has a title and one sentence on the left, and on
// the right either its chart, its "Details" tables or its "Why?" answers.
const $ = (id) => document.getElementById(id);
const el = (tag, cls, ...kids) => { const x = document.createElement(tag); if (cls) x.className = cls; x.append(...kids.filter((k) => k != null)); return x; };
const btn = (text, on, fn) => { const b = el('button', '', text); b.setAttribute('aria-pressed', on); b.onclick = fn; return b; };
const sum = (a) => a.reduce((x, y) => x + y, 0);
const fmt = (v) => Math.round(v).toLocaleString('en-US');
const STATUS = [['d', 'Dropped out'], ['e', 'Still enrolled'], ['g', 'Graduated']];

let screens = []; let at = 0; let viewAt = 0; let panel = null; let tabAt = 0; let colAt = 0; let loading = false;

// ---- blocks -----------------------------------------------------------------
const head = (name, note) => el('h2', '', name, el('span', '', note));
const key = (items) => el('div', 'key', ...items.map(([cls, name]) => el('span', '', el('i', cls), name)));

function seg(cls, n, total, ...label) {
  const s = el('div', cls, ...label);
  s.style.flex = `${n / total} 1 0`;
  return s;
}

const draw = {
  status(b) {
    const total = sum(b.counts);
    return el('div', `status${b.big ? ' big' : ''}`, head(b.name, b.note), el('div', 'bar', ...b.counts.map((c, i) => {
      const p = c / total * 100;
      const s = seg(STATUS[i][0] + (p < 10 ? ' s' : ''), c, total, p >= 4 ? `${Math.round(p)}%` : '');
      s.title = `${STATUS[i][1]}: ${fmt(c)} students`;
      return s;
    })));
  },
  parts(b) {
    const total = sum(b.segs.map((s) => s.n));
    return el('div', 'parts', head(b.name, b.note), el('div', 'bar', ...b.segs.map((s, i) =>
      seg(`p${i + 1}`, s.n, total, el('b', '', fmt(s.n)), el('span', '', s.name)))));
  },
  list: (b) => el('div', 'list', ...b.rows.map((r) => el('div', '', el('span', '', r.name, el('small', '', r.note)), el('b', '', r.value)))),
  bars(b) {
    const most = Math.max(...b.rows.map((r) => sum(r.segs.map((s) => s[1]))));
    return el('div', `bars${b.rows.length > 10 ? ' many' : ''}`, head(b.name, b.note), ...b.rows.map((r) => {
      const line = el('div', 'line', ...r.segs.filter((s) => s[1]).map(([cls, v]) => {
        const x = el('i', cls);
        x.style.width = `${v / most * 100}%`;
        x.title = `${b.key ? b.key.find((k) => k[0] === cls)[1] : r.name}: ${fmt(v)}`;
        return x;
      }));
      return el('div', 'row', el('span', '', r.name, r.note ? el('small', '', r.note) : null), line, el('b', '', r.label));
    }), b.key ? key(b.key) : null);
  },
  columns(b) {
    const c = b.columns[colAt];
    const pick = el('select', '', ...b.columns.map((x, i) => { const o = el('option', '', x.name); o.value = i; return o; }));
    pick.value = colAt;
    pick.onchange = () => { colAt = +pick.value; show(); $('show').querySelector('select').focus(); };
    const most = Math.max(...c.kept.map((k, i) => k + c.fixed[i]));
    const hist = (after) => el('div', 'hist', ...c.names.map((name, i) => {
      const fixed = after ? c.fixed[i] : 0;
      const col = el('div');
      for (const [cls, v] of [['p1', fixed], ['p3', c.kept[i]]]) {
        if (v) { const x = el('i', cls); x.style.height = `${v / most * 100}%`; col.append(x); }
      }
      col.title = `${name}: ${fmt(c.kept[i] + fixed)} students${fixed ? `, ${fmt(fixed)} of them fixed` : ''}`;
      return col;
    }));
    const gaps = [c.empty && `${fmt(c.empty)} empty`, c.bad && `${fmt(c.bad)} impossible`].filter(Boolean).join(', ');
    return el('div', 'columns', el('label', '', 'Column', pick),
      head('Before', gaps || 'Nothing to fix'), hist(false),
      head('After', gaps ? `${fmt(c.empty + c.bad)} fixed` : 'Unchanged'), hist(true),
      el('div', 'ticks', ...c.ticks.map(([p, t]) => { const x = el('span', '', t); x.style.left = `${p * 100}%`; return x; })),
      key([['p3', 'Original values'], ['p1', 'Fixed values']]));
  },
};

// ---- right side -------------------------------------------------------------
const tabs = (names, on, pick) => el('div', 'tabs', ...names.map((name, i) => btn(name, i === on, () => pick(i))));

function chart(s) {
  const { blocks } = s.views[viewAt];
  const body = el('div', `view n${blocks.length}`, ...blocks.map((b) => draw[b.type](b)));
  const bars = body.querySelectorAll('.status');
  if (bars.length) bars[bars.length - 1].after(key(STATUS));
  return [s.views.length > 1 ? tabs(s.views.map((x) => x.name), viewAt, (i) => { viewAt = i; show(); }) : null, body];
}

function details(s) {
  const t = s.details[tabAt];
  const cells = (tag, texts) => el('tr', '', ...texts.map((x, i) => el(tag, t.cols[i].num ? 'num' : '', x)));
  return [tabs(s.details.map((x) => x.name), tabAt, (i) => { tabAt = i; show(); }),
    el('div', 'scroll', el('table', '', el('thead', '', cells('th', t.cols.map((c) => c.name))),
      el('tbody', '', ...t.rows.map((r) => cells('td', r)))))];
}

function why(s) {
  const list = s.why.length ? s.why : [{ q: 'No questions yet', a: 'Add them to app/DECISIONS.md under the name of this screen.' }];
  return [el('div', 'scroll why', ...list.flatMap((x) => [el('h2', '', x.q), el('p', '', x.a)]))];
}

// ---- page -------------------------------------------------------------------
function show() {
  const s = screens[at]; const v = s.views[viewAt];
  $('title').textContent = v.title || s.title;
  $('text').textContent = v.text || s.text;
  $('steps').replaceChildren(...screens.map((x, i) => btn(x.nav, i === at, () => go(i))));
  $('back').disabled = at === 0;
  $('next').disabled = at === screens.length - 1;
  for (const [id, text] of [['details', 'Details'], ['why', 'Why?']]) {
    $(id).hidden = false;
    $(id).textContent = panel === id ? 'Back to chart' : text;
    $(id).setAttribute('aria-pressed', panel === id);
  }
  $('show').replaceChildren(...({ details, why }[panel] || chart)(s).filter(Boolean));
  const scroll = $('show').querySelector('.scroll');
  if (scroll) scroll.tabIndex = 0;             // so the arrow keys can scroll it
  document.body.dataset.screen = s.nav;        // the app's self-test waits for this
}

function go(i) {
  if (i < 0 || i >= screens.length) return;
  at = i; viewAt = 0; tabAt = 0; panel = null;
  show();
}

function toggle(name) { panel = panel === name ? null : name; tabAt = 0; show(); }

async function load(again) {
  if (loading) return;
  loading = true;
  $('reload').textContent = 'Reading the data…';
  let label = 'Reload data (F9)';
  try {
    const r = await fetch(again ? '/api/reload' : '/api/screens', { method: again ? 'POST' : 'GET' });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error);
    screens = d;
    show();
    if (again) label = 'Data reloaded';
  } catch (e) {
    $('title').textContent = 'The data could not be read';
    $('text').textContent = e.message;
  }
  loading = false;
  $('reload').textContent = label;
  setTimeout(() => { if (!loading) $('reload').textContent = 'Reload data (F9)'; }, 2500);
}

$('back').onclick = () => go(at - 1);
$('next').onclick = () => go(at + 1);
$('details').onclick = () => toggle('details');
$('why').onclick = () => toggle('why');
$('reload').onclick = () => load(true);
addEventListener('keydown', (e) => {
  if (e.key === 'F9') { e.preventDefault(); load(true); return; }
  if (!screens.length || e.target.tagName === 'SELECT') return;
  if (e.key === 'Escape' && panel) toggle(panel);
  if (e.key === 'ArrowRight') go(at + 1);
  if (e.key === 'ArrowLeft') go(at - 1);
});
load(false);
