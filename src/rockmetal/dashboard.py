"""Interactive dashboard: a single self-contained HTML file (Plotly.js embedded, no internet needed)."""
import json
import os

import numpy as np

from . import config as C

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Acoustic Evolution of Rock and Metal</title>
<style>
  :root { --ink:#191919; --muted:#666; --line:#e6e6e6; --bg:#fafafa; --card:#fff; --metal:__METAL__; --rock:__ROCK__; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--ink); background:var(--bg); }
  header { padding:28px 32px 8px; }
  h1 { margin:0 0 4px; font-size:24px; }
  .sub { color:var(--muted); font-size:14px; }
  main { padding:8px 32px 40px; display:grid; gap:16px; grid-template-columns: repeat(12, 1fr); }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; }
  .card h2 { font-size:15px; margin:0 0 2px; }
  .card p.note { color:var(--muted); font-size:12.5px; margin:0 0 8px; }
  .kpis { grid-column: 1 / -1; display:grid; grid-template-columns: repeat(5, 1fr); gap:16px; }
  .kpi { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
  .kpi .v { font-size:26px; font-weight:650; }
  .kpi .l { color:var(--muted); font-size:12.5px; }
  .filters { grid-column: 1 / -1; display:flex; gap:16px; align-items:center; flex-wrap:wrap; font-size:13px; }
  select, button { font:inherit; padding:6px 10px; border:1px solid #ccc; border-radius:8px; background:#fff; color:var(--ink); }
  button.on { background:var(--ink); color:#fff; border-color:var(--ink); }
  .w12 { grid-column: span 12; } .w7 { grid-column: span 7; } .w5 { grid-column: span 5; } .w6 { grid-column: span 6; }
  table { border-collapse:collapse; width:100%; font-size:12.5px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); vertical-align:top; }
  th { color:var(--muted); font-weight:600; }
  .legend { display:flex; gap:14px; font-size:12.5px; color:var(--muted); margin:4px 0 6px; }
  .dot { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }
  @media (max-width: 900px) { .w7,.w5,.w6 { grid-column: span 12; } .kpis { grid-template-columns: repeat(2, 1fr); } }
</style>
<script>__PLOTLY__</script>
</head>
<body>
<header>
  <h1>The Acoustic Evolution of Rock and Metal (2000–2023)</h1>
  <div class="sub">Source: Spotify 1 Million Tracks (Kaggle) · processed with PySpark · __DATE__</div>
</header>
<main>
  <section class="kpis" id="kpis"></section>

  <div class="filters">
    <label>Feature <select id="feat"></select></label>
    <label>Highlighted subgenre <select id="hl"><option value="">(none)</option></select></label>
    <span class="legend"><span><span class="dot" style="background:var(--metal)"></span>Metal</span>
      <span><span class="dot" style="background:var(--rock)"></span>Rock</span></span>
  </div>

  <section class="card w12">
    <h2>Yearly averages</h2>
    <p class="note">Thin lines are subgenres, thick dotted lines are family averages. Hover to see the values.</p>
    <div id="trend" style="height:380px"></div>
  </section>

  <section class="card w7">
    <h2>Sound fingerprint of each subgenre</h2>
    <p class="note">Distance of each feature from the rock/metal average (z-score). Red is higher, blue is lower.</p>
    <div id="finger" style="height:520px"></div>
  </section>
  <section class="card w5">
    <h2>What explains popularity?</h2>
    <p class="note" id="rfnote"></p>
    <div id="imp" style="height:470px"></div>
  </section>

  <section class="card w12">
    <h2>Genre networks</h2>
    <p class="note" id="netnote"></p>
    <div class="filters" style="margin-bottom:6px">
      <button id="b_sound" class="on">Sound similarity</button>
      <button id="b_artist">Shared artists</button>
      <span class="legend"><span><span class="dot" style="background:var(--metal)"></span>Metal</span>
        <span><span class="dot" style="background:var(--rock)"></span>Rock</span>
        <span><span class="dot" style="background:__OTHER__"></span>Other genres</span></span>
    </div>
    <div id="net" style="height:640px"></div>
  </section>

  <section class="card w6">
    <h2>Are the subgenres converging?</h2>
    <p class="note" id="convnote"></p>
    <div id="conv" style="height:340px"></div>
  </section>
  <section class="card w6">
    <h2>Artists that appear in several genres</h2>
    <p class="note" id="xnote"></p>
    <div style="max-height:340px; overflow:auto"><table id="xtab"></table></div>
  </section>
</main>
<script>
const D = __DATA__;
const COL = {Metal: getComputedStyle(document.documentElement).getPropertyValue('--metal').trim(),
             Rock: getComputedStyle(document.documentElement).getPropertyValue('--rock').trim(),
             "Other": "__OTHER__"};
const BASE = {font:{family:'system-ui, -apple-system, Segoe UI, Roboto, sans-serif', size:12, color:'#191919'},
              paper_bgcolor:'#fff', plot_bgcolor:'#fff', margin:{l:56,r:16,t:10,b:44},
              xaxis:{gridcolor:'#eee', zeroline:false}, yaxis:{gridcolor:'#eee', zeroline:false}, showlegend:false,
              hoverlabel:{bgcolor:'#fff', bordercolor:'#ccc', font:{color:'#191919'}}};
const CFG = {displayModeBar:false, responsive:true};
const fmt = n => n.toLocaleString('en-US');
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

// KPI
document.getElementById('kpis').innerHTML = D.kpis.map(k =>
  `<div class="kpi"><div class="v">${k.v}</div><div class="l">${k.l}</div></div>`).join('');

// Filtreler
const featSel = document.getElementById('feat'), hlSel = document.getElementById('hl');
D.feats.forEach(f => featSel.add(new Option(D.labels[f], f)));
featSel.value = 'energy';
D.subgenres.forEach(g => hlSel.add(new Option(`${g} (${D.genre2fam[g]})`, g)));

function drawTrend() {
  const f = featSel.value, hl = hlSel.value, tr = [];
  D.subgenres.forEach(g => {
    const s = D.sub[g], on = g === hl;
    tr.push({x:s.year, y:s[f], mode:'lines', name:g, line:{color:COL[D.genre2fam[g]], width: on ? 3.5 : 1},
             opacity: hl && !on ? 0.25 : (on ? 1 : 0.55),
             hovertemplate:`<b>${g}</b><br>%{x}: %{y:.3f}<extra></extra>`});
  });
  Object.keys(D.fam).forEach(fam => {
    const s = D.fam[fam];
    tr.push({x:s.year, y:s[f], mode:'lines', name:fam + ' average', line:{color:COL[fam], width:3, dash:'dot'},
             hovertemplate:`<b>${fam} average</b><br>%{x}: %{y:.3f}<extra></extra>`});
  });
  Plotly.react('trend', tr, {...BASE, xaxis:{...BASE.xaxis, title:{text:'Release year'}},
                              yaxis:{...BASE.yaxis, type:'linear', title:{text:D.labels[f]}}, hovermode:'closest'}, CFG);
}
featSel.onchange = drawTrend; hlSel.onchange = drawTrend; drawTrend();

// Parmak izi
(function () {
  const z = D.finger, lim = Math.max(...z.z.flat().map(Math.abs));
  Plotly.newPlot('finger', [{type:'heatmap', z:z.z, x:z.cols.map(c => D.labels[c] || c), y:z.rows,
    zmin:-lim, zmax:lim, colorscale:[[0,'__D0__'],[0.5,'__D1__'],[1,'__D2__']], xgap:2, ygap:2,
    colorbar:{title:{text:'z', side:'right'}, thickness:10},
    hovertemplate:'<b>%{y}</b><br>%{x}: %{z:.2f}<extra></extra>'}],
    {...BASE, margin:{l:150,r:10,t:10,b:110}, yaxis:{autorange:'reversed'}, xaxis:{tickangle:-40}}, CFG);
})();

// Feature importance
document.getElementById('rfnote').textContent =
  `Random Forest (Spark MLlib). R² = ${D.rf.R2.toFixed(3)}, RMSE = ${D.rf.RMSE.toFixed(1)} (always guessing the average: ${D.rf.RMSE_baseline.toFixed(1)}).`;
Plotly.newPlot('imp', [{type:'bar', orientation:'h', x:D.imp.v, y:D.imp.k.map(k => D.labels[k] || k),
  marker:{color:COL.Metal}, text:D.imp.v.map(v => v.toFixed(2)), textposition:'outside', cliponaxis:false,
  hovertemplate:'%{y}: %{x:.3f}<extra></extra>'}],
  {...BASE, margin:{l:130,r:40,t:10,b:40}, xaxis:{...BASE.xaxis, title:{text:'importance'}}}, CFG);

// Networks
function drawNet(which) {
  const N = D.nets[which], idx = {}; N.nodes.forEach((n, i) => idx[n.id] = i);
  const ex = [], ey = [];
  N.edges.forEach(e => { const a = N.nodes[idx[e.a]], b = N.nodes[idx[e.b]];
    ex.push(a.x, b.x, null); ey.push(a.y, b.y, null); });
  const nmax = Math.max(...N.nodes.map(n => n.n));
  const tr = [{x:ex, y:ey, mode:'lines', line:{color:'#d6d6d6', width:1}, hoverinfo:'skip'}];
  ['Other', 'Rock', 'Metal'].forEach(fam => {
    const ns = N.nodes.filter(n => n.family === fam);
    tr.push({x:ns.map(n => n.x), y:ns.map(n => n.y), mode:'markers+text', text:ns.map(n => n.id),
      textposition:'top center', textfont:{size: fam === 'Other' ? 9 : 11, color: fam === 'Other' ? '#888' : '#191919'},
      marker:{color:COL[fam], size:ns.map(n => 8 + 22 * Math.sqrt(n.n / nmax)), line:{color:'#fff', width:2}},
      customdata:ns.map(n => [n.n, n.community, n.top]),
      hovertemplate:`<b>%{text}</b><br>${N.size_label}: %{customdata[0]:,}<br>community: %{customdata[1]}<br>strongest links: %{customdata[2]}<extra></extra>`});
  });
  const ax = {visible:false};
  Plotly.react('net', tr, {...BASE, margin:{l:10,r:10,t:10,b:10}, xaxis:ax, yaxis:ax, hovermode:'closest'}, CFG);
  document.getElementById('netnote').textContent = N.note;
  document.getElementById('b_sound').classList.toggle('on', which === 'sound');
  document.getElementById('b_artist').classList.toggle('on', which === 'artist');
}
document.getElementById('b_sound').onclick = () => drawNet('sound');
document.getElementById('b_artist').onclick = () => drawNet('artist');
drawNet('sound');

// Convergence
(function () {
  const c = D.conv, tr = [{x:c.year, y:c.all, mode:'lines', name:'All subgenres',
    line:{color:'#666', width:2, dash:'dash'}, hovertemplate:'All subgenres<br>%{x}: %{y:.2f}<extra></extra>'}];
  Object.keys(c.fam).forEach(f => tr.push({x:c.year, y:c.fam[f], mode:'lines', name:'within ' + f,
    line:{color:COL[f], width:2}, hovertemplate:`within ${f}<br>%{x}: %{y:.2f}<extra></extra>`}));
  Plotly.newPlot('conv', tr, {...BASE, showlegend:true, legend:{orientation:'h', y:1.12},
    xaxis:{...BASE.xaxis, type:'linear'}, yaxis:{...BASE.yaxis, type:'linear', title:{text:'mean distance'}}}, CFG);
  document.getElementById('convnote').textContent =
    `Mean distance between the subgenres’ average sound vectors, per year. A fall would mean convergence. Slope ${c.slope.toFixed(4)} per year, p = ${c.p.toFixed(3)}.`;
})();

// Crossover artists
document.getElementById('xnote').textContent =
  `${(100 * D.cross.share).toFixed(1)}% of rock/metal artists appear in more than one genre.`;
document.getElementById('xtab').innerHTML = '<tr><th>Artist</th><th>Genres</th><th>Tracks</th><th>Genre list</th></tr>' +
  D.cross.rows.map(r => `<tr><td>${esc(r.a)}</td><td>${r.t}</td><td>${fmt(r.s)}</td><td>${esc(r.g)}</td></tr>`).join('');
</script>
</body>
</html>
"""


def _r(x, nd=4):
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), nd) for v in x]


def _net_payload(G, pos, size_label, note):
    nodes = []
    for n in G:
        nb = sorted(G[n].items(), key=lambda kv: -kv[1]["weight"])[:3]
        nodes.append({"id": n, "x": round(float(pos[n][0]), 4), "y": round(float(pos[n][1]), 4),
                      "family": G.nodes[n].get("family", C.OTHER_FAMILY), "n": int(G.nodes[n].get("n", 0)),
                      "community": int(G.nodes[n].get("community", -1)),
                      "top": ", ".join(h for h, _ in nb)})
    edges = [{"a": a, "b": b, "w": round(float(d["weight"]), 4)} for a, b, d in G.edges(data=True)]
    return {"nodes": nodes, "edges": edges, "size_label": size_label, "note": note}


def build_dashboard(*, kpis, sub_year, fam_year, genre2fam, order, z, rf_metrics, importances,
                    sound, artist, conv, conv_stats, cross, cross_share, date, path=None):
    """Write all results into one HTML file. sound/artist: (G, pos, note) tuples."""
    import plotly
    feats = C.CLUST_FEATS
    data = {
        "kpis": kpis,
        "feats": feats, "labels": C.LABEL, "subgenres": order, "genre2fam": genre2fam,
        "sub": {g: {"year": d["year"].astype(int).tolist(), **{f: _r(d[f]) for f in feats}}
                for g, d in sub_year.sort_values("year").groupby("genre") if g in genre2fam},
        "fam": {f: {"year": d["year"].astype(int).tolist(), **{c: _r(d[c]) for c in feats}}
                for f, d in fam_year.sort_values("year").groupby("family")},
        "finger": {"z": [_r(row, 3) for row in z.values], "cols": list(z.columns),
                   "rows": [f"{g} ({genre2fam[g]})" for g in z.index]},
        "rf": {k: float(v) for k, v in rf_metrics.items()},
        "imp": {"k": list(importances.index), "v": _r(importances.values)},
        "nets": {"sound": _net_payload(*sound[:2], "tracks", sound[2]),
                 "artist": _net_payload(*artist[:2], "artists", artist[2])},
        "conv": {"year": conv["year"].astype(int).tolist(), "all": _r(conv["All subgenres"]),
                 "fam": {f: _r(conv[f]) for f in C.FAM_COLORS if f in conv},
                 "slope": float(conv_stats["slope"]), "p": float(conv_stats["p"])},
        "cross": {"share": float(cross_share),
                  "rows": [{"a": a, "t": int(r.n_genres), "s": int(r.tracks), "g": r.genres}
                           for a, r in cross.iterrows()]},
    }
    js_path = os.path.join(os.path.dirname(plotly.__file__), "package_data", "plotly.min.js")
    plotly_js = open(js_path, encoding="utf-8").read()
    # Small placeholders first, the data and the Plotly library last (so no placeholder is searched inside them)
    html = (TEMPLATE
            .replace("__METAL__", C.FAM_COLORS["Metal"]).replace("__ROCK__", C.FAM_COLORS["Rock"])
            .replace("__OTHER__", C.OTHER).replace("__DATE__", date)
            .replace("__D0__", C.DIV_STEPS[0]).replace("__D1__", C.DIV_STEPS[1]).replace("__D2__", C.DIV_STEPS[2])
            .replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__PLOTLY__", plotly_js.replace("</script", "<\\/script")))
    path = path or (C.HTML_DIR / "dashboard.html")
    C.HTML_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path
