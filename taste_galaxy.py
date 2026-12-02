"""Interactive 2D Taste Galaxy & Click-to-Play Audio Explorer for SonicTaste."""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from config import AUDIO_CACHE_DIR, AUDIO_OVERRIDES_DIR, DATA_DIR
from dataset import build_contrast_features, iter_group_kfold_splits, load_aligned_dataset, pool_layers
from embedder import DEFAULT_WINDOWS_NPZ_PATH
from models.knn import _l2_normalize
from models.sklearn_heads import RidgeBaselineModel
from models.torch_head import TorchTasteModel

GALAXY_CACHE_PATH = DATA_DIR / "taste_galaxy_cache.json"
CACHE_VERSION = 3


def _find_audio_file(track_id: int) -> Optional[Path]:
    for folder in (AUDIO_OVERRIDES_DIR, AUDIO_CACHE_DIR):
        if not folder.exists():
            continue
        for ext in (".mp3", ".m4a", ".wav", ".flac", ".ogg"):
            cand = folder / f"{track_id}{ext}"
            if cand.exists():
                return cand
    return None


def _compute_aligned_tsne(layer_vecs: np.ndarray, ratings: np.ndarray) -> np.ndarray:
    """Projects (N, 768) embeddings to 2D via PCA(50)->t-SNE and aligns 1*->5* up-and-right."""
    centered = _l2_normalize(layer_vecs.astype(np.float32) - layer_vecs.mean(axis=0, keepdims=True))
    pca_50 = PCA(n_components=50, random_state=42).fit_transform(centered)
    coords = TSNE(
        n_components=2,
        perplexity=35,
        init="pca",
        learning_rate="auto",
        random_state=42,
    ).fit_transform(pca_50)
    coords = coords - coords.mean(axis=0, keepdims=True)

    centered_r = ratings.astype(np.float32) - float(ratings.mean())
    gx = float(np.mean(coords[:, 0] * centered_r))
    gy = float(np.mean(coords[:, 1] * centered_r))
    if abs(gx) > 1e-8 or abs(gy) > 1e-8:
        cur_angle = float(np.arctan2(gy, gx))
        theta = (-np.pi / 4.0) - cur_angle
        c, s = float(np.cos(theta)), float(np.sin(theta))
        coords = coords @ np.array([[c, -s], [s, c]], dtype=np.float32).T

    scale = float(np.max(np.abs(coords))) or 1.0
    return coords / scale


def build_or_load_galaxy(force_recompute: bool = False) -> List[Dict[str, Any]]:
    """Computes (or loads cached) Early/Mid/Late 2D t-SNE coordinates + 5-fold OOF predictions."""
    base_ds = load_aligned_dataset(sync_from_db=True)
    n_base = len(base_ds.track_ids)

    if not force_recompute and GALAXY_CACHE_PATH.exists():
        try:
            cached = json.loads(GALAXY_CACHE_PATH.read_text(encoding="utf-8"))
            if cached.get("version") == CACHE_VERSION and cached.get("n_tracks") == n_base and cached.get("points"):
                print(f"[Taste Galaxy] Loaded cached 2D map ({n_base} tracks).")
                return cached["points"]
        except Exception:
            pass

    print(f"[Taste Galaxy] Computing Early/Mid/Late 2D t-SNE + 5-fold OOF predictions for {n_base} tracks...")
    coords_early = _compute_aligned_tsne(base_ds.embeddings[:, 0:3, :].mean(axis=1), base_ds.ratings)
    coords_mid = _compute_aligned_tsne(pool_layers(base_ds.embeddings, mode="mid"), base_ds.ratings)
    coords_late = _compute_aligned_tsne(base_ds.embeddings[:, 9:13, :].mean(axis=1), base_ds.ratings)

    oof_preds: Dict[int, Tuple[float, float, float]] = {}
    if DEFAULT_WINDOWS_NPZ_PATH.exists():
        win_ds = load_aligned_dataset(npz_path=DEFAULT_WINDOWS_NPZ_PATH, sync_from_db=True)
        w_ds, _, x_contrast = build_contrast_features(base_ds, win_ds)
        nw = len(w_ds.track_ids)
        oof_r = np.zeros(nw, dtype=np.float32)
        oof_t = np.zeros(nw, dtype=np.float32)
        for tr_idx, va_idx in iter_group_kfold_splits(w_ds, n_splits=5):
            oof_r[va_idx] = RidgeBaselineModel(layer_mode="mean").fit(x_contrast[tr_idx], w_ds.ratings[tr_idx]).predict(x_contrast[va_idx])
            tm = TorchTasteModel(arch="linear", normalize_mode="l2", seed=42).fit(w_ds.embeddings[tr_idx], w_ds.ratings[tr_idx])
            oof_t[va_idx] = tm.predict(w_ds.embeddings[va_idx])
        blend = np.clip(0.60 * oof_r + 0.40 * oof_t, 1.0, 5.0)
        r_clip = np.clip(oof_r, 1.0, 5.0)
        t_clip = np.clip(oof_t, 1.0, 5.0)
        for i, tid in enumerate(w_ds.track_ids):
            oof_preds[int(tid)] = (round(float(blend[i]), 2), round(float(r_clip[i]), 2), round(float(t_clip[i]), 2))

    points: List[Dict[str, Any]] = []
    for i, tid in enumerate(base_ds.track_ids):
        tid_int = int(tid)
        pred_tuple = oof_preds.get(tid_int)
        points.append(
            {
                "id": tid_int,
                "xm": round(float(coords_mid[i, 0]), 4),
                "ym": round(float(coords_mid[i, 1]), 4),
                "xe": round(float(coords_early[i, 0]), 4),
                "ye": round(float(coords_early[i, 1]), 4),
                "xl": round(float(coords_late[i, 0]), 4),
                "yl": round(float(coords_late[i, 1]), 4),
                "r": float(base_ds.ratings[i]),
                "p": pred_tuple[0] if pred_tuple else None,
                "pr": pred_tuple[1] if pred_tuple else None,
                "pt": pred_tuple[2] if pred_tuple else None,
                "a": str(base_ds.artists[i]),
                "t": str(base_ds.titles[i]),
                "has_audio": _find_audio_file(tid_int) is not None,
            }
        )

    GALAXY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    GALAXY_CACHE_PATH.write_text(
        json.dumps({"version": CACHE_VERSION, "n_tracks": n_base, "points": points}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[Taste Galaxy] Cached 2D map to {GALAXY_CACHE_PATH}")
    return points


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SonicTaste — Taste Galaxy</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#f1f5f9; --muted:#94a3b8; --accent:#6366f1; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:16px; }
  .wrap { max-width:1280px; margin:0 auto; display:grid; gap:12px; }
  .bar { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px 16px; }
  h1 { margin:0; font-size:18px; }
  .sub { font-size:12px; color:var(--muted); margin-top:2px; }
  .controls { display:flex; flex-wrap:wrap; align-items:center; gap:8px; }
  input, select, button { background:#0f172a; border:1px solid var(--border); color:var(--text); border-radius:8px; padding:6px 10px; font-size:12px; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); font-weight:600; }
  .pills { display:flex; flex-wrap:wrap; align-items:center; gap:6px; }
  .pill { display:flex; align-items:center; gap:6px; padding:4px 10px; border-radius:999px; border:1px solid var(--border); background:var(--card); font-size:12px; }
  .pill.off { opacity:0.35; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; }
  .canvas-box { position:relative; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
  canvas { width:100%; height:68vh; min-height:460px; display:block; cursor:grab; }
  canvas:active { cursor:grabbing; }
  #tooltip { position:absolute; pointer-events:none; background:#020617ee; border:1px solid var(--border); border-radius:8px; padding:7px 10px; font-size:12px; max-width:260px; display:none; z-index:10; }
  .pinned-tooltip { position:absolute; background:#020617f2; border:1px solid var(--accent); border-radius:8px; padding:7px 22px 7px 10px; font-size:12px; max-width:260px; z-index:8; box-shadow:0 4px 14px rgba(0,0,0,0.45); }
  #pinned-leaders { position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:7; }
  .pinned-close { position:absolute; top:3px; right:6px; background:transparent; border:none; color:var(--muted); cursor:pointer; font-size:13px; line-height:1; padding:1px 3px; }
  .pinned-close:hover { color:#fff; }
  .player { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; background:var(--card); border:1px solid var(--border); border-radius:12px; padding:10px 16px; }
  audio { height:34px; flex:1 1 320px; }
  .table-box { display:none; background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
  .table-scroll { overflow-x:auto; max-height:66vh; overflow-y:auto; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th { position:sticky; top:0; background:#0f172a; color:var(--muted); text-align:left; padding:9px 12px; border-bottom:1px solid var(--border); cursor:pointer; user-select:none; white-space:nowrap; }
  th:hover { color:var(--text); }
  td { padding:7px 12px; border-bottom:1px solid #1e293b88; }
  tr:hover td { background:#0f172a88; }
  .num { text-align:right; font-family:ui-monospace,monospace; }
  .pager { display:flex; align-items:center; justify-content:space-between; padding:10px 14px; border-top:1px solid var(--border); font-size:12px; color:var(--muted); }
  .combo-wrap { position:relative; display:inline-flex; align-items:center; background:#0f172a; border:1px solid var(--border); border-radius:8px; }
  .combo-wrap input { border:none; background:transparent; outline:none; width:195px; padding:6px 4px 6px 10px; }
  .combo-btn { background:transparent; border:none; color:var(--muted); padding:4px 6px; cursor:pointer; font-size:12px; line-height:1; border-radius:4px; }
  .combo-btn:hover { color:var(--text); background:#1e293b; }
  .combo-menu { display:none; position:absolute; top:calc(100% + 4px); left:0; width:245px; max-height:260px; overflow-y:auto; background:#0f172a; border:1px solid var(--border); border-radius:8px; box-shadow:0 10px 25px rgba(0,0,0,0.5); z-index:30; }
  .combo-menu.open { display:block; }
  .combo-item { padding:6px 10px; font-size:12px; cursor:pointer; display:flex; justify-content:space-between; align-items:center; }
  .combo-item:hover { background:#1e293b; color:#fff; }
  .combo-item.active { color:#a5b4fc; font-weight:600; }
</style>
</head>
<body>
<div class="wrap">
  <div class="bar">
    <div>
      <h1>SonicTaste — 2D Taste Explorer</h1>
      <div class="sub">Scroll to zoom, drag to pan, hover for details, <strong>click any dot to play</strong>, <strong>Shift+click or right-click to pin bubbles</strong>.</div>
    </div>
    <div class="controls">
      <select id="view-mode" onchange="onViewModeChange()">
        <option value="mid" selected>Galaxy: Mid Layers (3–8, Timbre)</option>
        <option value="early">Galaxy: Early Layers (0–2, Beat/EQ)</option>
        <option value="late">Galaxy: Late Layers (9–12, Structure)</option>
        <option value="diag">Diagnostic: Predicted vs. Actual ★</option>
        <option value="table">Table: Ranked Catalog &amp; Outliers</option>
      </select>
      <div class="combo-wrap" id="artist-combo-wrap">
        <input id="artist-filter" type="text" placeholder="Compare artists (e.g. IVE, aespa)..." autocomplete="off" oninput="onArtistInput()" onfocus="openArtistDropdown(false)" />
        <button type="button" class="combo-btn" onclick="clearArtistInput()" title="Clear artist">&times;</button>
        <button type="button" class="combo-btn" onclick="toggleArtistDropdown()" title="Show all artists">&#9662;</button>
        <div id="artist-dropdown" class="combo-menu"></div>
      </div>
      <select id="color-mode" onchange="draw()">
        <option value="rating" selected>Color: Actual Rating (1★–5★)</option>
        <option value="residual">Color: Outlier Gap (Pred - Actual)</option>
      </select>
      <label style="display:flex; align-items:center; gap:5px; font-size:12px; color:var(--muted); cursor:pointer;">
        <input id="outliers-only" type="checkbox" onchange="draw()" /> Outliers Only (|Gap| &ge; 1.2★)
      </label>
      <select id="date-field" onchange="draw()" title="Which date column to filter">
        <option value="sd" selected>Date: Scored On</option>
        <option value="rd">Date: Release Date</option>
      </select>
      <input id="date-from" type="date" onchange="draw()" title="From date (inclusive)" />
      <input id="date-to" type="date" onchange="draw()" title="To date (inclusive)" />
      <label style="display:flex; align-items:center; gap:5px; font-size:12px; color:var(--muted); cursor:pointer;" title="Fade non-matching dots instead of hiding them">
        <input id="dim-nonmatching" type="checkbox" onchange="draw()" /> Dim Non-Matching
      </label>
      <button onclick="clearFilters()">Clear</button>
      <button class="primary" onclick="resetView()">Reset View</button>
    </div>
  </div>

  <div class="pills" id="legend"></div>

  <div class="canvas-box" id="canvas-box">
    <canvas id="galaxy"></canvas>
    <svg id="pinned-leaders"></svg>
    <div id="pinned-tooltips"></div>
    <div id="tooltip"></div>
  </div>

  <div class="table-box" id="table-box">
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th class="num" onclick="setSort('id')">ID <span id="sort-id"></span></th>
            <th onclick="setSort('a')">Artist <span id="sort-a"></span></th>
            <th onclick="setSort('t')">Track <span id="sort-t"></span></th>
            <th class="num" onclick="setSort('r')">Actual ★ <span id="sort-r"></span></th>
            <th class="num" onclick="setSort('p')">Pred ★ <span id="sort-p"></span></th>
            <th class="num" onclick="setSort('pr')">Ridge ★ <span id="sort-pr"></span></th>
            <th class="num" onclick="setSort('pt')">Torch ★ <span id="sort-pt"></span></th>
            <th class="num" onclick="setSort('gap')">Gap (Pred-Act) <span id="sort-gap"></span></th>
            <th style="text-align:center;">Preview</th>
          </tr>
        </thead>
        <tbody id="table-body"></tbody>
      </table>
    </div>
    <div class="pager">
      <span id="pager-info">0 tracks</span>
      <div style="display:flex; gap:8px; align-items:center;">
        <button onclick="changePage(-1)">&larr; Prev</button>
        <span id="pager-page">Page 1</span>
        <button onclick="changePage(1)">Next &rarr;</button>
      </div>
    </div>
  </div>

  <div class="player">
    <div id="now-playing" class="sub" style="margin:0; min-width:240px;">Click any track dot to play its 30s preview...</div>
    <audio id="audio-player" controls></audio>
  </div>
</div>

<script>
const POINTS = __POINTS_JSON__;
const STAR_BUCKETS = [
  { star: 5.0, label: "5.0★", color: "#c084fc" },
  { star: 4.5, label: "4.5★", color: "#818cf8" },
  { star: 4.0, label: "4.0★", color: "#38bdf8" },
  { star: 3.5, label: "3.5★", color: "#34d399" },
  { star: 3.0, label: "3.0★", color: "#a3e635" },
  { star: 2.5, label: "2.5★", color: "#fde047" },
  { star: 2.0, label: "2.0★", color: "#fb923c" },
  { star: 1.5, label: "1.5★", color: "#f87171" },
  { star: 1.0, label: "1.0★", color: "#64748b" },
];
const ARTIST_RING_COLORS = ["#facc15", "#f472b6", "#4ade80", "#fb923c"];
const activeStars = new Set(STAR_BUCKETS.map(b => b.star));
function starBucket(r) { return Math.round(r * 2) / 2; }
const artists = Array.from(new Set(POINTS.map(p => p.a))).sort((a, b) => a.localeCompare(b));
const artistSetLower = new Set(artists.map(a => a.toLowerCase()));

function matchesQuery(p, q, includeTrack = false) {
  const aLow = p.a.toLowerCase();
  if (artistSetLower.has(q)) return aLow === q;
  if (aLow.includes(q)) return true;
  return includeTrack ? p.t.toLowerCase().includes(q) : false;
}

function renderArtistDropdown(showAll = true) {
  const input = document.getElementById("artist-filter");
  const menu = document.getElementById("artist-dropdown");
  if (!input || !menu) return;
  const raw = input.value || "";
  const parts = raw.split(",");
  const selectedLower = new Set(parts.map(s => s.trim().toLowerCase()).filter(Boolean));
  const tail = parts[parts.length - 1].trim().toLowerCase();
  const list = (showAll || !tail) ? artists : artists.filter(a => a.toLowerCase().includes(tail));
  if (!list.length) {
    menu.innerHTML = `<div class="combo-item" style="color:var(--muted); cursor:default;">No matching artists</div>`;
    return;
  }
  menu.innerHTML = list.map(a => {
    const isSel = selectedLower.has(a.toLowerCase());
    const attr = a.replace(/&/g, "&amp;").replace(/"/g, "&quot;");
    return `<div class="combo-item ${isSel ? 'active' : ''}" data-artist="${attr}" onclick="selectArtistOption(this.dataset.artist)"><span>${a}</span><span>${isSel ? '✓' : ''}</span></div>`;
  }).join("");
}
window.openArtistDropdown = function(showAll = true) {
  renderArtistDropdown(showAll);
  document.getElementById("artist-dropdown")?.classList.add("open");
};
window.toggleArtistDropdown = function() {
  const menu = document.getElementById("artist-dropdown");
  if (!menu) return;
  if (menu.classList.contains("open")) {
    menu.classList.remove("open");
  } else {
    openArtistDropdown(true);
  }
};
window.onArtistInput = function() {
  openArtistDropdown(false);
  draw();
};
window.selectArtistOption = function(name) {
  const input = document.getElementById("artist-filter");
  const raw = input.value || "";
  if (raw.includes(",")) {
    const prefix = raw.slice(0, raw.lastIndexOf(",") + 1).trimEnd();
    input.value = `${prefix} ${name}`.trim();
  } else {
    input.value = name;
  }
  document.getElementById("artist-dropdown")?.classList.remove("open");
  draw();
};
window.clearArtistInput = function() {
  document.getElementById("artist-filter").value = "";
  document.getElementById("artist-dropdown")?.classList.remove("open");
  draw();
};
document.addEventListener("click", (e) => {
  const wrap = document.getElementById("artist-combo-wrap");
  if (wrap && !wrap.contains(e.target)) {
    document.getElementById("artist-dropdown")?.classList.remove("open");
  }
});

function renderLegend(artistQueries = []) {
  const counts = {};
  for (const b of STAR_BUCKETS) counts[b.star] = 0;
  for (const p of POINTS) {
    const sb = starBucket(p.r);
    counts[sb] = (counts[sb] || 0) + 1;
  }
  const starControlsHtml = `<button class="pill" onclick="selectAllStars()" title="Select all star tiers">All</button><button class="pill" onclick="clearAllStars()" title="Deselect all star tiers">None</button>`;
  const starHtml = STAR_BUCKETS.map(b => {
    const on = activeStars.has(b.star);
    return `<button class="pill ${on ? '' : 'off'}" onclick="toggleStar(${b.star})">
      <span class="dot" style="background:${b.color};"></span>
      <span>${b.label} (${counts[b.star] || 0})</span>
    </button>`;
  }).join("");
  const artistHtml = artistQueries.map((q, idx) => {
    const col = ARTIST_RING_COLORS[idx % ARTIST_RING_COLORS.length];
    return `<span class="pill"><span class="dot" style="background:${col};"></span><span>${q}</span></span>`;
  }).join("");
  document.getElementById("legend").innerHTML = starControlsHtml + starHtml + artistHtml;
}
window.toggleStar = function(star) {
  if (activeStars.has(star)) activeStars.delete(star); else activeStars.add(star);
  draw();
};
window.selectAllStars = function() {
  for (const b of STAR_BUCKETS) activeStars.add(b.star);
  draw();
};
window.clearAllStars = function() {
  activeStars.clear();
  draw();
};
const pinnedIds = new Set();
window.clearFilters = function() {
  document.getElementById("artist-filter").value = "";
  document.getElementById("date-from").value = "";
  document.getElementById("date-to").value = "";
  document.getElementById("outliers-only").checked = false;
  pinnedIds.clear();
  draw();
};
window.unpinTrack = function(id) {
  pinnedIds.delete(id);
  draw();
};

function normalizeDateBound(raw, isEnd) {
  if (!raw) return "";
  if (/^\d{4}$/.test(raw)) return isEnd ? `${raw}-12-31` : `${raw}-01-01`;
  if (/^\d{4}-\d{2}$/.test(raw)) return isEnd ? `${raw}-31` : `${raw}-01`;
  return raw.slice(0, 10);
}

function matchesDateRange(p, dateField, dateFrom, dateTo) {
  if (!dateFrom && !dateTo) return true;
  const raw = (dateField === "rd" ? p.rd : p.sd) || "";
  if (!raw) return false;
  if (dateFrom && normalizeDateBound(raw, false) < dateFrom) return false;
  if (dateTo && normalizeDateBound(raw, true) > dateTo) return false;
  return true;
}

function isPointVisible(p, outliersOnly, dateField, dateFrom, dateTo) {
  if (!activeStars.has(starBucket(p.r))) return false;
  if (outliersOnly && (p.p === null || Math.abs(p.p - p.r) < 1.2)) return false;
  if (!matchesDateRange(p, dateField, dateFrom, dateTo)) return false;
  return true;
}

const canvas = document.getElementById("galaxy");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
let zoom = 1.0, panX = 0, panY = 0, dragging = false, moved = false, lastX = 0, lastY = 0;
let screenPts = [];
let sortCol = "p", sortDir = -1, curPage = 1;
const PAGE_SIZE = 50;

function onViewModeChange() {
  curPage = 1;
  resetView();
}
window.onViewModeChange = onViewModeChange;

function setSort(col) {
  if (sortCol === col) sortDir *= -1;
  else { sortCol = col; sortDir = (col === "a" || col === "t") ? 1 : -1; }
  curPage = 1;
  draw();
}
window.setSort = setSort;

function changePage(delta) {
  curPage = Math.max(1, curPage + delta);
  draw();
}
window.changePage = changePage;

function resetView() { zoom = 1.0; panX = 0; panY = 0; draw(); }
window.resetView = resetView;

function getNormCoords(p, viewMode) {
  if (viewMode === "early") return [p.xe, p.ye];
  if (viewMode === "late") return [p.xl, p.yl];
  if (viewMode === "diag") {
    const pred = p.p !== null ? p.p : p.r;
    const jitter = (((p.id * 2654435761) % 100) - 50) / 360.0;
    const nx = ((pred - 3.0) / 2.2);
    const ny = -((p.r + jitter - 3.0) / 2.2);
    return [nx, ny];
  }
  return [p.xm, p.ym];
}

function toScreen(nx, ny, w, h) {
  const s = Math.min(w, h) * 0.44 * zoom;
  return [w / 2 + panX + nx * s, h / 2 + panY + ny * s];
}

function colorFor(p, mode) {
  if (mode === "residual" && p.p !== null) {
    const gap = p.p - p.r;
    if (gap >= 1.2) return "#22c55e";
    if (gap >= 0.5) return "#86efac";
    if (gap <= -1.2) return "#ef4444";
    if (gap <= -0.5) return "#fca5a5";
    return "#64748b";
  }
  const found = STAR_BUCKETS.find(b => b.star === starBucket(p.r));
  return found ? found.color : "#64748b";
}

function drawDiagGrid(w, h) {
  ctx.save();
  ctx.strokeStyle = "#334155";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, monospace";
  ctx.lineWidth = 1;
  for (let v = 1; v <= 5; v++) {
    const nx = (v - 3.0) / 2.2;
    const ny = -(v - 3.0) / 2.2;
    const [sx] = toScreen(nx, 0, w, h);
    const [, sy] = toScreen(0, ny, w, h);
    ctx.beginPath(); ctx.moveTo(sx, 20); ctx.lineTo(sx, h - 24); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(36, sy); ctx.lineTo(w - 20, sy); ctx.stroke();
    ctx.fillText(`${v}.0★`, sx - 12, h - 8);
    ctx.fillText(`${v}★`, 8, sy + 4);
  }
  // Diagonal y = x line
  const [x1, y1] = toScreen((1 - 3.0) / 2.2, -(1 - 3.0) / 2.2, w, h);
  const [x2, y2] = toScreen((5 - 3.0) / 2.2, -(5 - 3.0) / 2.2, w, h);
  ctx.strokeStyle = "#64748b";
  ctx.setLineDash([5, 5]);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillText("Predicted ★ →", w / 2 - 40, h - 8);
  ctx.restore();
}

function renderTable(queriesLower, outliersOnly, dateField, dateFrom, dateTo) {
  const rows = POINTS.filter(p => {
    if (!isPointVisible(p, outliersOnly, dateField, dateFrom, dateTo)) return false;
    if (queriesLower.length && !queriesLower.some(q => matchesQuery(p, q, true))) return false;
    return true;
  });

  const valOf = (p, col) => {
    if (col === "gap") return p.p !== null ? (p.p - p.r) : null;
    return p[col];
  };
  rows.sort((x, y) => {
    const vx = valOf(x, sortCol), vy = valOf(y, sortCol);
    if (vx === null && vy === null) return 0;
    if (vx === null) return 1;
    if (vy === null) return -1;
    if (typeof vx === "string") return vx.localeCompare(vy) * sortDir;
    return (vx - vy) * sortDir;
  });

  for (const col of ["id", "a", "t", "r", "p", "pr", "pt", "gap"]) {
    const el = document.getElementById(`sort-${col}`);
    if (el) el.textContent = (col === sortCol) ? (sortDir > 0 ? "▲" : "▼") : "";
  }

  const totalPages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  curPage = Math.min(curPage, totalPages);
  const start = (curPage - 1) * PAGE_SIZE;
  const slice = rows.slice(start, start + PAGE_SIZE);

  document.getElementById("pager-info").textContent = `Showing ${rows.length ? start + 1 : 0}–${Math.min(start + PAGE_SIZE, rows.length)} of ${rows.length} tracks`;
  document.getElementById("pager-page").textContent = `Page ${curPage} / ${totalPages}`;

  document.getElementById("table-body").innerHTML = slice.map(p => {
    const gap = p.p !== null ? (p.p - p.r) : null;
    const gapColor = gap === null ? "#94a3b8" : (gap >= 1.2 ? "#4ade80" : (gap <= -1.2 ? "#f87171" : "#94a3b8"));
    const gapTxt = gap !== null ? `${gap >= 0 ? "+" : ""}${gap.toFixed(2)}` : "--";
    const playBtn = p.has_audio
      ? `<button onclick="playTrackById(${p.id})" style="padding:3px 9px;">&#9654;</button>`
      : `<span style="color:#475569;">—</span>`;
    return `<tr>
      <td class="num" style="color:#64748b; font-family:ui-monospace,monospace;">${p.id}</td>
      <td><strong>${p.a}</strong></td>
      <td>${p.t}</td>
      <td class="num">${p.r.toFixed(1)}★</td>
      <td class="num" style="color:#a5b4fc; font-weight:600;">${p.p !== null ? p.p.toFixed(2) : "--"}</td>
      <td class="num">${p.pr !== null ? p.pr.toFixed(2) : "--"}</td>
      <td class="num">${p.pt !== null ? p.pt.toFixed(2) : "--"}</td>
      <td class="num" style="color:${gapColor}; font-weight:600;">${gapTxt}</td>
      <td style="text-align:center;">${playBtn}</td>
    </tr>`;
  }).join("");
}

window.playTrackById = function(id) {
  const p = POINTS.find(x => x.id === id);
  if (p) playTrack(p);
};

function draw() {
  const viewMode = document.getElementById("view-mode").value;
  const isTable = viewMode === "table";
  document.getElementById("canvas-box").style.display = isTable ? "none" : "block";
  document.getElementById("table-box").style.display = isTable ? "block" : "none";

  const queries = document.getElementById("artist-filter").value.split(",").map(s => s.trim()).filter(Boolean);
  renderLegend(queries);
  const queriesLower = queries.map(q => q.toLowerCase());
  const outliersOnly = document.getElementById("outliers-only").checked;
  const dateField = document.getElementById("date-field").value;
  const dateFrom = document.getElementById("date-from").value;
  const dateTo = document.getElementById("date-to").value;
  const dimNonMatching = document.getElementById("dim-nonmatching").checked;

  if (isTable) {
    renderTable(queriesLower, outliersOnly, dateField, dateFrom, dateTo);
    return;
  }

  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  if (viewMode === "diag") drawDiagGrid(w, h);

  const hasArtistFilter = queriesLower.length > 0;
  const mode = document.getElementById("color-mode").value;
  screenPts = [];
  const dimmed = [];
  const activePts = [];
  const highlighted = [];

  for (const p of POINTS) {
    if (viewMode === "diag" && p.p === null) continue;
    const matches = isPointVisible(p, outliersOnly, dateField, dateFrom, dateTo);
    if (!matches && !dimNonMatching) continue;
    const [nx, ny] = getNormCoords(p, viewMode);
    const [sx, sy] = toScreen(nx, ny, w, h);
    if (!matches) {
      dimmed.push({ sx, sy, p });
      continue;
    }
    const matchIdx = hasArtistFilter ? queriesLower.findIndex(q => matchesQuery(p, q, false)) : -1;
    screenPts.push({ sx, sy, p });
    if (matchIdx >= 0) {
      highlighted.push({ sx, sy, p, ringColor: ARTIST_RING_COLORS[matchIdx % ARTIST_RING_COLORS.length] });
    } else {
      activePts.push({ sx, sy, p });
    }
  }
  for (const dp of dimmed) {
    ctx.globalAlpha = 0.12;
    ctx.fillStyle = colorFor(dp.p, mode);
    ctx.beginPath();
    ctx.arc(dp.sx, dp.sy, 2.4, 0, Math.PI * 2);
    ctx.fill();
  }
  for (const ap of activePts) {
    ctx.globalAlpha = hasArtistFilter ? 0.14 : 0.78;
    ctx.fillStyle = colorFor(ap.p, mode);
    ctx.beginPath();
    ctx.arc(ap.sx, ap.sy, hasArtistFilter ? 2.6 : Math.min(5.2, 2.8 + Math.log2(zoom + 1) * 0.8), 0, Math.PI * 2);
    ctx.fill();
  }
  for (const hp of highlighted) {
    ctx.globalAlpha = 1.0;
    ctx.fillStyle = colorFor(hp.p, mode);
    ctx.beginPath();
    ctx.arc(hp.sx, hp.sy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = hp.ringColor;
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }
  ctx.globalAlpha = 1.0;
  for (const sp of screenPts) {
    if (!pinnedIds.has(sp.p.id)) continue;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    ctx.arc(sp.sx, sp.sy, 6.5, 0, Math.PI * 2);
    ctx.stroke();
  }
  renderPinnedTooltips(w, h);
}

function formatTooltipHtml(p) {
  const predTxt = p.p !== null ? ` | OOF Pred: ${p.p.toFixed(2)}★` : "";
  return `<strong>${p.a}</strong><br>${p.t} <span style="color:#64748b; font-size:11px;">(ID: ${p.id})</span><br><span style="color:#94a3b8;">Actual: ${p.r.toFixed(1)}★${predTxt}</span>`;
}

function renderPinnedTooltips(w, h) {
  const host = document.getElementById("pinned-tooltips");
  const svg = document.getElementById("pinned-leaders");
  if (!host) return;
  const visible = screenPts
    .filter(sp => pinnedIds.has(sp.p.id) && sp.sx >= 0 && sp.sy >= 0 && sp.sx <= w && sp.sy <= h)
    .sort((a, b) => a.sy - b.sy || a.sx - b.sx);
  if (!visible.length) {
    host.innerHTML = "";
    if (svg) svg.innerHTML = "";
    return;
  }

  host.innerHTML = visible.map(sp => `
    <div class="pinned-tooltip" data-id="${sp.p.id}" style="left:0px; top:0px;">
      <button type="button" class="pinned-close" onclick="unpinTrack(${sp.p.id})" title="Unpin">&times;</button>
      ${formatTooltipHtml(sp.p)}
    </div>
  `).join("");

  const placed = [];
  const gap = 8;
  const overlaps = (a, b) => !(a.r + gap <= b.l || a.l >= b.r + gap || a.b + gap <= b.t || a.t >= b.b + gap);
  const lines = [];

  visible.forEach((sp, i) => {
    const el = host.children[i];
    const bw = el.offsetWidth || 220;
    const bh = el.offsetHeight || 62;
    const clampX = (x) => Math.max(8, Math.min(w - bw - 8, x));
    const clampY = (y) => Math.max(8, Math.min(h - bh - 8, y));

    const candidates = [
      [sp.sx + 14, sp.sy - bh - 10],   // top-right
      [sp.sx + 14, sp.sy + 12],        // bottom-right
      [sp.sx - bw - 14, sp.sy - bh - 10], // top-left
      [sp.sx - bw - 14, sp.sy + 12],   // bottom-left
    ];
    // Add vertical push-down / push-up fallbacks if all 4 corners collide
    for (let step = 1; step <= 6; step++) {
      candidates.push([sp.sx + 14, sp.sy + 12 + step * (bh + gap)]);
      candidates.push([sp.sx + 14, sp.sy - bh - 10 - step * (bh + gap)]);
      candidates.push([sp.sx - bw - 14, sp.sy + 12 + step * (bh + gap)]);
    }

    let chosen = null;
    for (const [cx, cy] of candidates) {
      const l = clampX(cx), t = clampY(cy);
      const box = { l, t, r: l + bw, b: t + bh };
      if (!placed.some(p => overlaps(box, p))) {
        chosen = box;
        break;
      }
    }
    if (!chosen) {
      const l = clampX(sp.sx + 14), t = clampY(sp.sy + 12);
      chosen = { l, t, r: l + bw, b: t + bh };
    }
    placed.push(chosen);
    el.style.left = `${chosen.l}px`;
    el.style.top = `${chosen.t}px`;

    const ax = Math.max(chosen.l, Math.min(chosen.r, sp.sx));
    const ay = Math.max(chosen.t, Math.min(chosen.b, sp.sy));
    lines.push(`<line x1="${sp.sx.toFixed(1)}" y1="${sp.sy.toFixed(1)}" x2="${ax.toFixed(1)}" y2="${ay.toFixed(1)}" stroke="#6366f1" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.85" />`);
  });

  if (svg) svg.innerHTML = lines.join("");
}

function findNearest(mx, my) {
  let best = null, bestD2 = 100;
  for (const sp of screenPts) {
    const dx = sp.sx - mx, dy = sp.sy - my;
    const d2 = dx * dx + dy * dy;
    if (d2 < bestD2) { bestD2 = d2; best = sp; }
  }
  return best;
}

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left - rect.width / 2;
  const my = e.clientY - rect.top - rect.height / 2;
  panX = mx - (mx - panX) * factor;
  panY = my - (my - panY) * factor;
  zoom = Math.max(0.5, Math.min(20, zoom * factor));
  draw();
}, { passive: false });

canvas.addEventListener("mousedown", (e) => {
  if (e.button === 0) {
    dragging = true; moved = false; lastX = e.clientX; lastY = e.clientY;
  }
});
canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const hit = findNearest(e.clientX - rect.left, e.clientY - rect.top);
  if (hit) {
    if (pinnedIds.has(hit.p.id)) pinnedIds.delete(hit.p.id); else pinnedIds.add(hit.p.id);
    draw();
  }
});
window.addEventListener("mouseup", (e) => {
  if (e.button === 0 && dragging && !moved) {
    const rect = canvas.getBoundingClientRect();
    const hit = findNearest(e.clientX - rect.left, e.clientY - rect.top);
    if (hit) {
      if (e.shiftKey) {
        if (pinnedIds.has(hit.p.id)) pinnedIds.delete(hit.p.id); else pinnedIds.add(hit.p.id);
        draw();
      } else {
        playTrack(hit.p);
      }
    }
  }
  dragging = false;
});
window.addEventListener("mousemove", (e) => {
  if (dragging) {
    if (Math.abs(e.clientX - lastX) + Math.abs(e.clientY - lastY) > 3) moved = true;
    panX += e.clientX - lastX; panY += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    draw();
    return;
  }
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  if (mx < 0 || my < 0 || mx > rect.width || my > rect.height) { tooltip.style.display = "none"; return; }
  const best = findNearest(mx, my);
  if (!best || pinnedIds.has(best.p.id)) { tooltip.style.display = "none"; return; }
  tooltip.innerHTML = formatTooltipHtml(best.p);
  tooltip.style.left = `${Math.min(rect.width - 240, best.sx + 12)}px`;
  tooltip.style.top = `${Math.max(8, best.sy - 12)}px`;
  tooltip.style.display = "block";
});

function playTrack(p) {
  const np = document.getElementById("now-playing");
  const audio = document.getElementById("audio-player");
  const predTxt = p.p !== null ? ` | OOF Pred: ${p.p.toFixed(2)}★` : "";
  if (!p.has_audio) {
    np.textContent = `${p.a} - ${p.t} (${p.r.toFixed(1)}★${predTxt}) — No cached preview`;
    return;
  }
  np.innerHTML = `<strong>${p.a} - ${p.t}</strong> (${p.r.toFixed(1)}★${predTxt})`;
  audio.src = `/audio/${p.id}`;
  audio.play().catch(() => {});
}

window.addEventListener("resize", draw);
draw();
</script>
</body>
</html>
"""


def _enrich_live_dates(points: List[Dict[str, Any]]) -> None:
    """Attaches live release_date (rd) and last_scored_at (sd) from kpop_ratings.db."""
    import sqlite3
    from config import KPOP_DB_PATH
    if not KPOP_DB_PATH.exists():
        return
    conn = sqlite3.connect(f"file:{KPOP_DB_PATH}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT tr.id, COALESCE(al.release_date, ''), COALESCE(tr.last_scored_at, '') "
            "FROM tracks tr JOIN albums al ON tr.album_id = al.id"
        ).fetchall()
        date_map = {int(tid): (rd, sd) for tid, rd, sd in rows}
    finally:
        conn.close()
    for p in points:
        rd, sd = date_map.get(int(p["id"]), ("", ""))
        p["rd"] = rd
        p["sd"] = sd


def serve_galaxy(port: int = 5006, recompute: bool = False) -> None:
    points = build_or_load_galaxy(force_recompute=recompute)
    _enrich_live_dates(points)
    html_bytes = HTML_TEMPLATE.replace("__POINTS_JSON__", json.dumps(points, ensure_ascii=False)).encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return
            if path.startswith("/audio/"):
                try:
                    tid = int(unquote(path[len("/audio/"):]).strip("/"))
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                audio_file = _find_audio_file(tid)
                if not audio_file:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                data = audio_file.read_bytes()
                total = len(data)
                ctype = mimetypes.guess_type(str(audio_file))[0] or "audio/mpeg"
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[len("bytes="):].split(",")[0].strip()
                    s_str, _, e_str = spec.partition("-")
                    start = max(0, min(int(s_str) if s_str else 0, total - 1))
                    end = max(start, min(int(e_str) if e_str else total - 1, total - 1))
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(total))
                self.send_header("Accept-Ranges", "bytes")
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, format: str, *args: Any) -> None:
            return

    httpd = ThreadingHTTPServer(("127.0.0.1", port), _Handler)
    print(f"SonicTaste Taste Galaxy running at http://127.0.0.1:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Taste Galaxy.")
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch SonicTaste 2D Taste Galaxy viewer.")
    parser.add_argument("--port", type=int, default=5006)
    parser.add_argument("--recompute", action="store_true", help="Force recomputing t-SNE and OOF predictions.")
    args = parser.parse_args()
    serve_galaxy(port=args.port, recompute=args.recompute)


if __name__ == "__main__":
    main()
