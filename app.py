import config  # Initializes zero-trace local .cache paths before other imports

import base64
import io
import json
import random
import socket
import threading
import uuid
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from predict import VenoScanEngine, render_triage_card_bytes
from species_kb import country_name

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VenoScan — Clinical Snake Triage &amp; Identification</title>
<style>
  :root {
    --paper: #f5f4ef;
    --surface: #ffffff;
    --subtle: #eeece4;
    --line: #dcd9cf;
    --line-strong: #c4c0b4;
    --ink: #1a1d1b;
    --muted: #5a605c;
    --primary: #164e42;
    --primary-hover: #0f3a31;
    --ven: #b91c1c;
    --ven-bg: #fef2f2;
    --ven-line: #f3c4c4;
    --harm: #15614c;
    --harm-bg: #effaf5;
    --harm-line: #b7e4d3;
    --warn: #9a5b07;
    --warn-bg: #fffbeb;
    --warn-line: #f3d48c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }

  .topbar {
    background: var(--surface);
    border-bottom: 1px solid var(--line);
    padding: 10px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
  .brand h1 {
    margin: 0;
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.38rem;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .brand span { color: var(--muted); font-size: 0.83rem; }
  .top-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .chip {
    font-size: 0.74rem;
    color: var(--muted);
    background: var(--subtle);
    border: 1px solid var(--line);
    padding: 4px 9px;
    border-radius: 6px;
    font-variant-numeric: tabular-nums;
  }
  .btn-shutdown {
    background: transparent;
    color: var(--ven);
    border: 1px solid var(--ven-line);
    padding: 4px 11px;
    border-radius: 6px;
    font-size: 0.77rem;
    font-weight: 600;
    cursor: pointer;
  }
  .btn-shutdown:hover { background: var(--ven-bg); border-color: var(--ven); }

  .container {
    max-width: 1420px;
    margin: 14px auto 22px;
    padding: 0 20px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .row-top {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    align-items: stretch;
  }
  @media (max-width: 980px) { .row-top { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 10px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
  }
  .card-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 11px;
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    flex-wrap: wrap;
  }
  .card-head small {
    font-weight: 500;
    text-transform: none;
    letter-spacing: 0;
    font-size: 0.76rem;
  }

  .dropzone {
    border: 1.5px dashed var(--line-strong);
    border-radius: 8px;
    padding: 15px 14px;
    text-align: center;
    cursor: pointer;
    background: var(--paper);
    transition: border-color 0.15s, background 0.15s;
  }
  .dropzone:hover, .dropzone.drag { border-color: var(--primary); background: #eef5f2; }
  .dropzone strong { display: block; font-size: 0.91rem; color: var(--ink); margin-bottom: 3px; }
  .dropzone small { color: var(--muted); font-size: 0.77rem; display: block; }
  .dropzone .same-rule { color: var(--primary); font-weight: 600; margin-top: 3px; }

  .thumbs { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }
  .thumb-wrap { position: relative; width: 54px; height: 54px; }
  .thumb-wrap img {
    width: 54px; height: 54px; object-fit: cover;
    border-radius: 6px; border: 1px solid var(--line-strong);
  }
  .thumb-num {
    position: absolute; bottom: 2px; left: 2px; background: rgba(20,23,22,0.78);
    color: #fff; font-size: 10px; font-weight: 700; padding: 0 4px; border-radius: 3px;
  }
  .thumb-del {
    position: absolute; top: -5px; right: -5px; width: 18px; height: 18px;
    border-radius: 50%; border: 1px solid var(--line-strong); background: var(--surface);
    color: var(--ink); font-size: 11px; line-height: 1; cursor: pointer;
    display: flex; align-items: center; justify-content: center; font-weight: 700;
  }
  .thumb-del:hover { background: var(--ven); color: #fff; border-color: var(--ven); }

  .field { margin-top: 12px; }
  .field-head {
    display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 4px; flex-wrap: wrap;
  }
  .field-head label { font-size: 0.8rem; font-weight: 600; color: var(--ink); }
  .mode-pill {
    font-size: 0.72rem; font-weight: 600; padding: 2px 8px; border-radius: 999px;
    background: var(--subtle); color: var(--muted); border: 1px solid var(--line);
  }
  .mode-pill.geo {
    background: var(--harm-bg); color: var(--primary); border-color: var(--harm-line);
  }
  .combo { position: relative; }
  .combo-wrap { position: relative; display: flex; align-items: center; }
  .combo-input {
    width: 100%; padding: 8px 34px 8px 11px; border: 1px solid var(--line-strong);
    border-radius: 6px; background: var(--surface); color: var(--ink);
    font-size: 0.86rem; outline: none;
  }
  .combo-input::-webkit-search-cancel-button { -webkit-appearance: none; appearance: none; }
  .combo-input:focus { border-color: var(--primary); box-shadow: 0 0 0 2px rgba(22,78,66,0.14); }
  .combo-clear {
    position: absolute; right: 6px; border: none; background: transparent;
    color: var(--muted); font-size: 16px; cursor: pointer; padding: 2px 6px; display: none;
  }
  .combo-clear:hover { color: var(--ink); }
  .combo-list {
    display: none; position: absolute; top: calc(100% + 4px); left: 0; right: 0;
    max-height: 230px; overflow-y: auto; background: var(--surface);
    border: 1px solid var(--primary); border-radius: 7px;
    box-shadow: 0 12px 26px rgba(0,0,0,0.16); z-index: 300;
  }
  .combo-list.open { display: block; }
  .combo-item {
    padding: 8px 12px; cursor: pointer; font-size: 0.85rem;
    display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid #f2f0ea;
  }
  .combo-item:last-child { border-bottom: none; }
  .combo-item:hover, .combo-item.active { background: #e8f3ee; color: var(--primary); font-weight: 600; }
  .combo-item .cc { color: var(--muted); font-size: 0.74rem; font-family: monospace; }
  .combo-empty { padding: 9px 12px; color: var(--muted); font-size: 0.82rem; }

  .toggles-row {
    margin-top: 11px; display: grid; grid-template-columns: 1fr 1fr; gap: 9px;
  }
  @media (max-width: 600px) { .toggles-row { grid-template-columns: 1fr; } }
  .toggle-item {
    display: flex; align-items: flex-start; gap: 6px;
    font-size: 0.77rem; color: var(--muted); cursor: pointer;
    background: var(--paper); border: 1px solid var(--line); border-radius: 6px; padding: 7px 9px;
  }
  .toggle-item input { margin-top: 2px; accent-color: var(--primary); }

  .actions-grid { margin-top: 11px; display: grid; grid-template-columns: 1fr auto; gap: 8px; }
  .btn {
    border-radius: 7px; padding: 9px 14px; font-size: 0.85rem; font-weight: 600;
    cursor: pointer; border: 1px solid transparent; transition: 0.15s;
  }
  .btn-main { background: var(--primary); color: #ffffff; }
  .btn-main:hover:not(:disabled) { background: var(--primary-hover); }
  .btn-ghost { background: var(--surface); color: var(--ink); border-color: var(--line-strong); }
  .btn-ghost:hover:not(:disabled) { background: var(--subtle); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-sm { padding: 6px 10px; font-size: 0.78rem; }

  .demo-bar {
    margin-top: auto; padding-top: 11px; border-top: 1px solid var(--line);
    display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
  }
  .demo-bar span { font-size: 0.76rem; color: var(--muted); }
  .demo-btns { display: flex; gap: 7px; }

  .loading-bar {
    display: none; margin-top: 9px; padding: 7px 11px; border-radius: 6px;
    background: var(--subtle); border: 1px solid var(--line);
    color: var(--primary); font-size: 0.8rem; font-weight: 600;
  }
  .gt-note {
    display: none; margin-top: 9px; padding: 7px 11px; border-radius: 6px;
    background: #eef4fa; border: 1px solid #cbd8e6; color: #1e3a5f; font-size: 0.78rem;
  }

  .idle-box {
    flex: 1; display: flex; flex-direction: column; justify-content: center; padding: 8px 4px;
  }
  .idle-box h2 {
    margin: 0 0 6px; font-family: Georgia, "Times New Roman", serif;
    font-size: 1.25rem; color: var(--ink);
  }
  .idle-box p { margin: 0 0 14px; color: var(--muted); font-size: 0.85rem; }
  .stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
  .stat-tile {
    background: var(--paper); border: 1px solid var(--line); border-radius: 8px;
    padding: 11px 12px; text-align: center;
  }
  .stat-tile strong { display: block; font-size: 1.15rem; color: var(--primary); font-variant-numeric: tabular-nums; }
  .stat-tile small { font-size: 0.74rem; color: var(--muted); }

  .verdict-banner {
    border-radius: 8px; padding: 12px 14px; border: 1px solid var(--line);
    border-left: 5px solid var(--line-strong); background: var(--paper);
  }
  .verdict-banner.ven { background: var(--ven-bg); border-color: var(--ven-line); border-left-color: var(--ven); }
  .verdict-banner.harm { background: var(--harm-bg); border-color: var(--harm-line); border-left-color: var(--harm); }
  .verdict-banner.warn { background: var(--warn-bg); border-color: var(--warn-line); border-left-color: var(--warn); }

  .v-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .v-title { font-family: Georgia, "Times New Roman", serif; font-size: 1.38rem; font-weight: 700; }
  .ven .v-title { color: var(--ven); }
  .harm .v-title { color: var(--harm); }
  .warn .v-title { color: var(--warn); }
  .v-pct { font-size: 1.28rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .v-meta { margin-top: 2px; font-size: 0.78rem; color: var(--muted); }

  .meter-wrap { margin-top: 10px; }
  .meter-track { position: relative; height: 8px; border-radius: 999px; background: #e2dfd5; margin-top: 15px; }
  .meter-fill { height: 100%; border-radius: 999px; transition: width 0.3s ease; }
  .meter-tau {
    position: absolute; top: -16px; transform: translateX(-50%);
    font-size: 0.7rem; font-weight: 700; color: var(--ink); white-space: nowrap;
  }
  .meter-tau-line {
    position: absolute; top: -3px; width: 2px; height: 14px; background: var(--ink); transform: translateX(-50%);
  }

  .notice-row {
    margin-top: 9px; padding: 8px 10px; border-radius: 6px;
    background: var(--warn-bg); border: 1px solid var(--warn-line); color: #78350f;
    font-size: 0.8rem; display: flex; align-items: center; justify-content: space-between; gap: 10px;
  }

  .result-split {
    margin-top: 12px; display: grid; grid-template-columns: 1.05fr 1fr; gap: 12px; flex: 1;
  }
  @media (max-width: 700px) { .result-split { grid-template-columns: 1fr; } }

  .sub-pane {
    background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 11px 13px;
    display: flex; flex-direction: column;
  }
  .sub-head {
    font-size: 0.71rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between;
  }
  .sp-common { font-family: Georgia, "Times New Roman", serif; font-size: 1.05rem; font-weight: 700; margin: 0; }
  .sp-binom { font-style: italic; font-size: 0.82rem; color: var(--muted); margin-bottom: 7px; }
  .kv { display: grid; grid-template-columns: 82px 1fr; gap: 3px 8px; font-size: 0.79rem; margin-bottom: 7px; }
  .kv span:nth-child(odd) { color: var(--muted); font-weight: 600; }
  .sp-note { font-size: 0.78rem; color: var(--ink); line-height: 1.4; margin-bottom: 8px; }
  .ext-links { margin-top: auto; display: flex; gap: 12px; font-size: 0.77rem; }
  .ext-links a { color: var(--primary); text-decoration: none; font-weight: 600; }
  .ext-links a:hover { text-decoration: underline; }

  .sp-item {
    padding: 5px 7px; margin: 0 -7px 4px; border-radius: 6px; cursor: pointer;
    border: 1px solid transparent; transition: 0.12s;
  }
  .sp-item:hover { background: #ffffff; }
  .sp-item.selected { background: #ffffff; border-color: var(--line-strong); }
  .sp-item:last-child { margin-bottom: 0; }
  .sp-top { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; font-size: 0.79rem; margin-bottom: 3px; }
  .sp-tag {
    display: inline-block; font-size: 0.63rem; font-weight: 700; padding: 0 5px;
    border-radius: 3px; margin-left: 4px; vertical-align: middle;
  }
  .tag-v { background: var(--ven-bg); color: var(--ven); border: 1px solid var(--ven-line); }
  .tag-h { background: var(--harm-bg); color: var(--harm); border: 1px solid var(--harm-line); }
  .bar-bg { height: 5px; border-radius: 999px; background: #e3e0d6; overflow: hidden; }
  .bar-val { height: 100%; border-radius: 999px; transition: width 0.25s ease; }

  .photo-tabs { display: none; gap: 6px; flex-wrap: wrap; align-items: center; }
  .photo-tab {
    background: var(--paper); color: var(--muted); border: 1px solid var(--line-strong);
    padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; font-weight: 600;
    cursor: pointer; text-transform: none; letter-spacing: 0;
  }
  .photo-tab:hover { background: var(--subtle); color: var(--ink); }
  .photo-tab.active { background: var(--primary); color: #fff; border-color: var(--primary); }

  .pipeline-grid {
    display: grid;
    grid-template-columns: 1fr 18px 1fr 18px 1fr 18px 1fr;
    gap: 8px;
    align-items: stretch;
  }
  .pipe-arrow {
    display: flex; align-items: center; justify-content: center;
    color: var(--line-strong); font-size: 1.15rem; font-weight: 700; user-select: none;
  }
  @media (max-width: 1020px) {
    .pipeline-grid { grid-template-columns: 1fr 1fr; gap: 12px; }
    .pipe-arrow { display: none; }
  }
  @media (max-width: 600px) { .pipeline-grid { grid-template-columns: 1fr; } }

  .step-box {
    margin: 0; border: 1px solid var(--line); border-radius: 8px; overflow: hidden;
    background: var(--paper); cursor: zoom-in; display: flex; flex-direction: column;
  }
  .step-box figcaption {
    padding: 7px 10px; background: var(--surface); border-bottom: 1px solid var(--line);
  }
  .step-top { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
  .step-badge {
    font-size: 0.67rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
    background: var(--subtle); color: var(--primary); padding: 1px 6px; border-radius: 4px;
  }
  .step-title { font-size: 0.79rem; font-weight: 700; color: var(--ink); margin-top: 2px; }
  .step-sub { font-size: 0.72rem; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .step-frame {
    height: 215px; background: #141716; display: flex; align-items: center; justify-content: center;
    color: #7c8480; font-size: 0.78rem; padding: 0;
  }
  .step-frame img { width: 100%; height: 100%; object-fit: contain; display: none; }

  .legend-row {
    margin-top: 8px; font-size: 0.72rem; color: var(--muted);
    display: flex; gap: 14px; flex-wrap: wrap; align-items: center;
  }
  .swatch-box {
    display: inline-block; width: 14px; height: 10px; border-radius: 2px;
    vertical-align: -1px; margin-right: 4px; background: transparent;
  }

  .telemetry-bar {
    margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--line);
    display: grid; grid-template-columns: repeat(5, 1fr); gap: 9px;
  }
  @media (max-width: 900px) { .telemetry-bar { grid-template-columns: repeat(2, 1fr); } }
  .tel-cell { background: var(--paper); border: 1px solid var(--line); border-radius: 6px; padding: 6px 10px; }
  .tel-cell small { display: block; font-size: 0.68rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .tel-cell strong { font-size: 0.85rem; font-variant-numeric: tabular-nums; color: var(--ink); }

  .disclaimer { text-align: center; font-size: 0.74rem; color: var(--muted); margin: 0 0 18px; padding: 0 20px; }

  .lightbox {
    display: none; position: fixed; inset: 0; background: rgba(15,18,16,0.9);
    align-items: center; justify-content: center; flex-direction: column; padding: 24px;
    z-index: 1000; cursor: zoom-out;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 92vw; max-height: 82vh; border-radius: 8px; }
  .lightbox-cap { color: #e5e7eb; margin-top: 10px; font-size: 0.88rem; font-weight: 600; }

  .shutdown-overlay {
    display: none; position: fixed; inset: 0; background: rgba(245,244,239,0.97);
    align-items: center; justify-content: center; text-align: center; z-index: 999;
  }
  .shutdown-box {
    background: var(--surface); border: 1px solid var(--line); border-radius: 10px;
    padding: 26px 34px; max-width: 400px;
  }
</style>
</head>
<body>

<header class="topbar">
  <div class="brand">
    <h1>VenoScan</h1>
    <span>Clinical Snake Toxicity Triage &amp; 1,784-Species Identification</span>
  </div>
  <div class="top-right">
    <div class="chip" id="hwBadge">Loading engine...</div>
    <div class="chip">ConvNeXt-V2-Base 80% + EfficientNetV2-M 20%</div>
    <button class="btn-shutdown" id="shutdownBtn">Shut Down Server</button>
  </div>
</header>

<main class="container">
  <div class="row-top">
    <!-- LEFT CARD -->
    <section class="card">
      <div class="card-head">
        <span>1. Specimen Input</span>
        <small>Drop, browse, or press Ctrl+V</small>
      </div>

      <div id="dropzone" class="dropzone">
        <strong>Upload 1–6 photos of the SAME snake</strong>
        <small>JPG / PNG / WEBP — multiple angles of one specimen pool predictions (Observation Mode)</small>
        <small class="same-rule">Testing a different snake? Click Clear first so two different species aren't merged.</small>
        <input id="fileInput" type="file" accept="image/*" multiple style="display:none;" />
      </div>
      <div id="thumbs" class="thumbs"></div>

      <div class="field">
        <div class="field-head">
          <label for="countryInput">Geographic Location (Optional)</label>
          <span id="modePill" class="mode-pill">Visual-Only Mode</span>
        </div>
        <div class="combo" id="countryCombo">
          <div class="combo-wrap">
            <input id="countryInput" name="geo_region_lookup" class="combo-input" type="search"
                   role="combobox" aria-autocomplete="list" aria-expanded="false"
                   autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false"
                   data-lpignore="true" data-1p-ignore="true" data-bwignore="true" data-form-type="other"
                   placeholder="Leave blank for Visual-Only, or type a country (e.g., Egypt)..." />
            <button type="button" id="countryClear" class="combo-clear" title="Reset to Visual-Only">&times;</button>
          </div>
          <div id="countryList" class="combo-list" role="listbox"></div>
        </div>
      </div>

      <div class="toggles-row">
        <label class="toggle-item">
          <input id="ttaCheck" type="checkbox" checked />
          <span><strong>4-View TTA</strong> — max accuracy (uncheck for faster CPU)</span>
        </label>
        <label class="toggle-item">
          <input id="forceCheck" type="checkbox" />
          <span><strong>Force full-frame</strong> — skip YOLO crop &amp; non-snake check</span>
        </label>
      </div>

      <div class="actions-grid">
        <button id="analyzeBtn" class="btn btn-main" disabled>Run Triage</button>
        <button id="clearBtn" class="btn btn-ghost" disabled>Clear</button>
      </div>

      <div id="loadingBar" class="loading-bar">Running 4-step pipeline (YOLO localization → 384px ensemble → LayerCAM)...</div>
      <div id="gtBox" class="gt-note"></div>

      <div class="demo-bar" id="demoSection">
        <span id="demoLabel"><strong>Blind-Test Samples</strong></span>
        <div class="demo-btns">
          <button id="demoVenBtn" class="btn btn-ghost btn-sm">Sample Venomous</button>
          <button id="demoHarmBtn" class="btn btn-ghost btn-sm">Sample Harmless</button>
        </div>
      </div>
    </section>

    <!-- RIGHT CARD -->
    <section class="card">
      <div class="card-head">
        <span>2. Clinical Triage Verdict &amp; Species ID</span>
        <button id="downloadBtn" class="btn btn-ghost btn-sm" style="display:none; padding:3px 9px;">Download Report (PNG)</button>
      </div>

      <div id="idleBox" class="idle-box">
        <h2>Awaiting Specimen Photo</h2>
        <p>Upload or paste (Ctrl+V) 1–6 angles of a snake on the left—or click a single-image blind-test sample—to compute calibrated venomous risk, identify the top 5 candidate species out of 1,784, and inspect every stage of the pipeline below.</p>
        <div class="stat-grid">
          <div class="stat-tile"><strong>96.55%</strong><small>Blind Test Accuracy</small></div>
          <div class="stat-tile"><strong>94.86%</strong><small>Venomous Recall</small></div>
          <div class="stat-tile"><strong>1,784</strong><small>Global Snake Species</small></div>
        </div>
      </div>

      <div id="resultBox" style="display:none; flex-direction:column; flex:1;">
        <div id="verdictBanner" class="verdict-banner">
          <div class="v-top">
            <div class="v-title" id="verdictTitle">—</div>
            <div class="v-pct" id="riskFigure"></div>
          </div>
          <div class="v-meta" id="verdictMeta"></div>

          <div id="meterWrap" class="meter-wrap">
            <div class="meter-track">
              <div id="meterFill" class="meter-fill"></div>
              <div id="tauLabel" class="meter-tau"></div>
              <div id="tauLine" class="meter-tau-line"></div>
            </div>
          </div>

          <div id="noticeRow" class="notice-row" style="display:none;">
            <span id="noticeText"></span>
            <button id="overrideBtn" class="btn btn-ghost btn-sm" style="display:none;">Run Full-Frame Anyway</button>
          </div>
        </div>

        <div id="resultSplit" class="result-split">
          <div class="sub-pane">
            <div class="sub-head">
              <span id="spPaneTitle">Primary Match</span>
              <span id="spRankPct" style="color:var(--primary);"></span>
            </div>
            <h3 class="sp-common" id="spCommon">—</h3>
            <div class="sp-binom" id="spBinom"></div>
            <div class="kv">
              <span>Family</span><span id="spFamily">—</span>
              <span>Venom</span><span id="spVenom">—</span>
              <span>Range</span><span id="spRegions">—</span>
            </div>
            <div class="sp-note" id="spNote"></div>
            <div class="ext-links">
              <a id="wikiLink" href="#" target="_blank" rel="noopener">Wikipedia &rarr;</a>
              <a id="rdbLink" href="#" target="_blank" rel="noopener">Reptile DB &rarr;</a>
            </div>
          </div>

          <div class="sub-pane">
            <div class="sub-head">
              <span>Top-5 Species (Click to Inspect)</span>
            </div>
            <div id="speciesBars"></div>
          </div>
        </div>
      </div>
    </section>
  </div>

  <!-- SYMMETRICAL ROW 2: FULL 4-STEP VISUAL PIPELINE -->
  <section class="card">
    <div class="card-head">
      <span>3. Step-by-Step Visual Pipeline</span>
      <div id="photoTabs" class="photo-tabs"></div>
      <small>Click any step image to zoom full-screen</small>
    </div>

    <div class="pipeline-grid">
      <figure class="step-box" data-cap="Step 1 — Original Field Photograph">
        <figcaption>
          <div class="step-top"><span class="step-badge">Step 1</span><small>Zoom</small></div>
          <div class="step-title">Original Photograph</div>
          <div class="step-sub" id="subStep1">Raw EXIF-corrected input</div>
        </figcaption>
        <div class="step-frame"><span class="vis-ph">Original photo</span><img id="imgOrig" alt="Original photo" /></div>
      </figure>

      <div class="pipe-arrow">&rarr;</div>

      <figure class="step-box" data-cap="Step 2 — YOLOv8m-oiv7 Localization &amp; Crop Mask">
        <figcaption>
          <div class="step-top"><span class="step-badge">Step 2</span><small>Zoom</small></div>
          <div class="step-title">YOLO Localization &amp; Crop</div>
          <div class="step-sub" id="subStep2">Dimmed area discarded before CNN</div>
        </figcaption>
        <div class="step-frame"><span class="vis-ph">YOLO localization mask</span><img id="imgLoc" alt="YOLO localization mask" /></div>
      </figure>

      <div class="pipe-arrow">&rarr;</div>

      <figure class="step-box" data-cap="Step 3 — Localized 384×384 Network Input">
        <figcaption>
          <div class="step-top"><span class="step-badge">Step 3</span><small>Zoom</small></div>
          <div class="step-title">384×384 Network Input</div>
          <div class="step-sub" id="subStep3">Fed into ConvNeXt &amp; EffNetV2</div>
        </figcaption>
        <div class="step-frame"><span class="vis-ph">384×384 cropped input</span><img id="imgCrop" alt="Cropped 384px specimen" /></div>
      </figure>

      <div class="pipe-arrow">&rarr;</div>

      <figure class="step-box" data-cap="Step 4 — Dual-Backbone Ensemble LayerCAM Attention">
        <figcaption>
          <div class="step-top"><span class="step-badge">Step 4</span><small>Zoom</small></div>
          <div class="step-title">Ensemble LayerCAM Attention</div>
          <div class="step-sub" id="subStep4">Regions driving triage verdict</div>
        </figcaption>
        <div class="step-frame"><span class="vis-ph">Ensemble LayerCAM heatmap</span><img id="imgCam" alt="LayerCAM heatmap" /></div>
      </figure>
    </div>

    <div class="legend-row">
      <span><span class="swatch-box" style="border:2px dashed #d97706;"></span>Dashed Amber: Raw YOLO box</span>
      <span><span class="swatch-box" style="border:2px solid #10b981;"></span>Solid Emerald: +15% margin crop sent to Step 3</span>
      <span><span class="swatch-box" style="border:2px dashed #64748b;"></span>Dashed Gray: Auto full-frame fallback (conf &lt; 20%)</span>
      <span><span class="swatch-box" style="border:2px solid #3b82f6;"></span>Solid Blue: Manual full-frame override</span>
      <span><span class="swatch-box" style="background:#374151; border:1px solid #374151;"></span>Dimmed: Background removed</span>
    </div>

    <div class="telemetry-bar">
      <div class="tel-cell"><small>ConvNeXt-V2-Base (80%)</small><strong id="telCnx">—</strong></div>
      <div class="tel-cell"><small>EfficientNetV2-M (20%)</small><strong id="telEff">—</strong></div>
      <div class="tel-cell"><small>Species-Head Aggregate</small><strong id="telAgg">—</strong></div>
      <div class="tel-cell"><small>Backbone Agreement</small><strong id="telAgree">—</strong></div>
      <div class="tel-cell"><small>Total Latency</small><strong id="telLat">—</strong></div>
    </div>
  </section>
</main>

<p class="disclaimer">
  VenoScan is an academic computer-vision triage prototype — it does not replace emergency clinical diagnosis or hospital antivenom protocols.
</p>

<div id="lightbox" class="lightbox">
  <img id="lightboxImg" alt="Zoomed visual" />
  <div id="lightboxCap" class="lightbox-cap"></div>
</div>

<div id="shutdownOverlay" class="shutdown-overlay">
  <div class="shutdown-box">
    <h2 style="margin:0 0 8px; font-family:Georgia,serif;">VenoScan Server Stopped</h2>
    <p style="margin:0; color:var(--muted); font-size:0.86rem;">The local inference server has shut down cleanly. You can close this browser tab.</p>
  </div>
</div>

<script>
let selectedImages = [];
let allCountries = [];
let selectedCountryCode = '';
let selectedCountryLabel = '';
let countrySetByDemo = false;
let filteredList = [];
let activeIdx = -1;
let hasDemoSource = false;
let currentReportId = null;
let currentPhotos = [];
let currentPhotoIdx = 0;
let currentVerdict = '';

const cInput = document.getElementById('countryInput');
const cList = document.getElementById('countryList');
const cClear = document.getElementById('countryClear');
const modePill = document.getElementById('modePill');

function setCountry(code, name, fromDemo = false) {
  selectedCountryCode = code || '';
  selectedCountryLabel = code ? `${name} (${code})` : '';
  countrySetByDemo = Boolean(code && fromDemo);
  cInput.value = selectedCountryLabel;
  cClear.style.display = code ? 'block' : 'none';
  if (code) {
    modePill.textContent = fromDemo ? `Demo Region: ${name}` : `VenoScan-Geo: ${name}`;
    modePill.className = 'mode-pill geo';
  } else {
    modePill.textContent = 'Visual-Only Mode';
    modePill.className = 'mode-pill';
  }
  cList.classList.remove('open');
  cInput.setAttribute('aria-expanded', 'false');
  activeIdx = -1;
}

function getRankedCountries(query) {
  const q = (query || '').trim().toLowerCase();
  const baseItem = { code: '', name: 'Visual-Only Mode (No Country Prior)' };
  if (!q) return [baseItem, ...allCountries];

  const starts = [];
  const contains = [];
  allCountries.forEach(c => {
    const nl = c.name.toLowerCase();
    const cl = c.code.toLowerCase();
    if (nl.startsWith(q) || cl === q) starts.push(c);
    else if (nl.includes(q) || cl.includes(q)) contains.push(c);
  });
  return [...starts, ...contains];
}

function openCountrySuggestions(query) {
  filteredList = getRankedCountries(query);
  cList.innerHTML = '';

  if (filteredList.length === 0) {
    cList.innerHTML = '<div class="combo-empty">No matching country found.</div>';
  } else {
    filteredList.forEach((item, idx) => {
      const div = document.createElement('div');
      div.className = 'combo-item' + (idx === activeIdx ? ' active' : '');
      div.innerHTML = item.code
        ? `<span>${item.name}</span><span class="cc">${item.code}</span>`
        : `<span><strong>${item.name}</strong></span><span class="cc">—</span>`;
      div.addEventListener('mousedown', e => {
        e.preventDefault();
        setCountry(item.code, item.name, false);
      });
      cList.appendChild(div);
    });
  }
  cList.classList.add('open');
  cInput.setAttribute('aria-expanded', 'true');
}

cInput.addEventListener('focus', () => {
  const q = (cInput.value === selectedCountryLabel) ? '' : cInput.value;
  activeIdx = -1;
  openCountrySuggestions(q);
});
cInput.addEventListener('input', () => {
  activeIdx = 0;
  cClear.style.display = cInput.value ? 'block' : 'none';
  openCountrySuggestions(cInput.value);
});
cInput.addEventListener('keydown', e => {
  if (!cList.classList.contains('open')) openCountrySuggestions(cInput.value);
  if (e.key === 'ArrowDown') {
    e.preventDefault();
    activeIdx = Math.min(filteredList.length - 1, activeIdx + 1);
    openCountrySuggestions(cInput.value);
  } else if (e.key === 'ArrowUp') {
    e.preventDefault();
    activeIdx = Math.max(0, activeIdx - 1);
    openCountrySuggestions(cInput.value);
  } else if (e.key === 'Enter') {
    e.preventDefault();
    if (filteredList.length > 0) {
      const pick = filteredList[Math.max(0, activeIdx)];
      setCountry(pick.code, pick.name, false);
    }
  } else if (e.key === 'Escape') {
    cInput.value = selectedCountryLabel;
    cList.classList.remove('open');
    cInput.setAttribute('aria-expanded', 'false');
  }
});
cInput.addEventListener('blur', () => {
  setTimeout(() => {
    cList.classList.remove('open');
    cInput.setAttribute('aria-expanded', 'false');
    const typed = cInput.value.trim();
    if (typed === '') {
      setCountry('', '', false);
      return;
    }
    if (typed !== selectedCountryLabel) {
      const q = typed.toLowerCase();
      const exact = allCountries.find(c => c.name.toLowerCase() === q || c.code.toLowerCase() === q);
      if (exact) setCountry(exact.code, exact.name, false);
      else cInput.value = selectedCountryLabel;
    }
  }, 150);
});
cClear.addEventListener('click', () => { setCountry('', '', false); cInput.focus(); });

function compressImageFile(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = reject;
    reader.onload = ev => {
      const img = new Image();
      img.onerror = reject;
      img.onload = () => {
        const maxSide = 1400;
        let w = img.width, h = img.height;
        if (Math.max(w, h) <= maxSide) { resolve(ev.target.result); return; }
        const scale = maxSide / Math.max(w, h);
        const canvas = document.createElement('canvas');
        canvas.width = Math.round(w * scale);
        canvas.height = Math.round(h * scale);
        canvas.getContext('2d').drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve(canvas.toDataURL('image/jpeg', 0.92));
      };
      img.src = ev.target.result;
    };
    reader.readAsDataURL(file);
  });
}

function renderThumbs() {
  const thumbs = document.getElementById('thumbs');
  thumbs.innerHTML = '';
  selectedImages.forEach((item, idx) => {
    const wrap = document.createElement('div');
    wrap.className = 'thumb-wrap';
    const img = document.createElement('img');
    img.src = item.data;
    const num = document.createElement('span');
    num.className = 'thumb-num';
    num.textContent = `#${idx + 1}`;
    const del = document.createElement('button');
    del.className = 'thumb-del';
    del.type = 'button';
    del.textContent = '×';
    del.addEventListener('click', () => { selectedImages.splice(idx, 1); renderThumbs(); });
    wrap.appendChild(img);
    wrap.appendChild(num);
    wrap.appendChild(del);
    thumbs.appendChild(wrap);
  });
  const hasAny = selectedImages.length > 0;
  document.getElementById('analyzeBtn').disabled = !hasAny;
  document.getElementById('clearBtn').disabled = !hasAny;
}

async function addFiles(fileList) {
  if (countrySetByDemo) setCountry('', '', false);
  document.getElementById('gtBox').style.display = 'none';

  const files = Array.from(fileList).filter(f => f.type.startsWith('image/'));
  if (!files.length) return;
  const remaining = Math.max(0, 6 - selectedImages.length);
  const toLoad = remaining > 0 ? files.slice(0, remaining) : files.slice(0, 6);
  if (remaining === 0) selectedImages = [];
  for (const f of toLoad) {
    selectedImages.push({ name: f.name || 'pasted.jpg', data: await compressImageFile(f) });
  }
  renderThumbs();
}

const dz = document.getElementById('dropzone');
const fi = document.getElementById('fileInput');
dz.addEventListener('click', () => fi.click());
fi.addEventListener('change', e => { addFiles(e.target.files); fi.value = ''; });
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('drag'); });
dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
dz.addEventListener('drop', e => { e.preventDefault(); dz.classList.remove('drag'); addFiles(e.dataTransfer.files); });

document.addEventListener('paste', e => {
  const items = e.clipboardData && e.clipboardData.items ? Array.from(e.clipboardData.items) : [];
  const imgFiles = items.filter(i => i.type.startsWith('image/')).map(i => i.getAsFile()).filter(Boolean);
  if (imgFiles.length) { selectedImages = []; addFiles(imgFiles); }
});

document.getElementById('clearBtn').addEventListener('click', () => {
  selectedImages = []; fi.value = ''; renderThumbs();
  document.getElementById('gtBox').style.display = 'none';
  if (countrySetByDemo) setCountry('', '', false);
});

function setVisImg(id, src) {
  const img = document.getElementById(id);
  const ph = img.parentElement.querySelector('.vis-ph');
  if (src) {
    img.src = src;
    img.style.display = 'block';
    if (ph) ph.style.display = 'none';
  } else {
    img.style.display = 'none';
    if (ph) ph.style.display = 'block';
  }
}

function showPhotoSteps(idx) {
  currentPhotoIdx = idx;
  const p = currentPhotos[idx];
  if (!p) return;
  setVisImg('imgOrig', p.orig_b64);
  setVisImg('imgLoc', p.localized_b64);
  setVisImg('imgCrop', p.crop_b64);
  setVisImg('imgCam', p.heatmap_b64 || p.localized_b64);

  document.getElementById('subStep1').textContent = `Original resolution: ${p.orig_dims} px`;
  document.getElementById('subStep2').textContent = p.localization;
  if (p.status === 'manual_full_frame') {
    document.getElementById('subStep3').textContent = `Full ${p.orig_dims} frame (YOLO skipped) → 384×384`;
  } else if (p.status === 'detected' && p.bg_cut_pct >= 2.0) {
    document.getElementById('subStep3').textContent = `Cropped ${p.crop_dims} from ${p.orig_dims} → 384×384`;
  } else if (p.status === 'detected') {
    document.getElementById('subStep3').textContent = `Snake fills frame (${p.orig_dims}) → 384×384`;
  } else {
    document.getElementById('subStep3').textContent = `Full ${p.orig_dims} fallback → 384×384`;
  }
  document.getElementById('subStep4').textContent = p.risk_pct !== null
    ? `${currentVerdict} evidence · Photo #${p.index} risk: ${p.risk_pct.toFixed(1)}%`
    : 'Skipped by non-snake gate';

  document.querySelectorAll('.photo-tab').forEach((btn, i) => btn.classList.toggle('active', i === idx));
}

function showSpeciesDetail(sp) {
  if (!sp) return;
  document.getElementById('spPaneTitle').textContent = sp.rank === 1 ? 'Primary Match' : `Candidate #${sp.rank}`;
  document.getElementById('spRankPct').textContent = `${sp.prob_pct.toFixed(2)}%`;
  document.getElementById('spCommon').textContent = sp.common_name;
  document.getElementById('spBinom').textContent = sp.species;
  document.getElementById('spFamily').textContent = sp.family;
  document.getElementById('spVenom').textContent = sp.venom_profile;
  document.getElementById('spRegions').textContent = sp.regions && sp.regions.length ? sp.regions.join(', ') : 'Global / Multi-region';
  document.getElementById('spNote').textContent = sp.note;
  document.getElementById('wikiLink').href = sp.wiki_url;
  document.getElementById('rdbLink').href = sp.reptile_db_url;
  document.querySelectorAll('.sp-item').forEach((el, idx) => el.classList.toggle('selected', idx === sp.rank - 1));
}

function setBusy(on) {
  document.getElementById('loadingBar').style.display = on ? 'block' : 'none';
  document.getElementById('analyzeBtn').disabled = on || selectedImages.length === 0;
  document.getElementById('clearBtn').disabled = on || selectedImages.length === 0;
  if (hasDemoSource) {
    document.getElementById('demoVenBtn').disabled = on;
    document.getElementById('demoHarmBtn').disabled = on;
  }
}

function renderReport(data) {
  document.getElementById('idleBox').style.display = 'none';
  document.getElementById('resultBox').style.display = 'flex';
  currentReportId = data.report_id || null;
  currentVerdict = data.verdict || '';
  document.getElementById('downloadBtn').style.display = currentReportId ? 'inline-block' : 'none';

  const gtBox = document.getElementById('gtBox');
  if (data.ground_truth) { gtBox.style.display = 'block'; gtBox.textContent = data.ground_truth; }
  else { gtBox.style.display = 'none'; }

  currentPhotos = data.per_photo || [];
  const tabsEl = document.getElementById('photoTabs');
  tabsEl.innerHTML = '';
  if (currentPhotos.length > 1) {
    tabsEl.style.display = 'flex';
    currentPhotos.forEach((p, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'photo-tab' + (idx === 0 ? ' active' : '');
      btn.textContent = p.risk_pct !== null ? `Angle #${p.index} (${p.risk_pct.toFixed(1)}%)` : `Photo #${p.index}`;
      btn.addEventListener('click', () => showPhotoSteps(idx));
      tabsEl.appendChild(btn);
    });
  } else {
    tabsEl.style.display = 'none';
  }
  if (currentPhotos.length > 0) showPhotoSteps(0);

  const banner = document.getElementById('verdictBanner');
  const vTitle = document.getElementById('verdictTitle');
  const rFig = document.getElementById('riskFigure');
  const vMeta = document.getElementById('verdictMeta');
  const meterWrap = document.getElementById('meterWrap');
  const noticeRow = document.getElementById('noticeRow');
  const noticeText = document.getElementById('noticeText');
  const overrideBtn = document.getElementById('overrideBtn');
  const split = document.getElementById('resultSplit');

  banner.className = 'verdict-banner';

  if (data.rejected_non_snake) {
    banner.classList.add('warn');
    vTitle.textContent = 'No Snake Detected';
    rFig.textContent = '';
    vMeta.textContent = `${data.localization} · ${data.latency_ms} ms`;
    meterWrap.style.display = 'none';
    split.style.display = 'none';
    noticeRow.style.display = 'flex';
    noticeText.textContent = data.warning;
    overrideBtn.style.display = selectedImages.length > 0 ? 'inline-block' : 'none';
    document.getElementById('telCnx').textContent = '—';
    document.getElementById('telEff').textContent = '—';
    document.getElementById('telAgg').textContent = '—';
    document.getElementById('telAgree').textContent = '—';
    document.getElementById('telLat').textContent = `${data.latency_ms} ms`;
    return;
  }

  const isVen = data.verdict === 'VENOMOUS';
  banner.classList.add(isVen ? 'ven' : 'harm');
  vTitle.textContent = isVen ? 'VENOMOUS — High Risk' : 'HARMLESS — Low Risk';
  rFig.textContent = `${data.risk_pct.toFixed(1)}%`;
  const poolNote = data.n_images > 1 ? `Pooled across ${data.n_images} angles` : 'Single photo';
  vMeta.textContent = `${data.mode_label} · ${poolNote} · ${data.localization}`;

  meterWrap.style.display = 'block';
  const fill = document.getElementById('meterFill');
  fill.style.width = `${Math.min(100, Math.max(1, data.risk_pct))}%`;
  fill.style.background = isVen ? '#b91c1c' : '#15614c';
  document.getElementById('tauLabel').style.left = `${data.tau_pct}%`;
  document.getElementById('tauLabel').textContent = `Cutoff τ* ${data.tau_pct}%`;
  document.getElementById('tauLine').style.left = `${data.tau_pct}%`;

  if (data.warning) {
    noticeRow.style.display = 'flex';
    noticeText.textContent = data.warning;
    overrideBtn.style.display = 'none';
  } else {
    noticeRow.style.display = 'none';
  }

  split.style.display = 'grid';
  const barsEl = document.getElementById('speciesBars');
  barsEl.innerHTML = '';
  (data.top5 || []).forEach((item, idx) => {
    const col = item.venomous ? '#b91c1c' : '#15614c';
    const tag = item.venomous ? '<span class="sp-tag tag-v">V</span>' : '<span class="sp-tag tag-h">H</span>';
    const rowDiv = document.createElement('div');
    rowDiv.className = 'sp-item' + (idx === 0 ? ' selected' : '');
    rowDiv.innerHTML = `
      <div class="sp-top">
        <span><strong>${item.rank}. ${item.common_name}</strong>${tag}</span>
        <strong>${item.prob_pct.toFixed(1)}%</strong>
      </div>
      <div class="bar-bg"><div class="bar-val" style="width:${Math.min(100, item.prob_pct)}%; background:${col};"></div></div>`;
    rowDiv.addEventListener('click', () => showSpeciesDetail(item));
    barsEl.appendChild(rowDiv);
  });
  if (data.top5 && data.top5.length) showSpeciesDetail(data.top5[0]);

  if (data.telemetry) {
    document.getElementById('telCnx').textContent = `${data.telemetry.convnext_raw_pct.toFixed(1)}% raw score`;
    document.getElementById('telEff').textContent = `${data.telemetry.effnet_raw_pct.toFixed(1)}% raw score`;
    document.getElementById('telAgg').textContent = `${data.telemetry.species_agg_pct.toFixed(1)}% summed risk`;
    document.getElementById('telAgree').textContent = data.telemetry.agreement;
    document.getElementById('telLat').textContent = `${data.latency_ms} ms`;
  }
}

async function runPredict(forceOverride = null) {
  const typedC = cInput.value.trim();
  if (typedC && typedC !== selectedCountryLabel) {
    const q = typedC.toLowerCase();
    const exact = allCountries.find(c => c.name.toLowerCase() === q || c.code.toLowerCase() === q);
    if (exact) setCountry(exact.code, exact.name, false);
  }
  setBusy(true);
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        images: selectedImages.map(i => i.data),
        country: selectedCountryCode,
        force_full_frame: forceOverride !== null ? forceOverride : document.getElementById('forceCheck').checked,
        use_tta: document.getElementById('ttaCheck').checked,
      }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    renderReport(data);
  } catch (err) {
    alert('Analysis error: ' + err.message);
  } finally {
    setBusy(false);
  }
}

document.getElementById('analyzeBtn').addEventListener('click', () => runPredict(null));
document.getElementById('overrideBtn').addEventListener('click', () => runPredict(true));
document.getElementById('downloadBtn').addEventListener('click', () => {
  if (currentReportId) window.location.href = `/api/report_card?id=${encodeURIComponent(currentReportId)}&photo=${currentPhotoIdx}`;
});

async function runDemo(venomous) {
  // Clear any previously uploaded user thumbnails so the UI stays 100% consistent
  if (selectedImages.length > 0) {
    selectedImages = [];
    fi.value = '';
    renderThumbs();
  }
  setBusy(true);
  try {
    const res = await fetch('/api/demo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        venomous,
        force_full_frame: document.getElementById('forceCheck').checked,
        use_tta: document.getElementById('ttaCheck').checked,
      }),
    });
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    if (data.used_country) {
      const found = allCountries.find(c => c.code === data.used_country);
      setCountry(data.used_country, found ? found.name : data.used_country, true);
    } else {
      setCountry('', '', false);
    }
    renderReport(data);
  } catch (err) {
    alert('Demo error: ' + err.message);
  } finally {
    setBusy(false);
  }
}

document.getElementById('demoVenBtn').addEventListener('click', () => runDemo(1));
document.getElementById('demoHarmBtn').addEventListener('click', () => runDemo(0));

const lb = document.getElementById('lightbox');
document.querySelectorAll('.step-box').forEach(box => {
  box.addEventListener('click', () => {
    const img = box.querySelector('img');
    if (!img || !img.src || img.style.display === 'none') return;
    document.getElementById('lightboxImg').src = img.src;
    document.getElementById('lightboxCap').textContent = box.getAttribute('data-cap') || '';
    lb.classList.add('open');
  });
});
lb.addEventListener('click', () => lb.classList.remove('open'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') lb.classList.remove('open'); });

document.getElementById('shutdownBtn').addEventListener('click', async () => {
  if (!confirm('Shut down the local VenoScan server?')) return;
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch (e) {}
  document.getElementById('shutdownOverlay').style.display = 'flex';
});

async function initMeta() {
  const res = await fetch('/api/meta');
  const data = await res.json();
  document.getElementById('hwBadge').textContent = data.device_label;
  document.getElementById('ttaCheck').checked = data.default_tta;
  allCountries = data.countries;
  hasDemoSource = data.has_demo_source;
  if (!hasDemoSource) {
    document.getElementById('demoSection').style.display = 'none';
  } else {
    document.getElementById('demoLabel').innerHTML = `<strong>Blind-Test Samples</strong> (${data.demo_source_label})`;
  }
}
initMeta();
</script>
</body>
</html>
"""


def rgb_to_b64_jpeg(arr: np.ndarray | None) -> str | None:
    if arr is None:
        return None
    im = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_rgb(data_url: str) -> np.ndarray:
    try:
        raw_b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
        raw_bytes = base64.b64decode(raw_b64, validate=False)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    except Exception as exc:
        raise ValueError("Uploaded file could not be decoded as a valid image.") from exc


class DemoSampler:
    """Provides single-photo blind-test samples from portable demo_samples/ OR full local test.csv."""

    def __init__(self):
        self.mode = None
        self.label = ""
        self.test_df = None
        self.demo_dir = config.ROOT / "demo_samples"
        self.specimens: dict[int, list[dict]] = {0: [], 1: []}
        self._last_id: dict[int, str | None] = {0: None, 1: None}

        manifest_path = self.demo_dir / "manifest.json"
        if config.TEST_CSV.exists() and config.IMAGE_ROOT.exists():
            self.mode = "full"
            self.test_df = pd.read_csv(config.TEST_CSV)
            self.label = f"{len(self.test_df):,} held-out blind-test images"
        elif manifest_path.exists():
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in data.get("specimens", []):
                self.specimens[int(item["venomous"])].append(item)
            total = len(self.specimens[0]) + len(self.specimens[1])
            if total > 0:
                self.mode = "pack"
                self.label = f"{total} bundled blind-test specimens"

    @property
    def available(self) -> bool:
        return self.mode is not None

    def sample(self, ven_flag: int) -> tuple[list[np.ndarray], str, str]:
        if self.mode == "full":
            sub = self.test_df[self.test_df["venomous"] == ven_flag]
            row = sub.sample(1).iloc[0]
            with Image.open(config.IMAGE_ROOT / row["image_path"]) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            raw_c = str(row["code"]).strip().upper() if pd.notna(row.get("code")) else ""
            code = "" if raw_c in ("", "UNKNOWN", "NAN", "NONE") else raw_c
            loc_disp = f"{country_name(code)} ({code})" if code else "Unknown"
            gt = (
                f"Blind-Test Ground Truth: {row['binomial_name']} — "
                f"{'VENOMOUS' if ven_flag == 1 else 'HARMLESS'} · Region: {loc_disp}"
            )
            return [rgb], code, gt

        if self.mode == "pack":
            pool = self.specimens[ven_flag]
            candidates = [s for s in pool if s["id"] != self._last_id[ven_flag]] or pool
            chosen = random.choice(candidates)
            self._last_id[ven_flag] = chosen["id"]
            with Image.open(self.demo_dir / chosen["images"][0]) as im:
                rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
            code = chosen.get("code") or ""
            loc_disp = f"{country_name(code)} ({code})" if code else "Unknown"
            gt = (
                f"Demo Pack Ground Truth: {chosen['binomial_name']} — "
                f"{'VENOMOUS' if ven_flag == 1 else 'HARMLESS'} · Region: {loc_disp}"
            )
            return [rgb], code, gt

        raise RuntimeError("No demo source available.")


def make_handler(engine: VenoScanEngine, sampler: DemoSampler):
    countries_meta = [
        {"code": c, "name": country_name(c)} for c in engine.supported_countries
    ]
    report_cache: OrderedDict[str, dict] = OrderedDict()
    cache_lock = threading.Lock()

    def store_report(res: dict) -> str:
        rid = uuid.uuid4().hex[:12]
        with cache_lock:
            report_cache[rid] = res
            while len(report_cache) > 8:
                report_cache.popitem(last=False)
        return rid

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _safe_write(self, payload: bytes):
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_json(self, obj: dict, status: int = 200):
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self._safe_write(payload)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self._safe_write(body)
            elif parsed.path == "/api/meta":
                self._send_json(
                    {
                        "app": "venoscan",
                        "countries": countries_meta,
                        "device_label": engine.device_label,
                        "default_tta": engine.default_tta,
                        "has_demo_source": sampler.available,
                        "demo_source_label": sampler.label,
                    }
                )
            elif parsed.path == "/api/report_card":
                qs = parse_qs(parsed.query)
                rid = qs.get("id", [""])[0]
                with cache_lock:
                    res = report_cache.get(rid)
                if res is None:
                    self.send_error(404, "Report expired; run triage again.")
                    return
                with engine._lock:
                    p_idx = int(qs.get("photo", ["0"])[0]) if qs.get("photo", ["0"])[0].isdigit() else 0
                    png_bytes = render_triage_card_bytes(res, photo_idx=p_idx)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header(
                    "Content-Disposition",
                    'attachment; filename="venoscan_triage_report.png"',
                )
                self.send_header("Content-Length", str(len(png_bytes)))
                self.end_headers()
                self._safe_write(png_bytes)
            else:
                self.send_error(404)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 30 * 1024 * 1024:
                    self._send_json(
                        {"error": "Upload payload exceeds 30 MB limit."}, status=413
                    )
                    return
                body = (
                    json.loads(self.rfile.read(length).decode("utf-8"))
                    if length > 0
                    else {}
                )

                if self.path == "/api/shutdown":
                    self._send_json({"ok": True})
                    threading.Timer(0.25, self.server.shutdown).start()
                    return

                if self.path == "/api/predict":
                    imgs = [b64_to_rgb(d) for d in body.get("images", [])]
                    ff = bool(
                        body.get("force_full_frame", body.get("force_analyze", False))
                    )
                    res = engine.predict_images(
                        imgs,
                        country_code=body.get("country") or None,
                        force_full_frame=ff,
                        bypass_gate=ff,
                        use_tta=bool(body.get("use_tta", engine.default_tta)),
                    )
                    rid = store_report(res)
                    self._send_json(self._serialize(res, rid))
                    return

                if self.path == "/api/demo" and sampler.available:
                    ven_flag = int(body.get("venomous", 1))
                    imgs, code, gt = sampler.sample(ven_flag)
                    res = engine.predict_images(
                        imgs,
                        country_code=code or None,
                        force_full_frame=bool(body.get("force_full_frame", False)),
                        bypass_gate=True,
                        use_tta=bool(body.get("use_tta", engine.default_tta)),
                    )
                    rid = store_report(res)
                    out = self._serialize(res, rid)
                    out["used_country"] = code if code in engine.country_priors else ""
                    out["ground_truth"] = gt
                    self._send_json(out)
                    return

                self.send_error(404)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

        @staticmethod
        def _serialize(res: dict, report_id: str) -> dict:
            per_photo_out = [
                {
                    "index": p["index"],
                    "orig_b64": rgb_to_b64_jpeg(p["orig_rgb"]),
                    "localized_b64": rgb_to_b64_jpeg(p["localized_rgb"]),
                    "crop_b64": rgb_to_b64_jpeg(p["crop_rgb"]),
                    "heatmap_b64": rgb_to_b64_jpeg(p["heatmap_rgb"]),
                    "localization": p["localization"],
                    "status": p["status"],
                    "bg_cut_pct": p["bg_cut_pct"],
                    "orig_dims": p["orig_dims"],
                    "crop_dims": p["crop_dims"],
                    "risk_pct": p["risk_pct"],
                }
                for p in res.get("per_photo", [])
            ]
            return {
                "report_id": report_id,
                "rejected_non_snake": res["rejected_non_snake"],
                "warning": res["warning"],
                "localization": res["localization"],
                "verdict": res["verdict"],
                "risk_pct": res["risk_pct"],
                "tau_pct": res["tau_pct"],
                "mode_label": res["mode_label"],
                "n_images": res.get("n_images", 1),
                "latency_ms": res.get("latency_ms", 0.0),
                "telemetry": res.get("telemetry"),
                "top5": res["top5"],
                "primary_species": res.get("primary_species"),
                "per_photo": per_photo_out,
            }

    return Handler


def find_free_port(host: str, start: int = 7860, end: int = 7870) -> tuple[int, bool]:
    import urllib.request

    for p in range(start, end):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.25)
            if s.connect_ex((host, p)) == 0:
                try:
                    with urllib.request.urlopen(
                        f"http://{host}:{p}/api/meta", timeout=0.6
                    ) as resp:
                        if (
                            json.loads(resp.read().decode("utf-8")).get("app")
                            == "venoscan"
                        ):
                            return p, True
                except Exception:
                    continue
            else:
                return p, False
    return start, False


def main():
    host = "127.0.0.1"
    port, already_running = find_free_port(host)
    url = f"http://{host}:{port}"

    if already_running:
        print(f"VenoScan is already running at {url} — opening browser...", flush=True)
        webbrowser.open(url)
        return

    sampler = DemoSampler()
    engine = VenoScanEngine()

    server = ThreadingHTTPServer((host, port), make_handler(engine, sampler))
    print("\n============================================================", flush=True)
    print(f" VenoScan is running at: {url}", flush=True)
    print(f" Hardware: {engine.device_label}", flush=True)
    if sampler.available:
        print(f" Blind-Test Samples: {sampler.label}", flush=True)
    print(" Use 'Shut Down Server' in the browser (or Ctrl+C) to exit.", flush=True)
    print("============================================================\n", flush=True)

    threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("VenoScan server shut down cleanly.", flush=True)


if __name__ == "__main__":
    main()
