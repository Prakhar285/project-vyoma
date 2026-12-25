# Project Vyoma — Nocturnal Orbital Observatory & Multi-Hazard Telemetry
from __future__ import annotations

import html
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_ingestion import (
    fetch_earthquakes,
    fetch_fire_hotspots,
    fetch_weather,
    get_nearby_max_frp,
)
from src.spectral_engine import analyze_change

# ---------------------------------------------------------------------------
# Page Config (no emoji page_icon)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Project Vyoma · Orbital Observatory",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths, Curated Observatory Palette & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
TILES_DIR = ROOT / "data" / "tiles"
METRICS_PATH = ROOT / "models" / "metrics.json"

# Nocturnal Star-Atlas Palette
INK_BG = "#0E1016"
PANEL_BG = "#161A24"
PANEL_DEEP = "#11141D"
PARCHMENT = "#F2ECE1"
TAUPE = "#A9A295"
GOLD = "#D9A85B"
GOLD_SOFT = "#E7C486"
SAGE = "#5BA8A0"
VERMILION = "#D95D48"
AMBER = "#E09145"
BORDER_HAIR = "rgba(242, 236, 225, 0.13)"

FONT_DISPLAY = "'Henny Penny', Georgia, serif"
FONT_SERIF = "'Cormorant Garamond', Georgia, 'Times New Roman', serif"
FONT_SANS = "'Smooch Sans', 'Trebuchet MS', sans-serif"

PRESETS: dict[str, tuple[float, float]] = {
    "Agartala, Tripura — Flood & Border Watch": (23.8315, 91.2868),
    "Uttarakhand Forest Belt — Wildfire & Seismic": (29.9457, 78.1642),
    "Mumbai Coast — Monsoon & Surge": (19.0760, 72.8777),
    "Los Angeles, USA — Wildfire & Faultline": (34.0522, -118.2437),
    "Tokyo, Japan — Seismic & Typhoon Arc": (35.6762, 139.6503),
}

SIM_PRESETS: dict[str, dict[str, float]] = {
    "calm": {
        "rainfall": 6.0,
        "wind": 12.0,
        "temp": 25.0,
        "humidity": 58.0,
        "frp": 0.0,
        "spectral_delta": 0.03,
    },
    "flood": {
        "rainfall": 195.0,
        "wind": 66.0,
        "temp": 22.0,
        "humidity": 94.0,
        "frp": 0.0,
        "spectral_delta": 0.48,
    },
    "fire": {
        "rainfall": 0.0,
        "wind": 72.0,
        "temp": 45.0,
        "humidity": 12.0,
        "frp": 215.0,
        "spectral_delta": 0.56,
    },
}

FEATURES = ("rainfall", "wind", "temp", "humidity", "frp", "spectral_delta")
SATELLITE_FEATURES = {"frp", "spectral_delta"}
QUAKE_COLS = ["place", "magnitude", "lat", "lon", "depth_km", "time_utc"]
FIRE_COLS = ["latitude", "longitude", "frp", "acq_date", "confidence"]

RISK_META: dict[str, dict[str, str]] = {
    "Low": {
        "color": "#5BA8A0",
        "bg": "rgba(91, 168, 160, 0.10)",
        "border": "rgba(91, 168, 160, 0.42)",
        "action": "All atmospheric and orbital indicators remain within nominal bounds. Continue standard scheduled passes.",
    },
    "Moderate": {
        "color": "#D9A85B",
        "bg": "rgba(217, 168, 91, 0.11)",
        "border": "rgba(217, 168, 91, 0.48)",
        "action": "Localized anomalies registered in telemetry feeds. Narrow observation intervals and cross-check regional stations.",
    },
    "High": {
        "color": "#E09145",
        "bg": "rgba(224, 145, 69, 0.14)",
        "border": "rgba(224, 145, 69, 0.58)",
        "action": "Elevated multi-hazard convergence detected. Prepare regional advisories and inspect incoming thermal/optical passes.",
    },
    "Critical": {
        "color": "#D95D48",
        "bg": "rgba(217, 93, 72, 0.16)",
        "border": "rgba(217, 93, 72, 0.72)",
        "action": "Critical hazard threshold breached across primary drivers. Escalate immediate early-warning alert for target coordinates.",
    },
}

# ---------------------------------------------------------------------------
# Handcrafted Inline SVG Library (Zero Emojis)
# ---------------------------------------------------------------------------
SATELLITE_SVG = (
    '<svg viewBox="0 0 200 200" xmlns="http://www.w3.org/2000/svg" fill="none">'
    '<g transform="rotate(-42 100 100)">'
    # Brushed gold solar struts
    '<rect x="44" y="92" width="112" height="10" rx="4" fill="#B5843B"/>'
    '<rect x="44" y="92" width="112" height="4" rx="2" fill="#E7C486"/>'
    # Left solar panel (cerulean-slate with parchment grid)
    '<rect x="12" y="62" width="46" height="68" rx="10" fill="#6F9AB8" stroke="#161A24" stroke-width="3"/>'
    '<rect x="16" y="66" width="38" height="60" rx="6" fill="#88B2CE" opacity="0.45"/>'
    '<path d="M27 65 V127 M43 65 V127 M15 83 H55 M15 99 H55 M15 114 H55" stroke="#F2ECE1" stroke-width="1.8" stroke-opacity="0.65"/>'
    # Right solar panel
    '<rect x="142" y="62" width="46" height="68" rx="10" fill="#6F9AB8" stroke="#161A24" stroke-width="3"/>'
    '<rect x="146" y="66" width="38" height="60" rx="6" fill="#88B2CE" opacity="0.45"/>'
    '<path d="M157 65 V127 M173 65 V127 M145 83 H185 M145 99 H185 M145 114 H185" stroke="#F2ECE1" stroke-width="1.8" stroke-opacity="0.65"/>'
    # Lower optical neck
    '<rect x="95" y="128" width="10" height="16" rx="3" fill="#D9A85B"/>'
    # Warm glowing aqua-sage optical dome
    '<circle cx="100" cy="161" r="19" fill="#5BA8A0"/>'
    '<path d="M88 159 A14 14 0 0 1 112 159" stroke="#F2ECE1" stroke-width="3" stroke-linecap="round" opacity="0.72"/>'
    # Dish collar
    '<rect x="74" y="138" width="52" height="20" rx="8" fill="#E8E1D3" stroke="#161A24" stroke-width="2.5"/>'
    # Main capsule body (moonlit silver-parchment)
    '<rect x="78" y="53" width="44" height="81" rx="18" fill="#D5CFC2" stroke="#161A24" stroke-width="3"/>'
    '<rect x="85" y="61" width="11" height="63" rx="5.5" fill="#F6F2E9" opacity="0.78"/>'
    # Top cap
    '<rect x="76" y="40" width="48" height="17" rx="8.5" fill="#2A3245" stroke="#D9A85B" stroke-width="2"/>'
    # Porthole & beacon
    '<circle cx="100" cy="84" r="7" fill="#161A24"/>'
    '<circle cx="100" cy="84" r="4" fill="#D9A85B"/>'
    '<circle cx="100" cy="106" r="4" fill="#D95D48"/>'
    '</g></svg>'
)

SVG_ICONS: dict[str, str] = {
    "rain": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#5BA8A0" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z"/></svg>'
    ),
    "wind": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#D9A85B" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9.59 4.59A2 2 0 1 1 11 8H2m10.59 11.41A2 2 0 1 0 14 16H2m15.73-8.27A2.5 2.5 0 1 1 19.5 12H2"/></svg>'
    ),
    "thermo": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#E09145" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 14.76V3.5a2.5 2.5 0 0 0-5 0v11.26a4.5 4.5 0 1 0 5 0z"/></svg>'
    ),
    "flame": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#D95D48" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.072-2.143-.224-4.054 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.153.433-2.294 1-3a2.5 2.5 0 0 0 2.5 2.5z"/></svg>'
    ),
    "compass": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#D9A85B" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9.5"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/></svg>'
    ),
    "globe": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#D9A85B" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="9.5"/><path d="M2.5 12h19M12 2.5a15 15 0 0 1 0 19M12 2.5a15 15 0 0 0 0 19"/></svg>'
    ),
    "prism": (
        '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#5BA8A0" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">'
        '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 12 12 17 22 12"/><polyline points="2 17 12 22 22 17"/></svg>'
    ),
    "shield": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/></svg>'
    ),
    "pulse": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#D9A85B" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "pin": (
        '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#D9A85B" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>'
    ),
}

# ---------------------------------------------------------------------------
# Stylesheet: Henny Penny + Cormorant Garamond + Smooch Sans & Star-Atlas Sky
# ---------------------------------------------------------------------------
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400;1,600&family=Henny+Penny&family=Smooch+Sans:wght@400;500;600;700&display=swap');

:root {
  --ink-bg: #0E1016;
  --panel-bg: rgba(22, 26, 36, 0.80);
  --panel-solid: #161A24;
  --parchment: #F2ECE1;
  --taupe: #A9A295;
  --gold: #D9A85B;
  --gold-soft: #E7C486;
  --sage: #5BA8A0;
  --vermilion: #D95D48;
  --hairline: rgba(242, 236, 225, 0.13);
  --hairline-gold: rgba(217, 168, 91, 0.34);
}

html, body, [class*="css"] {
  font-family: 'Smooch Sans', 'Trebuchet MS', sans-serif;
  font-size: 17px;
  color: var(--parchment);
}

/* Deep nocturnal observatory sky */
.stApp {
  background:
    radial-gradient(ellipse 75% 50% at 84% 6%, rgba(217, 168, 91, 0.085), transparent 62%),
    radial-gradient(ellipse 68% 48% at 14% 92%, rgba(91, 168, 160, 0.085), transparent 65%),
    linear-gradient(170deg, #0B0D13 0%, #0E1016 48%, #131722 100%);
  background-attachment: fixed;
  color: var(--parchment);
}

header[data-testid="stHeader"] {
  background: transparent;
}

/* Layer orbiting background cleanly behind widgets */
div.element-container:has(.vy-sky) {
  position: static !important;
  z-index: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
  height: 0 !important;
}
[data-testid="stMainBlockContainer"] {
  position: relative;
  z-index: 2;
  padding-top: 1.4rem;
  padding-bottom: 3.2rem;
  max-width: 1400px;
}

.vy-sky {
  position: fixed;
  inset: 0;
  z-index: 0;
  pointer-events: none;
  overflow: hidden;
}

.vy-horizon {
  position: absolute;
  left: -4%;
  bottom: -24px;
  width: 108%;
  height: auto;
  opacity: 0.42;
}

.vy-orbit-arcs {
  position: absolute;
  top: -4%;
  right: -6%;
  width: 86vw;
  max-width: 1180px;
  opacity: 0.20;
}

.vy-sat-carrier {
  position: absolute;
  top: 8%;
  left: -140px;
  width: 118px;
  height: 118px;
  opacity: 0.68;
  filter: drop-shadow(0 14px 28px rgba(5, 7, 12, 0.65));
  animation: vyOrbitGlide 48s cubic-bezier(0.37, 0.04, 0.63, 0.96) infinite;
  will-change: transform;
}
.vy-sat-bob {
  width: 100%;
  height: 100%;
  animation: vyBob 6.8s ease-in-out infinite;
}

@keyframes vyOrbitGlide {
  0%   { transform: translate(-6vw, 24vh) rotate(-14deg) scale(0.85); opacity: 0.0; }
  7%   { opacity: 0.70; }
  34%  { transform: translate(35vw, 5vh) rotate(-2deg) scale(1.0); }
  68%  { transform: translate(76vw, 14vh) rotate(10deg) scale(0.94); }
  92%  { opacity: 0.65; }
  100% { transform: translate(114vw, 35vh) rotate(22deg) scale(0.84); opacity: 0.0; }
}
@keyframes vyBob {
  0%, 100% { transform: translateY(0px) rotate(0deg); }
  50%      { transform: translateY(-9px) rotate(3.5deg); }
}

.vy-star {
  position: absolute;
  fill: #D9A85B;
  opacity: 0.36;
  animation: vyTwinkle 5.2s ease-in-out infinite;
}
.vy-star.ivory { fill: #F2ECE1; }
.vy-star.sage  { fill: #5BA8A0; }
@keyframes vyTwinkle {
  0%, 100% { opacity: 0.18; transform: scale(0.84); }
  50%      { opacity: 0.72; transform: scale(1.16); }
}

/* Sidebar — Observatory Logbook */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #11141D 0%, #161B26 100%);
  border-right: 1px solid var(--hairline);
  z-index: 3;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 1.05rem;
  letter-spacing: 0.03em;
  color: var(--parchment);
}
.vy-side-head {
  display: flex;
  align-items: center;
  gap: 0.55rem;
  font-family: 'Henny Penny', Georgia, serif;
  font-size: 1.25rem;
  color: var(--gold-soft);
  padding-bottom: 0.55rem;
  margin-bottom: 0.85rem;
  border-bottom: 1px solid var(--hairline);
}
.vy-side-plate {
  background: rgba(14, 16, 22, 0.72);
  border: 1px solid var(--hairline);
  border-top: 2px solid var(--gold);
  border-radius: 6px;
  padding: 0.9rem 1rem;
  margin-top: 0.5rem;
}
.vy-side-plate-title {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 0.92rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--gold);
  margin-bottom: 0.5rem;
}
.vy-side-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 0.24rem 0;
  border-bottom: 1px dashed rgba(242, 236, 225, 0.09);
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 1.02rem;
  color: var(--taupe);
}
.vy-side-row:last-child { border-bottom: none; }
.vy-side-row strong {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--parchment);
}

/* Editorial Masthead */
.vy-masthead {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 1.2rem;
  padding: 1.25rem 1.6rem;
  margin-bottom: 1.15rem;
  background: rgba(22, 26, 36, 0.76);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--hairline);
  border-top: 2px solid var(--gold);
  border-radius: 10px;
  box-shadow: 0 18px 42px rgba(5, 7, 12, 0.42);
}
.vy-brand {
  display: flex;
  align-items: center;
  gap: 1.05rem;
}
.vy-crest {
  width: 60px;
  height: 60px;
  flex-shrink: 0;
  border-radius: 50%;
  background: radial-gradient(circle at 35% 30%, #232A3B 0%, #11141D 80%);
  border: 1px solid var(--hairline-gold);
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 5px;
  box-shadow: 0 0 0 4px rgba(217, 168, 91, 0.06);
}
.vy-title {
  font-family: 'Henny Penny', Georgia, serif;
  font-size: 2.3rem;
  font-weight: 400;
  letter-spacing: 0.03em;
  line-height: 1.08;
  color: var(--parchment);
  margin: 0;
}
.vy-subtitle {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-style: italic;
  font-size: 1.12rem;
  color: var(--taupe);
  margin-top: 0.15rem;
}
.vy-coord-tag {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-family: 'Smooch Sans', sans-serif;
  font-style: normal;
  font-weight: 600;
  font-size: 0.98rem;
  letter-spacing: 0.07em;
  color: var(--gold-soft);
  margin-left: 0.55rem;
  padding: 1px 9px;
  border: 1px solid var(--hairline-gold);
  border-radius: 4px;
  background: rgba(14, 16, 22, 0.65);
}

.vy-status-group {
  display: flex;
  flex-wrap: wrap;
  gap: 0.55rem;
}
.vy-status {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-family: 'Smooch Sans', sans-serif;
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  padding: 5px 12px;
  border-radius: 4px;
  background: rgba(14, 16, 22, 0.78);
  border: 1px solid var(--hairline);
  color: var(--taupe);
}
.vy-status.live    { border-color: rgba(91, 168, 160, 0.45); color: var(--parchment); }
.vy-status.offline { border-color: rgba(217, 168, 91, 0.55); color: var(--gold-soft); }
.vy-status.dead    { border-color: rgba(217, 93, 72, 0.65); color: #F5B5A8; }
.vy-pip {
  width: 7px;
  height: 7px;
  border-radius: 50%;
}

/* Unified Bespoke Telemetry Instrument Strip (replaces stock AI 4-box metric grid) */
.vy-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  background: rgba(22, 26, 36, 0.78);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border: 1px solid var(--hairline);
  border-radius: 8px;
  margin-bottom: 1.35rem;
  overflow: hidden;
}
@media (max-width: 820px) {
  .vy-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.vy-strip-cell {
  padding: 0.95rem 1.25rem;
  border-right: 1px solid var(--hairline);
  display: flex;
  flex-direction: column;
  gap: 0.18rem;
}
.vy-strip-cell:last-child { border-right: none; }
.vy-strip-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-family: 'Smooch Sans', sans-serif;
  font-size: 0.94rem;
  font-weight: 700;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--taupe);
}
.vy-strip-val {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 2.05rem;
  font-weight: 600;
  line-height: 1.1;
  color: var(--parchment);
  font-variant-numeric: tabular-nums;
}
.vy-strip-unit {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 1.0rem;
  font-weight: 500;
  color: var(--gold-soft);
  margin-left: 4px;
}
.vy-strip-note {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-style: italic;
  font-size: 0.92rem;
  color: var(--taupe);
}

/* Architectural Editorial Navigation Rail (Anti-AI Tabs) */
.stTabs [data-baseweb="tab-list"] {
  gap: 2.1rem;
  background: transparent;
  padding: 0 0.25rem;
  border-bottom: 1px solid var(--hairline);
  margin-bottom: 1.25rem;
}
.stTabs [data-baseweb="tab"] {
  font-family: 'Smooch Sans', sans-serif;
  font-weight: 700;
  font-size: 1.18rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--taupe);
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  padding: 0.7rem 0.15rem 0.75rem 0.15rem;
  transition: color 0.18s ease, border-color 0.18s ease;
}
.stTabs [data-baseweb="tab"]:hover {
  color: var(--parchment);
}
.stTabs [aria-selected="true"] {
  color: var(--gold-soft) !important;
  border-bottom: 2px solid var(--gold) !important;
}
.stTabs [data-baseweb="tab-highlight"] {
  background-color: var(--gold) !important;
  height: 2px !important;
}

/* Section Headers with Henny Penny + SVG */
.vy-sec-head {
  display: flex;
  align-items: center;
  gap: 0.65rem;
  margin: 0.2rem 0 0.75rem 0;
  padding-bottom: 0.45rem;
  border-bottom: 1px solid var(--hairline);
}
.vy-sec-title {
  font-family: 'Henny Penny', Georgia, serif;
  font-size: 1.38rem;
  color: var(--parchment);
  letter-spacing: 0.02em;
  margin: 0;
}
.vy-sec-sub {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-style: italic;
  font-size: 1.02rem;
  color: var(--taupe);
  margin-left: auto;
}

/* Dossier & Framed Cards */
.vy-dossier {
  background: rgba(22, 26, 36, 0.78);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border: 1px solid var(--hairline);
  border-left: 3px solid var(--gold);
  border-radius: 8px;
  padding: 1.05rem 1.2rem;
  margin-bottom: 0.9rem;
}
.vy-dossier-kicker {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 0.92rem;
  font-weight: 700;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  color: var(--gold);
  margin-bottom: 0.35rem;
}
.vy-dossier-line {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  padding: 0.32rem 0;
  border-bottom: 1px dashed rgba(242, 236, 225, 0.09);
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 1.05rem;
  color: var(--taupe);
}
.vy-dossier-line:last-child { border-bottom: none; }
.vy-dossier-line strong {
  color: var(--parchment);
  font-weight: 600;
}

/* Risk Proclamation Banner */
.vy-risk-plate {
  display: flex;
  align-items: flex-start;
  gap: 1.1rem;
  border-radius: 10px;
  padding: 1.35rem 1.55rem;
  margin: 0.65rem 0 1.25rem 0;
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
}
.vy-risk-icon {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  background: rgba(14, 16, 22, 0.65);
  border: 1px solid currentColor;
}
.vy-risk-eyebrow {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 0.95rem;
  font-weight: 700;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--taupe);
}
.vy-risk-heading {
  font-family: 'Henny Penny', Georgia, serif;
  font-size: 2.05rem;
  line-height: 1.15;
  margin: 0.12rem 0 0.3rem 0;
}
.vy-risk-conf {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-style: italic;
  font-size: 1.22rem;
  color: var(--parchment);
  margin-left: 0.65rem;
}
.vy-risk-copy {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 1.12rem;
  line-height: 1.45;
  color: var(--parchment);
  margin: 0;
}

/* Custom Signal Ledger (with micro bar gauges) */
.vy-ledger {
  background: rgba(22, 26, 36, 0.76);
  border: 1px solid var(--hairline);
  border-radius: 8px;
  padding: 0.95rem 1.15rem;
}
.vy-ledger-item {
  padding: 0.42rem 0;
  border-bottom: 1px dashed rgba(242, 236, 225, 0.08);
}
.vy-ledger-item:last-child { border-bottom: none; }
.vy-ledger-row {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  margin-bottom: 0.25rem;
}
.vy-ledger-name {
  font-family: 'Smooch Sans', sans-serif;
  font-size: 1.02rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--taupe);
}
.vy-ledger-val {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-size: 1.14rem;
  font-weight: 600;
  color: var(--parchment);
}
.vy-meter-track {
  width: 100%;
  height: 4px;
  border-radius: 999px;
  background: rgba(242, 236, 225, 0.09);
  overflow: hidden;
}
.vy-meter-fill {
  height: 100%;
  border-radius: 999px;
}

/* Plate footnote */
.vy-plate-note {
  font-family: 'Cormorant Garamond', Georgia, serif;
  font-style: italic;
  font-size: 1.02rem;
  color: var(--taupe);
  padding: 0.7rem 1rem;
  margin-top: 0.65rem;
  border-left: 2px solid var(--hairline-gold);
  background: rgba(22, 26, 36, 0.52);
  border-radius: 0 6px 6px 0;
}

/* Buttons & Streamlit Native Controls Polish */
.stButton button {
  font-family: 'Smooch Sans', sans-serif !important;
  font-size: 1.08rem !important;
  font-weight: 700 !important;
  letter-spacing: 0.09em !important;
  text-transform: uppercase !important;
  background: rgba(22, 26, 36, 0.88) !important;
  color: var(--parchment) !important;
  border: 1px solid var(--hairline-gold) !important;
  border-radius: 5px !important;
  padding: 0.42rem 0.9rem !important;
  transition: all 0.18s ease !important;
}
.stButton button:hover {
  background: var(--gold) !important;
  color: #0E1016 !important;
  border-color: var(--gold-soft) !important;
}
.stButton button[kind="primary"] {
  background: linear-gradient(135deg, #D9A85B 0%, #B8863B 100%) !important;
  color: #0E1016 !important;
  border-color: var(--gold-soft) !important;
}
.stButton button[kind="primary"]:hover {
  background: linear-gradient(135deg, #E7C486 0%, #D9A85B 100%) !important;
}

.stRadio label, .stSlider label, .stSelectbox label, .stCheckbox label {
  font-family: 'Smooch Sans', sans-serif !important;
  font-size: 1.06rem !important;
  letter-spacing: 0.05em !important;
  color: var(--parchment) !important;
}
div[data-testid="stDataFrame"] {
  border: 1px solid var(--hairline);
  border-radius: 8px;
  overflow: hidden;
  background: rgba(17, 20, 29, 0.82);
}
</style>
"""

ORBIT_SKY_HTML = (
    '<div class="vy-sky" aria-hidden="true">'
    # Delicate brass & parchment orbital paths
    '<svg class="vy-orbit-arcs" viewBox="0 0 1200 420" xmlns="http://www.w3.org/2000/svg" fill="none">'
    '<path d="M -40 340 Q 520 -40 1240 280" stroke="#D9A85B" stroke-width="1.3" stroke-dasharray="5 11"/>'
    '<path d="M -20 395 Q 560 45 1240 345" stroke="#F2ECE1" stroke-width="0.9" stroke-dasharray="2 12" opacity="0.5"/>'
    '</svg>'
    # Twinkling 4-point celestial stars
    '<svg class="vy-star" style="top:9%;left:14%;width:18px;animation-delay:0.2s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star ivory" style="top:16%;left:39%;width:12px;animation-delay:1.5s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star" style="top:7%;left:67%;width:20px;animation-delay:2.2s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star sage" style="top:23%;left:85%;width:14px;animation-delay:0.9s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star ivory" style="top:35%;left:23%;width:11px;animation-delay:3.1s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star" style="top:29%;left:57%;width:14px;animation-delay:2.6s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star ivory" style="top:49%;left:92%;width:15px;animation-delay:1.8s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    '<svg class="vy-star sage" style="top:58%;left:9%;width:11px;animation-delay:3.8s" viewBox="0 0 24 24"><path d="M12 0L14.4 9.6L24 12L14.4 14.4L12 24L9.6 14.4L0 12L9.6 9.6Z"/></svg>'
    # Orbiting cute satellite
    '<div class="vy-sat-carrier"><div class="vy-sat-bob">'
    + SATELLITE_SVG
    + '</div></div>'
    # Layered midnight-indigo & dusty-sage horizon arc
    '<svg class="vy-horizon" viewBox="0 0 1440 240" xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="none">'
    '<path d="M0 142 Q720 18 1440 142 L1440 240 L0 240 Z" fill="#171C29"/>'
    '<path d="M0 176 Q720 72 1440 176 L1440 240 L0 240 Z" fill="#1E2B3A"/>'
    '<path d="M0 208 Q720 124 1440 208 L1440 240 L0 240 Z" fill="#2B4E58"/>'
    '<path d="M0 233 Q720 170 1440 233 L1440 240 L0 240 Z" fill="#5BA8A0" opacity="0.45"/>'
    '</svg>'
    '</div>'
)


# ---------------------------------------------------------------------------
# Version-Safe Helpers & Data Loading
# ---------------------------------------------------------------------------
def stretch_kw() -> dict[str, Any]:
    try:
        parts = [int(p) for p in st.__version__.split(".")[:2]]
        if (parts[0], parts[1]) >= (1, 50):
            return {"width": "stretch"}
    except Exception:
        pass
    return {"use_container_width": True}


@st.cache_data(ttl=300, show_spinner=False)
def load_quakes(min_magnitude: float, offline: bool) -> tuple[pd.DataFrame, str]:
    return fetch_earthquakes(min_magnitude=min_magnitude, offline=offline)


@st.cache_data(ttl=300, show_spinner=False)
def load_weather(lat: float, lon: float, offline: bool) -> tuple[dict[str, float], str]:
    return fetch_weather(lat, lon, offline=offline)


@st.cache_data(ttl=300, show_spinner=False)
def load_fires(offline: bool) -> tuple[pd.DataFrame, str]:
    return fetch_fire_hotspots(offline=offline, max_rows=150)


@st.cache_data(show_spinner=False)
def load_model_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


def safe_fetch(loader: Any, empty: Any, offline: bool, *args: Any) -> tuple[Any, str]:
    for mode in ([True] if offline else [False, True]):
        try:
            return loader(*args, mode)
        except Exception as exc:
            st.sidebar.warning(f"{loader.__name__} fallback triggered: {exc}")
    return empty, "Unavailable"


def with_columns(df: pd.DataFrame | None, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame() if df is None else df.copy()
    for col in cols:
        if col not in out.columns:
            out[col] = np.nan
    return out


def to_float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def fmt(value: float | None, digits: int = 1) -> str:
    return "—" if value is None else f"{value:,.{digits}f}"


def first_of(mapping: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def as_percent(value: Any) -> float | None:
    num = to_float(value)
    if num is None:
        return None
    return num * 100.0 if num <= 1.0 else num


def parse_pairs(raw: Any) -> list[tuple[str, float | None]]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        items: list[Any] = list(raw.items())
    elif isinstance(raw, pd.Series):
        items = list(raw.to_dict().items())
    else:
        items = list(raw)

    pairs: list[tuple[str, float | None]] = []
    for item in items:
        if isinstance(item, dict):
            name = first_of(item, "feature", "name", "factor", "class", "label")
            score = first_of(item, "importance", "value", "score", "weight", "contribution", "probability")
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            name, score = item[0], item[1]
        else:
            name, score = item, None
        if name is not None:
            pairs.append((str(name), to_float(score)))
    return pairs


def quick_predict(features: dict[str, float]) -> tuple[str | None, float | None, dict[str, Any]]:
    try:
        from src.risk_model import predict_risk

        res = predict_risk(features) or {}
        raw_lvl = first_of(res, "risk_level", "label", "prediction")
        lvl = str(raw_lvl).strip().title() if raw_lvl is not None else "Low"
        conf = as_percent(first_of(res, "probability", "confidence"))
        return lvl, conf, res
    except Exception:
        return None, None, {}


# ---------------------------------------------------------------------------
# UI Fragment Builders
# ---------------------------------------------------------------------------
def status_badge(label: str, source: str) -> str:
    low = source.lower()
    if "unavailable" in low:
        cls, dot = "dead", VERMILION
    elif any(k in low for k in ("offline", "cache", "fallback", "sample")):
        cls, dot = "offline", GOLD
    else:
        cls, dot = "live", SAGE
    return (
        f'<span class="vy-status {cls}">'
        f'<span class="vy-pip" style="background:{dot}"></span>'
        f'{html.escape(label)} · {html.escape(source)}</span>'
    )


def section_header(icon_key: str, title: str, subtitle: str = "") -> None:
    sub_html = f'<span class="vy-sec-sub">{html.escape(subtitle)}</span>' if subtitle else ""
    st.markdown(
        f'<div class="vy-sec-head">{SVG_ICONS[icon_key]}'
        f'<div class="vy-sec-title">{html.escape(title)}</div>{sub_html}</div>',
        unsafe_allow_html=True,
    )


def style_figure(fig: go.Figure, height: int, title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(
            text=title,
            font=dict(family=FONT_SERIF, size=18, color=PARCHMENT),
            x=0.02,
        )
        if title
        else None,
        paper_bgcolor="rgba(22, 26, 36, 0.65)",
        plot_bgcolor="rgba(14, 16, 22, 0.72)",
        font=dict(family=FONT_SERIF, color=TAUPE, size=14),
        margin=dict(l=12, r=12, t=44 if title else 10, b=12),
    )
    return fig


def render_chart(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, config={"displaylogo": False}, **stretch_kw())


def build_orbital_map(
    quakes: pd.DataFrame,
    fires: pd.DataFrame,
    lat: float,
    lon: float,
    layer: str,
    globe: bool,
    offline: bool,
) -> go.Figure:
    fig = go.Figure()

    if layer in ("All Hazards", "Seismic Only"):
        q = quakes.dropna(subset=["lat", "lon"])
        if not q.empty:
            mags = pd.to_numeric(q["magnitude"], errors="coerce").fillna(1.0)
            fig.add_trace(
                go.Scattergeo(
                    lat=q["lat"],
                    lon=q["lon"],
                    name="Seismic (USGS)",
                    mode="markers",
                    marker=dict(
                        size=(mags.clip(lower=1.0) * 2.8).tolist(),
                        color=mags,
                        colorscale=[[0.0, "#A9A295"], [0.45, "#D9A85B"], [1.0, "#D95D48"]],
                        cmin=2.0,
                        cmax=7.0,
                        opacity=0.86,
                        line=dict(width=0.6, color="#0E1016"),
                    ),
                    customdata=q[["place", "magnitude", "depth_km", "time_utc"]].astype(str).to_numpy(),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "M%{customdata[1]} · Depth %{customdata[2]} km<br>"
                        "%{customdata[3]}<extra></extra>"
                    ),
                )
            )

    if layer in ("All Hazards", "Thermal Hotspots Only"):
        f = fires.dropna(subset=["latitude", "longitude"])
        if not f.empty:
            frp = pd.to_numeric(f["frp"], errors="coerce").fillna(0.0).clip(lower=0.0)
            regions = f["region"].astype(str) if "region" in f.columns else pd.Series(["FIRMS Detection"] * len(f))
            custom = np.column_stack([regions.to_numpy(), f[["frp", "acq_date", "confidence"]].astype(str).to_numpy()])
            fig.add_trace(
                go.Scattergeo(
                    lat=f["latitude"],
                    lon=f["longitude"],
                    name="Thermal Fires (FIRMS)",
                    mode="markers",
                    marker=dict(
                        size=(6.0 + np.sqrt(frp).clip(upper=18.0) * 0.65).tolist(),
                        color=VERMILION,
                        symbol="diamond",
                        opacity=0.88,
                        line=dict(width=0.7, color=PARCHMENT),
                    ),
                    customdata=custom,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "FRP %{customdata[1]} MW · %{customdata[2]} (conf: %{customdata[3]})"
                        "<extra></extra>"
                    ),
                )
            )

    # Target reticle
    fig.add_trace(
        go.Scattergeo(
            lat=[lat],
            lon=[lon],
            name="Selected Target",
            mode="markers",
            marker=dict(
                size=16,
                color=GOLD_SOFT,
                symbol="star",
                line=dict(width=1.3, color="#0E1016"),
            ),
            hovertemplate="<b>Target Observatory Point</b><br>%{lat:.4f}°, %{lon:.4f}°<extra></extra>",
        )
    )

    online = not offline
    fig.update_geos(
        projection_type="orthographic" if globe else "natural earth",
        projection_rotation=dict(lon=lon, lat=lat if globe else 0, roll=0),
        bgcolor="rgba(0, 0, 0, 0)",
        showland=online,
        landcolor="#1C2230",
        showocean=online,
        oceancolor="#0B0E17",
        showcoastlines=online,
        coastlinecolor="#8E754B",
        coastlinewidth=0.75,
        showcountries=online,
        countrycolor="rgba(242, 236, 225, 0.16)",
        showlakes=online,
        lakecolor="#101522",
        showframe=True,
        framecolor="rgba(217, 168, 91, 0.28)",
        lataxis=dict(showgrid=True, gridcolor="rgba(242, 236, 225, 0.08)", dtick=30),
        lonaxis=dict(showgrid=True, gridcolor="rgba(242, 236, 225, 0.08)", dtick=30),
    )

    style_figure(fig, height=540)
    fig.update_layout(
        paper_bgcolor="rgba(22, 26, 36, 0.56)",
        legend=dict(
            orientation="h",
            y=0.02,
            x=0.02,
            bgcolor="rgba(14, 16, 22, 0.86)",
            bordercolor="rgba(217, 168, 91, 0.30)",
            borderwidth=1,
            font=dict(family=FONT_SERIF, color=PARCHMENT, size=13),
        ),
        uirevision=f"{lat:.4f},{lon:.4f},{globe}",
    )
    return fig


def build_heatmap(
    data: np.ndarray, title: str, colorscale: Any, zmin: float, zmax: float
) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=data,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(
                thickness=9,
                outlinewidth=0,
                tickfont=dict(family=FONT_SERIF, size=12, color=TAUPE),
            ),
            hovertemplate="row %{y}, col %{x}<br>value: %{z:.3f}<extra></extra>",
        )
    )
    style_figure(fig, height=345, title=title)
    fig.update_xaxes(showticklabels=False, constrain="domain")
    fig.update_yaxes(showticklabels=False, autorange="reversed", scaleanchor="x")
    return fig


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
def _apply_location_preset() -> None:
    st.session_state.lat, st.session_state.lon = PRESETS[st.session_state.preset]


def _apply_sim_preset(key: str) -> None:
    for feat, val in SIM_PRESETS[key].items():
        st.session_state[f"sim_{feat}"] = float(val)


def render_sidebar() -> tuple[float, float, float, bool]:
    first_preset = next(iter(PRESETS))
    st.session_state.setdefault("preset", first_preset)
    st.session_state.setdefault("lat", PRESETS[first_preset][0])
    st.session_state.setdefault("lon", PRESETS[first_preset][1])

    with st.sidebar:
        st.markdown(
            f'<div class="vy-side-head">{SVG_ICONS["compass"]}<span>Observatory Controls</span></div>',
            unsafe_allow_html=True,
        )
        st.selectbox("Preset Coordinates", list(PRESETS), key="preset", on_change=_apply_location_preset)

        c_lat, c_lon = st.columns(2)
        with c_lat:
            lat = st.number_input("Latitude", -90.0, 90.0, step=0.1, format="%.4f", key="lat")
        with c_lon:
            lon = st.number_input("Longitude", -180.0, 180.0, step=0.1, format="%.4f", key="lon")

        min_mag = st.slider("Minimum Seismic Magnitude", 1.0, 6.5, 2.5, 0.5)
        offline = st.toggle(
            "Offline Archive Mode",
            value=False,
            help="Routes all feeds to cached local samples for guaranteed zero-network operation.",
        )

        if st.button("Refresh Telemetry", type="primary", **stretch_kw()):
            st.cache_data.clear()

        metrics = load_model_metrics()
        if metrics:
            acc = as_percent(metrics.get("accuracy"))
            crit_rec = as_percent(metrics.get("critical_recall"))
            high_rec = as_percent(metrics.get("high_recall"))
            st.markdown(
                '<div class="vy-side-plate">'
                '<div class="vy-side-plate-title">Model Validation Plate</div>'
                '<div class="vy-side-row"><span>Ensemble</span><strong>Random Forest · 150</strong></div>'
                f'<div class="vy-side-row"><span>Test Accuracy</span><strong>{fmt(acc, 1)}%</strong></div>'
                f'<div class="vy-side-row"><span>Critical Recall</span><strong>{fmt(crit_rec, 1)}%</strong></div>'
                f'<div class="vy-side-row"><span>High Recall</span><strong>{fmt(high_rec, 1)}%</strong></div>'
                '</div>',
                unsafe_allow_html=True,
            )

    return float(lat), float(lon), float(min_mag), offline


# ---------------------------------------------------------------------------
# Tab I: Orbital Dispatch (Asymmetric Globe + Live Target Dossier)
# ---------------------------------------------------------------------------
def render_map_tab(
    quakes: pd.DataFrame,
    fires: pd.DataFrame,
    weather: dict[str, Any],
    max_frp: float | None,
    lat: float,
    lon: float,
    offline: bool,
) -> None:
    section_header(
        "globe",
        "Orbital Dispatch",
        "Real-time global seismic and thermal observations paired with target telemetry",
    )

    col_globe, col_dossier = st.columns([1.85, 1.0], gap="large")

    with col_dossier:
        layer = st.radio(
            "Telemetry Overlay",
            ["All Hazards", "Seismic Only", "Thermal Hotspots Only"],
        )
        projection = st.radio(
            "Cartographic Projection",
            ["3D Globe (Orthographic)", "2D Atlas (Natural Earth)"],
        )

        # Compute quick live assessment for target dossier
        live_vec = {
            "rainfall": float(to_float(weather.get("rainfall")) or 0.0),
            "wind": float(to_float(weather.get("wind")) or 0.0),
            "temp": float(to_float(weather.get("temp")) or 25.0),
            "humidity": float(to_float(weather.get("humidity")) or 50.0),
            "frp": float(max_frp or 0.0),
            "spectral_delta": 0.0,
        }
        lvl, conf, _ = quick_predict(live_vec)
        lvl_color = RISK_META.get(lvl or "Low", RISK_META["Low"])["color"]

        top_q_text = "No events above filter"
        if not quakes.empty:
            q_num = quakes.assign(magnitude=pd.to_numeric(quakes["magnitude"], errors="coerce")).dropna(subset=["magnitude"])
            if not q_num.empty:
                r0 = q_num.nlargest(1, "magnitude").iloc[0]
                top_q_text = f"M{r0['magnitude']:.1f} · {str(r0['place'])[:30]}"

        frp_status = f"{fmt(max_frp)} MW within 220 km" if (max_frp or 0) > 0 else "Clear within 220 km"

        st.markdown(
            '<div class="vy-dossier">'
            '<div class="vy-dossier-kicker">Target Site Briefing</div>'
            f'<div class="vy-dossier-line"><span>Coordinates</span><strong>{lat:+.4f}°, {lon:+.4f}°</strong></div>'
            f'<div class="vy-dossier-line"><span>Active Quakes Listed</span><strong>{len(quakes)} events</strong></div>'
            f'<div class="vy-dossier-line"><span>Peak Global Quake</span><strong>{html.escape(top_q_text)}</strong></div>'
            f'<div class="vy-dossier-line"><span>Thermal Proximity</span><strong>{html.escape(frp_status)}</strong></div>'
            f'<div class="vy-dossier-line"><span>Live Baseline Risk</span>'
            f'<strong style="color:{lvl_color}">{html.escape(lvl or "Unavailable")}'
            f'{f" ({conf:.0f}%)" if conf is not None else ""}</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )
        if offline:
            st.markdown(
                '<div class="vy-plate-note">Offline archive active: rendering graticule and cached hazard markers without CDN coastlines.</div>',
                unsafe_allow_html=True,
            )

    with col_globe:
        render_chart(
            build_orbital_map(quakes, fires, lat, lon, layer, projection.startswith("3D"), offline)
        )

    st.write("")
    t_left, t_right = st.columns(2, gap="large")
    with t_left:
        section_header("pulse", "Seismic Ledger", "Top 10 by magnitude")
        q_top = quakes.assign(magnitude=pd.to_numeric(quakes["magnitude"], errors="coerce"))
        st.dataframe(q_top.nlargest(10, "magnitude")[QUAKE_COLS], hide_index=True, **stretch_kw())
    with t_right:
        section_header("flame", "Thermal Ledger", "Top 10 by radiative power")
        f_top = fires.assign(frp=pd.to_numeric(fires["frp"], errors="coerce"))
        cols = (["region"] if "region" in f_top.columns else []) + FIRE_COLS
        st.dataframe(f_top.nlargest(10, "frp")[cols], hide_index=True, **stretch_kw())


# ---------------------------------------------------------------------------
# Tab II: Spectral Optics (NDWI / NBR Plates)
# ---------------------------------------------------------------------------
def render_spectral_tab() -> tuple[float, str]:
    section_header(
        "prism",
        "Spectral Optics",
        "Pixel-level band algebra on calibrated 10 m Sentinel-2 validation plates",
    )

    c1, c2 = st.columns([1.0, 1.8], gap="large")
    scenario = c1.radio(
        "Optical Calibration Pair",
        ["flood", "fire"],
        format_func=lambda s: "Flood Inundation (NDWI)" if s == "flood" else "Wildfire Burn Scar (NBR)",
        horizontal=True,
    )
    threshold = c2.slider(
        "Detection Threshold (Delta Index)",
        0.05,
        0.80,
        0.25 if scenario == "flood" else 0.27,
        0.01,
        key=f"spectral_thresh_{scenario}",
    )

    pre_path = TILES_DIR / f"{scenario}_pre.npy"
    post_path = TILES_DIR / f"{scenario}_post.npy"

    try:
        res = analyze_change(
            pre_path=pre_path,
            post_path=post_path,
            hazard_type=scenario,
            threshold=threshold,
            pixel_size_m=10.0,
        )
        pre_nir = np.load(pre_path)[..., 1]
        post_nir = np.load(post_path)[..., 1]
    except FileNotFoundError:
        st.error(
            f"Validation tiles missing at `{pre_path}` / `{post_path}`. "
            "Run `python data/generate_samples.py` first."
        )
        return 0.0, scenario
    except Exception as exc:
        st.error(f"Spectral analysis failed: {type(exc).__name__}: {exc}")
        return 0.0, scenario

    change_map = np.asarray(res["change_map"], dtype=float)
    index_name = str(res.get("index_name", "NDWI" if scenario == "flood" else "NBR"))
    severity_pct = to_float(first_of(res, "severity_pct", "affected_pct")) or 0.0
    area_km2 = to_float(first_of(res, "affected_area_km2", "area_km2")) or 0.0
    mean_delta = to_float(res.get("mean_delta"))
    if mean_delta is None:
        mean_delta = float(np.nanmean(change_map))
    max_delta = to_float(res.get("max_delta"))
    if max_delta is None:
        max_delta = float(np.nanmax(change_map))

    # Custom Optical Measurement Bar (matching observatory aesthetic)
    st.markdown(
        '<div class="vy-strip">'
        '<div class="vy-strip-cell">'
        '<div class="vy-strip-top"><span>Affected Footprint</span></div>'
        f'<div class="vy-strip-val">{severity_pct:.2f}<span class="vy-strip-unit">%</span></div>'
        '<div class="vy-strip-note">Pixels above threshold</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        '<div class="vy-strip-top"><span>Affected Surface</span></div>'
        f'<div class="vy-strip-val">{area_km2:.4f}<span class="vy-strip-unit">km²</span></div>'
        '<div class="vy-strip-note">10 m x 10 m grid cell</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Mean Delta {html.escape(index_name)}</span></div>'
        f'<div class="vy-strip-val">{mean_delta:.3f}</div>'
        '<div class="vy-strip-note">Tile-wide mean shift</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Peak Delta {html.escape(index_name)}</span></div>'
        f'<div class="vy-strip-val">{max_delta:.3f}</div>'
        '<div class="vy-strip-note">Maximum pixel intensity</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    lo = float(np.nanmin([pre_nir, post_nir]))
    hi = float(np.nanmax([pre_nir, post_nir]))
    nir_scale = [[0.0, "#0B0D14"], [0.42, "#242C3F"], [0.76, "#8E754B"], [1.0, "#F2ECE1"]]
    delta_scale = (
        [[0.0, "#8C4235"], [0.5, "#111520"], [0.78, "#5BA8A0"], [1.0, "#D8F0EC"]]
        if scenario == "flood"
        else [[0.0, "#5BA8A0"], [0.5, "#111520"], [0.76, "#D95D48"], [1.0, "#F5CB7A"]]
    )

    finite = np.abs(change_map[np.isfinite(change_map)])
    limit = float(finite.max()) if finite.size and finite.max() > 0 else 1.0

    h1, h2, h3 = st.columns(3)
    with h1:
        render_chart(build_heatmap(pre_nir, "Plate I · Pre-Event (NIR)", nir_scale, lo, hi))
    with h2:
        render_chart(build_heatmap(post_nir, "Plate II · Post-Event (NIR)", nir_scale, lo, hi))
    with h3:
        render_chart(build_heatmap(change_map, f"Plate III · Delta {index_name} Map", delta_scale, -limit, limit))

    st.markdown(
        '<div class="vy-plate-note">'
        'Plate note: These arrays are Sentinel-2-calibrated synthetic validation tiles (Green, NIR, SWIR) for deterministic offline verification. '
        'Live Copernicus or ISRO Bhuvan B3/B8/B12 bands plug directly into <code>src/spectral_engine.py</code> with zero math changes.'
        '</div>',
        unsafe_allow_html=True,
    )
    coupled_delta = round(float(np.clip(severity_pct / 100.0, 0.0, 0.70)), 3)
    return coupled_delta, scenario


# ---------------------------------------------------------------------------
# Tab III: Risk Observatory & What-If Simulator
# ---------------------------------------------------------------------------
def render_risk_panel(features: dict[str, float]) -> None:
    try:
        from src.risk_model import predict_risk

        result = predict_risk(features) or {}
    except FileNotFoundError:
        st.error("Model file `models/risk_model.joblib` not found. Run `python src/train_model.py` first.")
        return
    except Exception as exc:
        st.error(f"Risk prediction failed: {type(exc).__name__}: {exc}")
        return

    raw_level = first_of(result, "risk_level", "label", "prediction")
    level = "Low" if raw_level is None else str(raw_level).strip().title()
    meta = RISK_META.get(level, RISK_META["Low"])

    probs = parse_pairs(first_of(result, "probabilities", "class_probs"))
    confidence = as_percent(first_of(result, "probability", "confidence"))
    if confidence is None:
        match = [p for name, p in probs if name.strip().title() == level]
        confidence = as_percent(match[0]) if match else None
    conf_text = f"{confidence:.1f}% ensemble confidence" if confidence is not None else "confidence unreported"

    st.markdown(
        f'<div class="vy-risk-plate" style="background:{meta["bg"]};border:1px solid {meta["border"]};border-left:5px solid {meta["color"]}">'
        f'<div class="vy-risk-icon" style="color:{meta["color"]}">{SVG_ICONS["shield"]}</div>'
        '<div>'
        '<div class="vy-risk-eyebrow">Multi-Hazard Assessment · Random Forest Ensemble</div>'
        f'<div class="vy-risk-heading" style="color:{meta["color"]}">{html.escape(level)} Risk'
        f'<span class="vy-risk-conf">({html.escape(conf_text)})</span></div>'
        f'<p class="vy-risk-copy">{html.escape(meta["action"])}</p>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    drivers = parse_pairs(first_of(result, "top_factors", "drivers", "feature_importances"))
    scored_drivers = [(n, s) for n, s in drivers if s is not None]
    scored_drivers.sort(key=lambda pair: abs(pair[1]), reverse=True)

    left, right = st.columns([1.3, 1.0], gap="large")
    with left:
        if scored_drivers:
            names = [n for n, _ in scored_drivers[:8]]
            vals = [s for _, s in scored_drivers[:8]]
            bar_colors = [GOLD if n in SATELLITE_FEATURES else SAGE for n in names]
            fig_imp = go.Figure(
                go.Bar(
                    x=vals,
                    y=names,
                    orientation="h",
                    marker=dict(color=bar_colors, line=dict(width=0.6, color=PARCHMENT)),
                    hovertemplate="<b>%{y}</b>: %{x:.1%}<extra></extra>",
                )
            )
            style_figure(fig_imp, height=330, title="Signal Weights (Gold = Satellite · Sage = Weather)")
            fig_imp.update_xaxes(tickformat=".0%", gridcolor="rgba(242, 236, 225, 0.09)", zeroline=False)
            fig_imp.update_yaxes(autorange="reversed", automargin=True)
            render_chart(fig_imp)
        else:
            st.caption("Feature driver weights were not reported by the model.")

    with right:
        class_probs = [(n, p) for n, p in probs if p is not None]
        if class_probs:
            order = list(RISK_META)
            class_probs.sort(key=lambda c: order.index(c[0].title()) if c[0].title() in order else 99)
            fig_prob = go.Figure(
                go.Bar(
                    x=[p for _, p in class_probs],
                    y=[n.title() for n, _ in class_probs],
                    orientation="h",
                    marker_color=[RISK_META.get(n.title(), RISK_META["Low"])["color"] for n, _ in class_probs],
                    hovertemplate="%{y}: %{x:.1%}<extra></extra>",
                )
            )
            style_figure(fig_prob, height=330, title="Class Probability Distribution")
            fig_prob.update_xaxes(tickformat=".0%", gridcolor="rgba(242, 236, 225, 0.09)")
            fig_prob.update_yaxes(autorange="reversed", automargin=True)
            render_chart(fig_prob)
        else:
            # Bespoke Visual Signal Ledger with proportional micro-meters
            ledger_specs = [
                ("Rainfall", features["rainfall"], 250.0, "mm", SAGE),
                ("Wind Speed", features["wind"], 120.0, "km/h", SAGE),
                ("Temperature", features["temp"], 55.0, "°C", AMBER),
                ("Humidity", features["humidity"], 100.0, "%", SAGE),
                ("Fire Radiative Power", features["frp"], 250.0, "MW", VERMILION),
                ("Spectral Delta", features["spectral_delta"], 0.70, "Δ", GOLD),
            ]
            rows_html = []
            for label, val, cap, unit, bar_col in ledger_specs:
                pct = min(max((val / cap) * 100.0, 0.0), 100.0)
                val_str = f"{val:.3f}" if unit == "Δ" else f"{val:.1f} {unit}"
                rows_html.append(
                    '<div class="vy-ledger-item">'
                    f'<div class="vy-ledger-row"><span class="vy-ledger-name">{label}</span>'
                    f'<span class="vy-ledger-val">{val_str}</span></div>'
                    '<div class="vy-meter-track">'
                    f'<div class="vy-meter-fill" style="width:{pct:.1f}%;background:{bar_col}"></div>'
                    '</div></div>'
                )
            st.markdown(
                '<div class="vy-ledger">'
                '<div class="vy-dossier-kicker">Active Signal Ledger</div>'
                + "".join(rows_html)
                + '</div>',
                unsafe_allow_html=True,
            )


def render_risk_tab(
    weather: dict[str, Any], max_frp: float | None, coupled_delta: float, scenario: str
) -> None:
    section_header(
        "pulse",
        "Risk Observatory",
        "Real-time ensemble scoring and interactive hazard stress testing",
    )

    mode = st.radio(
        "Inference Mode",
        ["Live Telemetry Vector", "What-If Stress Simulator"],
        horizontal=True,
    )

    if mode == "Live Telemetry Vector":
        o1, o2 = st.columns([1.0, 1.8], gap="large")
        couple_tile = o1.checkbox(
            f"Couple Tab II {scenario.title()} delta ({coupled_delta:.2f})",
            value=False,
            help="Leave unchecked to evaluate pure live weather + thermal FRP with spectral_delta at 0.00.",
        )
        default_delta = coupled_delta if couple_tile else 0.0
        manual_delta = o2.slider(
            "Optical Spectral Delta Override",
            0.0,
            0.70,
            float(default_delta),
            0.01,
        )

        features = {
            "rainfall": float(to_float(weather.get("rainfall")) or 0.0),
            "wind": float(to_float(weather.get("wind")) or 0.0),
            "temp": float(to_float(weather.get("temp")) or 25.0),
            "humidity": float(to_float(weather.get("humidity")) or 50.0),
            "frp": float(max_frp or 0.0),
            "spectral_delta": float(manual_delta),
        }
    else:
        for feat, val in SIM_PRESETS["calm"].items():
            st.session_state.setdefault(f"sim_{feat}", float(val))

        b1, b2, b3 = st.columns(3)
        b1.button("Calm Baseline", on_click=_apply_sim_preset, args=("calm",), **stretch_kw())
        b2.button("Monsoon Flood Surge", on_click=_apply_sim_preset, args=("flood",), **stretch_kw())
        b3.button("Wildfire Outbreak", on_click=_apply_sim_preset, args=("fire",), **stretch_kw())

        s1, s2, s3 = st.columns(3, gap="large")
        with s1:
            rain = st.slider("Rainfall (mm)", 0.0, 250.0, step=1.0, key="sim_rainfall")
            wind = st.slider("Wind Speed (km/h)", 0.0, 120.0, step=1.0, key="sim_wind")
        with s2:
            temp = st.slider("Temperature (°C)", 0.0, 55.0, step=0.5, key="sim_temp")
            hum = st.slider("Humidity (%)", 5.0, 100.0, step=1.0, key="sim_humidity")
        with s3:
            frp = st.slider("Fire Radiative Power (MW)", 0.0, 250.0, step=2.0, key="sim_frp")
            s_delta = st.slider("Spectral Delta", 0.0, 0.70, step=0.01, key="sim_spectral_delta")

        features = {
            "rainfall": float(rain),
            "wind": float(wind),
            "temp": float(temp),
            "humidity": float(hum),
            "frp": float(frp),
            "spectral_delta": float(s_delta),
        }

    render_risk_panel(features)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    st.markdown(ORBIT_SKY_HTML, unsafe_allow_html=True)

    lat, lon, min_mag, offline = render_sidebar()

    with st.spinner("Receiving orbital & surface feeds..."):
        quakes, q_src = safe_fetch(load_quakes, pd.DataFrame(), offline, min_mag)
        weather, w_src = safe_fetch(load_weather, {}, offline, lat, lon)
        fires, f_src = safe_fetch(load_fires, pd.DataFrame(), offline)

    quakes = with_columns(quakes, QUAKE_COLS)
    fires = with_columns(fires, FIRE_COLS)
    weather = weather or {}

    max_frp: float | None = None
    if f_src != "Unavailable":
        try:
            max_frp = to_float(get_nearby_max_frp(lat, lon, fires, radius_deg=2.0))
        except Exception as exc:
            st.sidebar.warning(f"Nearby FRP lookup failed: {exc}")

    # Masthead with custom satellite SVG emblem & Henny Penny wordmark
    st.markdown(
        '<div class="vy-masthead">'
        '<div class="vy-brand">'
        '<div class="vy-crest">' + SATELLITE_SVG + '</div>'
        '<div>'
        '<div class="vy-title">Project Vyoma</div>'
        '<div class="vy-subtitle">Multi-Hazard Orbital Observatory &amp; Early Warning'
        f'<span class="vy-coord-tag">{SVG_ICONS["pin"]} {lat:+.4f}°, {lon:+.4f}°</span></div>'
        '</div>'
        '</div>'
        '<div class="vy-status-group">'
        + status_badge("Seismic", str(q_src))
        + status_badge("Weather", str(w_src))
        + status_badge("Thermal", str(f_src))
        + '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Unified Bespoke Observatory Telemetry Bar
    rain_v = to_float(weather.get("rainfall"))
    wind_v = to_float(weather.get("wind"))
    temp_v = to_float(weather.get("temp"))
    hum_v = to_float(weather.get("humidity"))

    st.markdown(
        '<div class="vy-strip">'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Precipitation</span>{SVG_ICONS["rain"]}</div>'
        f'<div class="vy-strip-val">{fmt(rain_v)}<span class="vy-strip-unit">mm</span></div>'
        f'<div class="vy-strip-note">{html.escape(str(w_src))}</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Surface Wind</span>{SVG_ICONS["wind"]}</div>'
        f'<div class="vy-strip-val">{fmt(wind_v)}<span class="vy-strip-unit">km/h</span></div>'
        '<div class="vy-strip-note">10 m sustained vector</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Atmosphere</span>{SVG_ICONS["thermo"]}</div>'
        f'<div class="vy-strip-val">{fmt(temp_v)}<span class="vy-strip-unit">°C</span>'
        f' <span style="color:#A9A295;font-size:1.3rem;">/</span> {fmt(hum_v, 0)}<span class="vy-strip-unit">%</span></div>'
        '<div class="vy-strip-note">Temperature &amp; relative humidity</div>'
        '</div>'
        '<div class="vy-strip-cell">'
        f'<div class="vy-strip-top"><span>Nearby Max FRP</span>{SVG_ICONS["flame"]}</div>'
        f'<div class="vy-strip-val">{fmt(max_frp)}<span class="vy-strip-unit">MW</span></div>'
        f'<div class="vy-strip-note">{html.escape(str(f_src))}</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    tab_map, tab_spectral, tab_risk = st.tabs(
        ["I · Orbital Dispatch", "II · Spectral Optics", "III · Risk Observatory"]
    )
    with tab_map:
        render_map_tab(quakes, fires, weather, max_frp, lat, lon, offline)
    with tab_spectral:
        coupled_delta, scenario = render_spectral_tab()
    with tab_risk:
        render_risk_tab(weather, max_frp, coupled_delta, scenario)


if __name__ == "__main__":
    main()