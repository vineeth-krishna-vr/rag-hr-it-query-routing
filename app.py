"""
NexusAI — Smart Workplace Assistant (app.py)
Premium Streamlit UI featuring:
  • Ultra-premium iOS-style glassmorphism
  • Animated 8-step RAG flow visualizer
  • Live KPI panel with glow cards
  • Reasoning trace sidebar
  • PDF Vector ingestion with live progress
Run with: ./venv/bin/streamlit run app.py
"""

from __future__ import annotations

import os, time
import streamlit as st
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv
from agent_core import AgentOrchestrator, AgentResult  # pyrefly: ignore [missing-import]

load_dotenv()

# ─────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NexusAI · Smart Workplace Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
#  DESIGN SYSTEM — complete CSS overhaul
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Sora:wght@400;600;700;800&display=swap');

/* ══════════════════════════════════════════════════
   TOKENS — Pastel + Bright
══════════════════════════════════════════════════ */
:root {
    /* backgrounds */
    --bg:           #f0f4ff;
    --bg2:          #e8eeff;
    --surface:      rgba(255,255,255,0.70);
    --surface-hover:rgba(255,255,255,0.90);
    --glass:        rgba(255,255,255,0.62);
    --glass-border: rgba(160,130,255,0.22);
    --glow-border:  rgba(130,100,255,0.45);

    /* vibrant pastels */
    --violet:  #7c3aed;
    --violet-p:#ddd6fe;
    --pink:    #ec4899;
    --pink-p:  #fce7f3;
    --cyan:    #0ea5e9;
    --cyan-p:  #e0f2fe;
    --emerald: #059669;
    --emerald-p:#d1fae5;
    --amber:   #d97706;
    --amber-p: #fef3c7;
    --rose:    #e11d48;
    --rose-p:  #ffe4e6;
    --blue:    #2563eb;
    --blue-p:  #dbeafe;
    --peach:   #f97316;
    --peach-p: #ffedd5;
    --mint:    #10b981;
    --mint-p:  #ecfdf5;
    --lav:     #8b5cf6;
    --lav-p:   #ede9fe;

    /* text */
    --text-1: #1e1b4b;
    --text-2: #4c4784;
    --text-3: #9794c8;

    --r-lg:   18px;
    --r-xl:   26px;
    --r-pill: 999px;

    --blur: blur(24px) saturate(180%);
    --shadow-card: 0 4px 24px rgba(120,100,220,0.10), 0 1px 4px rgba(120,100,220,0.06);
    --shadow-hover: 0 8px 36px rgba(120,100,220,0.18);
}

/* ══════════════════════════════════════════════════
   RESET / GLOBAL
══════════════════════════════════════════════════ */
*, *::before, *::after { box-sizing: border-box; }

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewBlockContainer"] {
    background: linear-gradient(145deg, #f0f4ff 0%, #fce7f3 50%, #e0f2fe 100%) !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    color: #1e1b4b !important;
}

h1,h2,h3,h4,h5,h6 { font-family: 'Sora', sans-serif !important; color: #1e1b4b !important; }

[data-testid="stHeader"] {
    background: transparent !important;
}
[data-testid="stToolbar"] { display: none !important; }

/* Force the sidebar container to be permanently expanded and visible on screen */
section[data-testid="stSidebar"] {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    width: 280px !important;
    min-width: 280px !important;
    max-width: 280px !important;
    height: 100vh !important;
    transform: translate3d(0px, 0px, 0px) !important;
    transform: none !important;
    margin-left: 0 !important;
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    z-index: 999990 !important;
}

/* Force the internal scrollable wrapper container inside the sidebar to render and display its children */
section[data-testid="stSidebar"] > div:first-child {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    width: 280px !important;
    min-width: 280px !important;
    max-width: 280px !important;
    height: 100% !important;
}

/* Shift the main content container globally to leave room for the fixed sidebar */
div[data-testid="stAppViewContainer"] {
    padding-left: 280px !important;
}

/* Completely remove and hide all expand, collapse, and toggle button controls */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[aria-label="Expand sidebar"],
button[aria-label="Collapse sidebar"],
button[data-testid="stBaseButton-headerNoPadding"] {
    display: none !important;
}

[data-testid="stAppViewBlockContainer"] {
    padding-top: 2rem !important;
    max-width: 1300px !important;
}

/* ══════════════════════════════════════════════════
   FORCE DARK TEXT ON ALL STREAMLIT ELEMENTS
══════════════════════════════════════════════════ */

/* Generic text & paragraphs */
p, span, div, li, a, label, caption { color: #1e1b4b !important; }

/* Streamlit markdown blocks */
.stMarkdown, .stMarkdown p, .stMarkdown li,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
.stMarkdown h4, .stMarkdown h5, .stMarkdown h6,
.stMarkdown strong, .stMarkdown em, .stMarkdown code {
    color: #1e1b4b !important;
}

/* stText, stCaption */
[data-testid="stText"]    { color: #1e1b4b !important; }
[data-testid="stCaption"] { color: #4c4784 !important; }

/* Form labels and widget labels */
.stTextInput label,
.stTextArea label,
.stSelectbox label,
.stFileUploader label,
.stRadio label,
.stCheckbox label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p { color: #1e1b4b !important; font-weight: 500; }

/* Text input / textarea values */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: #1e1b4b !important;
    background: rgba(255,255,255,0.85) !important;
    border: 1px solid rgba(167,139,250,0.30) !important;
    color: var(--t1) !important;
    background: rgba(255,255,255,0.90) !important;
    border: 1.5px solid rgba(167,139,250,0.28) !important;
    border-radius: 12px !important;
    font-family: 'Inter', sans-serif !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--violet) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.10) !important;
    outline: none !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder { color: var(--t3) !important; }

/* Selectbox */
[data-baseweb="select"] > div {
    color: var(--t1) !important;
    background: rgba(255,255,255,0.90) !important;
    border: 1.5px solid rgba(167,139,250,0.28) !important;
    border-radius: 12px !important;
}
[data-baseweb="select"] span { color: var(--t1) !important; }
[data-baseweb="popover"] li,
[data-baseweb="menu"]    li { color: var(--t1) !important; }

/* Alerts */
[data-testid="stAlert"] { border-radius: 14px !important; }
[data-testid="stAlert"] p { color: var(--t1) !important; }

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
    border: 2px dashed rgba(167,139,250,0.40) !important;
    border-radius: 16px !important;
    background: rgba(255,255,255,0.60) !important;
}
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderDropzone"] p { color: var(--t2) !important; }

/* Divider */
hr { border-color: rgba(167,139,250,0.18) !important; margin: 20px 0 !important; }

/* Spinner */
[data-testid="stSpinner"] p { color: var(--t2) !important; }

/* Form submit button */
.stFormSubmitButton button { color: var(--t1) !important; font-weight: 600 !important; }

/* Expander */
[data-testid="stExpander"] {
    border: 1px solid rgba(167,139,250,0.22) !important;
    border-radius: var(--r-lg) !important;
    background: rgba(255,255,255,0.65) !important;
    box-shadow: var(--card-shadow) !important;
    overflow: hidden;
}
[data-testid="stExpander"] summary {
    padding: 14px 18px !important;
    color: var(--t1) !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p { color: var(--t1) !important; }

/* Form block */
[data-testid="stForm"] {
    border: 1px solid rgba(167,139,250,0.22) !important;
    border-radius: var(--r-lg) !important;
    background: rgba(255,255,255,0.65) !important;
    box-shadow: var(--card-shadow) !important;
    padding: 20px !important;
}

/* ══════════════════════════════════════════════════
   AMBIENT BLOBS
══════════════════════════════════════════════════ */
.blob {
    position: fixed; border-radius: 50%;
    pointer-events: none; z-index: -999;
    will-change: transform;
}
.blob-1 {
    top:-15%; left:-8%; width:600px; height:600px;
    background: radial-gradient(circle, rgba(167,139,250,0.32) 0%, transparent 65%);
    filter: blur(70px);
    animation: blob-drift 18s ease-in-out infinite alternate;
}
.blob-2 {
    bottom:-15%; right:-8%; width:650px; height:650px;
    background: radial-gradient(circle, rgba(125,211,252,0.30) 0%, transparent 65%);
    filter: blur(80px);
    animation: blob-drift 24s ease-in-out infinite alternate-reverse;
}
.blob-3 {
    top:38%; left:35%; width:500px; height:500px;
    background: radial-gradient(circle, rgba(249,168,212,0.26) 0%, transparent 65%);
    filter: blur(90px);
    animation: blob-drift 20s ease-in-out infinite alternate;
}
.blob-4 {
    top:60%; left:3%; width:360px; height:360px;
    background: radial-gradient(circle, rgba(110,231,183,0.24) 0%, transparent 65%);
    filter: blur(70px);
    animation: blob-drift 16s ease-in-out infinite alternate-reverse;
}
@keyframes blob-drift {
    0%   { transform: translate(0,0) scale(1); }
    100% { transform: translate(32px,22px) scale(1.06); }
}

/* ══════════════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: rgba(245,240,255,0.84) !important;
    backdrop-filter: var(--blur) !important;
    -webkit-backdrop-filter: var(--blur) !important;
    border-right: 1px solid rgba(167,139,250,0.22) !important;
    box-shadow: 4px 0 28px rgba(120,90,220,0.07) !important;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] .stMarkdown li {
    color: var(--t2) !important;
    font-size: 0.875rem !important;
}

/* Sidebar brand block */
.sb-brand { text-align: center; padding: 28px 0 20px; }
.sb-logo {
    width: 60px; height: 60px; border-radius: 18px;
    background: linear-gradient(135deg, #a78bfa, #38bdf8);
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 1.75rem;
    box-shadow: 0 8px 24px rgba(139,92,246,0.28);
    margin-bottom: 10px;
}
.sb-name {
    font-family: 'Sora', sans-serif; font-weight: 700;
    font-size: 1.05rem; color: var(--t1);
    display: block; margin-bottom: 6px;
}
.sb-tag {
    display: inline-block;
    padding: 3px 12px; border-radius: var(--r-pill);
    font-size: 0.67rem; font-weight: 700; letter-spacing: 0.8px;
    background: var(--lav-p); border: 1px solid rgba(139,92,246,0.28);
    color: var(--lav);
}

/* All buttons */
.stButton > button {
    background: rgba(255,255,255,0.82) !important;
    border: 1px solid rgba(167,139,250,0.30) !important;
    color: var(--t2) !important;
    border-radius: 12px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: all 0.22s ease !important;
    width: 100% !important;
}
.stButton > button:hover {
    background: #fff !important;
    border-color: rgba(124,58,237,0.50) !important;
    color: var(--violet) !important;
    box-shadow: 0 4px 14px rgba(124,58,237,0.13) !important;
    transform: translateY(-1px) !important;
}

/* ══════════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════════ */
.section-header {
    font-family: 'Sora', sans-serif;
    font-size: 0.67rem; font-weight: 700; letter-spacing: 1.8px;
    text-transform: uppercase; color: var(--t3);
    margin: 20px 0 12px;
    display: flex; align-items: center; gap: 8px;
}
.section-header::after {
    content: ''; flex: 1; height: 1px;
    background: linear-gradient(to right, rgba(167,139,250,0.30), transparent);
}

/* ══════════════════════════════════════════════════
   TRACE LOG
══════════════════════════════════════════════════ */
.trace-card {
    padding: 10px 14px; margin-bottom: 8px;
    border-radius: 14px;
    background: rgba(255,255,255,0.75);
    border: 1px solid rgba(167,139,250,0.20);
    border-left: 3px solid var(--violet);
    box-shadow: 0 2px 8px rgba(120,100,220,0.06);
}
.trace-step   { font-size: 0.64rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; color: var(--violet); }
.trace-label  { font-size: 0.83rem; color: var(--t1); margin-top: 3px; line-height: 1.4; }
.trace-detail { font-size: 0.74rem; color: var(--t2); font-style: italic; margin-top: 2px; }
.trace-time   { font-size: 0.63rem; color: var(--t3); float: right; margin-top: -18px; }

/* ══════════════════════════════════════════════════
   TABS
══════════════════════════════════════════════════ */
div[data-baseweb="tab-list"] {
    background: rgba(255,255,255,0.72) !important;
    backdrop-filter: var(--blur) !important;
    border: 1px solid rgba(167,139,250,0.25) !important;
    border-radius: var(--r-pill) !important;
    padding: 5px !important;
    gap: 4px !important;
    display: inline-flex !important;
    margin-bottom: 28px !important;
    box-shadow: 0 2px 12px rgba(120,100,220,0.08) !important;
    align-items: center !important;
}
div[data-baseweb="tab"] {
    background: transparent !important;
    color: var(--t2) !important;
    font-family: 'Sora', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    padding: 9px 24px !important;
    border-radius: var(--r-pill) !important;
    border: none !important;
    transition: all 0.22s ease !important;
    line-height: 1 !important;
}
div[data-baseweb="tab"]:hover {
    background: rgba(167,139,250,0.12) !important;
    color: var(--violet) !important;
}
div[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(135deg, #7c3aed, #38bdf8) !important;
    color: #fff !important;
    box-shadow: 0 4px 14px rgba(124,58,237,0.32) !important;
}
div[data-baseweb="tab-border"] { display: none !important; }
div[data-baseweb="tab-highlight"] { display: none !important; }
[data-testid="stTabContent"] { padding-top: 8px !important; }

/* ══════════════════════════════════════════════════
   RAG FLOW DIAGRAM
══════════════════════════════════════════════════ */
.rag-wrapper {
    background: rgba(255,255,255,0.70);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid rgba(167,139,250,0.24);
    border-radius: var(--r-xl);
    padding: 20px 16px 18px;
    box-shadow: var(--card-shadow);
    margin-bottom: 20px;
    overflow: hidden;
}
.rag-title {
    font-family: 'Sora', sans-serif;
    font-size: 0.68rem; font-weight: 700; letter-spacing: 1.6px;
    text-transform: uppercase; color: var(--t3); margin-bottom: 14px;
}
.rag-flow {
    display: flex; align-items: stretch;
    justify-content: space-between;
    gap: 4px; overflow-x: auto;
    padding-bottom: 2px;
}
.rag-node {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    padding: 12px 8px;
    min-width: 80px; flex: 1;
    border-radius: 14px;
    border: 1px solid rgba(167,139,250,0.20);
    background: rgba(255,255,255,0.60);
    color: var(--t2);
    transition: all 0.3s cubic-bezier(0.16,1,0.3,1);
    cursor: default; text-align: center;
}
.rag-node:hover {
    transform: translateY(-2px);
    border-color: rgba(124,58,237,0.30);
    box-shadow: 0 4px 14px rgba(124,58,237,0.10);
}
.rag-node.done {
    border-color: rgba(5,150,105,0.32);
    background: var(--mint-p);
    color: var(--emerald);
    box-shadow: 0 0 12px rgba(5,150,105,0.10);
}
.rag-node.active {
    border: 2px solid var(--cyan);
    background: var(--cyan-p);
    color: var(--cyan);
    box-shadow: 0 0 20px rgba(14,165,233,0.28);
    animation: node-pulse 1.6s ease-in-out infinite;
}
@keyframes node-pulse {
    0%,100% { box-shadow: 0 0 12px rgba(14,165,233,0.18); transform: scale(1); }
    50%      { box-shadow: 0 0 24px rgba(14,165,233,0.38); transform: scale(1.025); }
}
.rag-icon  { font-size: 1.3rem; line-height: 1; margin-bottom: 5px; display: block; }
.rag-num   { font-size: 0.55rem; font-weight: 700; text-transform: uppercase; letter-spacing: 1px; opacity: 0.45; margin-bottom: 2px; display: block; }
.rag-label { font-size: 0.70rem; font-weight: 700; white-space: nowrap; display: block; }

.rag-arrow {
    font-size: 0.85rem; color: var(--t3);
    flex-shrink: 0; align-self: center;
    padding: 0 1px; transition: all 0.3s ease;
}
.rag-arrow.done   { color: var(--emerald); opacity: 0.85; }
.rag-arrow.active { color: var(--cyan); animation: arrow-bounce 0.7s ease-in-out infinite alternate; }
@keyframes arrow-bounce { to { transform: translateX(4px); } }

/* ══════════════════════════════════════════════════
   KPI CARDS
══════════════════════════════════════════════════ */
.kpi-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px; margin-bottom: 20px;
}
.kpi-card {
    background: rgba(255,255,255,0.75);
    backdrop-filter: var(--blur);
    -webkit-backdrop-filter: var(--blur);
    border: 1px solid rgba(167,139,250,0.22);
    border-radius: var(--r-lg);
    padding: 18px 16px 14px;
    text-align: center;
    box-shadow: var(--card-shadow);
    transition: all 0.30s cubic-bezier(0.16,1,0.3,1);
}
.kpi-card:hover {
    transform: translateY(-3px);
    border-color: rgba(124,58,237,0.32);
    box-shadow: var(--hover-shadow);
}
.kpi-label {
    font-size: 0.62rem; font-weight: 700; letter-spacing: 1.6px;
    text-transform: uppercase; color: var(--t3); margin-bottom: 8px;
}
.kpi-val {
    font-family: 'Sora', sans-serif;
    font-size: 2rem; font-weight: 800; line-height: 1;
    display: block;
}
.kpi-bar-track {
    height: 6px; border-radius: 999px;
    background: rgba(167,139,250,0.14);
    margin-top: 12px; overflow: hidden;
}
.kpi-bar-fill {
    height: 100%; border-radius: 999px;
    transition: width 1.2s cubic-bezier(0.16,1,0.3,1);
}

/* ══════════════════════════════════════════════════
   INTENT CHIPS
══════════════════════════════════════════════════ */
.chip {
    display: inline-block; padding: 4px 12px;
    border-radius: var(--r-pill);
    font-size: 0.67rem; font-weight: 700;
    text-transform: uppercase; letter-spacing: 0.8px;
    margin-bottom: 8px; vertical-align: middle;
}
.chip-calculator { background: var(--amber-p);   color: var(--amber);   border: 1px solid rgba(217,119,6,0.22); }
.chip-ticket     { background: var(--rose-p);    color: var(--rose);    border: 1px solid rgba(225,29,72,0.22); }
.chip-policy     { background: var(--blue-p);    color: var(--blue);    border: 1px solid rgba(37,99,235,0.22); }
.chip-general    { background: var(--mint-p);    color: var(--mint);    border: 1px solid rgba(16,185,129,0.22); }

/* ══════════════════════════════════════════════════
   CHAT MESSAGES
══════════════════════════════════════════════════ */
[data-testid="stChatMessage"] {
    border-radius: 20px !important;
    border: 1px solid rgba(167,139,250,0.22) !important;
    backdrop-filter: var(--blur) !important;
    -webkit-backdrop-filter: var(--blur) !important;
    background: rgba(255,255,255,0.72) !important;
    margin-bottom: 12px !important;
    box-shadow: var(--card-shadow) !important;
    animation: msg-in 0.35s cubic-bezier(0.16,1,0.3,1) both;
}
[data-testid="stChatMessage"]:hover {
    border-color: rgba(124,58,237,0.35) !important;
    box-shadow: var(--shadow-hover) !important;
}
@keyframes msg-in {
    from { opacity:0; transform:translateY(14px); }
    to   { opacity:1; transform:translateY(0); }
}

/* ══════════════════════════════════════════════════
   CHAT INPUT
══════════════════════════════════════════════════ */
.stChatInputContainer {
    border-radius: 22px !important;
    background: rgba(255,255,255,0.75) !important;
    border: 1.5px solid rgba(167,139,250,0.30) !important;
    backdrop-filter: var(--blur) !important;
    box-shadow: var(--shadow-card) !important;
}
.stChatInputContainer:focus-within {
    border-color: var(--violet) !important;
    box-shadow: var(--shadow-card), 0 0 0 3px rgba(124,58,237,0.12) !important;
}

/* ══════════════════════════════════════════════════
   EXPANDERS / FORMS
══════════════════════════════════════════════════ */
div[data-testid="stExpander"] {
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-lg) !important;
    background: var(--glass) !important;
    box-shadow: var(--shadow-card) !important;
}
div.stForm {
    border: 1px solid var(--glass-border) !important;
    border-radius: var(--r-lg) !important;
    background: var(--glass) !important;
    box-shadow: var(--shadow-card) !important;
    padding: 22px !important;
}

/* ══════════════════════════════════════════════════
   RETRIEVED DOC CARD
══════════════════════════════════════════════════ */
.doc-card {
    padding: 12px 16px;
    margin-bottom: 10px;
    border-radius: 16px;
    background: rgba(255,255,255,0.02);
    border: 1px solid rgba(255,255,255,0.07);
    transition: border-color 0.25s;
}
.doc-card:hover { border-color: rgba(34,211,238,0.25); }
.doc-id    { font-weight:700; color:var(--cyan); font-size:0.83rem; }
.doc-match { font-size:0.72rem; color:var(--emerald); font-weight:700; }
.doc-body  { font-size:0.8rem; color:var(--text-2); margin-top:6px; line-height:1.5; }

/* ══════════════════════════════════════════════════
   INGEST PROGRESS CARD
══════════════════════════════════════════════════ */
.ingest-card {
    padding: 14px 18px;
    border-radius: 18px;
    background: rgba(34,211,238,0.07);
    border: 1px solid rgba(34,211,238,0.25);
    display: flex; align-items: center; gap: 10px;
    margin: 8px 0;
}
.ingest-msg { font-weight: 600; color: var(--cyan); font-size: 0.88rem; }

/* ══════════════════════════════════════════════════
   SECTION HEADERS
══════════════════════════════════════════════════ */
.section-header {
    font-family: 'Sora', sans-serif;
    font-size: 0.7rem; font-weight:700; letter-spacing:1.6px;
    text-transform: uppercase; color: var(--text-3);
    margin: 20px 0 12px;
    display: flex; align-items: center; gap: 8px;
}
.section-header::after {
    content:''; flex:1; height:1px;
    background: linear-gradient(to right, rgba(255,255,255,0.08), transparent);
}

/* ══════════════════════════════════════════════════
   SCROLLBAR
══════════════════════════════════════════════════ */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.08); border-radius:99px; }
</style>

<!-- Ambient blobs -->
<div class="blob blob-1"></div>
<div class="blob blob-2"></div>
<div class="blob blob-3"></div>


""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────────────────────
if "messages"     not in st.session_state: st.session_state.messages     = []
if "agent"        not in st.session_state: st.session_state.agent        = None
if "last_result"  not in st.session_state: st.session_state.last_result  = None
if "current_step" not in st.session_state: st.session_state.current_step = 0
if "api_key"      not in st.session_state:
    st.session_state.api_key = (
        os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY", "")
    )

if st.session_state.api_key and st.session_state.agent is None:
    try:
        st.session_state.agent = AgentOrchestrator(grok_api_key=st.session_state.api_key)
    except Exception:
        pass


# ─────────────────────────────────────────────────────────────
#  8-STEP RAG FLOW RENDERER
# ─────────────────────────────────────────────────────────────
RAG_STEPS = [
    ("1", "Upload PDF",  "📄"),
    ("2", "Extracted",   "🔍"),
    ("3", "Chunked",     "✂️"),
    ("4", "Embeddings",  "🔢"),
    ("5", "Stored DB",   "💾"),
    ("6", "Question",    "💬"),
    ("7", "Retrieve",    "🧲"),
    ("8", "Answer",      "✨"),
]

def render_rag_flow(active: int = 0):
    nodes = ""
    for i, (num, label, icon) in enumerate(RAG_STEPS):
        sn = i + 1
        if active > 0 and sn < active:   cls = "done"
        elif sn == active:                cls = "active"
        else:                             cls = ""

        if i < len(RAG_STEPS) - 1:
            if active > 0 and sn < active:  ac = "done"
            elif sn == active:              ac = "active"
            else:                           ac = ""
            arrow = f'<div class="rag-arrow {ac}">›</div>'
        else:
            arrow = ""

        nodes += f"""
        <div class="rag-node {cls}">
            <div class="rag-icon">{icon}</div>
            <div class="rag-num">Step {num}</div>
            <div class="rag-label">{label}</div>
        </div>{arrow}"""

    st.markdown(f"""
    <div class="rag-wrapper">
        <div class="rag-title">⚡ Interactive RAG Pipeline</div>
        <div class="rag-flow">{nodes}</div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  KPI CARDS RENDERER
# ─────────────────────────────────────────────────────────────
def render_kpis(result: AgentResult | None):
    if result is None:
        metrics = [
            ("Retrieval Confidence", "—", 0,   "#2563eb"),
            ("Groundedness",         "—", 0,   "#059669"),
            ("Hallucination Risk",   "—", 0,   "#e11d48"),
        ]
    else:
        metrics = [
            ("Retrieval Confidence", f"{result.retrieval_confidence:.0%}",
             result.retrieval_confidence * 100, "#2563eb"),
            ("Groundedness",         f"{result.groundedness:.0%}",
             result.groundedness * 100,         "#059669"),
            ("Hallucination Risk",   f"{result.hallucination_risk:.0%}",
             result.hallucination_risk * 100,   "#e11d48"),
        ]
    cards = '<div class="kpi-row">'
    for lbl, val, pct, color in metrics:
        cards += f"""
        <div class="kpi-card">
            <div class="kpi-label">{lbl}</div>
            <div class="kpi-val" style="color:{color}">{val}</div>
            <div class="kpi-bar-track">
                <div class="kpi-bar-fill" style="width:{pct}%;background:{color}"></div>
            </div>
        </div>"""
    cards += "</div>"
    st.markdown(cards, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  TRACE LOG RENDERER
# ─────────────────────────────────────────────────────────────
def render_trace(result: AgentResult | None):
    if result is None or not result.trace:
        st.markdown(
            '<p style="color:var(--text-3);font-size:0.82rem;padding:8px 0">'
            'No trace yet — ask something to see the agent reasoning.</p>',
            unsafe_allow_html=True
        )
        return
    for e in result.trace:
        detail_html = f'<div class="trace-detail">{e.detail}</div>' if e.detail else ""
        st.markdown(f"""
        <div class="trace-card">
            <span class="trace-time">{e.timestamp}</span>
            <div class="trace-step">{e.step}</div>
            <div class="trace-label">{e.label}</div>
            {detail_html}
        </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
        <div class="sb-logo">⚡</div><br>
        <div class="sb-name">NexusAI</div>
        <div class="sb-tag">RAG · 8-Step Pipeline</div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown('<div class="section-header">🔗 Reasoning Trace</div>', unsafe_allow_html=True)
    render_trace(st.session_state.last_result)

    st.divider()

    st.markdown('<div class="section-header">⚡ Quick Prompts</div>', unsafe_allow_html=True)
    quick_prompts = [
        "What is the remote work policy?",
        "Calculate 1547 * 23 + 89",
        "I need to file a ticket for VPN issues",
        "How many sick days do I get?",
        "What is the password policy?",
    ]
    for qp in quick_prompts:
        if st.button(qp, key=f"qp_{hash(qp)}", use_container_width=True):
            st.session_state.pending_prompt = qp
            st.rerun()

    st.divider()

    if st.button("🗑️  Clear Conversation", use_container_width=True):
        st.session_state.messages     = []
        st.session_state.last_result  = None
        st.session_state.current_step = 0
        st.rerun()


# ─────────────────────────────────────────────────────────────
#  MAIN HEADER
# ─────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-bottom:24px">
    <div style="
        font-family:'Sora',sans-serif;
        font-size:2.4rem;font-weight:800;line-height:1.15;
        background:linear-gradient(135deg,#7c3aed 0%,#ec4899 45%,#0ea5e9 100%);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
        background-clip:text;
        display:inline-block;margin-bottom:8px">
        NexusAI
    </div>
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <span style="
            padding:4px 14px;border-radius:999px;font-size:0.7rem;font-weight:700;
            letter-spacing:.8px;text-transform:uppercase;
            background:#ede9fe;border:1px solid rgba(124,58,237,0.30);
            color:#7c3aed">
            ✦ Pastel Glass · 8-Step RAG
        </span>
        <span style="color:var(--text-3);font-size:0.85rem">
            Enterprise PDF Q&amp;A · Policy Engine · Math Tools · Support Ticketing
        </span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["💬  AI Workspace", "📚  Vector Memory"])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 1 — AI WORKSPACE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab1:

    # RAG Flow diagram
    render_rag_flow(st.session_state.current_step)

    # KPI panel
    st.markdown('<div class="section-header">📊 Model KPIs</div>', unsafe_allow_html=True)
    render_kpis(st.session_state.last_result)

    # Retrieved documents
    if st.session_state.last_result and st.session_state.last_result.retrieved_docs:
        with st.expander("📎 Retrieved Source Documents", expanded=False):
            for doc in st.session_state.last_result.retrieved_docs:
                sim = 1 - doc.get("distance", 1.0)
                st.markdown(f"""
                <div class="doc-card">
                    <div style="display:flex;justify-content:space-between;align-items:center">
                        <span class="doc-id">[{doc['id']}] {doc['title']}</span>
                        <span class="doc-match">{sim:.0%} match</span>
                    </div>
                    <div class="doc-body">{doc['content']}</div>
                </div>""", unsafe_allow_html=True)

    st.divider()

    # ── Chat history ──────────────────────────────────────────
    for msg in st.session_state.messages:
        avatar = "👤" if msg["role"] == "user" else "⚡"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant" and msg.get("intent"):
                intent = msg["intent"]
                st.markdown(
                    f'<span class="chip chip-{intent}">{intent}</span>',
                    unsafe_allow_html=True
                )
            st.markdown(msg["content"])

    # ── Pending quick prompt ──────────────────────────────────
    pending = st.session_state.pop("pending_prompt", None)

    # ── Chat input ────────────────────────────────────────────
    user_input = st.chat_input("Ask about policies, calculate anything, file a support ticket…")
    prompt = pending or user_input

    if prompt:
        if not st.session_state.api_key:
            st.error("⚠️ Configure GROQ_API_KEY in your `.env` file.")
            st.stop()

        if st.session_state.agent is None:
            try:
                st.session_state.agent = AgentOrchestrator(grok_api_key=st.session_state.api_key)
            except Exception as e:
                st.error(f"❌ Failed to initialise agent: {e}")
                st.stop()

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(prompt)

        with st.chat_message("assistant", avatar="⚡"):
            with st.spinner("⚡ Orchestrating pipeline…"):
                def on_step(sn, _):
                    if sn in (1, 2):   st.session_state.current_step = 6
                    elif sn in (3, 4): st.session_state.current_step = 7
                    elif sn == 5:      st.session_state.current_step = 8

                try:
                    result: AgentResult = st.session_state.agent.run(prompt, step_callback=on_step)
                except Exception as e:
                    st.error(f"❌ Agent error: {e}")
                    st.stop()

            st.session_state.current_step = 9
            st.session_state.last_result  = result

            st.markdown(
                f'<span class="chip chip-{result.intent}">{result.intent}</span>',
                unsafe_allow_html=True
            )
            st.markdown(result.response)

            st.session_state.messages.append({
                "role":    "assistant",
                "content": result.response,
                "intent":  result.intent,
            })

        st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TAB 2 — VECTOR MEMORY EXPLORER
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
with tab2:
    st.markdown("""
    <div style="margin-bottom:20px">
        <div style="font-family:'Sora',sans-serif;font-size:1.3rem;font-weight:700;color:var(--text-1);margin-bottom:4px">
            Vector Memory Explorer
        </div>
        <div style="font-size:0.87rem;color:var(--text-2)">
            Upload PDFs, run semantic queries, and seed custom policies directly into your ChromaDB vector store.
        </div>
    </div>
    """, unsafe_allow_html=True)

    agent = st.session_state.agent
    if agent is None:
        st.info("🔑 Configure GROQ_API_KEY in your `.env` to activate the memory explorer.")
    else:
        policy_col = agent._chroma.get_collection("company_policies")

        # ── PDF Ingestion ──────────────────────────────────────
        st.markdown('<div class="section-header">📂 PDF Ingestion</div>', unsafe_allow_html=True)
        uploaded_pdf = st.file_uploader(
            "Upload a PDF — it will be extracted, chunked, embedded, and stored in ChromaDB",
            type=["pdf"]
        )
        if uploaded_pdf:
            if st.button("🚀  Ingest & Index PDF", use_container_width=True):
                from agent_core import ingest_pdf_content  # pyrefly: ignore [missing-import]
                prog = st.empty()

                def on_ingest(sn, msg):
                    st.session_state.current_step = sn
                    with prog.container():
                        st.markdown(f"""
                        <div class="ingest-card">
                            <span style="font-size:1.3rem">⚡</span>
                            <span class="ingest-msg">{msg}</span>
                        </div>""", unsafe_allow_html=True)
                        render_rag_flow(sn)

                try:
                    n = ingest_pdf_content(
                        file_name=uploaded_pdf.name,
                        file_bytes=uploaded_pdf.read(),
                        collection=policy_col,
                        callback=on_ingest,
                    )
                    st.success(f"🎉 Indexed **{uploaded_pdf.name}** → **{n} chunks** stored in ChromaDB!")
                    st.session_state.current_step = 0
                    time.sleep(2.0)
                    st.rerun()
                except Exception as err:
                    st.error(f"Ingestion failed: {err}")
                    st.session_state.current_step = 0

        st.divider()

        # ── CSV Ingestion ──────────────────────────────────────
        st.markdown('<div class="section-header">📊 CSV Ingestion</div>', unsafe_allow_html=True)
        uploaded_csv = st.file_uploader(
            "Upload a CSV — each row will be converted to a text document, embedded, and stored in ChromaDB",
            type=["csv"],
            key="csv_uploader",
        )
        if uploaded_csv:
            if st.button("🚀  Ingest & Index CSV", use_container_width=True, key="ingest_csv_btn"):
                from agent_core import ingest_csv_content  # pyrefly: ignore [missing-import]
                prog_csv = st.empty()

                def on_ingest_csv(sn, msg):
                    st.session_state.current_step = sn
                    with prog_csv.container():
                        st.markdown(f"""
                        <div class="ingest-card">
                            <span style="font-size:1.3rem">📊</span>
                            <span class="ingest-msg">{msg}</span>
                        </div>""", unsafe_allow_html=True)
                        render_rag_flow(sn)

                try:
                    n = ingest_csv_content(
                        file_name=uploaded_csv.name,
                        file_bytes=uploaded_csv.read(),
                        collection=policy_col,
                        callback=on_ingest_csv,
                    )
                    st.success(f"🎉 Indexed **{uploaded_csv.name}** → **{n} rows** stored in ChromaDB!")
                    st.session_state.current_step = 0
                    time.sleep(2.0)
                    st.rerun()
                except Exception as err:
                    st.error(f"CSV ingestion failed: {err}")
                    st.session_state.current_step = 0

        st.divider()

        # ── Semantic Search ────────────────────────────────────
        st.markdown('<div class="section-header">🔍 Semantic Vector Search</div>', unsafe_allow_html=True)
        query = st.text_input(
            "Search the vector store",
            placeholder="e.g.  remote work,  parental leave,  password policy…"
        )
        if query:
            try:
                docs, _ = agent.executor._tools["semantic_retrieval"].run(query, n_results=4)
                st.markdown(f'<p style="color:var(--text-2);font-size:0.82rem;margin-bottom:10px">Found <b>{len(docs)}</b> semantic matches</p>', unsafe_allow_html=True)
                for doc in docs:
                    sim = 1.0 - doc.get("distance", 1.0)
                    st.markdown(f"""
                    <div class="doc-card">
                        <div style="display:flex;justify-content:space-between;align-items:center">
                            <span class="doc-id">[{doc['id']}] {doc['title']}</span>
                            <span class="doc-match">{sim:.0%} match</span>
                        </div>
                        <div class="doc-body">{doc['content']}</div>
                    </div>""", unsafe_allow_html=True)
            except Exception as err:
                st.error(f"Search failed: {err}")

        st.divider()

        # ── All documents ──────────────────────────────────────
        with st.expander("📂  Browse All Policy Documents", expanded=False):
            try:
                all_docs = policy_col.get()
                if all_docs and all_docs["ids"]:
                    st.markdown(f'<p style="color:var(--text-2);font-size:0.82rem;margin-bottom:12px">{len(all_docs["ids"])} documents indexed</p>', unsafe_allow_html=True)
                    for i in range(len(all_docs["ids"])):
                        meta = all_docs["metadatas"][i]
                        cat  = meta.get("category", "General")
                        cat_color = "#60a5fa" if cat == "IT" else "#a78bfa"
                        st.markdown(f"""
                        <div class="doc-card">
                            <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
                                <span style="font-weight:700;color:var(--cyan);font-size:0.83rem">
                                    [{all_docs['ids'][i]}] {meta.get('title','—')}
                                </span>
                                <span style="
                                    padding:2px 9px;border-radius:999px;font-size:0.62rem;font-weight:700;
                                    background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);
                                    color:{cat_color}">
                                    {cat}
                                </span>
                            </div>
                            <div class="doc-body">{all_docs['documents'][i]}</div>
                        </div>""", unsafe_allow_html=True)
                else:
                    st.write("No policies loaded yet.")
            except Exception as err:
                st.error(f"Could not read collection: {err}")

        st.divider()

        # ── Seed custom policy ─────────────────────────────────
        st.markdown('<div class="section-header">➕ Seed Custom Policy</div>', unsafe_allow_html=True)
        with st.form("add_policy_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                new_id    = st.text_input("Document ID", placeholder="HR-007")
                new_title = st.text_input("Document Title", placeholder="New Leave Policy")
            with c2:
                new_cat     = st.selectbox("Category", ["HR", "IT", "General"])
            new_content = st.text_area("Policy Content", placeholder="Describe the policy in detail…", height=120)
            submitted   = st.form_submit_button("💾  Seed into Vector Store", use_container_width=True)

            if submitted:
                if new_id and new_title and new_content:
                    try:
                        policy_col.add(
                            ids=[new_id],
                            documents=[new_content],
                            metadatas=[{"category": new_cat, "title": new_title}]
                        )
                        st.success(f"🎉 Policy **{new_id}: {new_title}** added to ChromaDB!")
                        time.sleep(1.0)
                        st.rerun()
                    except Exception as err:
                        st.error(f"Failed to add policy: {err}")
                else:
                    st.warning("Please fill in all fields before seeding.")
