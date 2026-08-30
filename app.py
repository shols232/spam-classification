import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import re
import os
from collections import Counter
from datetime import datetime
import gmail_auth as gauth

# ── PAGE CONFIG  (must be the very first Streamlit call) ────────────────────
st.set_page_config(
    page_title="LightGBM Spam Detector",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── SVG ICON LIBRARY ─────────────────────────────────────────────────────────
def icon(name: str, size: int = 15, color: str = "currentColor") -> str:
    lib = {
        "shield":       f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
        "cpu":          f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/></svg>',
        "database":     f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
        "bar-chart":    f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/><line x1="2" y1="20" x2="22" y2="20"/></svg>',
        "layers":       f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
        "alert-circle": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
        "check-circle": f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
        "mail":         f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z"/><polyline points="22,6 12,13 2,6"/></svg>',
        "zap":          f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>',
        "refresh":      f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
    }
    return lib.get(name, "")


# ── GLOBAL CSS ────────────────────────────────────────────────────────────────
STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
}

/* ── FORCE DARK TEXT ON NATIVE WIDGETS ──────────────────────────────────
   The app forces a white background but never overrode native Streamlit
   widget text color, so checkboxes/captions/etc. fall back to whatever
   the browser's light/dark theme preference is — often near-invisible
   light gray on this white background. Pin it dark everywhere by default;
   specific components below can still override with their own classes. */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6,
[data-testid="stCheckbox"] label p,
[data-testid="stCheckbox"] label span,
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: #111827 !important;
}
[data-testid="stCaptionContainer"] p,
[data-testid="stCaptionContainer"] span,
[data-testid="stMetricLabel"] {
    color: #6b7280 !important;
}

/* Buttons must win over the broad text-color rule above (higher
   specificity: chained attribute selectors beat the plain descendant
   rule), otherwise buttons can end up with mismatched or invisible
   text against their own background.

   IMPORTANT: Streamlit has changed its button test-id naming across
   versions — older versions render "baseButton-secondary", newer ones
   render "stBaseButton-secondary" (same for link buttons: "stBaseLink
   Button-*"). Since we can't be sure which version any given machine
   has installed, every selector below uses $= (ends-with) instead of
   an exact match, so it matches either naming convention without
   needing to know the installed Streamlit version.

   "Secondary"-style controls (Clear Chat, Settings, Check New Mail)
   get a solid dark background with white text — rather than chasing
   text-color alone — because they render through multiple different
   underlying components (st.button, st.link_button, st.popover) that
   don't share identical internal markup; a solid background removes
   the contrast problem regardless of which one produced it. */
button[data-testid$="basebutton-secondary" i],
a[data-testid$="baselinkbutton-secondary" i],
button[data-testid$="popoverbutton" i] {
    background: #374151 !important;
    border: none !important;
    border-radius: 9px !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 10px 20px !important;
    transition: background 0.18s ease !important;
}
button[data-testid$="basebutton-secondary" i]:hover,
a[data-testid$="baselinkbutton-secondary" i]:hover,
button[data-testid$="popoverbutton" i]:hover {
    background: #1f2937 !important;
}
button[data-testid$="basebutton-secondary" i] p,
button[data-testid$="basebutton-secondary" i] span,
button[data-testid$="basebutton-secondary" i] div,
a[data-testid$="baselinkbutton-secondary" i] p,
a[data-testid$="baselinkbutton-secondary" i] span,
a[data-testid$="baselinkbutton-secondary" i] div,
button[data-testid$="popoverbutton" i] p,
button[data-testid$="popoverbutton" i] span,
button[data-testid$="popoverbutton" i] div {
    color: #ffffff !important;
}

button[data-testid$="basebutton-primary" i] p,
button[data-testid$="basebutton-primary" i] span,
button[data-testid$="basebutton-primary" i] div,
a[data-testid$="baselinkbutton-primary" i] p,
a[data-testid$="baselinkbutton-primary" i] span,
a[data-testid$="baselinkbutton-primary" i] div {
    color: #ffffff !important;
}
a[data-testid$="baselinkbutton-primary" i] {
    background: #111827 !important;
    border: none !important;
    border-radius: 9px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12) !important;
}
a[data-testid$="baselinkbutton-primary" i]:hover {
    background: #2563eb !important;
}

/* ── NATIVE CHART CARD ───────────────────────────────────────────────── */
[data-testid="stVegaLiteChart"] {
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 12px 16px 4px;
    background: #ffffff;
}


/* ── SEGMENTED MODE TOGGLE (Paste Email / Gmail Inbox) ──────────────── */
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    background: #f3f4f6;
    padding: 4px;
    border-radius: 12px;
    gap: 4px !important;
}
section[data-testid="stSidebar"] [data-testid$="basebutton-secondary" i] {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #6b7280 !important;
}
section[data-testid="stSidebar"] [data-testid$="basebutton-secondary" i]:hover {
    background: #e5e7eb !important;
}
section[data-testid="stSidebar"] [data-testid$="basebutton-primary" i] {
    box-shadow: none !important;
}

/* ── GMAIL INBOX ROWS ────────────────────────────────────────────────── */
.gmail-row {
    border: 1px solid #e5e7eb;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    background: #ffffff;
}
.gmail-subject {
    font-size: 15px;
    font-weight: 600;
    color: #111827 !important;
    margin-bottom: 4px;
}
.gmail-snippet {
    font-size: 13px;
    color: #6b7280 !important;
    line-height: 1.5;
    margin-bottom: 8px;
}
.gmail-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 99px;
}
.gmail-badge-spam { background: #fee2e2; color: #dc2626 !important; }
.gmail-badge-ham  { background: #dcfce7; color: #16a34a !important; }
.gmail-conf {
    font-size: 12px;
    color: #9ca3af !important;
    margin-left: 8px;
}
.why-flagged {
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px dashed #e5e7eb;
}
.why-flagged-label {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #9ca3af !important;
    margin-bottom: 6px;
}
.why-flagged-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.why-chip {
    font-size: 12px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 99px;
}
.why-chip-spam { background: #fee2e2; color: #b91c1c !important; }
.why-chip-ham  { background: #dcfce7; color: #15803d !important; }

#MainMenu, footer, header { visibility: hidden; }

.stApp { background: #ffffff; }

/* ── SIDEBAR — layout/width controlled by JS (pg-sb-style in <head>) ── */

section[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] > div * {
    max-width: 100% !important;
    box-sizing: border-box !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding: 0 !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] .block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0 !important;
    width: 100% !important;
}
section[data-testid="stSidebar"] .stMarkdown,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    width: 100% !important;
    max-width: 100% !important;
    overflow: hidden !important;
}

button[data-testid$="basebutton-headernopadding" i],
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
button[kind="headerNoPadding"],
.st-emotion-cache-1rs6os {
    display: none !important;
    visibility: hidden !important;
}


/* ── MAIN BLOCK ──────────────────────────────────────────────────────── */
.block-container {
    padding-top: 20px !important;
    padding-bottom: 20px !important;
    max-width: 840px !important;
    margin: 0 auto !important;
    transition: padding 0.32s ease;
}

/* ── BUTTONS ─────────────────────────────────────────────────────────── */
[data-testid$="basebutton-primary" i] {
    background: #111827 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    font-size: 15px !important;
    font-weight: 600 !important;
    font-family: 'Inter', sans-serif !important;
    padding: 10px 20px !important;
    transition: background 0.18s ease, box-shadow 0.18s ease !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12) !important;
}
[data-testid$="basebutton-primary" i]:hover {
    background: #2563eb !important;
    box-shadow: 0 3px 10px rgba(37,99,235,0.25) !important;
}


/* Secondary-style buttons (Clear Chat, Settings, Check New Mail, etc.)
   are defined earlier in this stylesheet — one consolidated rule
   covering all three Streamlit test-id families they can render as. */

/* ── TEXT AREA ───────────────────────────────────────────────────────── */
.stTextArea textarea {
    font-family: 'Inter', sans-serif !important;
    font-size: 16px !important;
    border: 1.5px solid #e5e7eb !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    color: #111827 !important;
    background: #ffffff !important;
    resize: none !important;
    line-height: 1.6 !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
}
.stTextArea textarea:focus {
    border-color: #2563eb !important;
    box-shadow: 0 0 0 3px rgba(37,99,235,0.09) !important;
    outline: none !important;
}
.stTextArea textarea::placeholder { color: #9ca3af !important; }

/* ── INPUT SECTION DIVIDER ───────────────────────────────────────────── */
.input-divider {
    height: 1px;
    background: #e5e7eb;
    margin: 20px 0 18px;
}

/* ── CHAT SCROLL AREA ────────────────────────────────────────────────── */
.chat-scroll {
    max-height: calc(100vh - 320px);
    overflow-y: auto;
    padding: 8px 0 16px;
    scroll-behavior: smooth;
}
.chat-scroll::-webkit-scrollbar { width: 5px; }
.chat-scroll::-webkit-scrollbar-track { background: transparent; }
.chat-scroll::-webkit-scrollbar-thumb {
    background: #e5e7eb;
    border-radius: 99px;
}

/* ── CHAT MESSAGE BUBBLES ────────────────────────────────────────────── */
.msg-wrap {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    margin-bottom: 22px;
}
.msg-wrap.msg-user { flex-direction: row-reverse; }

.msg-avatar {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    font-size: 11px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    letter-spacing: 0.3px;
}
.msg-user-av  { background: #2563eb; color: #fff; }
.msg-bot-av   { background: #111827; color: #fff; }

.msg-bubble {
    max-width: 82%;
    border-radius: 14px;
    font-size: 16px;
    line-height: 1.65;
}
.msg-user-bubble {
    background: #f3f4f6;
    color: #111827;
    padding: 13px 17px;
    border-bottom-right-radius: 4px;
    white-space: pre-wrap;
    word-break: break-word;
}
.msg-bot-bubble {
    background: transparent;
    border-bottom-left-radius: 4px;
    width: 100%;
    max-width: 100%;
}

/* ── RESULT CARDS ────────────────────────────────────────────────────── */
.result-card {
    border-radius: 13px;
    padding: 16px 20px;
    margin-top: 2px;
}
.result-phishing   { background: #fef2f2; border: 1px solid #fecaca; }
.result-legitimate { background: #f0fdf4; border: 1px solid #bbf7d0; }

.result-verdict {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 18px;
    font-weight: 700;
    margin-bottom: 8px;
    line-height: 1.3;
}
.verdict-phishing   { color: #dc2626; }
.verdict-legitimate { color: #16a34a; }

.result-detail {
    font-size: 15px;
    color: #4b5563;
    line-height: 1.65;
}

/* ── WELCOME SCREEN ──────────────────────────────────────────────────── */
.welcome-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 80px 24px 48px;
    text-align: center;
}
.welcome-icon-wrap {
    width: 62px;
    height: 62px;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 22px;
}
.welcome-title {
    font-size: 32px;
    font-weight: 600;
    color: #111827;
    letter-spacing: -0.6px;
    margin-bottom: 10px;
    line-height: 1.2;
}
.welcome-sub {
    font-size: 17px;
    color: #6b7280;
    max-width: 420px;
    line-height: 1.65;
    margin: 0 auto 32px;
}
.hint-row {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    justify-content: center;
    max-width: 640px;
}
.hint-card {
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 12px 16px;
    font-size: 15px;
    color: #374151;
    line-height: 1.5;
    text-align: left;
    max-width: 195px;
    cursor: default;
    transition: border-color 0.15s ease;
}
.hint-card:hover { border-color: #d1d5db; }
.hint-card-icon  { margin-bottom: 7px; display: block; }

/* ── SIDEBAR COMPONENTS ─────────────────────────────────────────────── */
.sb-header {
    padding: 20px 18px 18px;
    border-bottom: 1px solid #e5e7eb;
}
.sb-brand-row {
    display: flex;
    align-items: center;
    gap: 11px;
}
.sb-brand-icon {
    width: 38px;
    height: 38px;
    background: #111827;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.sb-brand-name {
    font-size: 16px;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.3px;
    line-height: 1.2;
}
.sb-brand-sub {
    font-size: 12px;
    color: #9ca3af;
    font-weight: 400;
    margin-top: 1px;
}
.sb-section {
    padding: 14px 14px 16px;
    border-bottom: 1px solid #e5e7eb;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}
.sb-section-title {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 15px;
    font-weight: 700;
    color: #9ca3af;
    text-transform: uppercase;
    letter-spacing: 0.9px;
    margin-bottom: 13px;
    user-select: none;
}
.sb-row {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    padding: 4px 0;
    gap: 8px;
}
.sb-key {
    font-size: 13px;
    color: #6b7280;
    font-weight: 400;
    flex-shrink: 0;
}
.sb-val {
    font-size: 13px;
    color: #111827;
    font-weight: 600;
    text-align: right;
    max-width: 58%;
    line-height: 1.4;
}
.badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 99px;
    font-size: 11px;
    font-weight: 600;
}
.badge-blue  { background: #dbeafe; color: #1d4ed8; }
.badge-green { background: #dcfce7; color: #15803d; }
.badge-gray  { background: #f3f4f6; color: #374151; }

/* Metric bars */
.metric-block { margin-bottom: 14px; width: 100%; box-sizing: border-box; }
.metric-block:last-child { margin-bottom: 0; }
.metric-label-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}
.metric-name { font-size: 13px; color: #374151; font-weight: 500; min-width: 0; flex: 1; }
.metric-pct  { font-size: 13px; color: #2563eb;  font-weight: 700; flex-shrink: 0; padding-left: 6px; }
.metric-track {
    height: 9px;
    width: 100%;
    background: #e5e7eb;
    border-radius: 99px;
    overflow: hidden;
    box-sizing: border-box;
    display: block;
}
.metric-fill {
    height: 9px;
    border-radius: 99px;
    background: linear-gradient(90deg, #60a5fa, #2563eb);
    display: block;
    min-width: 4px;
}

/* Pipeline tags */
.pipeline-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 2px;
}
.pipeline-tag {
    font-size: 11px;
    color: #374151;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    padding: 3px 8px;
    font-weight: 500;
}

/* Warning override */
.stAlert {
    border-radius: 10px !important;
    font-size: 14px !important;
}

/* ── MOBILE RESPONSIVE ──────────────────────────────────────────────── */
@media (max-width: 768px) {
    .hint-row   { flex-direction:column !important; gap:8px !important; }
    .hint-card  { width:100% !important; max-width:100% !important;
                  font-size:13px !important; padding:12px 14px !important; }
    .welcome-wrap       { padding:24px 16px !important; }
    .welcome-icon-wrap  { width:54px !important; height:54px !important; }
    .welcome-title      { font-size:22px !important; }
    .welcome-sub        { font-size:14px !important; }
    .main .block-container { padding-left:12px !important; padding-right:12px !important; }
    .result-card    { padding:16px 14px !important; }
    .result-verdict { font-size:15px !important; }
    .result-detail  { font-size:13px !important; }
    .msg-user, .msg-bot { max-width:95% !important; font-size:14px !important; }
    .stTextArea textarea { font-size:14px !important; }
    #pg-hb { top:10px !important; }
}
@media (max-width: 480px) {
    .welcome-title { font-size:19px !important; }
    .welcome-sub   { font-size:13px !important; }
    div[data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; }
    div[data-testid="column"]            { min-width:100% !important; width:100% !important; }
    .stButton > button                   { width:100% !important; }
}
</style>
"""


# ── HAMBURGER BUTTON  (injected into parent document via JS) ─────────────────
HAMBURGER_HTML = """
<!DOCTYPE html><html><body style="margin:0;padding:0;overflow:hidden;">
<script>
(function () {
    var pdoc   = window.parent;
    var doc    = pdoc.document;
    var SB_W   = 285;
    var SB_C   = 52;
    var BG     = '#f7f7f8';
    var OPEN_K = '__pgSidebarOpen';
    var INIT_K = '__pgHamburgerReady';

    var styleEl = doc.getElementById('pg-sb-style');
    if (!styleEl) {
        styleEl = doc.createElement('style');
        styleEl.id = 'pg-sb-style';
        doc.head.appendChild(styleEl);
    }

    if (pdoc[OPEN_K] === undefined) pdoc[OPEN_K] = true;

    var TR = 'min-width .3s cubic-bezier(.4,0,.2,1),max-width .3s cubic-bezier(.4,0,.2,1)';

    function isMobile() { return pdoc.innerWidth <= 768; }

    function applyCSS(open) {
        var mobile = isMobile();
        var w = open ? SB_W : (mobile ? 0 : SB_C);

        styleEl.textContent = [
            'section[data-testid="stSidebar"]{',
            '  display:block!important;visibility:visible!important;',
            '  min-width:' + w + 'px!important;max-width:' + w + 'px!important;width:' + w + 'px!important;',
            '  background-color:' + BG + '!important;',
            '  border-right:' + (w > 0 ? '1px solid #e5e7eb' : 'none') + '!important;',
            '  overflow:hidden!important;',
            '  transform:translateX(0)!important;',
            '  transition:' + TR + '!important;',
            '}',
            'section[data-testid="stSidebar"] div,',
            'section[data-testid="stSidebar"] section{',
            '  max-width:' + w + 'px!important;',
            '  box-sizing:border-box!important;',
            '}',
            'section[data-testid="stSidebar"]>div{',
            '  opacity:' + (open ? '1' : '0') + '!important;',
            '  transition:opacity .2s ease!important;',
            '  pointer-events:' + (open ? 'auto' : 'none') + '!important;',
            '}'
        ].join('');

        var sb = doc.querySelector('[data-testid="stSidebar"]');
        if (!sb) return;

        sb.style.setProperty('display',         'block',          'important');
        sb.style.setProperty('visibility',      'visible',        'important');
        sb.style.setProperty('min-width',        w + 'px',        'important');
        sb.style.setProperty('max-width',        w + 'px',        'important');
        sb.style.setProperty('width',            w + 'px',        'important');
        sb.style.setProperty('background-color', BG,              'important');
        sb.style.setProperty('overflow',         'hidden',        'important');
        sb.style.setProperty('transform',        'translateX(0)', 'important');

        if (mobile && open) {
            sb.style.setProperty('position', 'fixed',  'important');
            sb.style.setProperty('top',      '0',      'important');
            sb.style.setProperty('left',     '0',      'important');
            sb.style.setProperty('height',   '100vh',  'important');
            sb.style.setProperty('z-index',  '9999',   'important');
        } else {
            sb.style.removeProperty('position');
            sb.style.removeProperty('height');
            sb.style.removeProperty('z-index');
        }

        var bd = doc.getElementById('pg-bd');
        if (mobile && open && !bd) {
            bd = doc.createElement('div');
            bd.id = 'pg-bd';
            bd.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;' +
                               'background:rgba(0,0,0,0.45);z-index:9998;transition:opacity .2s;';
            bd.onclick = function () { pdoc.pgToggle(); };
            doc.body.appendChild(bd);
        } else if ((!mobile || !open) && bd) {
            bd.parentNode.removeChild(bd);
        }

        var el = sb.firstElementChild;
        for (var i = 0; i < 3 && el; i++) {
            el.style.setProperty('max-width',  w + 'px',       'important');
            el.style.setProperty('width',      '100%',         'important');
            el.style.setProperty('overflow',   'hidden',       'important');
            el.style.setProperty('box-sizing', 'border-box',   'important');
            if (i === 0) {
                el.style.setProperty('opacity',        open ? '1' : '0',    'important');
                el.style.setProperty('pointer-events', open ? 'auto' : 'none', 'important');
            }
            el = el.firstElementChild;
        }
    }

    var BTN  = 34;
    var MENU = '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#374151" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>';

    function btnLeft(open) {
        if (open) return SB_W - BTN - 9;
        return isMobile() ? 12 : Math.round((SB_C - BTN) / 2);
    }

    function positionBtn(open) {
        var btn = doc.getElementById('pg-hb');
        if (btn) btn.style.left = btnLeft(open) + 'px';
    }

    pdoc.pgToggle = function () {
        pdoc[OPEN_K] = !pdoc[OPEN_K];
        applyCSS(pdoc[OPEN_K]);
        positionBtn(pdoc[OPEN_K]);
    };

    applyCSS(pdoc[OPEN_K]);
    setTimeout(function () { applyCSS(pdoc[OPEN_K]); }, 300);
    setTimeout(function () { applyCSS(pdoc[OPEN_K]); }, 800);

    if (pdoc[INIT_K]) return;
    pdoc[INIT_K] = true;

    function createBtn() {
        if (doc.getElementById('pg-hb')) return;
        var btn = doc.createElement('button');
        btn.id        = 'pg-hb';
        btn.title     = 'Toggle sidebar';
        btn.innerHTML = MENU;
        btn.style.cssText = [
            'position:fixed',
            'top:8px',
            'left:' + btnLeft(pdoc[OPEN_K]) + 'px',
            'z-index:999999',
            'width:' + BTN + 'px',
            'height:' + BTN + 'px',
            'border:1px solid #e5e7eb',
            'border-radius:8px',
            'background:#ffffff',
            'cursor:pointer',
            'display:flex',
            'align-items:center',
            'justify-content:center',
            'box-shadow:0 1px 4px rgba(0,0,0,0.09)',
            'padding:0',
            'outline:none',
            'transition:left .3s cubic-bezier(.4,0,.2,1),box-shadow .18s,border-color .18s'
        ].join(';');
        btn.onmouseenter = function () {
            btn.style.boxShadow   = '0 2px 8px rgba(0,0,0,0.14)';
            btn.style.borderColor = '#d1d5db';
        };
        btn.onmouseleave = function () {
            btn.style.boxShadow   = '0 1px 4px rgba(0,0,0,0.09)';
            btn.style.borderColor = '#e5e7eb';
        };
        btn.onclick = function () { pdoc.pgToggle(); };
        doc.body.appendChild(btn);
    }

    function hideNativeToggle() {
        ['[data-testid="collapsedControl"]',
         '[data-testid="stSidebarCollapsedControl"]',
         'button[data-testid="baseButton-headerNoPadding"]'
        ].forEach(function (s) {
            doc.querySelectorAll(s).forEach(function (el) {
                el.style.setProperty('display', 'none', 'important');
            });
        });
    }

    var raf = null;
    new MutationObserver(function () {
        if (raf) return;
        raf = pdoc.requestAnimationFrame(function () {
            raf = null;
            applyCSS(pdoc[OPEN_K]);
            createBtn();
            positionBtn(pdoc[OPEN_K]);
            hideNativeToggle();
            var chat = doc.getElementById('pg-chat-scroll');
            if (chat) chat.scrollTop = chat.scrollHeight;
        });
    }).observe(doc.body, { childList: true, subtree: true });

    pdoc.addEventListener('resize', function () {
        applyCSS(pdoc[OPEN_K]);
        positionBtn(pdoc[OPEN_K]);
    });

    if (doc.readyState === 'loading') {
        doc.addEventListener('DOMContentLoaded', createBtn);
    } else {
        setTimeout(createBtn, 100);
    }
})();
</script>
</body></html>
"""


# ── MODEL TRAINING  (cached — runs only once per session) ────────────────────
@st.cache_resource(show_spinner=False)
def load_resources():
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.stem import PorterStemmer, WordNetLemmatizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score)
    import shap

    for corpus in ["stopwords", "punkt", "punkt_tab",
                   "wordnet", "omw-1.4",
                   "averaged_perceptron_tagger",
                   "averaged_perceptron_tagger_eng"]:
        nltk.download(corpus, quiet=True)

    base_dir  = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, "LEVI_DATASET.csv")
    raw = pd.read_csv(data_path)
    raw["email_text"] = raw["subject"].fillna("") + " " + raw["body"].fillna("")
    df  = raw[["email_text", "label"]].copy()

    total_raw = len(df)
    spam_raw  = int((df["label"] == 1).sum())
    ham_raw   = int((df["label"] == 0).sum())

    df = df.drop_duplicates(subset=["email_text"]).reset_index(drop=True)
    df = df.dropna(subset=["email_text", "label"]).reset_index(drop=True)

    def clean(text):
        t = str(text)
        t = re.sub(r"<[^>]+>",                   " ", t)
        t = re.sub(r"https?://\S+|www\.\S+",     " ", t)
        t = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " ", t)
        t = re.sub(r"[^\w\s]",                    " ", t)
        t = re.sub(r"\d+",                        " ", t)
        t = re.sub(r"[^a-zA-Z\s]",               " ", t)
        t = re.sub(r"\s+",                        " ", t).strip()
        return t

    df["email_text"] = df["email_text"].apply(clean)
    df["email_text"] = df["email_text"].str.lower()

    sw = set(stopwords.words("english"))
    df["email_text"] = df["email_text"].apply(
        lambda t: " ".join(w for w in t.split() if w not in sw))

    all_w = " ".join(df["email_text"]).split()
    freq  = Counter(all_w)
    frequent_words = set(w for w, _ in freq.most_common(20))
    df["email_text"] = df["email_text"].apply(
        lambda t: " ".join(w for w in t.split() if w not in frequent_words))

    all_w = " ".join(df["email_text"]).split()
    freq  = Counter(all_w)
    rare_words = set(w for w, c in freq.items() if c < 2)
    df["email_text"] = df["email_text"].apply(
        lambda t: " ".join(w for w in t.split() if w not in rare_words))

    stemmer    = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    def full_process(text):
        tokens = text.split()
        tokens = [stemmer.stem(w)         for w in tokens]
        tokens = [lemmatizer.lemmatize(w) for w in tokens]
        return " ".join(tokens)

    df["processed"] = df["email_text"].apply(full_process)

    tfidf = TfidfVectorizer(max_features=5000)
    X = tfidf.fit_transform(df["processed"])
    y = df["label"]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)

    model = LGBMClassifier(n_estimators=200, random_state=42, verbose=-1)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    metrics = {
        "accuracy":  round(accuracy_score (y_te, y_pred) * 100, 2),
        "precision": round(precision_score(y_te, y_pred) * 100, 2),
        "recall":    round(recall_score   (y_te, y_pred) * 100, 2),
        "f1":        round(f1_score       (y_te, y_pred) * 100, 2),
    }

    # SHAP explainer, built once and cached with everything else — used to
    # surface the top terms driving each individual prediction.
    shap_explainer = shap.TreeExplainer(model)
    feature_names  = tfidf.get_feature_names_out()

    return {
        "model":          model,
        "vectorizer":     tfidf,
        "stop_words":     sw,
        "frequent_words": frequent_words,
        "rare_words":     rare_words,
        "stemmer":        stemmer,
        "lemmatizer":     lemmatizer,
        "metrics":        metrics,
        "shap_explainer": shap_explainer,
        "feature_names":  feature_names,
        "stats": {
            "total":       total_raw,
            "spam":        spam_raw,
            "ham":         ham_raw,
            "after_clean": len(df),
            "train":       X_tr.shape[0],
            "test":        X_te.shape[0],
        },
    }


# ── PREDICT ───────────────────────────────────────────────────────────────────
def _vectorize(text: str, res: dict):
    """Runs the same clean -> stopwords -> freq/rare removal -> stem/lemmatize
    -> TF-IDF pipeline used in training, on a single piece of input text."""
    from nltk.tokenize import word_tokenize

    sw  = res["stop_words"]
    fw  = res["frequent_words"]
    rw  = res["rare_words"]
    stm = res["stemmer"]
    lem = res["lemmatizer"]

    t = str(text)
    t = re.sub(r"<[^>]+>",                   " ", t)
    t = re.sub(r"https?://\S+|www\.\S+",     " ", t)
    t = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", " ", t)
    t = re.sub(r"[^\w\s]",                    " ", t)
    t = re.sub(r"\d+",                        " ", t)
    t = re.sub(r"[^a-zA-Z\s]",               " ", t)
    t = re.sub(r"\s+",                        " ", t).strip().lower()
    t = " ".join(w for w in t.split() if w not in sw)
    t = " ".join(w for w in t.split() if w not in fw)
    t = " ".join(w for w in t.split() if w not in rw)

    tokens    = word_tokenize(t)
    tokens    = [stm.stem(w)        for w in tokens]
    tokens    = [lem.lemmatize(w)   for w in tokens]
    processed = " ".join(tokens)

    return res["vectorizer"].transform([processed])


def predict_email(text: str, res: dict):
    vec   = _vectorize(text, res)
    pred  = res["model"].predict(vec)[0]
    proba = res["model"].predict_proba(vec)[0]
    return int(pred), proba


def explain_prediction(vec, pred: int, res: dict, top_n: int = 5):
    """Returns up to top_n (token, shap_value) pairs — the TF-IDF terms
    present in this email that pushed the LightGBM model's decision most
    strongly toward the predicted class. Positive SHAP values push toward
    spam; negative values push toward ham."""
    explainer = res.get("shap_explainer")
    if explainer is None:
        return []

    try:
        shap_vals = explainer.shap_values(vec.toarray())
    except Exception:
        return []

    if isinstance(shap_vals, list):
        contribs = shap_vals[1][0]
    else:
        arr = np.asarray(shap_vals)
        contribs = arr[0] if arr.ndim == 2 else arr

    feature_names = res["feature_names"]
    nonzero_idx = vec.nonzero()[1]
    term_contribs = [(feature_names[i], float(contribs[i])) for i in nonzero_idx]

    if pred == 1:
        term_contribs = [t for t in term_contribs if t[1] > 0]
        term_contribs.sort(key=lambda t: t[1], reverse=True)
    else:
        term_contribs = [t for t in term_contribs if t[1] < 0]
        term_contribs.sort(key=lambda t: t[1])

    return term_contribs[:top_n]


def predict_and_explain(text: str, res: dict, top_n: int = 5):
    vec   = _vectorize(text, res)
    pred  = int(res["model"].predict(vec)[0])
    proba = res["model"].predict_proba(vec)[0]
    top_terms = explain_prediction(vec, pred, res, top_n=top_n)
    return pred, proba, top_terms


# ── "WHY FLAGGED" EXPLANATION HTML ──────────────────────────────────────────
def build_why_flagged_html(top_terms, pred: int) -> str:
    """top_terms: list of (token, shap_value). Renders as a small chip row."""
    if not top_terms:
        return ""
    chip_class = "why-chip-spam" if pred == 1 else "why-chip-ham"
    chips = "".join(
        f'<span class="why-chip {chip_class}">{term}</span>'
        for term, _ in top_terms
    )
    label = "Top terms pushing toward spam" if pred == 1 else "Top terms pushing toward ham"
    return (
        '<div class="why-flagged">'
        f'<div class="why-flagged-label">{label}</div>'
        f'<div class="why-flagged-chips">{chips}</div>'
        '</div>'
    )


# ── BUILD RESULT HTML ─────────────────────────────────────────────────────────
def build_result(pred: int, proba, top_terms=None) -> str:
    why_html = build_why_flagged_html(top_terms or [], pred)
    if pred == 1:
        return (
            '<div class="result-card result-phishing">'
            f'<div class="result-verdict verdict-phishing">'
            f'{icon("alert-circle", 18, "#dc2626")} Spam Email Detected'
            '</div>'
            '<div class="result-detail">This email exhibits characteristics commonly '
            'associated with spam — unsolicited content, promotional language, urgency cues, '
            'or suspicious patterns. Treat this email with caution.'
            '</div>'
            f'{why_html}'
            '</div>'
        )
    return (
        '<div class="result-card result-legitimate">'
        f'<div class="result-verdict verdict-legitimate">'
        f'{icon("check-circle", 18, "#16a34a")} Ham Email (Not Spam)'
        '</div>'
        '<div class="result-detail">This email does not exhibit typical spam patterns. '
        'It appears to be a legitimate ham email based on the language and content '
        'features analysed by the model.'
        '</div>'
        f'{why_html}'
        '</div>'
    )


# ── GMAIL INBOX SCAN ─────────────────────────────────────────────────────────
def render_gmail_inbox(res: dict) -> None:
    st.markdown("### Gmail Inbox Scan")

    # 1) Handle OAuth redirect back from Google (code shows up in the URL)
    query_params = st.query_params
    if "code" in query_params and "gmail_creds" not in st.session_state:
        try:
            creds = gauth.exchange_code_for_credentials(query_params["code"])
            st.session_state["gmail_creds"] = gauth.credentials_to_dict(creds)
            st.query_params.clear()
            st.rerun()
        except Exception as e:
            # Clear the stale/used code so a retry starts a clean auth
            # round-trip instead of re-submitting an already-consumed code.
            st.query_params.clear()
            st.error(f"Google sign-in failed: {e}. Click Connect Gmail below to try again.")

    # 2) Not connected yet -> show connect button
    if "gmail_creds" not in st.session_state:
        st.info("Connect your Gmail account (read-only + label changes) to scan your inbox for spam.")
        auth_url = gauth.get_auth_url()
        st.link_button("Connect Gmail", auth_url, type="primary")
        return

    # 3) Connected -> build service
    creds = gauth.credentials_from_dict(st.session_state["gmail_creds"])
    service = gauth.build_gmail_service(creds)

    has_baseline = "gmail_last_history_id" in st.session_state

    if "gmail_fetch_limit" not in st.session_state:
        st.session_state["gmail_fetch_limit"] = 20
    if "gmail_scan_all" not in st.session_state:
        st.session_state["gmail_scan_all"] = False

    col_settings, col_b, col_c = st.columns([1, 2, 2])
    with col_settings:
        with st.popover("⚙️ Settings", use_container_width=True):
            st.session_state["gmail_scan_all"] = st.checkbox(
                "Scan entire inbox (ignores limit below, capped at 500 for safety)",
                value=st.session_state["gmail_scan_all"],
            )
            st.session_state["gmail_fetch_limit"] = st.slider(
                "Messages per full scan", 5, 50, st.session_state["gmail_fetch_limit"],
                disabled=st.session_state["gmail_scan_all"],
            )
    with col_b:
        scan_clicked = st.button("Full Scan", type="primary", use_container_width=True)
    with col_c:
        incremental_clicked = st.button(
            "Check New Mail", use_container_width=True, disabled=not has_baseline,
        )
    # None signals "no limit" to gauth.fetch_recent_messages (internally
    # capped at 500 messages so a huge inbox can't run indefinitely).
    max_msgs = None if st.session_state["gmail_scan_all"] else st.session_state["gmail_fetch_limit"]

    def _classify_batch(messages):
        for m in messages:
            text = f"{m['subject']} {m['body']}".strip()
            pred, proba, top_terms = predict_and_explain(text if text else m["snippet"], res)
            m["pred"] = pred
            m["confidence"] = round(float(max(proba)) * 100, 1)
            m["top_terms"] = top_terms
        return messages

    def _log_scan(messages):
        spam_n = sum(1 for m in messages if m["pred"] == 1)
        ham_n  = len(messages) - spam_n
        log = st.session_state.setdefault("gmail_scan_log", [])
        log.append({
            "label": f"Scan {len(log) + 1} — {datetime.now().strftime('%H:%M:%S')}",
            "spam": spam_n,
            "ham": ham_n,
        })

    if scan_clicked:
        with st.spinner("Fetching and classifying messages..."):
            messages = gauth.fetch_recent_messages(service, max_results=max_msgs)
            messages = _classify_batch(messages)
            st.session_state["gmail_scan_results"] = messages
            st.session_state["gmail_last_history_id"] = gauth.get_current_history_id(service)
            _log_scan(messages)

    if incremental_clicked:
        start_id = st.session_state.get("gmail_last_history_id")
        with st.spinner("Checking for new mail..."):
            new_ids = gauth.fetch_new_message_ids_since(service, start_id)

        if new_ids is None:
            # Gmail only retains ~7 days of history — the baseline expired.
            st.warning("Change history has expired since your last scan — running a full scan instead.")
            with st.spinner("Fetching and classifying messages..."):
                messages = gauth.fetch_recent_messages(service, max_results=max_msgs)
                messages = _classify_batch(messages)
                st.session_state["gmail_scan_results"] = messages
                st.session_state["gmail_last_history_id"] = gauth.get_current_history_id(service)
                _log_scan(messages)
        elif not new_ids:
            st.info("No new mail since your last check.")
        else:
            with st.spinner(f"Classifying {len(new_ids)} new message(s)..."):
                new_messages = gauth.fetch_messages_by_ids(service, new_ids)
                new_messages = _classify_batch(new_messages)
                existing = st.session_state.get("gmail_scan_results", [])
                existing_ids = {m["id"] for m in existing}
                merged = [m for m in new_messages if m["id"] not in existing_ids] + existing
                st.session_state["gmail_scan_results"] = merged
                st.session_state["gmail_last_history_id"] = gauth.get_current_history_id(service)
                _log_scan(new_messages)

    # ── SPAM SUMMARY ─────────────────────────────────────────────────────
    scan_log = st.session_state.get("gmail_scan_log", [])
    if scan_log:
        st.markdown("#### Spam Breakdown")
        total_spam = sum(row["spam"] for row in scan_log)
        total_ham  = sum(row["ham"] for row in scan_log)
        m1, m2, m3 = st.columns(3)
        m1.metric("Scans run", len(scan_log))
        m2.metric("Total flagged spam", total_spam)
        m3.metric("Total ham", total_ham)
        st.markdown("---")

    results = st.session_state.get("gmail_scan_results", [])
    if not results:
        st.caption("Click \"Full Scan\" to classify your recent messages.")
        return

    spam_count = sum(1 for m in results if m["pred"] == 1)
    st.caption(f"{len(results)} messages in view — {spam_count} flagged as spam.")

    ids_to_remove = []  # messages actioned this run, cleared from view after

    for m in results:
        is_spam = m["pred"] == 1
        badge_class = "gmail-badge-spam" if is_spam else "gmail-badge-ham"
        badge_text = "SPAM" if is_spam else "HAM"
        why_html = build_why_flagged_html(m.get("top_terms", []), m["pred"])

        st.markdown(
            f'<div class="gmail-row">'
            f'<div class="gmail-subject">{m["subject"]}</div>'
            f'<span class="gmail-badge {badge_class}">{badge_text}</span>'
            f'<span class="gmail-conf">{m["confidence"]}% confidence</span>'
            f'<div class="gmail-snippet" style="margin-top:8px;">{m["snippet"]}</div>'
            f'{why_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

        col_move, col_open, col_gap = st.columns([1, 1, 2])
        with col_move:
            if st.button("Move to Spam", key=f"move_{m['id']}", type="primary", use_container_width=True):
                with st.spinner("Updating Gmail label..."):
                    gauth.move_messages_to_spam(service, [m["id"]])
                ids_to_remove.append(m["id"])
                st.success(f'Moved "{m["subject"]}" to Spam.')
        with col_open:
            gmail_url = f"https://mail.google.com/mail/u/0/#all/{m['id']}"
            st.link_button("Open in Gmail", gmail_url, type="primary", use_container_width=True)

    if ids_to_remove:
        st.session_state["gmail_scan_results"] = [
            m for m in results if m["id"] not in ids_to_remove
        ]
        st.rerun()

    st.markdown("---")
    spam_ids = [m["id"] for m in results if m["pred"] == 1]
    if st.button(
        f"Move All {len(spam_ids)} Flagged Messages to Spam",
        type="primary",
        disabled=not spam_ids,
        use_container_width=True,
    ):
        with st.spinner("Updating Gmail labels..."):
            gauth.move_messages_to_spam(service, spam_ids)
        st.success(f"Moved {len(spam_ids)} message(s) to Spam.")
        st.session_state["gmail_scan_results"] = [m for m in results if m["id"] not in spam_ids]
        st.rerun()


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
def render_sidebar(res: dict) -> None:
    m = res["metrics"]
    s = res["stats"]

    with st.sidebar:
        # Model Information
        st.markdown(f"""
        <div class="sb-section">
            <div class="sb-section-title">
                {icon("cpu", 15, "#9ca3af")} &nbsp; Model Information
            </div>
            <div class="sb-row">
                <span class="sb-key">Algorithm</span>
                <span class="sb-val">LightGBM</span>
            </div>
            <div class="sb-row">
                <span class="sb-key">Training Split</span>
                <span class="sb-val">80% Train &nbsp;/&nbsp; 20% Test</span>
            </div>
            <div class="sb-row">
                <span class="sb-key">Training Samples</span>
                <span class="sb-val">{s["train"]:,} emails</span>
            </div>
            <div class="sb-row">
                <span class="sb-key">Testing Samples</span>
                <span class="sb-val">{s["test"]:,} emails</span>
            </div>
            <div class="sb-row">
                <span class="sb-key">Task Type</span>
                <span class="sb-val">Binary Classification</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Dataset Info
        st.markdown(f"""
        <div class="sb-section">
            <div class="sb-section-title">
                {icon("database", 15, "#9ca3af")} &nbsp; Dataset
            </div>
            <div class="sb-row">
                <span class="sb-key">Total Entries</span>
                <span class="sb-val">{s["total"]:,} emails</span>
            </div>
            <div class="sb-row">
                <span class="sb-key">Source</span>
                <span class="sb-val">Kaggle</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Performance Metrics
        _perf_icon = icon("bar-chart", 15, "#9ca3af")
        _mhtml = ""
        for _label, _key in [
            ("Accuracy",  "accuracy"),
            ("Precision", "precision"),
            ("Recall",    "recall"),
            ("F1-Score",  "f1"),
        ]:
            _v = m[_key]
            _mhtml += (
                f'<div style="margin-bottom:14px;">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:7px;">'
                f'<span style="font-size:13px;color:#374151;font-weight:500;flex:1;min-width:0;">{_label}</span>'
                f'<span style="font-size:13px;color:#2563eb;font-weight:700;padding-left:6px;flex-shrink:0;">{_v}%</span>'
                f'</div>'
                f'<div style="height:9px;width:100%;background:#e5e7eb;border-radius:99px;overflow:hidden;">'
                f'<div style="height:9px;width:{_v}%;min-width:4px;background:linear-gradient(90deg,#60a5fa,#2563eb);border-radius:99px;"></div>'
                f'</div>'
                f'</div>'
            )
        st.markdown(
            '<div style="padding:14px 16px 18px 16px;border-bottom:1px solid #e5e7eb;box-sizing:border-box;">'
            '<div class="sb-section-title">' + _perf_icon + ' &nbsp; Performance Metrics</div>'
            + _mhtml +
            '</div>',
            unsafe_allow_html=True
        )

        # Preprocessing Pipeline
        st.markdown(f"""
        <div class="sb-section" style="border-bottom:none;">
            <div class="sb-section-title">
                {icon("layers", 15, "#9ca3af")} &nbsp; Preprocessing Pipeline
            </div>
            <div class="pipeline-tags">
                <span class="pipeline-tag">HTML Removal</span>
                <span class="pipeline-tag">URL Removal</span>
                <span class="pipeline-tag">Lowercase</span>
                <span class="pipeline-tag">Stop Words</span>
                <span class="pipeline-tag">Frequent Words</span>
                <span class="pipeline-tag">Rare Words</span>
                <span class="pipeline-tag">Tokenization</span>
                <span class="pipeline-tag">Stemming</span>
                <span class="pipeline-tag">Lemmatization</span>
                <span class="pipeline-tag">TF-IDF</span>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ── WELCOME SCREEN ────────────────────────────────────────────────────────────
def render_welcome() -> None:
    st.markdown(f"""
    <div class="welcome-wrap">
        <div class="welcome-icon-wrap">{icon("shield", 30, "#374151")}</div>
        <div class="welcome-title">Ready when you are.</div>
        <div class="welcome-sub">
            Paste any email subject line or body text below to instantly
            detect whether it is a spam email or a ham email.
        </div>
        <div class="hint-row">
            <div class="hint-card">
                <span class="hint-card-icon">{icon("mail", 15, "#6b7280")}</span>
                Paste a suspicious email you received
            </div>
            <div class="hint-card">
                <span class="hint-card-icon">{icon("check-circle", 15, "#6b7280")}</span>
                Test with a known ham (legitimate) email
            </div>
            <div class="hint-card">
                <span class="hint-card-icon">{icon("zap", 15, "#6b7280")}</span>
                Try a newsletter or promotional email
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    st.markdown(STYLES, unsafe_allow_html=True)

    components.html(HAMBURGER_HTML, height=0, scrolling=False)

    if "messages"  not in st.session_state:
        st.session_state.messages  = []
    if "input_key" not in st.session_state:
        st.session_state.input_key = 0

    with st.spinner("Setting up LightGBM Spam Detector — please wait on first launch..."):
        res = load_resources()

    st.sidebar.markdown("#### Mode")
    if "app_mode" not in st.session_state:
        st.session_state.app_mode = "Paste Email"

    col_m1, col_m2 = st.sidebar.columns(2)
    with col_m1:
        if st.button(
            "Paste Email", use_container_width=True,
            type="primary" if st.session_state.app_mode == "Paste Email" else "secondary",
        ):
            st.session_state.app_mode = "Paste Email"
            st.rerun()
    with col_m2:
        if st.button(
            "Gmail Inbox", use_container_width=True,
            type="primary" if st.session_state.app_mode == "Gmail Inbox" else "secondary",
        ):
            st.session_state.app_mode = "Gmail Inbox"
            st.rerun()
    mode = st.session_state.app_mode
    st.sidebar.markdown("---")

    render_sidebar(res)

    if mode == "Gmail Inbox":
        render_gmail_inbox(res)
        return

    if not st.session_state.messages:
        render_welcome()
    else:
        msgs_html = '<div class="chat-scroll" id="pg-chat-scroll">'
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                content = msg["content"].replace("<", "&lt;").replace(">", "&gt;")
                msgs_html += (
                    '<div class="msg-wrap msg-user">'
                    f'<div class="msg-bubble msg-user-bubble">{content}</div>'
                    '<div class="msg-avatar msg-user-av">You</div>'
                    '</div>'
                )
            else:
                msgs_html += (
                    '<div class="msg-wrap msg-bot">'
                    '<div class="msg-avatar msg-bot-av">AI</div>'
                    f'<div class="msg-bubble msg-bot-bubble">{msg["content"]}</div>'
                    '</div>'
                )
        msgs_html += '</div>'
        st.markdown(msgs_html, unsafe_allow_html=True)

    st.markdown('<div class="input-divider"></div>', unsafe_allow_html=True)

    email_input = st.text_area(
        label="",
        placeholder="Paste email subject or body text here to analyse...",
        height=110,
        key=f"email_input_{st.session_state.input_key}",
        label_visibility="collapsed",
    )

    col_pred, col_gap, col_ref = st.columns([5, 0.25, 2])

    with col_pred:
        predict_btn = st.button(
            "Analyse Email",
            use_container_width=True,
            type="primary",
        )
    with col_ref:
        refresh_btn = st.button(
            "Clear Chat",
            use_container_width=True,
            type="secondary",
        )

    if refresh_btn:
        st.session_state.messages  = []
        st.session_state.input_key += 1
        st.rerun()

    if predict_btn:
        if not email_input or not email_input.strip():
            st.warning("Please paste some email text before clicking Analyse Email.")
        else:
            with st.spinner("Analysing email..."):
                pred, proba, top_terms = predict_and_explain(email_input.strip(), res)

            result_html = build_result(pred, proba, top_terms)

            st.session_state.messages.append(
                {"role": "user",      "content": email_input.strip()})
            st.session_state.messages.append(
                {"role": "assistant", "content": result_html})

            st.session_state.input_key += 1
            st.rerun()


if __name__ == "__main__":
    main()
