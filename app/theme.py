"""Look and feel of the WildLens app: colours, CSS and small HTML building blocks.

Only used by streamlit_app.py. Colours match .streamlit/config.toml and the design canvas.
Photos in app/assets/ are Snapshot Serengeti camera-trap frames (LILA BC, CDLA-Permissive licence).
"""
import base64
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).resolve().parent / "assets"
PHOTO_CREDIT = "Photos: Snapshot Serengeti, LILA BC (CDLA-Permissive)"

# ---------------------------------------------------------------- palette ("field journal": light, greens, restrained)
INK = "#F5F7F2"          # page background
PANEL = "#FFFFFF"        # surfaces
SOFT = "#EEF2EA"         # chips
LINE = "#E2E7DD"         # hairlines
TEXT = "#18241C"
MUTED = "#5B6B60"
FOREST = "#1F5A3A"       # primary
SAGE = "#4F8A63"
MIST = "#9DBFA5"
AMBER = "#A66A00"        # threatened species, warnings
RED = "#B03A2E"          # people, alerts
BLUE = "#2E6FA8"         # vehicles, info
GREEN = FOREST

BOX_COLOURS = {"animal": "#4ADE80", "person": "#F05A3C", "vehicle": "#3B9AE8"}   # bright, to read on photos
SEVERITY_COLOURS = {"alert": RED, "warn": AMBER, "info": BLUE}
THREAT_STYLE = {"none": (FOREST, "None"), "low": (BLUE, "Low"), "medium": (AMBER, "Medium"), "high": (RED, "High")}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,500;6..72,600&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');
[data-testid="stAppViewContainer"] {{ background: {INK}; }}
[data-testid="stHeader"] {{ background: rgba(255,255,255,.96); border-bottom: 1px solid {LINE}; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {LINE}; }}
.block-container {{ padding-top: 4.6rem; max-width: 1280px; }}
h1, h2, h3 {{ font-family: 'Newsreader', Georgia, serif !important; font-weight: 500 !important; letter-spacing: -.01em; color: {TEXT}; }}
[data-testid="stFileUploaderDropzone"] {{ border: 1px dashed #B9C7B4; background: {PANEL}; border-radius: 10px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {FOREST}; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ border-color: {LINE}; border-radius: 10px; background: {PANEL}; }}
[data-testid="stChatMessage"] {{ background: {PANEL}; border: 1px solid {LINE}; border-radius: 10px; }}
[data-testid="stMain"] [data-testid="stImage"] img {{ border-radius: 8px; }}
.stButton button, .stDownloadButton button {{ border-radius: 8px; font-weight: 600; }}
.wl-hero {{ position: relative; height: 230px; border-radius: 12px; overflow: hidden; margin-bottom: 22px; background: #2B3A2F; }}
.wl-hero img {{ position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; }}
.wl-hero .shade {{ position: absolute; inset: 0; background: linear-gradient(90deg, rgba(14,34,22,.86) 0%, rgba(14,34,22,.55) 45%, rgba(14,34,22,0) 78%); }}
.wl-hero .txt {{ position: relative; padding: 34px 36px; max-width: 540px; color: #FFFFFF; }}
.wl-hero .eyebrow {{ font-size: 11.5px; letter-spacing: .1em; text-transform: uppercase; font-weight: 600; color: #BFD8C4; }}
.wl-hero .title {{ font-family: 'Newsreader', Georgia, serif; font-weight: 500; font-size: 44px; line-height: 1.05; margin: 8px 0 10px; letter-spacing: -.01em; }}
.wl-hero .sub {{ font-size: 15px; line-height: 1.55; color: #E3ECE4; }}
.wl-label {{ font-size: 11px; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
.wl-chips {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 2px 0 12px; }}
.wl-chip {{ padding: 4px 10px; border-radius: 6px; background: {SOFT}; font-size: 12.5px; color: {TEXT}; }}
.wl-chip b {{ font-family: 'JetBrains Mono', monospace; font-weight: 500; }}
.wl-chip.on {{ background: {FOREST}; color: #FFFFFF; }}
.wl-card {{ padding: 16px 18px; border-radius: 10px; background: {PANEL}; border: 1px solid {LINE}; margin-bottom: 12px; }}
.wl-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 0 0 22px; }}
.wl-kpi {{ padding: 16px 18px; border-radius: 10px; background: {PANEL}; border: 1px solid {LINE}; }}
.wl-kpi .k {{ font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
.wl-kpi .v {{ font-family: 'JetBrains Mono', monospace; font-size: 28px; font-weight: 500; margin: 6px 0 2px; }}
.wl-kpi .n {{ font-size: 12px; color: {MUTED}; }}
.wl-stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(78px, 1fr)); gap: 10px; margin-bottom: 12px; }}
.wl-stat {{ padding: 12px 14px; border-radius: 10px; background: {PANEL}; border: 1px solid {LINE}; }}
.wl-stat .k {{ font-size: 10.5px; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
.wl-stat .v {{ font-size: 15px; font-weight: 500; margin-top: 4px; }}
.wl-stat .v.num {{ font-family: 'JetBrains Mono', monospace; font-size: 20px; }}
.wl-threat {{ display: flex; justify-content: space-between; align-items: center; padding: 14px 16px; border-radius: 10px;
             background: {PANEL}; border: 1px solid {LINE}; margin-bottom: 12px; }}
.wl-threat .lvl {{ font-size: 22px; font-weight: 600; margin-top: 2px; }}
.wl-summary p {{ margin: 8px 0; line-height: 1.6; color: {TEXT}; }}
.wl-src {{ font-size: 12px; color: {MUTED}; }}
.wl-flag {{ display: flex; gap: 10px; align-items: flex-start; padding: 11px 14px; border-radius: 10px; background: {PANEL}; border: 1px solid {LINE}; margin-bottom: 8px; }}
.wl-dot {{ width: 7px; height: 7px; border-radius: 50%; margin-top: 7px; flex: none; }}
.wl-flag .msg {{ color: {MUTED}; font-size: 13.5px; }}
.wl-legend {{ display: flex; gap: 18px; font-size: 12.5px; color: {MUTED}; margin-top: -4px; }}
.wl-legend i {{ display: inline-block; width: 9px; height: 9px; margin-right: 6px; vertical-align: -1px; }}
table.wl-t {{ width: 100%; border-collapse: separate; border-spacing: 0; overflow: hidden; border: 1px solid {LINE}; border-radius: 10px; font-size: 13.5px; margin-bottom: 12px; background: {PANEL}; }}
table.wl-t th {{ background: {INK}; color: {MUTED}; font-weight: 600; text-align: left; padding: 10px 12px; border-bottom: 1px solid {LINE}; font-size: 10.5px; letter-spacing: .06em; text-transform: uppercase; white-space: nowrap; }}
table.wl-t td {{ padding: 10px 12px; border-bottom: 1px solid #EDF0EA; color: {TEXT}; }}
table.wl-t tr:last-child td {{ border-bottom: 0; }}
table.wl-t td.num {{ font-family: 'JetBrains Mono', monospace; }}
.wl-bar {{ margin-bottom: 14px; }}
.wl-bar .row {{ display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 6px; }}
.wl-bar .row span:last-child {{ font-family: 'JetBrains Mono', monospace; }}
.wl-bar .track {{ height: 6px; border-radius: 3px; background: #E6EBE2; }}
.wl-bar .fill {{ height: 100%; border-radius: 3px; }}
.wl-steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); border: 1px solid {LINE}; border-radius: 10px; background: {PANEL}; overflow: hidden; margin: 6px 0 26px; }}
.wl-step {{ padding: 16px 18px; border-right: 1px solid {LINE}; }}
.wl-step:last-child {{ border-right: 0; }}
.wl-step .no {{ font-family: 'JetBrains Mono', monospace; color: {SAGE}; font-size: 12px; }}
.wl-step .t {{ font-weight: 600; font-size: 14.5px; margin: 4px 0; color: {TEXT}; }}
.wl-step .d {{ color: {MUTED}; font-size: 13px; line-height: 1.5; }}
.wl-brand {{ display: flex; align-items: center; gap: 10px; margin: 0 0 2px; }}
.wl-brand .mark {{ width: 26px; height: 26px; border-radius: 7px; background: {FOREST}; display: flex; align-items: center; justify-content: center; }}
.wl-brand span {{ font-family: 'Newsreader', Georgia, serif; font-weight: 600; font-size: 23px; color: {TEXT}; }}
.wl-passage {{ padding: 14px 16px; border-radius: 10px; background: {PANEL}; border: 1px solid {LINE}; margin-bottom: 10px; }}
.wl-passage .h {{ display: flex; justify-content: space-between; font-weight: 600; margin-bottom: 4px; }}
.wl-passage .h span:last-child {{ font-family: 'JetBrains Mono', monospace; color: {SAGE}; font-weight: 400; font-size: 12.5px; }}
.wl-passage p {{ margin: 0; color: {MUTED}; font-size: 13.5px; line-height: 1.55; }}
.wl-credit {{ font-size: 11.5px; color: {MUTED}; margin-top: 28px; }}
@media (max-width: 700px) {{ .wl-hero .title {{ font-size: 32px; }} .wl-step {{ border-right: 0; border-bottom: 1px solid {LINE}; }} }}
</style>
"""


def html(markup):
    """Render a block of our own HTML (one line, so Markdown never turns it into a code block)."""
    st.markdown(markup.replace("\n", ""), unsafe_allow_html=True)


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


@lru_cache(maxsize=None)
def photo_uri(name):
    """A photo from app/assets as a data URI, so it can sit inside our HTML."""
    data = (ASSETS / name).read_bytes()
    return "data:image/jpeg;base64," + base64.b64encode(data).decode()


def brand():
    html('<div class="wl-brand"><div class="mark"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
         'stroke-width="2.4" aria-hidden="true"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="2.5"/></svg></div>'
         '<span>WildLens</span></div>')


def hero(eyebrow, title, sub="", photo="hero_analyse.jpg", position="60% 40%"):
    """Page title over a camera-trap photo, darkened on the left so the text reads."""
    html(f'<div class="wl-hero"><img src="{photo_uri(photo)}" alt="" style="object-position:{position}"><div class="shade"></div>'
         f'<div class="txt"><div class="eyebrow">{escape(eyebrow)}</div><div class="title">{escape(title)}</div>'
         + (f'<div class="sub">{escape(sub)}</div>' if sub else "") + "</div></div>")


def credit():
    html(f'<div class="wl-credit">{PHOTO_CREDIT}</div>')


def chips(items):
    """items: list of (label, value or None)."""
    html('<div class="wl-chips">' + "".join(
        f'<span class="wl-chip">{escape(label)}' + (f' <b>{escape(str(v))}</b>' if v is not None else "") + "</span>"
        for label, v in items) + "</div>")


def kpis(items):
    """items: list of (label, value, note, colour or None)."""
    html('<div class="wl-kpis">' + "".join(
        f'<div class="wl-kpi"><div class="k">{escape(k)}</div>'
        f'<div class="v" style="color:{c or TEXT}">{escape(str(v))}</div><div class="n">{escape(n)}</div></div>'
        for k, v, n, c in items) + "</div>")


def threat_card(level, reason):
    colour, label = THREAT_STYLE.get(level, THREAT_STYLE["none"])
    html(f'<div class="wl-threat" style="border-left:4px solid {colour}"><div><div class="wl-label">Threat level</div>'
         f'<div class="lvl" style="color:{colour}">{label}</div></div>'
         f'<div style="text-align:right;font-size:13px;color:{MUTED};max-width:60%">{escape(reason)}</div></div>')


def stats(items):
    """items: list of (label, value, is_number)."""
    html('<div class="wl-stats">' + "".join(
        f'<div class="wl-stat"><div class="k">{escape(k)}</div><div class="v{" num" if num else ""}">{escape(str(v))}</div></div>'
        for k, v, num in items) + "</div>")


def summary_card(text, sources, mode):
    src = " · ".join(f"[{s['n']}] {escape(s['title'])}" for s in sources) if sources else f"{escape(mode)} summary"
    html(f'<div class="wl-card wl-summary"><div class="wl-label">Conservation summary</div>'
         f'<p>{escape(text)}</p><div class="wl-src">{src}</div></div>')


def flags(anomalies):
    for f in anomalies:
        colour = SEVERITY_COLOURS.get(f["severity"], BLUE)
        html(f'<div class="wl-flag"><span class="wl-dot" style="background:{colour}"></span>'
             f'<div><b>{escape(f["type"].replace("_", " ").capitalize())}</b> <span style="color:{MUTED}">· {escape(f["severity"])}</span><br>'
             f'<span class="msg">{escape(f["message"])}</span></div></div>')


def table(headers, rows, numeric=()):
    """A small styled table. numeric: indexes of columns shown in the mono font."""
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(
        f'<td class="{"num" if i in numeric else ""}">{escape("" if c is None else str(c))}</td>' for i, c in enumerate(r))
        + "</tr>" for r in rows)
    html(f'<div style="overflow-x:auto"><table class="wl-t"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def bars(items, colour=FOREST, top=1.0, fmt="{:.1%}"):
    """items: list of (label, value, optional colour). Bar length = value / top."""
    out = ""
    for item in items:
        label, value = item[0], item[1]
        c = item[2] if len(item) > 2 and item[2] else colour
        out += (f'<div class="wl-bar"><div class="row"><span>{escape(label)}</span><span>{fmt.format(value)}</span></div>'
                f'<div class="track"><div class="fill" style="width:{100 * value / (top or 1):.1f}%;background:{c}"></div></div></div>')
    html(out)


def legend():
    html('<div class="wl-legend">' + "".join(f'<span><i style="background:{c}"></i>{k.capitalize()}</span>'
                                             for k, c in BOX_COLOURS.items()) + "</div>")


def steps(items):
    """items: list of (title, description)."""
    html('<div class="wl-steps">' + "".join(
        f'<div class="wl-step"><div class="no">0{i + 1}</div><div class="t">{escape(t)}</div><div class="d">{escape(d)}</div></div>'
        for i, (t, d) in enumerate(items)) + "</div>")


def passages(items):
    """RAG search results: list of dicts with title, text, score."""
    for p in items:
        html(f'<div class="wl-passage"><div class="h"><span>{escape(p["title"])}</span><span>{p["score"]:.2f}</span></div>'
             f'<p>{escape(p["text"][:420])}{"..." if len(p["text"]) > 420 else ""}</p></div>')
