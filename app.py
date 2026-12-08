"""WasteSort - a single-screen waste classification dashboard."""
import datetime
import html
import json
from pathlib import Path

import spaces
import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_v2_s

checkpoint = torch.load("garbage_model.pth", map_location="cpu")
class_names = checkpoint["class_names"]

model = efficientnet_v2_s(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
model.load_state_dict(checkpoint["state_dict"])
model.eval()
# ZeroGPU only attaches a GPU while a @spaces.GPU function is running, so the
# model starts on CPU and is moved to CUDA inside classify().
model.to("cpu")


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

with open("disposal_advice.json") as f:
    ADVICE = json.load(f)

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

GOAL = 10
TOTAL_IMAGES = "10,163"
TEST_ACCURACY = "97.91%"
MODEL_NAME = "EfficientNetV2-S"


def pretty(name):
    return name.replace("-", " ").title()


SAMPLE_IMAGES = [
    (str(path), pretty(path.stem))
    for path in sorted((Path(__file__).resolve().parent / "samples").glob("*.jpg"))
]


def icon_recycle(size=18):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.9" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M20 11a8 8 0 1 0-2.34 5.66"/>'
        '<path d="M20 4v7h-7"/></svg>'
    )


def icon_calendar(size=13):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.8" stroke-linecap="round">'
        '<rect x="3" y="5" width="18" height="16" rx="3"/>'
        '<path d="M8 3v4M16 3v4M3 10h18"/></svg>'
    )


def icon_leaf(size=26):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M20 4C13 4 5 7 5 15c0 3 2 5 5 5 8 0 10-9 10-16z"/>'
        '<path d="M4 21c3-6 7-9 12-11"/></svg>'
    )


def icon_scan(size=28):
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
        'stroke-linejoin="round"><path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3'
        'M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/>'
        '<path d="M8 12h8"/></svg>'
    )


def split_advice(text):
    tag, sep, body = text.partition(". ")
    tag = tag.replace(" - ", " · ")
    if not sep:
        return "DISPOSAL", text
    return tag, body.strip()


def header_html():
    day = datetime.date.today().strftime("%a, %d %b")
    return f"""
    <div class="topbar">
      <div class="brand">
        <span class="brand-mark">{icon_recycle(19)}</span>
        <span class="brand-copy">
          <span class="brand-name">WasteSort</span>
          <span class="brand-sub">Waste intelligence</span>
        </span>
      </div>
      <div class="topbar-right">
        <span class="date-pill">{icon_calendar(12)} {day}</span>
        <span class="online-pill"><i></i>Model online</span>
        <span class="avatar">WS</span>
      </div>
    </div>
    """


def hero_html():
    return f"""
    <div class="scan-hero">
      <div class="hero-top">
        <span class="hero-tag"><i></i>Smart waste recognition</span>
        <span class="hero-count">{len(class_names)} classes</span>
      </div>
      <h1>Sort smarter<span class="hero-dot">.</span></h1>
      <p>Drop a photo and I’ll tell you what it is and how to dispose of it.</p>
    </div>
    """


def samples_head_html():
    return """
    <div class="card-head">
      <span class="card-title">Sample images</span>
      <span class="head-tag">Tap to load</span>
    </div>
    """


def result_card(pairs):
    if not pairs:
        return f"""
        <div class="card-fill">
          <div class="card-head">
            <span class="card-title">Latest result</span>
            <span class="status-idle"><i></i>Ready</span>
          </div>
          <div class="result-empty">
            <span class="empty-icon">{icon_scan(27)}</span>
            <div class="result-name empty">No scan yet</div>
            <p>Upload a waste photo to see the prediction.</p>
          </div>
          <div class="result-foot"><span>Top 3 matches shown after each scan</span></div>
        </div>
        """

    best, confidence = pairs[0]
    alternatives = pairs[1:3]
    rows = "".join(
        f'<div class="alt-row"><span>{html.escape(pretty(name))}</span>'
        f'<span class="alt-meter"><i style="width:{prob:.1f}%"></i></span>'
        f'<b>{prob:.1f}%</b></div>'
        for name, prob in alternatives
    )
    return f"""
    <div class="card-fill">
      <div class="card-head">
        <span class="card-title">Latest result</span>
        <span class="confidence-badge">{confidence:.1f}<span>%</span></span>
      </div>
      <div class="result-main">
        <span class="micro-label">Identified as</span>
        <div class="result-name">{html.escape(pretty(best))}</div>
        <div class="confidence-meter"><span style="width:{confidence:.1f}%"></span></div>
        <div class="confidence-note">Model confidence</div>
      </div>
      <div class="alt-list">
        <span class="micro-label">Other possibilities</span>
        {rows}
      </div>
    </div>
    """


def session_card(history):
    history = history or []
    scans = len(history)
    average = sum(history) / scans if scans else None
    average_text = f"{average:.1f}%" if average is not None else "—"
    goal_pct = min(scans / GOAL, 1.0) * 100
    goal_text = "Goal reached" if scans >= GOAL else f"{max(GOAL - scans, 0)} to goal"

    values = history[-10:]
    bars = []
    for index in range(10):
        if index < len(values):
            height = max(16, min(values[index], 100))
            bars.append(f'<span class="session-bar on" style="height:{height:.0f}%"></span>')
        else:
            ghost = 18 + (index % 4) * 5
            bars.append(f'<span class="session-bar" style="height:{ghost}%"></span>')
    bars_html = "".join(bars)

    return f"""
    <div class="card-fill">
      <div class="card-head">
        <span class="card-title">This session</span>
        <span class="session-count">{scans:02d} / {GOAL}</span>
      </div>
      <div class="session-stats">
        <div class="stat"><b>{scans}</b><span>Scans</span></div>
        <div class="stat"><b>{average_text}</b><span>Avg. confidence</span></div>
      </div>
      <div class="goal-line"><span>Session goal</span><span>{goal_text}</span></div>
      <div class="goal-track"><i style="width:{goal_pct:.0f}%"></i></div>
      <div class="session-bars">{bars_html}</div>
    </div>
    """


def model_card():
    return f"""
    <div class="card-fill">
      <div class="card-head">
        <span class="card-title">Model profile</span>
        <span class="head-tag">v2-s</span>
      </div>
      <div class="model-score">{TEST_ACCURACY.replace('%', '')}<span>%</span></div>
      <div class="model-caption">Test accuracy</div>
      <p class="model-note">
        Measured on a held-out test set the model never saw during training.
      </p>
      <div class="model-split">
        <div><b>{len(class_names)}</b><span>classes</span></div>
        <div><b>{TOTAL_IMAGES}</b><span>images</span></div>
      </div>
      <div class="model-foot">{MODEL_NAME} · fine-tuned</div>
    </div>
    """


def guide_card(pairs):
    if not pairs:
        return f"""
        <div class="card-fill">
          <div class="card-head">
            <span class="card-title">Disposal guide</span>
            <span class="guide-leaf">{icon_leaf(16)}</span>
          </div>
          <div class="guide-intro">
            <div class="guide-name">Sort it right</div>
            <p>Scan an item and I’ll show the safest way to dispose of it.</p>
          </div>
          <div class="guide-tips">
            <div><span>01</span>Rinse recyclable containers</div>
            <div><span>02</span>Keep dry waste clean and dry</div>
            <div><span>03</span>Never bin batteries</div>
          </div>
        </div>
        """

    best, confidence = pairs[0]
    tag, body = split_advice(ADVICE[best])
    return f"""
    <div class="card-fill">
      <div class="card-head">
        <span class="card-title">Disposal guide</span>
        <span class="guide-leaf">{icon_leaf(16)}</span>
      </div>
      <div class="guide-top">
        <span class="guide-badge">{html.escape(tag)}</span>
        <div class="guide-name">{html.escape(pretty(best))}</div>
      </div>
      <p class="guide-copy">{html.escape(body)}</p>
      <div class="guide-foot"><span>Best match</span><b>{confidence:.1f}% confidence</b></div>
    </div>
    """


def analytics_card(history):
    history = history or []
    values = history[-12:]
    scans = len(history)
    average = sum(history) / scans if scans else None
    number = f"{average:.1f}" if average is not None else "—"
    number_suffix = "<span>%</span>" if average is not None else ""

    delta_html = '<span class="delta neutral">Session live</span>'
    if len(history) > 1:
        previous = sum(history[:-1]) / (len(history) - 1)
        delta = average - previous
        tone = "up" if delta >= 0 else "down"
        delta_html = f'<span class="delta {tone}">{delta:+.1f} pts</span>'

    width, height = 760, 122
    left, right, top, bottom = 3, 3, 10, 7
    xs = [left + i * (width - left - right) / 11 for i in range(12)]

    def y_of(value):
        return top + (1 - value / 100) * (height - top - bottom)

    grid = "".join(
        f'<line x1="{left}" y1="{y_of(level):.1f}" x2="{width - right}" '
        f'y2="{y_of(level):.1f}" stroke="#eeeae2" stroke-width="1" '
        'stroke-dasharray="2 6"/>'
        for level in (25, 50, 75)
    )
    if values:
        points = [(xs[i], y_of(value)) for i, value in enumerate(values)]
        polyline = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
        area = (
            f"M{points[0][0]:.1f},{y_of(0):.1f} L"
            + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)
            + f" L{points[-1][0]:.1f},{y_of(0):.1f} Z"
        )
        dots = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#fff" '
            'stroke="#ff5c35" stroke-width="2"/>'
            for x, y in points
        )
        chart = f"""
        <svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">
          <defs><linearGradient id="analyticsFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stop-color="#ff5c35" stop-opacity="0.18"/>
            <stop offset="1" stop-color="#ff5c35" stop-opacity="0"/>
          </linearGradient></defs>
          {grid}
          <path d="{area}" fill="url(#analyticsFill)"/>
          <polyline points="{polyline}" fill="none" stroke="#ff5c35" stroke-width="2.4"
            stroke-linejoin="round" stroke-linecap="round"/>
          {dots}
        </svg>"""
    else:
        chart = f"""
        <svg viewBox="0 0 {width} {height}" preserveAspectRatio="none">
          {grid}
          <line x1="{left}" y1="{y_of(50):.1f}" x2="{width - right}" y2="{y_of(50):.1f}"
            stroke="#ded8ce" stroke-width="1.5" stroke-dasharray="3 6"/>
        </svg>
        <span class="chart-empty">Your confidence trend appears here</span>"""

    labels = "".join(f"<span>{index:02d}</span>" for index in range(1, 13))
    description = (
        f"Average confidence across {scans} scan{'s' if scans != 1 else ''}"
        if scans else "Classify a photo to start your session chart"
    )
    return f"""
    <div class="card-fill analytics-grid">
      <div class="analytics-lead">
        <div class="card-head">
          <span class="card-title">Session confidence</span>
          {delta_html}
        </div>
        <div class="analytics-number">{number}{number_suffix}</div>
        <p>{description}</p>
      </div>
      <div class="analytics-chart">
        <div class="chart-wrap">{chart}</div>
        <div class="chart-labels">{labels}</div>
      </div>
      <div class="analytics-meta">
        <div><span>Model</span><b>{MODEL_NAME}</b></div>
        <div><span>Test accuracy</span><b>{TEST_ACCURACY}</b></div>
        <div><span>Training set</span><b>{TOTAL_IMAGES} images</b></div>
      </div>
    </div>
    """


CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

/* ---------------------------------------------------------------- theme lock
   Keep one appearance everywhere: a dark-mode browser must not repaint the
   text, because the cards are always light. */
html, body, #root, .gradio-container { color-scheme: light !important; }
:root, .dark, html.dark, .gradio-container, .gradio-container.dark {
  --body-text-color: #181613 !important;
  --body-text-color-subdued: #5f5950 !important;
  --block-title-text-color: #181613 !important;
  --block-label-text-color: #4c4741 !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f7f5f0 !important;
  --block-background-fill: #ffffff !important;
  --border-color-primary: #e9e5dc !important;
  --color-accent: #ff5c35 !important;
  --color-accent-soft: #ffede4 !important;
}

:root {
  --ink: #181613;
  --ink-soft: #4f4a43;
  --muted: #77716a;
  --line: #e9e5dc;
  --line-strong: #ddd7cc;
  --paper: #ffffff;
  --canvas: #f7f5f0;
  --page: #e8e5df;
  --peach: #fff7f1;
  --peach-line: #f4ddcf;
  --accent: #ff5c35;
  --accent-soft: #ffede4;
  --green: #1c9b65;
}

*, *::before, *::after { box-sizing: border-box; }
html, body {
  height: 100%;
  margin: 0 !important;
  overflow: hidden !important;
  background: var(--page) !important;
}
body, .gradio-container {
  font-family: 'Manrope', 'Segoe UI', system-ui, sans-serif !important;
  color: var(--ink) !important;
  -webkit-font-smoothing: antialiased;
}
::selection { background: #ffd7c8; color: var(--ink) !important; }
.gradio-container {
  width: 100% !important;
  max-width: none !important;
  margin: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}
.gradio-container .main, .gradio-container .wrap {
  max-width: none !important;
  padding: 0 !important;
}
footer { display: none !important; }
#root { height: 100vh; }
main.contain > .column {
  height: 100% !important;
  padding: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
}

#layout {
  width: min(1480px, calc(100vw - 32px)) !important;
  height: min(940px, calc(100vh - 32px)) !important;
  margin: auto !important;
  padding: 16px 18px !important;
  display: flex !important;
  flex: 0 0 auto !important;
  flex-direction: column !important;
  flex-wrap: nowrap !important;
  gap: 12px !important;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.72);
  border-radius: 27px;
  background: var(--canvas);
  box-shadow: 0 26px 70px rgba(57, 48, 36, 0.14);
}

#header {
  flex: 0 0 auto !important;
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}
#header .wrap, #header .html-container {
  height: 100% !important;
  padding: 0 !important;
  background: transparent !important;
}
#header .prose {
  height: 100% !important;
  max-width: none !important;
  margin: 0 !important;
}

.topbar {
  height: 44px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}
.brand, .topbar-right { display: flex; align-items: center; }
.brand { gap: 10px; min-width: 0; }
.topbar-right { gap: 9px; }
.brand-mark {
  width: 37px;
  height: 37px;
  flex: 0 0 auto;
  display: grid;
  place-items: center;
  border-radius: 12px;
  background: var(--ink);
  color: #fff !important;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.07);
}
.brand-copy { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
.brand-name {
  font-size: 15px;
  font-weight: 800;
  line-height: 1.1;
  letter-spacing: -0.035em;
}
.brand-sub {
  font-size: 8px;
  font-weight: 700;
  line-height: 1.2;
  letter-spacing: 0.11em;
  text-transform: uppercase;
  color: var(--muted) !important;
}
.date-pill {
  height: 30px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 0 11px;
  border: 1px solid var(--line);
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.62);
  color: var(--ink-soft) !important;
  font-size: 10px;
  font-weight: 600;
  white-space: nowrap;
}
.date-pill svg { color: var(--muted) !important; }
.online-pill {
  height: 30px;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 0 12px;
  border: 1px solid #dcebe2;
  border-radius: 999px;
  background: #f0faf4;
  color: #23724c !important;
  font-size: 9.5px;
  font-weight: 700;
  white-space: nowrap;
}
.online-pill i {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--green);
  box-shadow: 0 0 0 3px rgba(28, 155, 101, 0.1);
}
.avatar {
  width: 32px;
  height: 32px;
  display: grid;
  place-items: center;
  border-radius: 50%;
  background: var(--accent);
  color: #fff !important;
  font-size: 9px;
  font-weight: 800;
  letter-spacing: 0.02em;
  box-shadow: 0 4px 12px rgba(255, 92, 53, 0.22);
}

#workspace {
  flex: 1 1 0 !important;
  width: 100% !important;
  min-height: 0 !important;
  padding: 0 !important;
  display: grid !important;
  grid-template-columns: 252px minmax(0, 1fr) 276px;
  gap: 12px !important;
  overflow: hidden;
}
#leftcol, #rightcol {
  height: 100% !important;
  min-width: 0 !important;
  min-height: 0 !important;
  padding: 0 !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 12px !important;
  overflow: hidden;
  background: transparent !important;
}
#leftcol > .block, #rightcol > .block {
  width: 100% !important;
  min-height: 0 !important;
  margin: 0 !important;
}
#result { flex: 1.2 1 0 !important; }
#session { flex: 0.8 1 0 !important; }
#model { flex: 0.78 1 0 !important; }
#guide { flex: 1.22 1 0 !important; }

#scanpanel {
  height: 100% !important;
  min-width: 0 !important;
  min-height: 0 !important;
  padding: 16px 17px 14px !important;
  display: flex !important;
  flex-direction: column !important;
  flex-wrap: nowrap !important;
  gap: 9px !important;
  overflow: hidden;
  border: 1px solid var(--peach-line);
  border-radius: 24px;
  background:
    radial-gradient(460px 260px at 100% 0%, rgba(255, 164, 122, 0.18), transparent 68%),
    radial-gradient(300px 220px at 0% 100%, rgba(255, 220, 197, 0.22), transparent 72%),
    var(--peach);
  box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8);
}
#scanpanel > * { flex: 0 0 auto !important; }

#scanhead, #scanfoot {
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}
#scanhead .wrap, #scanhead .html-container, #scanfoot .wrap, #scanfoot .html-container {
  height: auto !important;
  padding: 0 !important;
  background: transparent !important;
}
#scanhead .prose, #scanfoot .prose {
  max-width: none !important;
  margin: 0 !important;
}

.scan-hero { padding: 2px 2px 0; }
.hero-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
}
.hero-tag {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  color: #9c6250 !important;
  font-size: 8.5px;
  font-weight: 800;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  white-space: nowrap;
}
.hero-tag i {
  width: 5px;
  height: 5px;
  border-radius: 50%;
  background: var(--accent);
}
.hero-count {
  flex: 0 0 auto;
  padding: 3px 8px;
  border: 1px solid #f0d8ca;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.55);
  color: #7a5f52 !important;
  font-size: 8px;
  font-weight: 700;
  white-space: nowrap;
}
.scan-hero h1 {
  margin: 7px 0 3px;
  font-size: clamp(28px, 2.6vw, 39px);
  font-weight: 800;
  line-height: 0.98;
  letter-spacing: -0.052em;
  color: var(--ink) !important;
}
.hero-dot { color: var(--accent) !important; }
.scan-hero p {
  max-width: 440px;
  margin: 0;
  color: #6d5a50 !important;
  font-size: 10.5px;
  font-weight: 500;
  line-height: 1.45;
}

#scan-actions {
  display: flex !important;
  flex-wrap: nowrap !important;
  gap: 8px !important;
  padding: 0 !important;
  min-height: 0 !important;
}
#scan-actions > * { min-width: 0 !important; margin: 0 !important; }
#classify-btn { flex: 1 1 auto !important; }
#reset-btn { flex: 0 0 106px !important; }

#bottomrow {
  flex: 0 0 clamp(148px, 18vh, 172px) !important;
  width: 100% !important;
  min-height: 0 !important;
  padding: 0 !important;
  display: grid !important;
  grid-template-columns: minmax(0, 1.65fr) minmax(0, 1fr);
  gap: 12px !important;
  overflow: hidden;
}
#bottomrow > * {
  min-width: 0 !important;
  min-height: 0 !important;
  margin: 0 !important;
}

#analytics {
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
  padding: 14px 17px !important;
  overflow: hidden;
  border: 1px solid var(--line) !important;
  border-radius: 22px !important;
  background: var(--paper) !important;
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.8), 0 10px 32px rgba(67, 57, 43, 0.035) !important;
}
#analytics .wrap, #analytics .html-container {
  height: 100% !important;
  padding: 0 !important;
  background: transparent !important;
}
#analytics .prose {
  height: 100% !important;
  max-width: none !important;
  margin: 0 !important;
}

#samples {
  height: 100% !important;
  min-width: 0 !important;
  min-height: 0 !important;
  padding: 12px 14px !important;
  display: flex !important;
  flex-direction: column !important;
  flex-wrap: nowrap !important;
  gap: 7px !important;
  overflow: hidden;
  border: 1px solid var(--line) !important;
  border-radius: 22px !important;
  background: var(--paper) !important;
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.8), 0 10px 32px rgba(67, 57, 43, 0.035) !important;
}
#samples-head {
  flex: 0 0 auto !important;
  padding: 0 !important;
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
}
#samples-head .wrap, #samples-head .html-container {
  height: auto !important;
  padding: 0 !important;
  background: transparent !important;
}
#samples-head .prose {
  max-width: none !important;
  margin: 0 !important;
}
#samples-gallery {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  overflow: hidden;
}
#samples-gallery .grid-wrap, #samples-gallery .grid-container {
  height: 100% !important;
  min-height: 0 !important;
}
#samples-gallery .grid-container {
  grid-template-columns: repeat(6, minmax(0, 1fr)) !important;
  grid-template-rows: repeat(2, minmax(0, 1fr)) !important;
  grid-auto-rows: minmax(0, 1fr) !important;
  gap: 6px !important;
}
#samples-gallery .thumbnail-item {
  overflow: hidden;
  border: 1px solid var(--line) !important;
  border-radius: 9px !important;
  background: #f7f5f0 !important;
  transition: border-color 0.16s ease, transform 0.16s ease;
}
#samples-gallery .thumbnail-item:hover {
  border-color: var(--accent) !important;
  transform: translateY(-1px);
}
#samples-gallery img {
  width: 100% !important;
  height: 100% !important;
  object-fit: cover !important;
}
#samples-gallery .icon-button-wrapper,
#samples-gallery .download-button,
#samples-gallery .caption-label {
  display: none !important;
}

#result, #session, #model, #guide {
  height: 100% !important;
  padding: 14px 15px !important;
  overflow: hidden;
  border: 1px solid var(--line) !important;
  border-radius: 20px !important;
  background: var(--paper) !important;
  box-shadow: 0 1px 0 rgba(255, 255, 255, 0.9), 0 10px 30px rgba(67, 57, 43, 0.035) !important;
}
#result .wrap, #session .wrap, #model .wrap, #guide .wrap {
  height: 100% !important;
  padding: 0 !important;
  background: transparent !important;
}
#result .html-container, #session .html-container, #model .html-container,
#guide .html-container {
  height: 100% !important;
  padding: 0 !important;
  background: transparent !important;
}
#result .prose, #session .prose, #model .prose, #guide .prose {
  height: 100% !important;
  max-width: none !important;
  margin: 0 !important;
}
.card-fill {
  flex: 1 1 auto;
  height: 100%;
  min-height: 0;
  display: flex;
  flex-direction: column;
}
.card-head {
  flex: 0 0 auto;
  min-height: 18px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
}
.card-title {
  color: var(--ink-soft) !important;
  font-size: 9px;
  font-weight: 800;
  line-height: 1;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}
.micro-label {
  display: block;
  color: var(--muted) !important;
  font-size: 7.5px;
  font-weight: 800;
  letter-spacing: 0.11em;
  line-height: 1.2;
  text-transform: uppercase;
}

.status-idle {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 7px;
  border-radius: 999px;
  background: #f4f1eb;
  color: #918a7f !important;
  font-size: 7.5px;
  font-weight: 700;
  white-space: nowrap;
}
.status-idle i {
  width: 4px;
  height: 4px;
  border-radius: 50%;
  background: #857f75;
}
.confidence-badge {
  flex: 0 0 auto;
  color: var(--ink) !important;
  font-size: clamp(35px, 3.2vw, 45px);
  font-weight: 700;
  line-height: 0.92;
  letter-spacing: -0.065em;
  white-space: nowrap;
}
.confidence-badge span {
  margin-left: 2px;
  color: var(--accent) !important;
  font-size: 0.46em;
  font-weight: 800;
  letter-spacing: -0.02em;
}
#result .card-head { align-items: flex-start; }
.head-tag {
  padding: 3px 6px;
  border: 1px solid var(--line);
  border-radius: 999px;
  color: var(--muted) !important;
  font-size: 7px;
  font-weight: 800;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}

.result-empty {
  flex: 1 1 auto;
  min-height: 0;
  padding: 8px 0 4px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: flex-start;
}
.empty-icon {
  width: 40px;
  height: 40px;
  margin-bottom: 9px;
  display: grid;
  place-items: center;
  border: 1px solid #eee9e0;
  border-radius: 13px;
  background: #faf8f4;
  color: #8e877b !important;
}
.result-name {
  max-width: 100%;
  color: var(--ink) !important;
  font-size: clamp(25px, 2.25vw, 34px);
  font-weight: 800;
  line-height: 1.02;
  letter-spacing: -0.052em;
  overflow: hidden;
}
.result-name.empty {
  margin-top: 1px;
  font-size: clamp(20px, 1.75vw, 25px);
  letter-spacing: -0.04em;
}
.result-empty p {
  max-width: 190px;
  margin: 5px 0 0;
  color: var(--muted) !important;
  font-size: 9px;
  font-weight: 500;
  line-height: 1.45;
}
.result-foot {
  flex: 0 0 auto;
  padding-top: 9px;
  border-top: 1px solid #f1ede6;
  color: #7d776d !important;
  font-size: 7.5px;
  font-weight: 600;
  line-height: 1.3;
}
.result-main {
  flex: 1 1 auto;
  min-height: 0;
  padding: 7px 0 3px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.result-main .result-name { margin: 4px 0 9px; }
.confidence-meter {
  width: 100%;
  height: 4px;
  overflow: hidden;
  border-radius: 99px;
  background: #f2eee8;
}
.confidence-meter span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, #ff8c64, var(--accent));
}
.confidence-note {
  margin-top: 5px;
  color: #7d776d !important;
  font-size: 7.5px;
  font-weight: 600;
}
.alt-list {
  flex: 0 0 auto;
  padding-top: 9px;
  border-top: 1px solid #f1ede6;
}
.alt-list .micro-label { margin-bottom: 6px; }
.alt-row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 52px 31px;
  align-items: center;
  gap: 6px;
  margin-top: 5px;
  font-size: 8.5px;
  font-weight: 600;
}
.alt-row > span:first-child {
  color: #4f4a43 !important;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.alt-row b {
  color: #6f6960 !important;
  font-size: 7.5px;
  font-weight: 700;
  text-align: right;
}
.alt-meter {
  height: 3px;
  overflow: hidden;
  border-radius: 99px;
  background: #f2eee8;
}
.alt-meter i {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: #d8d1c6;
}

.session-count {
  color: #6b665e !important;
  font-size: 8px;
  font-weight: 800;
  letter-spacing: 0.03em;
}
.session-stats {
  flex: 0 0 auto;
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 8px;
  margin-top: 9px;
}
.stat { min-width: 0; }
.stat b {
  display: block;
  color: var(--ink) !important;
  font-size: clamp(18px, 1.65vw, 23px);
  font-weight: 700;
  line-height: 1;
  letter-spacing: -0.035em;
  white-space: nowrap;
}
.stat span {
  display: block;
  margin-top: 3px;
  color: var(--muted) !important;
  font-size: 7px;
  font-weight: 700;
  letter-spacing: 0.04em;
  white-space: nowrap;
}
.goal-line {
  flex: 0 0 auto;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  margin-top: 10px;
  color: #6b665e !important;
  font-size: 7.5px;
  font-weight: 600;
}
.goal-line span:last-child { color: #b0a89d !important; }
.goal-track {
  flex: 0 0 auto;
  height: 3px;
  margin-top: 5px;
  overflow: hidden;
  border-radius: 99px;
  background: #f1ede6;
}
.goal-track i {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: var(--accent);
  transition: width 0.45s ease;
}
.session-bars {
  flex: 1 1 auto;
  height: 25px;
  min-height: 20px;
  margin-top: 8px;
  display: flex;
  align-items: flex-end;
  gap: 4px;
}
.session-bar {
  flex: 1 1 0;
  min-height: 3px;
  border-radius: 3px 3px 2px 2px;
  background: #f0ece5;
}
.session-bar.on { background: #ffb49a; }
.session-bar.on:nth-last-child(-n+2) { background: var(--accent); }

.model-score {
  flex: 0 0 auto;
  margin-top: 9px;
  color: var(--ink) !important;
  font-size: clamp(35px, 3.2vw, 45px);
  font-weight: 700;
  line-height: 0.92;
  letter-spacing: -0.065em;
}
.model-score span {
  margin-left: 2px;
  color: var(--accent) !important;
  font-size: 0.46em;
  font-weight: 800;
  letter-spacing: -0.02em;
}
.model-caption {
  flex: 0 0 auto;
  margin-top: 4px;
  color: var(--muted) !important;
  font-size: 7.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.model-note {
  flex: 0 0 auto;
  margin: 6px 0 0;
  color: var(--muted) !important;
  font-size: 8px;
  font-weight: 500;
  line-height: 1.45;
}
.model-split {
  flex: 0 0 auto;
  display: grid;
  grid-template-columns: 1fr 1.25fr;
  gap: 8px;
  margin-top: auto;
  padding-top: 11px;
  border-top: 1px solid #f1ede6;
}
.model-split div { min-width: 0; }
.model-split b {
  display: block;
  color: var(--ink) !important;
  font-size: 12px;
  font-weight: 700;
  line-height: 1;
  white-space: nowrap;
}
.model-split span {
  display: block;
  margin-top: 4px;
  color: var(--muted) !important;
  font-size: 6.8px;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.model-foot {
  flex: 0 0 auto;
  margin-top: 8px;
  color: #7d776d !important;
  font-size: 6.8px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.guide-leaf {
  width: 22px;
  height: 22px;
  display: grid;
  place-items: center;
  border-radius: 50%;
  background: #eef8f1;
  color: #288153 !important;
}
.guide-intro {
  flex: 0 0 auto;
  padding: 8px 0 6px;
}
.guide-name {
  color: var(--ink) !important;
  font-size: 17px;
  font-weight: 800;
  line-height: 1.05;
  letter-spacing: -0.035em;
}
.guide-intro p {
  margin: 5px 0 0;
  color: var(--muted) !important;
  font-size: 8.5px;
  font-weight: 500;
  line-height: 1.45;
}
.guide-tips {
  flex: 1 1 auto;
  min-height: 0;
  display: flex;
  flex-direction: column;
  justify-content: flex-end;
  gap: 4px;
}
.guide-tips div {
  display: flex;
  align-items: center;
  gap: 7px;
  padding: 5px 7px;
  border: 1px solid #f0ece5;
  border-radius: 8px;
  background: #fbfaf7;
  color: #777167 !important;
  font-size: 7.8px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
}
.guide-tips span {
  flex: 0 0 auto;
  color: #9a938a !important;
  font-size: 6.5px;
  font-weight: 800;
  letter-spacing: 0.06em;
}
.guide-top {
  flex: 0 0 auto;
  padding: 9px 0 5px;
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  gap: 4px;
}
.guide-badge {
  max-width: 100%;
  padding: 3px 6px;
  border-radius: 4px;
  background: #eff8f2;
  color: #2b7c53 !important;
  font-size: 6.5px;
  font-weight: 800;
  line-height: 1.2;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.guide-copy {
  flex: 1 1 auto;
  min-height: 0;
  margin: 2px 0 0;
  color: #6c665d !important;
  font-size: 9px;
  font-weight: 500;
  line-height: 1.55;
}
.guide-foot {
  flex: 0 0 auto;
  margin-top: 7px;
  padding-top: 8px;
  border-top: 1px solid #f1ede6;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  color: #7d776d !important;
  font-size: 7px;
  font-weight: 600;
}
.guide-foot b { color: #6e685f !important; font-weight: 700; white-space: nowrap; }

.analytics-grid {
  display: grid;
  grid-template-columns: minmax(150px, 0.64fr) minmax(0, 2.25fr) minmax(230px, 0.88fr);
  align-items: stretch;
  gap: clamp(16px, 2vw, 28px);
}
.analytics-lead {
  min-width: 0;
  display: flex;
  flex-direction: column;
  justify-content: center;
}
.analytics-lead .card-head { min-height: 15px; }
.analytics-number {
  margin-top: 6px;
  color: var(--ink) !important;
  font-size: clamp(28px, 2.55vw, 38px);
  font-weight: 700;
  line-height: 0.95;
  letter-spacing: -0.06em;
}
.analytics-number span {
  margin-left: 2px;
  color: var(--accent) !important;
  font-size: 0.45em;
  font-weight: 800;
}
.analytics-lead p {
  max-width: 185px;
  margin: 5px 0 0;
  color: var(--muted) !important;
  font-size: 8px;
  font-weight: 500;
  line-height: 1.4;
}
.delta {
  padding: 3px 6px;
  border-radius: 999px;
  font-size: 7px;
  font-weight: 800;
  white-space: nowrap;
}
.delta.up { background: #eaf8f0; color: #237a50 !important; }
.delta.down { background: #fff0eb; color: #b84525 !important; }
.delta.neutral { background: #f3f0ea; color: #948d82 !important; }
.analytics-chart {
  min-width: 0;
  min-height: 0;
  padding: 2px 6px 0;
  display: flex;
  flex-direction: column;
}
.chart-wrap {
  position: relative;
  flex: 1 1 auto;
  min-height: 30px;
}
.chart-wrap svg {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
}
.chart-empty {
  position: absolute;
  inset: 0;
  display: grid;
  place-items: center;
  color: #857f75 !important;
  font-size: 8px;
  font-weight: 600;
}
.chart-labels {
  flex: 0 0 auto;
  padding-top: 4px;
  display: flex;
  justify-content: space-between;
  color: #857f75 !important;
  font-size: 6.5px;
  font-weight: 700;
}
.analytics-meta {
  min-width: 0;
  padding-left: clamp(14px, 1.7vw, 24px);
  border-left: 1px solid #f0ece5;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 3px;
}
.analytics-meta div {
  min-width: 0;
  padding: 4px 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  border-bottom: 1px solid #f6f3ee;
}
.analytics-meta div:last-child { border-bottom: none; }
.analytics-meta span {
  color: var(--muted) !important;
  font-size: 7.5px;
  font-weight: 600;
  white-space: nowrap;
}
.analytics-meta b {
  color: #5f5a52 !important;
  font-size: 8px;
  font-weight: 700;
  text-align: right;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

#image-in {
  flex: 1 1 0 !important;
  width: 100% !important;
  min-height: 120px !important;
  margin: 0 !important;
  padding: 0 !important;
  overflow: hidden !important;
  border: none !important;
  border-radius: 16px !important;
  background: transparent !important;
  box-shadow: none !important;
}
#image-in > .wrap, #image-in .wrap {
  height: 100% !important;
  min-height: 0 !important;
  padding: 0 !important;
  background: transparent !important;
}
#image-in > div { min-height: 0 !important; }
#image-in .image-container {
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
  overflow: hidden !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  border: 1.5px dashed #e7c5b2 !important;
  border-radius: 16px !important;
  background: rgba(255, 255, 255, 0.6) !important;
}
#image-in .upload-container {
  width: 100% !important;
  height: 100% !important;
  min-height: 0 !important;
  padding: 12px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  border: none !important;
  border-radius: 15px !important;
  background: transparent !important;
  color: #7a6053 !important;
  cursor: pointer;
}
#image-in .upload-container .wrap {
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0 !important;
  flex-direction: column !important;
  color: #8e7061 !important;
  font-size: 10.5px !important;
  font-weight: 700 !important;
  line-height: 1.45 !important;
}
#image-in .upload-container .icon-wrap {
  width: 54px !important;
  height: 54px !important;
  margin-bottom: 10px !important;
  display: grid !important;
  place-items: center !important;
  border: 1px solid #f0d2c1 !important;
  border-radius: 50% !important;
  background: rgba(255, 255, 255, 0.78) !important;
  color: #cb876a !important;
  box-shadow: 0 8px 24px rgba(174, 109, 77, 0.08);
  transition: background 0.18s ease, transform 0.18s ease;
}
#image-in .upload-container svg {
  width: 24px !important;
  height: 24px !important;
  margin: 0 !important;
  color: #cb876a !important;
  opacity: 0.92;
}
#image-in .upload-container .or {
  display: block !important;
  margin: 2px 0 !important;
  color: #8f7a6c !important;
  font-size: 7.5px !important;
  font-weight: 600 !important;
}
#image-in .upload-container:hover {
  background: rgba(255, 255, 255, 0.36) !important;
}
#image-in .upload-container:hover .icon-wrap {
  background: #fff !important;
  transform: translateY(-1px);
}
#image-in .upload-container.hidden { display: none !important; }
#image-in .image-frame {
  width: 100% !important;
  height: 100% !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  overflow: hidden !important;
  border-radius: 13px !important;
}
#image-in img {
  max-width: 100% !important;
  max-height: 100% !important;
  width: auto !important;
  height: auto !important;
  object-fit: contain !important;
}
#image-in .icon-button-wrapper {
  top: 9px !important;
  right: 9px !important;
  gap: 4px !important;
}
#image-in .icon-button {
  width: 25px !important;
  height: 25px !important;
  border: 1px solid var(--line) !important;
  border-radius: 50% !important;
  background: rgba(255, 255, 255, 0.9) !important;
  color: #8f877b !important;
  backdrop-filter: blur(8px);
}
#image-in .icon-button[aria-label="Fullscreen"] { display: none !important; }
#image-in input[type="file"] { cursor: pointer !important; }

#classify-btn, #reset-btn {
  height: 39px !important;
  min-height: 39px !important;
  margin: 0 !important;
  padding: 0 18px !important;
  border-radius: 999px !important;
  font-family: 'Manrope', 'Segoe UI', sans-serif !important;
  font-size: 10px !important;
  font-weight: 700 !important;
  letter-spacing: -0.005em !important;
  box-shadow: none !important;
  transition: background 0.18s ease, border-color 0.18s ease, transform 0.18s ease;
}
#classify-btn {
  border: 1px solid var(--ink) !important;
  background: var(--ink) !important;
  color: #fff !important;
}
#classify-btn:hover {
  border-color: #2e2a25 !important;
  background: #2e2a25 !important;
}
#classify-btn:active, #reset-btn:active { transform: translateY(1px); }
#reset-btn {
  border: 1px solid #e3cbbc !important;
  background: rgba(255, 255, 255, 0.56) !important;
  color: #7e6253 !important;
}
#reset-btn:hover {
  border-color: #d4b29e !important;
  background: #fff !important;
}
#classify-btn:focus-visible, #reset-btn:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}

.scan-foot {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 0 3px;
  color: #8a6c5d !important;
  font-size: 7px;
  font-weight: 600;
  line-height: 1.2;
}
#scanfoot { flex: 0 0 auto !important; }

@supports (scrollbar-width: none) {
  * { scrollbar-width: none; }
}
::-webkit-scrollbar { width: 0 !important; height: 0 !important; }

@media (max-width: 1330px) {
  #layout { padding: 14px 16px !important; gap: 10px !important; }
  #workspace { grid-template-columns: 238px minmax(0, 1fr) 256px; gap: 10px !important; }
  #leftcol, #rightcol { gap: 10px !important; }
}

@media (max-width: 1150px) {
  #layout { width: calc(100vw - 20px) !important; height: calc(100vh - 20px) !important; }
  #workspace { grid-template-columns: 218px minmax(0, 1fr) 232px; }
  .date-pill { display: none; }
  #result, #session, #model, #guide { padding: 12px 13px !important; }
  .analytics-grid { grid-template-columns: 142px minmax(0, 1fr) 210px; gap: 16px; }
}

@media (max-height: 820px) {
  #layout {
    width: calc(100vw - 20px) !important;
    height: calc(100vh - 20px) !important;
    padding: 12px 15px !important;
    gap: 10px !important;
    border-radius: 22px;
  }
  .topbar { height: 40px; }
  .brand-mark { width: 34px; height: 34px; border-radius: 11px; }
  .brand-name { font-size: 14px; }
  .date-pill, .online-pill { height: 28px; }
  .avatar { width: 30px; height: 30px; }
  #workspace { gap: 10px !important; }
  #leftcol, #rightcol { gap: 10px !important; }
  #result, #session, #model, #guide {
    padding: 12px 13px !important;
    border-radius: 17px !important;
  }
  #scanpanel {
    padding: 13px 14px 11px !important;
    gap: 8px !important;
    border-radius: 20px;
  }
  .scan-hero { padding-top: 1px; }
  .scan-hero h1 { margin: 6px 0 3px; font-size: clamp(26px, 2.45vw, 34px); }
  .scan-hero p { font-size: 9.5px; line-height: 1.4; }
  .hero-tag { font-size: 7.5px; }
  .hero-count { font-size: 7px; }
  #image-in { border-radius: 14px !important; }
  #image-in .image-container { border-radius: 14px !important; }
  #classify-btn, #reset-btn { height: 37px !important; min-height: 37px !important; }
  #reset-btn { flex-basis: 100px !important; }
  .scan-foot { font-size: 6.5px; }
  #bottomrow { flex: 0 0 134px !important; gap: 10px !important; }
  #analytics {
    padding: 11px 15px !important;
    border-radius: 18px !important;
  }
  #samples {
    padding: 10px 12px !important;
    border-radius: 18px !important;
    gap: 5px !important;
  }
  .analytics-grid { gap: clamp(14px, 1.8vw, 22px); }
  .analytics-number { font-size: clamp(26px, 2.3vw, 32px); }
  .analytics-meta { padding-left: 15px; }
  .analytics-meta div { padding: 3px 0; }
  .model-score { font-size: clamp(32px, 2.9vw, 39px); }
  .result-name { font-size: clamp(23px, 2.05vw, 29px); }
  .result-name.empty { font-size: clamp(18px, 1.6vw, 22px); }
  .empty-icon { width: 35px; height: 35px; margin-bottom: 7px; }
  .stat b { font-size: clamp(17px, 1.55vw, 20px); }
  .guide-name { font-size: 15px; }
  .guide-intro p { font-size: 8px; }
  .guide-copy { font-size: 8.3px; line-height: 1.5; }
  .guide-tips div { padding: 4px 6px; font-size: 7.2px; }
  .goal-line { margin-top: 8px; }
  .session-bars { margin-top: 6px; }
}

@media (max-height: 700px) {
  #layout { padding: 10px 13px !important; gap: 8px !important; }
  .topbar { height: 36px; }
  .brand-sub { display: none; }
  #workspace { gap: 8px !important; }
  #leftcol, #rightcol { gap: 8px !important; }
  #result, #session, #model, #guide {
    padding: 11px 12px !important;
    border-radius: 15px !important;
  }
  #scanpanel { padding: 11px 12px 9px !important; gap: 7px !important; border-radius: 17px; }
  .scan-hero h1 { font-size: 25px; }
  .scan-hero p { font-size: 8.8px; }
  .hero-count { display: none; }
  #classify-btn, #reset-btn { height: 34px !important; min-height: 34px !important; font-size: 9.5px !important; }
  #bottomrow { flex-basis: 118px !important; gap: 8px !important; }
  #analytics { padding: 9px 13px !important; border-radius: 15px !important; }
  #samples { padding: 8px 10px !important; border-radius: 15px !important; gap: 4px !important; }
  .analytics-meta div:nth-child(3) { display: none; }
  .analytics-number { font-size: 25px; margin-top: 4px; }
  .analytics-lead p { font-size: 7.5px; margin-top: 3px; }
  .chart-labels { font-size: 6px; }
  .card-title { font-size: 8.3px; }
  .result-main { padding-top: 4px; }
  .result-name { font-size: 22px; }
  .result-empty p { font-size: 8px; }
  .empty-icon { display: none; }
  .alt-list { padding-top: 7px; }
  .model-score { font-size: 30px; margin-top: 6px; }
  .model-caption { margin-top: 2px; }
  .model-split { padding-top: 7px; }
  .model-foot { margin-top: 5px; }
  .guide-intro { padding: 5px 0 4px; }
  .guide-top { padding: 6px 0 3px; }
  .guide-foot { margin-top: 5px; padding-top: 6px; }
  .stat b { font-size: 16px; }
  .stat span { font-size: 6.5px; }
  .goal-line { margin-top: 6px; }
  .session-bars { height: 20px; min-height: 16px; margin-top: 5px; }
  .scan-foot { display: none; }
}

@media (max-height: 600px) {
  #layout { padding: 8px 11px !important; }
  #header { display: none !important; }
  #bottomrow { flex-basis: 104px !important; }
  .result-foot, .model-foot, .guide-tips, .goal-line { display: none; }
  .scan-hero p { display: none; }
  .scan-hero h1 { margin-bottom: 1px; }
}

"""


@spaces.GPU
def classify(image, state):
    state = dict(state or {})
    history = list(state.get("history", []))

    if image is None:
        gr.Warning("Add a photo before classifying.")
        return (
            state,
            result_card([]),
            session_card(history),
            guide_card([]),
            analytics_card(history),
        )

    device = pick_device()
    if next(model.parameters()).device.type != device:
        model.to(device)

    image = image.convert("RGB")
    with torch.no_grad():
        x = preprocess(image).unsqueeze(0).to(device)
        probs = torch.softmax(model(x), dim=1)[0].cpu()

    scored = sorted(zip(class_names, probs.tolist()), key=lambda pair: pair[1], reverse=True)
    pairs = [(name, probability * 100) for name, probability in scored]
    best, confidence = pairs[0]

    history.append(confidence)
    state = {
        "scans": len(history),
        "history": history,
        "last": f"{pretty(best)} {confidence:.1f}%",
    }

    return (
        state,
        result_card(pairs),
        session_card(history),
        guide_card(pairs),
        analytics_card(history),
    )


def reset_view():
    return (
        None,
        {"scans": 0, "history": [], "last": None},
        result_card([]),
        session_card([]),
        guide_card([]),
        analytics_card([]),
    )


def pick_sample(evt: gr.SelectData):
    return SAMPLE_IMAGES[evt.index][0]


with gr.Blocks(title="WasteSort — Waste Classifier") as demo:
    with gr.Column(elem_id="layout"):
        gr.HTML(header_html(), elem_id="header")
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="leftcol"):
                guide_out = gr.HTML(guide_card([]), elem_id="guide")
                session_out = gr.HTML(session_card([]), elem_id="session")
            with gr.Column(elem_id="scanpanel"):
                gr.HTML(hero_html(), elem_id="scanhead")
                image_in = gr.Image(
                    type="pil",
                    sources=["upload"],
                    show_label=False,
                    container=False,
                    elem_id="image-in",
                )
                with gr.Row(elem_id="scan-actions"):
                    button = gr.Button("Classify waste", variant="primary", elem_id="classify-btn")
                    reset = gr.Button("Reset", variant="secondary", elem_id="reset-btn")
                gr.HTML(
                    '<div class="scan-foot"><span>JPG, PNG or WEBP</span>'
                    '<span>One item per photo works best</span></div>',
                    elem_id="scanfoot",
                )
            with gr.Column(elem_id="rightcol"):
                result_out = gr.HTML(result_card([]), elem_id="result")
                gr.HTML(model_card(), elem_id="model")
        with gr.Row(elem_id="bottomrow"):
            analytics_out = gr.HTML(analytics_card([]), elem_id="analytics")
            with gr.Column(elem_id="samples"):
                gr.HTML(samples_head_html(), elem_id="samples-head")
                samples_gallery = gr.Gallery(
                    value=SAMPLE_IMAGES,
                    columns=6,
                    rows=2,
                    height="100%",
                    show_label=False,
                    container=False,
                    allow_preview=False,
                    object_fit="cover",
                    elem_id="samples-gallery",
                )

    session = gr.State({"scans": 0, "history": [], "last": None})
    button.click(
        classify,
        inputs=[image_in, session],
        outputs=[session, result_out, session_out, guide_out, analytics_out],
    )
    reset.click(
        reset_view,
        inputs=None,
        outputs=[image_in, session, result_out, session_out, guide_out, analytics_out],
        show_progress=False,
    )
    samples_gallery.select(
        pick_sample,
        inputs=None,
        outputs=image_in,
        show_progress=False,
    )

demo.launch(css=CSS, theme=gr.themes.Base())
