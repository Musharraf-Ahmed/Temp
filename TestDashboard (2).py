# ==========================================
# IMPORTS
# ==========================================

import html
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

# ==========================================
# CONSTANTS
# ==========================================

IMPACT_ORDER = ["critical", "serious", "moderate", "minor"]
IMPACT_COLORS = {
    "critical": "#ef4444",
    "serious": "#f97316",
    "moderate": "#facc15",
    "minor": "#22c55e",
}
REQUIRED_COLUMNS = {"page_url", "rule_id", "impact", "description"}

WCAG_MAP = {
    "color-contrast": "WCAG 1.4.3",
    "image-alt": "WCAG 1.1.1",
    "label": "WCAG 3.3.2",
    "button-name": "WCAG 4.1.2",
    "link-name": "WCAG 2.4.4",
    "aria-required-attr": "WCAG 4.1.2",
    "document-title": "WCAG 2.4.2",
    "html-has-lang": "WCAG 3.1.1",
    "landmark-one-main": "WCAG 1.3.1",
    "heading-order": "WCAG 1.3.1",
    "region": "WCAG 1.3.1",
    "aria-hidden-focus": "WCAG 4.1.2",
    # --- additional axe-core rule -> WCAG success criterion mappings ---
    "area-alt": "WCAG 4.1.2",
    "aria-allowed-attr": "WCAG 4.1.2",
    "aria-command-name": "WCAG 4.1.2",
    "aria-dialog-name": "WCAG 4.1.2",
    "aria-input-field-name": "WCAG 4.1.2",
    "aria-meter-name": "WCAG 1.1.1",
    "aria-progressbar-name": "WCAG 1.1.1",
    "aria-required-children": "WCAG 1.3.1",
    "aria-required-parent": "WCAG 1.3.1",
    "aria-roles": "WCAG 4.1.2",
    "aria-toggle-field-name": "WCAG 4.1.2",
    "aria-tooltip-name": "WCAG 4.1.2",
    "aria-treeitem-name": "WCAG 4.1.2",
    "aria-valid-attr": "WCAG 4.1.2",
    "aria-valid-attr-value": "WCAG 4.1.2",
    "aria-hidden-body": "WCAG 4.1.2",
    "audio-caption": "WCAG 1.2.1",
    "autocomplete-valid": "WCAG 1.3.5",
    "avoid-inline-spacing": "WCAG 1.4.12",
    "blink": "WCAG 2.2.2",
    "bypass": "WCAG 2.4.1",
    "css-orientation-lock": "WCAG 1.3.4",
    "definition-list": "WCAG 1.3.1",
    "dlitem": "WCAG 1.3.1",
    "duplicate-id": "WCAG 4.1.1",
    "duplicate-id-active": "WCAG 4.1.1",
    "duplicate-id-aria": "WCAG 4.1.2",
    "empty-heading": "WCAG 2.4.6",
    "empty-table-header": "WCAG 1.3.1",
    "focus-order-semantics": "WCAG 2.4.3",
    "form-field-multiple-labels": "WCAG 3.3.2",
    "frame-focusable-content": "WCAG 2.1.1",
    "frame-title": "WCAG 4.1.2",
    "html-lang-valid": "WCAG 3.1.1",
    "html-xml-lang-mismatch": "WCAG 3.1.1",
    "identical-links-same-purpose": "WCAG 2.4.9",
    "image-redundant-alt": "WCAG 1.1.1",
    "input-button-name": "WCAG 4.1.2",
    "input-image-alt": "WCAG 1.1.1",
    "label-content-name-mismatch": "WCAG 2.5.3",
    "label-title-only": "WCAG 3.3.2",
    "landmark-banner-is-top-level": "WCAG 1.3.1",
    "landmark-complementary-is-top-level": "WCAG 1.3.1",
    "landmark-contentinfo-is-top-level": "WCAG 1.3.1",
    "landmark-main-is-top-level": "WCAG 1.3.1",
    "landmark-no-duplicate-banner": "WCAG 1.3.1",
    "landmark-no-duplicate-contentinfo": "WCAG 1.3.1",
    "landmark-no-duplicate-main": "WCAG 1.3.1",
    "landmark-unique": "WCAG 1.3.1",
    "link-in-text-block": "WCAG 1.4.1",
    "list": "WCAG 1.3.1",
    "listitem": "WCAG 1.3.1",
    "marquee": "WCAG 2.2.2",
    "meta-refresh": "WCAG 2.2.1",
    "meta-viewport": "WCAG 1.4.4",
    "nested-interactive": "WCAG 4.1.2",
    "no-autoplay-audio": "WCAG 1.4.2",
    "object-alt": "WCAG 1.1.1",
    "p-as-heading": "WCAG 1.3.1",
    "page-has-heading-one": "WCAG 2.4.6",
    "role-img-alt": "WCAG 1.1.1",
    "scope-attr-valid": "WCAG 1.3.1",
    "scrollable-region-focusable": "WCAG 2.1.1",
    "select-name": "WCAG 4.1.2",
    "server-side-image-map": "WCAG 1.1.1",
    "skip-link": "WCAG 2.4.1",
    "summary-name": "WCAG 4.1.2",
    "svg-img-alt": "WCAG 1.1.1",
    "tabindex": "WCAG 2.4.3",
    "table-fake-caption": "WCAG 1.3.1",
    "target-size": "WCAG 2.5.8",
    "td-has-header": "WCAG 1.3.1",
    "td-headers-attr": "WCAG 1.3.1",
    "th-has-data-cells": "WCAG 1.3.1",
    "valid-lang": "WCAG 3.1.2",
    "video-caption": "WCAG 1.2.2",
}

# Fallback for rule ids that are not listed above (matched on the rule-id prefix / suffix).
WCAG_PATTERNS = [
    ("aria-", "WCAG 4.1.2"),
    ("landmark-", "WCAG 1.3.1"),
    ("duplicate-id", "WCAG 4.1.1"),
    ("table", "WCAG 1.3.1"),
    ("th-", "WCAG 1.3.1"),
    ("td-", "WCAG 1.3.1"),
    ("list", "WCAG 1.3.1"),
    ("heading", "WCAG 2.4.6"),
    ("frame", "WCAG 4.1.2"),
    ("html-", "WCAG 3.1.1"),
    ("label", "WCAG 3.3.2"),
    ("video-", "WCAG 1.2.2"),
    ("audio-", "WCAG 1.2.1"),
    ("color-", "WCAG 1.4.3"),
    ("focus", "WCAG 2.4.7"),
    ("skip", "WCAG 2.4.1"),
]
WCAG_SUFFIXES = [("-alt", "WCAG 1.1.1"), ("-name", "WCAG 4.1.2")]

# The original 12 rules, used only to generate demo data.
DEMO_RULES = [
    "color-contrast", "image-alt", "label", "button-name", "link-name", "aria-required-attr",
    "document-title", "html-has-lang", "landmark-one-main", "heading-order", "region", "aria-hidden-focus",
]

PRINCIPLES = {"1": "Perceivable", "2": "Operable", "3": "Understandable", "4": "Robust"}

RECOMMENDATIONS = {
    "image-alt": ("Image is missing alternative text.", "<img src='image.jpg' alt='Describe the image'>"),
    "color-contrast": (
        "Text/background contrast is too low.",
        "Use at least 4.5:1 contrast for normal text\nand 3:1 for large text (18pt+ or 14pt bold).",
    ),
    "button-name": ("Button has no accessible name.", "<button aria-label='Submit form'>Submit</button>"),
    "link-name": ("Link text is missing or not descriptive.", "<a href='/pricing'>View pricing plans</a>"),
    "label": (
        "Form input has no associated label.",
        "<label for='email'>Email</label>\n<input id='email' type='email'>",
    ),
    "document-title": ("Page has no <title>.", "<title>Descriptive Page Title | Brand</title>"),
    "html-has-lang": ("<html> element has no lang attribute.", "<html lang='en'>"),
    "landmark-one-main": ("Page has no <main> landmark.", "<main id='content'>...</main>"),
    "heading-order": (
        "Heading levels skip (e.g. h1 → h3).",
        "<h1>Page</h1>\n<h2>Section</h2>\n<h3>Sub-section</h3>",
    ),
    "aria-required-attr": (
        "ARIA role is missing a required attribute.",
        "<div role='checkbox' aria-checked='false' tabindex='0'></div>",
    ),
}


# ==========================================
# DATA LAYER
# ==========================================


def wcag_of(rule_id) -> str:
    """Rule id -> WCAG success criterion (explicit map first, then prefix/suffix patterns)."""
    rule = str(rule_id).strip().lower()
    if rule in WCAG_MAP:
        return WCAG_MAP[rule]
    for prefix, crit in WCAG_PATTERNS:
        if rule.startswith(prefix):
            return crit
    for suffix, crit in WCAG_SUFFIXES:
        if rule.endswith(suffix):
            return crit
    return "Other WCAG Rule"


def get_principle(wcag: str) -> str:
    """'WCAG 1.4.3' -> 'Perceivable' (first digit of the success criterion)."""
    if isinstance(wcag, str) and wcag.startswith("WCAG "):
        return PRINCIPLES.get(wcag[5:6], "Other")
    return "Other"


def demo_data() -> pd.DataFrame:
    """Sample data (repeated scans, slowly improving) so the app runs without a database."""
    rng = np.random.default_rng(42)
    names = ["shop", "careers", "support", "blog", "portal", "docs", "news", "events", "login", "pricing"]
    rules = DEMO_RULES
    rule_p = rng.dirichlet(np.linspace(4, 1, len(rules)))
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=14)
    rows = []
    for i, name in enumerate(names):
        base = 0.4 + i * 0.35  # each site has a different quality level
        for d, date in enumerate(dates):
            k = rng.poisson(base * 2.5 * (1.35 - 0.025 * d))  # findings fall over time
            for _ in range(k):
                rule = rng.choice(rules, p=rule_p)
                rows.append(
                    (f"https://{name}.example.com", rule,
                     rng.choice(IMPACT_ORDER, p=[0.12, 0.28, 0.40, 0.20]),
                     f"Sample finding for rule '{rule}'", date,
                     demo_ai_analysis(rule))
                )
    return pd.DataFrame(
        rows, columns=["page_url", "rule_id", "impact", "description", "scan_date", "ai_analysis"]
    )


def demo_ai_analysis(rule: str) -> str:
    """Sample AI analysis text for demo mode."""
    issue = RECOMMENDATIONS.get(rule, (f"Rule '{rule}' was violated.", None))[0]
    return (
        f"{issue} Likely impact: assistive-technology users may be blocked or misled. "
        f"Suggested action: fix in the shared template so every page is corrected at once."
    )


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean once, derive every column the views need (runs inside the cache)."""
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Table is missing required columns: {', '.join(sorted(missing))}")

    df = raw.dropna(subset=["page_url", "rule_id"]).copy()
    df["page_url"] = df["page_url"].astype(str)
    df["description"] = df["description"].fillna("").astype(str)
    if "ai_analysis" not in df.columns:  # optional column: keep the app working if it is absent
        df["ai_analysis"] = ""
    df["ai_analysis"] = df["ai_analysis"].fillna("").astype(str).str.strip()
    df["impact"] = df["impact"].astype(str).str.lower().str.strip()
    df.loc[~df["impact"].isin(IMPACT_ORDER), "impact"] = "minor"  # e.g. 'unknown'
    df["impact_rank"] = df["impact"].map({k: i for i, k in enumerate(IMPACT_ORDER)})
    df["is_critical"] = df["impact"].eq("critical")
    df["is_serious"] = df["impact"].eq("serious")
    df["wcag"] = df["rule_id"].map(wcag_of)
    df["principle"] = df["wcag"].map(get_principle)
    if "scan_date" in df.columns:
        df["scan_date"] = pd.to_datetime(df["scan_date"], errors="coerce").dt.normalize()
    return df.reset_index(drop=True)


@st.cache_resource
def get_engine():
    password = os.getenv("DB_PASSWORD", "Perficient2026")  # default for local dev; override in production
    if not password:
        raise RuntimeError("DB_PASSWORD environment variable is not set (or use DEMO_MODE=1).")
    url = URL.create(
        "postgresql+psycopg2",
        username=os.getenv("DB_USER", "postgres"),
        password=password,
        host=os.getenv("DB_HOST", "localhost"),
        database=os.getenv("DB_NAME", "Accessibility_Database"),
    )
    return create_engine(url, pool_pre_ping=True)


@st.cache_data(ttl=600, show_spinner="Loading accessibility data…")
def load_data(demo: bool) -> pd.DataFrame:
    raw = demo_data() if demo else pd.read_sql("SELECT * FROM accessibility_violations", get_engine())
    return prepare(raw)


def build_site_table(frame: pd.DataFrame) -> pd.DataFrame:
    t = (
        frame.groupby("page_url")
        .agg(
            Findings=("rule_id", "size"),
            Critical=("is_critical", "sum"),
            Serious=("is_serious", "sum"),
        )
        .reset_index()
    )
    t["Site"] = (
        t["page_url"].str.replace(r"^https?://", "", regex=True).str.rstrip("/").str.slice(0, 55)
    )
    return t


def rank_sites(table: pd.DataFrame, ascending: bool) -> pd.DataFrame:
    """Rank by critical issues first, then serious issues, then total findings."""
    return table.sort_values(["Critical", "Serious", "Findings"], ascending=ascending).reset_index(drop=True)


def build_wins(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-rule critical / serious impact, ranked so the most severe rules come first."""
    w = (
        frame.groupby("rule_id")
        .agg(
            Findings=("rule_id", "size"),
            Sites=("page_url", "nunique"),
            Critical=("is_critical", "sum"),
            Serious=("is_serious", "sum"),
        )
        .reset_index()
    )
    w["Critical + Serious"] = w["Critical"] + w["Serious"]
    w["WCAG"] = w["rule_id"].map(wcag_of).replace("Other WCAG Rule", "Other")
    return w.sort_values(["Critical", "Serious", "Findings"], ascending=False).reset_index(drop=True)


def ai_by_rule(frame: pd.DataFrame) -> pd.DataFrame:
    """Per rule: finding counts plus the most common non-empty ai_analysis text."""

    def top_text(s: pd.Series) -> str:
        s = s[s.str.len() > 0]
        return s.value_counts().index[0] if len(s) else ""

    t = (
        frame.groupby("rule_id")
        .agg(
            Findings=("rule_id", "size"),
            Critical=("is_critical", "sum"),
            Serious=("is_serious", "sum"),
            ai_analysis=("ai_analysis", top_text),
        )
        .reset_index()
        .sort_values(["Critical", "Serious", "Findings"], ascending=False)
        .reset_index(drop=True)
    )
    t["WCAG"] = t["rule_id"].map(wcag_of).replace("Other WCAG Rule", "Other")
    return t.rename(columns={"ai_analysis": "AI analysis"})


# ==========================================
# STYLING
# ==========================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html { font-size: 17px; }
.stApp, .stApp p, .stApp label, .stApp li, .stApp td, .stApp th,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}
.stApp {
    color: #e2e8f0;
    background:
        radial-gradient(1100px 600px at 8% -10%, rgba(99,102,241,.28), transparent 60%),
        radial-gradient(900px 500px at 98% 0%, rgba(6,182,212,.20), transparent 55%),
        radial-gradient(800px 500px at 50% 110%, rgba(236,72,153,.10), transparent 60%),
        #070b18;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.6rem; max-width: 1500px; }

h2, h3 { color: #f1f5f9; font-weight: 700; letter-spacing: -0.01em; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #0a0f1f 100%);
    border-right: 1px solid rgba(148,163,184,.15);
}
.brand { font-size: 1.5rem; font-weight: 800; color: #fff; margin-bottom: .2rem; }
.brand span { background: linear-gradient(90deg,#22d3ee,#a78bfa); -webkit-background-clip: text;
              -webkit-text-fill-color: transparent; }
.brand-sub { color: #94a3b8; font-size: .9rem; margin-bottom: 1rem; }

/* Hero */
.hero {
    padding: 28px 34px; border-radius: 22px; margin-bottom: 20px;
    background: linear-gradient(135deg, rgba(99,102,241,.38), rgba(6,182,212,.22));
    border: 1px solid rgba(255,255,255,.12);
    box-shadow: 0 24px 60px -24px rgba(99,102,241,.55);
}
.hero h1 {
    font-size: 2.5rem; font-weight: 800; margin: 0; padding: 0; line-height: 1.15;
    background: linear-gradient(90deg,#ffffff,#a5f3fc 70%); -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p { margin: 8px 0 0; color: #cbd5e1; font-size: 1.08rem; }
.chip {
    display: inline-block; padding: 3px 12px; border-radius: 999px; font-size: .82rem;
    font-weight: 700; letter-spacing: .04em; color: #fff; background: var(--accent, #6366f1);
}

/* KPI cards */
.kpi {
    position: relative; padding: 20px 22px 18px 26px; border-radius: 18px; overflow: hidden;
    background: rgba(255,255,255,.045); border: 1px solid rgba(148,163,184,.18);
    backdrop-filter: blur(8px); transition: transform .2s ease, box-shadow .2s ease; height: 100%;
}
.kpi:hover { transform: translateY(-4px); box-shadow: 0 16px 40px -16px var(--accent); }
.kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: var(--accent); }
.kpi-label { font-size: .82rem; text-transform: uppercase; letter-spacing: .09em; color: #94a3b8; font-weight: 600; }
.kpi-value { font-size: 2.35rem; font-weight: 800; color: #fff; line-height: 1.15; margin-top: 6px; }
.kpi-sub { font-size: .92rem; color: #94a3b8; margin-top: 2px; }

/* Insight cards */
.insight {
    padding: 18px 20px; border-radius: 16px; height: 100%;
    background: linear-gradient(160deg, rgba(255,255,255,.06), rgba(255,255,255,.02));
    border: 1px solid rgba(148,163,184,.18); border-top: 3px solid var(--accent);
}
.insight-title { font-weight: 700; font-size: 1.02rem; color: #f8fafc; margin-bottom: 6px; }
.insight-body { color: #cbd5e1; font-size: .98rem; line-height: 1.5; }
.insight-body b { color: #fff; }

/* Section headings */
.section { font-size: 1.5rem; font-weight: 700; color: #f8fafc; margin: 26px 0 2px; }
.section-sub { color: #94a3b8; margin-bottom: 10px; font-size: .98rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px; background: rgba(255,255,255,.04); padding: 6px; border-radius: 16px;
    border: 1px solid rgba(148,163,184,.12);
}
.stTabs [data-baseweb="tab"] {
    height: 48px; padding: 0 22px; border-radius: 12px; border: 1px solid transparent;
    transition: background .2s ease, box-shadow .2s ease, transform .2s ease;
}
.stTabs [data-baseweb="tab"]:hover { background: rgba(255,255,255,.07); transform: translateY(-1px); }
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 700; letter-spacing: .01em; }
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg,#6366f1 0%,#8b5cf6 45%,#06b6d4 100%);
    border: 1px solid rgba(255,255,255,.28);
    box-shadow: 0 10px 26px -8px rgba(99,102,241,.85), 0 0 0 1px rgba(6,182,212,.25),
                inset 0 -3px 0 rgba(255,255,255,.55);
}
.stTabs [aria-selected="true"] p { color: #fff; font-weight: 800; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* Buttons */
.stDownloadButton button, .stButton button {
    border-radius: 12px; font-weight: 600; border: 1px solid rgba(148,163,184,.3);
}
.stDownloadButton button:hover, .stButton button:hover { border-color: #22d3ee; color: #22d3ee; }

/* Print: every tab is expanded (JS adds .print-all), sidebar/tab bar hidden, full page height */
.print-all [role="tabpanel"] {
    display: block !important; visibility: visible !important; height: auto !important; opacity: 1 !important;
}
.print-all [role="tabpanel"]::before {
    content: attr(data-print-title); display: block; font-size: 1.7rem; font-weight: 800; color: #fff;
    margin: 6px 0 16px; padding-bottom: 8px; border-bottom: 2px solid #6366f1;
}
@media print {
    * { -webkit-print-color-adjust: exact !important; print-color-adjust: exact !important; }
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stToolbar"],
    header[data-testid="stHeader"], .stTabs [data-baseweb="tab-list"] { display: none !important; }
    html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
    section.main, .block-container {
        height: auto !important; overflow: visible !important; position: static !important;
        max-width: 100% !important;
    }
    .kpi, .insight, [data-testid="stVerticalBlockBorderWrapper"] { break-inside: avoid; }
    [role="tabpanel"] ~ [role="tabpanel"] { break-before: page; }
}
</style>
"""


PRINT_BUTTON_HTML = """
<style>
  body { margin: 0; background: transparent; }
  button {
    width: 100%; height: 40px; border-radius: 12px; cursor: pointer; color: #e2e8f0;
    font: 600 14px 'Inter','Segoe UI',sans-serif; background: rgba(255,255,255,.06);
    border: 1px solid rgba(148,163,184,.3);
  }
  button:hover { border-color: #22d3ee; color: #22d3ee; }
</style>
<button id="print-btn">🖨️ Print dashboard (all tabs)</button>
<script>
  document.getElementById("print-btn").addEventListener("click", function () {
    const p = window.parent, d = p.document;
    const tabs = d.querySelectorAll('button[role="tab"]');
    const panels = d.querySelectorAll('[role="tabpanel"]');
    tabs.forEach((t, i) => { if (panels[i]) panels[i].setAttribute("data-print-title", t.innerText.trim()); });
    d.body.classList.add("print-all");                 // expand every tab
    p.dispatchEvent(new Event("resize"));              // let charts re-measure
    const done = () => {
      d.body.classList.remove("print-all");
      p.dispatchEvent(new Event("resize"));
      p.removeEventListener("afterprint", done);
    };
    p.addEventListener("afterprint", done);
    setTimeout(() => p.print(), 1200);                 // wait for charts to redraw
  });
</script>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value))


def kpi(col, label, value, sub, color, icon):
    col.markdown(
        f'<div class="kpi" style="--accent:{color}">'
        f'<div class="kpi-label">{icon} {esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-sub">{esc(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def insight(col, icon, title, body_html, color):
    """body_html may contain <b> tags; callers must escape any data they put in it."""
    col.markdown(
        f'<div class="insight" style="--accent:{color}">'
        f'<div class="insight-title">{icon} {esc(title)}</div>'
        f'<div class="insight-body">{body_html}</div></div>',
        unsafe_allow_html=True,
    )


def section(title, sub=""):
    st.markdown(
        f'<div class="section">{esc(title)}</div>'
        + (f'<div class="section-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def style_fig(fig, height=380, top=20):
    grid = "rgba(148,163,184,.14)"
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=14, color="#e2e8f0"),
        margin=dict(l=8, r=8, t=top, b=8),
        height=height,
        legend=dict(orientation="h", y=1.1, x=0, title=None),
    )
    fig.update_xaxes(gridcolor=grid, zeroline=False)
    fig.update_yaxes(gridcolor=grid, zeroline=False)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displayModeBar": False})


def stacked_rules_fig(frame, top=10, height=380):
    """Top rules ranked by volume: stacked by severity, WCAG criterion in the label, total at the bar end."""
    ct = pd.crosstab(frame["rule_id"], frame["impact"]).reindex(columns=IMPACT_ORDER, fill_value=0)
    ct["Total"] = ct.sum(axis=1)
    ct = ct.nlargest(top, "Total").iloc[::-1]  # plotly draws the first category at the bottom
    labels = [
        f"{r} · {wcag_of(r).replace('WCAG ', '')}" if wcag_of(r) != "Other WCAG Rule" else r
        for r in ct.index
    ]
    fig = go.Figure()
    for imp in IMPACT_ORDER:
        fig.add_bar(
            name=imp, x=ct[imp], y=labels, orientation="h", marker_color=IMPACT_COLORS[imp],
            hovertemplate=f"%{{y}}<br>{imp}: %{{x:,}}<extra></extra>",
        )
    fig.add_trace(
        go.Scatter(
            x=ct["Total"], y=labels, mode="text", text=[f"{t:,}" for t in ct["Total"]],
            textposition="middle right", showlegend=False, hoverinfo="skip", cliponaxis=False,
            textfont=dict(color="#e2e8f0", size=13),
        )
    )
    fig.update_layout(barmode="stack", bargap=0.3)
    fig.update_xaxes(range=[0, float(ct["Total"].max()) * 1.15], title="Findings")
    fig.update_yaxes(title=None, categoryorder="array", categoryarray=labels)
    return style_fig(fig, height)


def short(label, n=60):
    label = str(label)
    return label if len(label) <= n else label[: n - 1] + "…"


# ==========================================
# MAIN
# ==========================================


def main():
    st.set_page_config(page_title="AI Accessibility Scanner", page_icon="♿", layout="wide")
    inject_css()

    demo = os.getenv("DEMO_MODE", "").lower() in {"1", "true", "yes"}

    try:
        df_all = load_data(demo)
    except Exception as e:
        st.error(f"Could not load data: {e}")
        st.info("Tip: set `DEMO_MODE=1` to preview the dashboard with sample data.")
        st.stop()

    has_dates = "scan_date" in df_all.columns and df_all["scan_date"].notna().any()

    # ---------------- Sidebar ----------------
    sb = st.sidebar
    sb.markdown('<div class="brand">♿ <span>Accessibility Scanner</span></div>', unsafe_allow_html=True)
    sb.markdown('<div class="brand-sub">AI-powered accessibility intelligence</div>', unsafe_allow_html=True)
    if demo:
        sb.warning("Demo mode: showing generated sample data.")

    sb.header("🎛️ Filters")
    sel_impact = sb.multiselect("Severity", IMPACT_ORDER, default=IMPACT_ORDER)
    principle_opts = [p for p in list(PRINCIPLES.values()) + ["Other"] if p in set(df_all["principle"])]
    sel_principle = sb.multiselect("WCAG principle", principle_opts, default=principle_opts)

    all_sites = sorted(df_all["page_url"].unique())

    def _select_all_sites():
        st.session_state["sel_sites"] = all_sites

    def _clear_sites():
        st.session_state["sel_sites"] = []

    sel_sites = sb.multiselect(
        "Websites", all_sites, key="sel_sites",
        placeholder="All websites (pick several)",
        help="Pick one or many sites. Leave empty to include every site.",
    )
    b1, b2 = sb.columns(2)
    b1.button("Select all", on_click=_select_all_sites, width="stretch")
    b2.button("Clear", on_click=_clear_sites, width="stretch")

    mask = df_all["impact"].isin(sel_impact) & df_all["principle"].isin(sel_principle)
    latest_only = False
    if sel_sites:
        mask &= df_all["page_url"].isin(sel_sites)

    if has_dates:
        dmin, dmax = df_all["scan_date"].min().date(), df_all["scan_date"].max().date()
        picked = sb.date_input("Scan date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
        if isinstance(picked, (tuple, list)) and len(picked) == 2 and tuple(picked) != (dmin, dmax):
            start, end = pd.Timestamp(picked[0]), pd.Timestamp(picked[1])
            mask &= (df_all["scan_date"] >= start) & (df_all["scan_date"] <= end)
        latest_only = sb.toggle(
            "Latest scan per site only", value=True,
            help="On: KPIs reflect each site's most recent scan. Off: all scans in the date range are combined.",
        )

    hist = df_all[mask]  # all scans, used for trends
    if latest_only:
        latest = hist.groupby("page_url")["scan_date"].transform("max")
        df = hist[(hist["scan_date"] == latest) | hist["scan_date"].isna()]
    else:
        df = hist

    sb.markdown("---")
    if sb.button("🔄 Refresh data", width="stretch"):
        load_data.clear()
        st.rerun()

    if df.empty:
        st.warning("No findings match the current filters. Adjust the filters in the sidebar.")
        st.stop()

    sb.caption(f"Showing **{len(df):,}** of {len(df_all):,} findings")
    sb.download_button(
        "📥 Download filtered data (CSV)",
        df.drop(columns=["impact_rank", "is_critical", "is_serious"]).to_csv(index=False),
        file_name="accessibility_findings.csv",
        mime="text/csv",
        width="stretch",
    )
    with sb:
        components.html(PRINT_BUTTON_HTML, height=52)

    # ---------------- Shared calculations (computed once) ----------------
    n = len(df)
    pages = df["page_url"].nunique()
    counts = df["impact"].value_counts().reindex(IMPACT_ORDER, fill_value=0)
    critical_count = int(counts["critical"])
    serious_count = int(counts["serious"])
    site_table = build_site_table(df)
    wins = build_wins(df)

    # WCAG summary data (same severity x WCAG cross-tab as the Risk Heatmap)
    heat = pd.crosstab(df["impact"], df["wcag"]).reindex(IMPACT_ORDER, fill_value=0)
    wcag_tbl = heat.T.rename(columns=str.title).rename_axis("WCAG Criterion")
    wcag_tbl["Total"] = wcag_tbl.sum(axis=1)
    wcag_tbl["Critical + Serious"] = wcag_tbl["Critical"] + wcag_tbl["Serious"]
    wcag_tbl = (
        wcag_tbl.reset_index()
        .sort_values(["Critical", "Serious", "Total"], ascending=False)
        .reset_index(drop=True)
    )
    criteria_affected = int((wcag_tbl["WCAG Criterion"] != "Other WCAG Rule").sum())

    # ---------------- Hero ----------------
    last_scan = f" · Last scan {df_all['scan_date'].max():%d %b %Y}" if has_dates else ""
    st.markdown(
        f'<div class="hero"><h1>AI-Powered Accessibility Scanner</h1>'
        f"<p>{pages:,} sites · {n:,} findings analysed{esc(last_scan)} · "
        f'<span class="chip" style="--accent:#ef4444">{critical_count:,} critical</span> '
        f'<span class="chip" style="--accent:#f97316">{serious_count:,} serious</span></p></div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📊 Executive Overview", "🌐 Site Analysis", "📋 WCAG & Compliance", "🧠 Remediation Assistant"]
    )

    # ==========================================
    # TAB 1 - EXECUTIVE OVERVIEW
    # ==========================================
    with tab1:
        c = st.columns(5)
        kpi(c[0], "Sites Monitored", f"{pages:,}", "unique URLs with findings", "#22d3ee", "🌐")
        kpi(c[1], "Total Findings", f"{n:,}", f"{n / pages:.1f} per site", "#8b5cf6", "🔍")
        kpi(c[2], "Critical Issues", f"{critical_count:,}", f"{critical_count / n:.1%} of findings", "#ef4444", "🚨")
        kpi(c[3], "Serious Issues", f"{serious_count:,}", f"{serious_count / n:.1%} of findings", "#f97316", "⚠️")
        kpi(c[4], "WCAG Criteria Affected", f"{criteria_affected:,}", "success criteria with findings", "#6366f1", "📘")

        # Key insights (merged with the former WCAG Summary)
        top_rule = df["rule_id"].value_counts()
        worst_site = rank_sites(site_table, ascending=False).iloc[0]
        cs_total = int(counts["critical"] + counts["serious"])
        top_crit = wcag_tbl.iloc[0]
        pr = df["principle"].value_counts()
        unmapped = int(wcag_tbl.loc[wcag_tbl["WCAG Criterion"] == "Other WCAG Rule", "Total"].sum())

        section("💡 Key Insights", "Computed from the current filter selection")
        i1, i2, i3, i4, i5 = st.columns(5)
        insight(i1, "📘", "Criteria affected",
                f"Findings map to <b>{criteria_affected}</b> WCAG success criteria"
                + (f", plus <b>{unmapped:,}</b> findings on rules without a WCAG mapping." if unmapped else "."),
                "#6366f1")
        insight(i2, "🚨", "Most severe criterion",
                (f"<b>{esc(top_crit['WCAG Criterion'])}</b> has the most critical (<b>{int(top_crit['Critical']):,}</b>) "
                 f"and serious (<b>{int(top_crit['Serious']):,}</b>) findings.") if cs_total
                else "No critical or serious findings in the current selection.", "#ef4444")
        insight(i3, "🧭", "Dominant WCAG principle",
                f"<b>{esc(pr.index[0])}</b> holds <b>{pr.iloc[0] / n:.0%}</b> of all findings "
                f"(<b>{pr.iloc[0]:,}</b>).", "#22d3ee")
        insight(i4, "⚠️", "Highest-risk site",
                f"<b>{esc(short(worst_site['Site'], 40))}</b> has <b>{int(worst_site['Critical']):,}</b> critical and "
                f"<b>{int(worst_site['Serious']):,}</b> serious issues.", "#f97316")
        insight(i5, "🔁", "Most common violation",
                f"<b>{esc(top_rule.index[0])}</b> appears <b>{top_rule.iloc[0]:,}</b> times "
                f"({top_rule.iloc[0] / n:.0%} of all findings).", "#8b5cf6")

        st.write("")
        g1, g2 = st.columns([1, 1.4])
        with g1:
            with st.container(border=True):
                section("Severity Mix", "Share of findings")
                pie = counts[counts > 0].reset_index()
                pie.columns = ["Severity", "Count"]
                fig = px.pie(
                    pie, names="Severity", values="Count", hole=0.62,
                    color="Severity", color_discrete_map=IMPACT_COLORS,
                    category_orders={"Severity": IMPACT_ORDER},
                )
                fig.update_traces(
                    textinfo="percent",
                    textposition="outside",          # labels sit outside the ring, so the thin "minor" slice no longer collides
                    textfont=dict(size=13),
                    sort=False,
                    direction="clockwise",
                    marker=dict(line=dict(color="#0b1020", width=3)),
                    automargin=True,                 # lets plotly reserve room for outside labels
                )
                fig.add_annotation(
                    text=f"<b>{n:,}</b><br>findings", showarrow=False,
                    font=dict(size=18, color="#fff"),
                )
                fig = style_fig(fig, 340)
                fig.update_layout(
                    legend=dict(
                        orientation="h",
                        yanchor="top", y=-0.08,      # below the chart instead of over it
                        xanchor="center", x=0.5,
                        font=dict(size=12),
                        title_text="",
                    ),
                    margin=dict(t=20, b=60, l=20, r=20),
                )
                show(fig)
        with g2:
            with st.container(border=True):
                section("Top Violations", "Most frequent rules, by severity (WCAG criterion in label)")
                show(stacked_rules_fig(df, 8, 340))

        # Trend
        dated = hist.dropna(subset=["scan_date"]) if has_dates else hist.iloc[0:0]
        if dated["scan_date"].nunique() > 1:
            section("📈 Severity Trend", "How findings evolve across scans, by severity")
            with st.container(border=True):
                trend = dated.groupby(["scan_date", "impact"]).size().reset_index(name="Findings")
                fig = px.area(
                    trend, x="scan_date", y="Findings", color="impact",
                    color_discrete_map=IMPACT_COLORS, category_orders={"impact": IMPACT_ORDER},
                )
                fig.update_xaxes(title=None)
                show(style_fig(fig, 520))

        # Site leaderboards
        section("🏁 Site Leaderboard", "Ranked by critical issues first, then serious issues")
        l, r = st.columns(2)
        with l:
            with st.container(border=True):
                st.markdown("**🚨 Highest-risk websites**")
                risk = rank_sites(site_table, ascending=False).head(10)
                risk_long = risk.melt(
                    id_vars=["Site", "Findings"], value_vars=["Critical", "Serious"],
                    var_name="Severity", value_name="Issues",
                )
                risk_long["Label"] = risk_long["Issues"].astype(str).where(risk_long["Issues"] > 0, "")
                fig = px.bar(
                    risk_long, x="Issues", y="Site", color="Severity", orientation="h", text="Label",
                    color_discrete_map={"Critical": IMPACT_COLORS["critical"], "Serious": IMPACT_COLORS["serious"]},
                    category_orders={"Severity": ["Critical", "Serious"], "Site": risk["Site"].tolist()},
                    hover_data={"Findings": True, "Label": False},
                    labels={"Issues": "Critical + serious issues"},
                )
                # plotly draws the first category at the bottom, so reverse the list to put the highest risk on top
                fig.update_yaxes(categoryorder="array", categoryarray=risk["Site"].tolist()[::-1], title=None)
                show(style_fig(fig, 400))
        with r:
            with st.container(border=True):
                st.markdown("**🏆 Best-performing websites**")
                best = rank_sites(site_table, ascending=True).head(10)
                best.insert(0, "Rank", range(1, len(best) + 1))
                st.dataframe(
                    best[["Rank", "Site", "Findings", "Critical", "Serious"]],
                    width="stretch", hide_index=True, height=400,
                )
                st.caption("Ranked by fewest critical issues, then fewest serious issues.")

    # ==========================================
    # TAB 2 - SITE ANALYSIS
    # ==========================================
    with tab2:
        section("🌐 Site Analysis", "Pick a website to drill into its findings")
        site_list = rank_sites(site_table, ascending=False)["page_url"].tolist()
        selected_site = st.selectbox("Select website (highest risk first)", site_list)

        site_df = df[df["page_url"] == selected_site]
        site_counts = site_df["impact"].value_counts().reindex(IMPACT_ORDER, fill_value=0)
        site_critical = int(site_counts["critical"])

        c = st.columns(5)
        kpi(c[0], "Total Findings", f"{len(site_df):,}", f"across {site_df['rule_id'].nunique()} rules", "#8b5cf6", "🔍")
        kpi(c[1], "Critical", f"{site_critical:,}", "Fix immediately", IMPACT_COLORS["critical"], "🚨")
        kpi(c[2], "Serious", f"{int(site_counts['serious']):,}", "Fix next", IMPACT_COLORS["serious"], "⚠️")
        kpi(c[3], "Moderate", f"{int(site_counts['moderate']):,}", "Plan in backlog", IMPACT_COLORS["moderate"], "🟡")
        kpi(c[4], "Minor", f"{int(site_counts['minor']):,}", "Polish", IMPACT_COLORS["minor"], "🟢")

        st.write("")
        with st.container(border=True):
            section("Most Common Issues", "Severity → rule breakdown (ring size = findings). Click a segment to zoom in.")
            m1, m2 = st.columns([1.25, 1])
            with m1:
                sun = site_df.groupby(["impact", "rule_id"]).size().reset_index(name="Findings")
                sun["impact"] = pd.Categorical(sun["impact"], categories=IMPACT_ORDER, ordered=True)
                sun = sun.sort_values(["impact", "Findings"], ascending=[True, False])
                fig = px.sunburst(
                    sun, path=["impact", "rule_id"], values="Findings", color="impact",
                    color_discrete_map=IMPACT_COLORS,
                )
                fig.update_traces(
                    sort=False,
                    marker=dict(line=dict(color="#0b1020", width=2)),
                    insidetextorientation="radial",
                    hovertemplate="<b>%{label}</b><br>%{value:,} findings<extra></extra>",
                )
                show(style_fig(fig, 460, top=10))
            with m2:
                top_issues = (
                    site_df.groupby("rule_id").size().reset_index(name="Findings")
                    .sort_values("Findings", ascending=False).head(10)
                )
                top_issues.insert(1, "WCAG", top_issues["rule_id"].map(wcag_of))
                top_issues.insert(0, "#", range(1, len(top_issues) + 1))
                st.markdown("**Top 10 rules by volume**")
                st.dataframe(
                    top_issues, width="stretch", hide_index=True, height=400,
                    column_config={
                        "Findings": st.column_config.ProgressColumn(
                            "Findings", min_value=0, max_value=int(top_issues["Findings"].max()), format="%d"
                        )
                    },
                )

        site_rules = (
            site_df.groupby("rule_id")
            .agg(Findings=("rule_id", "size"), Critical=("is_critical", "sum"), Serious=("is_serious", "sum"))
            .sort_values(["Critical", "Serious", "Findings"], ascending=False)
        )
        top_site_rule = site_rules.index[0]
        priority, p_color = (
            ("HIGH", "#ef4444") if site_critical > 10 else ("MEDIUM", "#f59e0b") if site_critical > 0 else ("LOW", "#22c55e")
        )

        section("🤖 AI Executive Summary")
        s1, s2 = st.columns([1, 2])
        insight(s1, "🎯", "Priority level",
                f'<span class="chip" style="--accent:{p_color}">{priority}</span><br><br>'
                f"<b>{len(site_df):,}</b> findings · <b>{site_critical:,}</b> critical", p_color)
        insight(s2, "🧭", "Recommendation",
                f"Start with <b>{esc(top_site_rule)}</b>: it accounts for "
                f"<b>{int(site_rules.iloc[0]['Findings']):,}</b> findings on this site "
                f"(<b>{int(site_rules.iloc[0]['Critical']):,}</b> critical, "
                f"<b>{int(site_rules.iloc[0]['Serious']):,}</b> serious). "
                f"Resolve critical and serious violations first, then work through frequently repeated issues.",
                "#6366f1")

        section("🧾 AI Analysis by Rule", "Most common ai_analysis text recorded for each rule on this site")
        ai_tbl = ai_by_rule(site_df)
        st.dataframe(
            ai_tbl[["rule_id", "WCAG", "Findings", "Critical", "Serious", "AI analysis"]],
            width="stretch", hide_index=True, height=320,
            column_config={"AI analysis": st.column_config.TextColumn("AI analysis", width="large")},
        )
        if not (ai_tbl["AI analysis"].str.len() > 0).any():
            st.caption("No ai_analysis text is recorded for this site.")

        section("Detailed Findings")
        cols = ["rule_id", "wcag", "impact", "description", "ai_analysis"] + (["scan_date"] if has_dates else [])
        site_view = site_df.sort_values("impact_rank")[cols]
        st.dataframe(site_view, width="stretch", hide_index=True, height=360)
        st.download_button(
            "📥 Download site findings (CSV)", site_view.to_csv(index=False),
            file_name="site_findings.csv", mime="text/csv",
        )

    # ==========================================
    # TAB 3 - WCAG & COMPLIANCE
    # ==========================================
    with tab3:
        section("📋 WCAG Compliance", "Findings mapped to the four WCAG principles (POUR)")

        p1, p2 = st.columns([1, 1.3])
        with p1:
            with st.container(border=True):
                st.markdown("**Principle radar**")
                pc = df["principle"].value_counts().reindex(list(PRINCIPLES.values()) + ["Other"], fill_value=0)
                pc = pc[(pc > 0) | pc.index.isin(PRINCIPLES.values())]
                fig = px.line_polar(r=pc.values, theta=pc.index, line_close=True)
                fig.update_traces(fill="toself", line_color="#22d3ee", fillcolor="rgba(34,211,238,.28)")
                fig.update_layout(
                    polar=dict(
                        bgcolor="rgba(0,0,0,0)",
                        radialaxis=dict(gridcolor="rgba(148,163,184,.25)"),
                        angularaxis=dict(gridcolor="rgba(148,163,184,.25)"),
                    )
                )
                show(style_fig(fig, 400, top=30))
        with p2:
            with st.container(border=True):
                st.markdown("**Where the findings live** (principle → criterion → rule)")
                tm = (
                    df.groupby(["principle", "wcag", "rule_id"])
                    .agg(Findings=("rule_id", "size"), Crit=("is_critical", "sum"), Ser=("is_serious", "sum"))
                    .reset_index()
                )
                tm["Critical + Serious"] = tm["Crit"] + tm["Ser"]
                fig = px.treemap(
                    tm, path=[px.Constant("All findings"), "principle", "wcag", "rule_id"],
                    values="Findings", color="Critical + Serious",
                    color_continuous_scale=["#1e3a8a", "#06b6d4", "#a855f7", "#ec4899"],
                )
                fig.update_traces(marker=dict(line=dict(color="#0b1020", width=2)))
                show(style_fig(fig, 400, top=10))

        section("🔥 Risk Heatmap", "Severity × WCAG criterion")
        with st.container(border=True):
            ct = pd.crosstab(df["impact"], df["wcag"]).reindex(IMPACT_ORDER, fill_value=0)
            fig = px.imshow(
                ct, text_auto=True, aspect="auto",
                color_continuous_scale=["#0f172a", "#7f1d1d", "#ef4444", "#fecaca"],
            )
            fig.update_xaxes(title=None)
            fig.update_yaxes(title=None)
            show(style_fig(fig, 320, top=10))

        section("WCAG Detailed Findings")
        wcag_summary = (
            df.groupby("wcag").size().reset_index(name="Violations").sort_values("Violations", ascending=False)
        )
        w1, w2 = st.columns([1, 2])
        with w1:
            st.markdown("**Violations by criterion**")
            st.dataframe(
                wcag_summary, width="stretch", hide_index=True, height=360,
                column_config={
                    "Violations": st.column_config.ProgressColumn(
                        "Violations", min_value=0, max_value=int(wcag_summary["Violations"].max()), format="%d"
                    )
                },
            )
        with w2:
            selected_wcag = st.selectbox("Filter by WCAG criterion", ["All"] + sorted(df["wcag"].unique()))
            wcag_filtered = df if selected_wcag == "All" else df[df["wcag"] == selected_wcag]
            export_cols = ["page_url", "rule_id", "wcag", "impact", "description"] + (["scan_date"] if has_dates else [])
            st.dataframe(wcag_filtered[export_cols], width="stretch", hide_index=True, height=300)
            st.download_button(
                "📥 Download WCAG compliance report (CSV)", wcag_filtered[export_cols].to_csv(index=False),
                file_name="wcag_compliance_report.csv", mime="text/csv",
            )

    # ==========================================
    # TAB 4 - REMEDIATION ASSISTANT
    # ==========================================
    with tab4:
        section("🧠 Remediation Assistant", "Fix the rules with the most critical and serious findings first")

        left, right = st.columns([1.2, 1])
        with left:
            with st.container(border=True):
                st.markdown("**🛠️ Fix-first roadmap** (ranked by critical, then serious)")
                roadmap = wins.head(10)[["rule_id", "WCAG", "Findings", "Sites", "Critical", "Serious", "Critical + Serious"]]
                st.dataframe(
                    roadmap, width="stretch", hide_index=True, height=400,
                    column_config={
                        "Critical + Serious": st.column_config.ProgressColumn(
                            "Critical + Serious", min_value=0,
                            max_value=int(max(roadmap["Critical + Serious"].max(), 1)), format="%d",
                        )
                    },
                )
                st.caption("Resolving a rule clears every critical and serious finding listed for it.")
        with right:
            with st.container(border=True):
                st.markdown("**Critical & serious findings per rule**")
                gain = wins.head(8)
                gain_long = gain.melt(
                    id_vars=["rule_id"], value_vars=["Critical", "Serious"],
                    var_name="Severity", value_name="Issues",
                )
                fig = px.bar(
                    gain_long, x="Issues", y="rule_id", color="Severity", orientation="h",
                    color_discrete_map={"Critical": IMPACT_COLORS["critical"], "Serious": IMPACT_COLORS["serious"]},
                    category_orders={"Severity": ["Critical", "Serious"], "rule_id": gain["rule_id"].tolist()},
                )
                fig.update_yaxes(autorange="reversed", title=None)
                show(style_fig(fig, 400))

        section("Fix guide")
        selected_rule = st.selectbox("Select violation", wins["rule_id"].tolist())
        row = wins[wins["rule_id"] == selected_rule].iloc[0]
        issue, fix = RECOMMENDATIONS.get(selected_rule, ("No built-in guidance for this rule.", None))

        f1, f2, f3 = st.columns(3)
        kpi(f1, "Findings", f"{int(row['Findings']):,}", f"across {int(row['Sites'])} sites", "#8b5cf6", "🔍")
        kpi(f2, "WCAG", row["WCAG"], f"{int(row['Critical']):,} critical", "#f97316", "📘")
        kpi(f3, "Critical + Serious", f"{int(row['Critical + Serious']):,}", "fix these first", "#ef4444", "🚨")

        st.write("")
        st.markdown(f"**Issue:** {issue}")
        if fix:
            st.markdown("**Suggested fix:**")
            st.code(fix, language="html" if fix.lstrip().startswith("<") else None)
        else:
            st.markdown(
                f"See the [axe-core rule documentation]"
                f"(https://dequeuniversity.com/rules/axe/html/{selected_rule}) for remediation guidance."
            )

        st.markdown("**🤖 AI analysis for this rule:**")
        rule_ai = df[(df["rule_id"] == selected_rule) & (df["ai_analysis"].str.len() > 0)]
        if rule_ai.empty:
            st.info("No AI analysis is recorded for this rule.")
        else:
            ai_counts = (
                rule_ai.groupby("ai_analysis")
                .agg(Findings=("rule_id", "size"), Pages=("page_url", "nunique"))
                .reset_index()
                .sort_values("Findings", ascending=False)
                .reset_index(drop=True)
            )
            st.info(ai_counts.iloc[0]["ai_analysis"])
            if len(ai_counts) > 1:
                with st.expander(f"All {len(ai_counts)} distinct AI analyses for this rule"):
                    st.dataframe(
                        ai_counts.rename(columns={"ai_analysis": "AI analysis"}),
                        width="stretch", hide_index=True,
                        column_config={"AI analysis": st.column_config.TextColumn("AI analysis", width="large")},
                    )

        affected = (
            df[df["rule_id"] == selected_rule]["page_url"].value_counts().head(5).reset_index()
        )
        affected.columns = ["Most affected pages", "Findings"]
        st.dataframe(affected, width="stretch", hide_index=True)

    st.caption("Issues are categorised by WCAG criterion and severity (critical · serious · moderate · minor).")


main()
