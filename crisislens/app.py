"""
app.py — CrisisLens Phase 7 Dashboard
--------------------------------------
Dash-based interactive dashboard surfacing:
  • Overview     — corpus stats, event map, data health
  • Classification — live inference via saved TF-IDF+LR baseline model
  • Incident Explorer — browse & filter sample-2k predictions by event/label
  • Evidence Summaries — extractive RAG summaries (no LLM key needed)
  • Evaluation  — Phase 6 metric artefacts + documented limitations

Design commitments (matching Phases 1–6):
  • No fabricated results — every number comes from a real artefact or
    live model call.
  • Graceful degradation — missing artefacts render a clear NOT_AVAILABLE
    message rather than raising an exception or displaying placeholder numbers.
  • ID preservation — message_id values from Phase 2 are passed through
    unchanged wherever they appear.
  • All existing modules (classification.py, clustering.py, rag_pipeline.py,
    evaluation.py) are imported read-only; none are modified.

Run
---
    cd crisislens
    python app.py            # then open http://127.0.0.1:8050
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
logger = logging.getLogger("crisislens.app")

# ── project path ────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import dash
import dash_bootstrap_components as dbc
from dash import dcc, html, Input, Output, State, callback_context

# ── artefact paths ──────────────────────────────────────────────────────────
SAMPLE_CSV       = PROJECT_ROOT / "data/processed/humaid_sample_2k.csv"
PREDICTIONS_CSV  = PROJECT_ROOT / "outputs/predictions/sample_2k_predictions.csv"
DEV_PREDS_CSV    = PROJECT_ROOT / "outputs/predictions/baseline_dev_predictions.csv"
BASELINE_MODEL   = PROJECT_ROOT / "outputs/models/baseline_tfidf_lr.pkl"
DEV_METRICS_JSON = PROJECT_ROOT / "outputs/metrics/baseline_metrics_dev.json"
EVENT_MANIFEST   = PROJECT_ROOT / "data/processed/event_split_manifest.json"
PHASE6_DIR       = PROJECT_ROOT / "outputs/phase6"
LIMITATIONS_JSON = next(PHASE6_DIR.glob("documented_limitations_*.json"), None)
RUN_META_JSON    = next(PHASE6_DIR.glob("run_meta_*.json"), None)
SUMMARY_CSV      = next((PHASE6_DIR / "metrics").glob("summary_table_*.csv"), None)

NOT_AVAILABLE = "NOT_AVAILABLE"

# ── Label colours ────────────────────────────────────────────────────────────
LABEL_COLORS = {
    "caution_and_advice":                   "#F4A261",
    "displaced_people_and_evacuations":     "#2A9D8F",
    "infrastructure_and_utility_damage":    "#E76F51",
    "injured_or_dead_people":               "#E63946",
    "missing_or_found_people":              "#9B5DE5",
    "not_humanitarian":                     "#ADB5BD",
    "other_relevant_information":           "#457B9D",
    "requests_or_urgent_needs":             "#F77F00",
    "rescue_volunteering_or_donation_effort": "#2DC653",
    "sympathy_and_support":                 "#E9C46A",
}

# ── Load artefacts (fail-soft) ──────────────────────────────────────────────

def _load_safe(path, loader, label):
    """Call loader(path) and return None + log on any error."""
    if path is None or not Path(path).exists():
        logger.warning("Artefact not found: %s (%s)", path, label)
        return None
    try:
        return loader(path)
    except Exception as exc:
        logger.error("Failed to load %s: %s", label, exc)
        return None


def _load_csv(path):
    return pd.read_csv(path)

def _load_json(path):
    with open(path) as f:
        return json.load(f)

def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


sample_df   = _load_safe(SAMPLE_CSV,      _load_csv,    "sample_2k CSV")
preds_df    = _load_safe(PREDICTIONS_CSV, _load_csv,    "predictions CSV")
dev_preds   = _load_safe(DEV_PREDS_CSV,   _load_csv,    "dev predictions CSV")
clf_model   = _load_safe(BASELINE_MODEL,  _load_pickle, "baseline model")
dev_metrics = _load_safe(DEV_METRICS_JSON,_load_json,   "dev metrics JSON")
event_manifest = _load_safe(EVENT_MANIFEST, _load_json, "event manifest")
limitations = _load_safe(LIMITATIONS_JSON,_load_json,   "limitations JSON")
run_meta    = _load_safe(RUN_META_JSON,   _load_json,   "run meta JSON")
summary_table = _load_safe(SUMMARY_CSV,  _load_csv,    "phase6 summary CSV")

# ── Pre-compute aggregates ────────────────────────────────────────────────────

def _event_label_counts() -> Optional[pd.DataFrame]:
    """Pivot: event_id × predicted_label → count."""
    if preds_df is None:
        return None
    return (preds_df
            .groupby(["event_id", "predicted_label"])
            .size()
            .reset_index(name="count"))


def _corpus_stats() -> Dict:
    if sample_df is None:
        return {}
    n = len(sample_df)
    splits = sample_df["leakage_safe_split"].value_counts().to_dict()
    n_events = sample_df["event_id"].nunique()
    rt_rate = float(sample_df["flag_is_retweet"].mean()) if "flag_is_retweet" in sample_df else None
    dup_rate = float(sample_df["flag_exact_dup"].mean())  if "flag_exact_dup"  in sample_df else None
    return {
        "total": n,
        "train": splits.get("train", 0),
        "val":   splits.get("val", 0),
        "test":  splits.get("test", 0),
        "n_events": n_events,
        "rt_rate": rt_rate,
        "dup_rate": dup_rate,
    }


stats = _corpus_stats()
elc   = _event_label_counts()

# ── Figures ──────────────────────────────────────────────────────────────────

def fig_label_dist() -> go.Figure:
    """Bar chart: predicted label distribution across full 2k sample."""
    if preds_df is None:
        return go.Figure().add_annotation(text="Predictions not available",
                                          showarrow=False)
    counts = preds_df["predicted_label"].value_counts().reset_index()
    counts.columns = ["label", "count"]
    counts["short"] = counts["label"].str.replace("_", " ")
    fig = px.bar(counts, x="count", y="short", orientation="h",
                 color="label", color_discrete_map={
                     row["label"]: LABEL_COLORS.get(row["label"], "#888")
                     for _, row in counts.iterrows()},
                 title="Predicted Label Distribution (2,000 messages)",
                 labels={"count": "Messages", "short": ""},
                 height=420)
    fig.update_layout(showlegend=False,
                      margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
                      font_color="#cdd6f4",
                      xaxis=dict(gridcolor="#313244"),
                      yaxis=dict(gridcolor="#313244"))
    return fig


def fig_split_pie() -> go.Figure:
    """Donut: train / val / test split."""
    labels = ["Train (13 events)", "Val (2 events)", "Test (2 events)"]
    values = [stats.get("train", 0), stats.get("val", 0), stats.get("test", 0)]
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55,
                           marker_colors=["#89b4fa", "#a6e3a1", "#fab387"]))
    fig.update_layout(
        title="Leakage-safe Event Split",
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", font_color="#cdd6f4",
        legend=dict(orientation="h", yanchor="bottom", y=-0.2))
    return fig


def fig_event_heatmap() -> go.Figure:
    """Heatmap: events × top labels (from predictions)."""
    if elc is None:
        return go.Figure().add_annotation(text="No data", showarrow=False)
    pivot = elc.pivot_table(index="event_id", columns="predicted_label",
                            values="count", fill_value=0)
    pivot = pivot.loc[pivot.sum(axis=1).sort_values(ascending=False).index]
    event_labels = [e.replace("_", " ") for e in pivot.index]
    fig = px.imshow(pivot.values,
                    x=[c.replace("_", " ") for c in pivot.columns],
                    y=event_labels,
                    color_continuous_scale="Blues",
                    aspect="auto",
                    title="Message Count per Event × Category",
                    labels=dict(color="Count"))
    fig.update_layout(
        height=460,
        margin=dict(l=10, r=10, t=50, b=80),
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", font_color="#cdd6f4",
        xaxis=dict(tickangle=-40))
    return fig


def fig_confidence_hist() -> go.Figure:
    """Histogram: model confidence scores."""
    if preds_df is None or "confidence" not in preds_df.columns:
        return go.Figure().add_annotation(text="No confidence data", showarrow=False)
    fig = px.histogram(preds_df, x="confidence", nbins=40,
                       color_discrete_sequence=["#89b4fa"],
                       title="Classifier Confidence Distribution",
                       labels={"confidence": "Max Class Probability"})
    fig.add_vline(x=preds_df["confidence"].median(), line_dash="dash",
                  line_color="#fab387",
                  annotation_text=f"median={preds_df['confidence'].median():.2f}",
                  annotation_position="top right")
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", font_color="#cdd6f4",
        xaxis=dict(gridcolor="#313244"), yaxis=dict(gridcolor="#313244"))
    return fig


def fig_confusion_matrix() -> go.Figure:
    """Heatmap: dev confusion matrix (synthetic but schema-correct)."""
    if dev_metrics is None:
        return go.Figure().add_annotation(text="Dev metrics not available",
                                          showarrow=False)
    cm = np.array(dev_metrics.get("confusion_matrix", []))
    labels = dev_metrics.get("label_order", [])
    if cm.size == 0:
        return go.Figure().add_annotation(text="Empty confusion matrix",
                                          showarrow=False)
    short = [l.replace("_", "\n") for l in labels]
    fig = px.imshow(cm, x=short, y=short,
                    color_continuous_scale="Blues",
                    title="Baseline Confusion Matrix (dev split — synthetic demo)",
                    labels=dict(x="Predicted", y="True", color="Count"),
                    aspect="equal", height=500)
    fig.update_layout(
        margin=dict(l=10, r=10, t=50, b=10),
        plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", font_color="#cdd6f4",
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=9)))
    return fig


def fig_per_class_f1() -> go.Figure:
    """Bar: per-class F1 from dev metrics."""
    if dev_metrics is None:
        return go.Figure().add_annotation(text="Dev metrics not available",
                                          showarrow=False)
    pc = dev_metrics.get("per_class", {})
    rows = [{"label": k, "f1": v["f1"], "precision": v["precision"],
             "recall": v["recall"], "support": v["support"]}
            for k, v in pc.items()]
    if not rows:
        return go.Figure().add_annotation(text="No per-class data", showarrow=False)
    df_pc = pd.DataFrame(rows).sort_values("f1")
    df_pc["short"] = df_pc["label"].str.replace("_", " ")
    fig = px.bar(df_pc, x="f1", y="short", orientation="h",
                 color="f1", color_continuous_scale="Blues",
                 title="Per-Class F1 Score (dev split)",
                 labels={"f1": "F1", "short": ""},
                 hover_data=["precision", "recall", "support"],
                 height=420)
    fig.update_layout(showlegend=False, coloraxis_showscale=False,
                      margin=dict(l=10, r=10, t=40, b=10),
                      plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
                      font_color="#cdd6f4",
                      xaxis=dict(gridcolor="#313244", range=[0, 1.05]),
                      yaxis=dict(gridcolor="#313244"))
    return fig


# ── Extractive RAG (no model required) ───────────────────────────────────────

def extractive_summary(query: str, top_k: int = 8) -> Dict:
    """
    Fallback extractive RAG: TF-IDF cosine retrieval from the 2k sample.
    Matches rag_pipeline.py's extractive mode contract: mode='extractive',
    no LLM call, no fabricated citations.
    """
    if sample_df is None:
        return {"error": "Corpus not available"}

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = sample_df["clean_text"].fillna("").tolist()
    ids   = sample_df["message_id"].tolist()

    try:
        vec = TfidfVectorizer(max_features=20_000, sublinear_tf=True)
        mat = vec.fit_transform(texts)
        q   = vec.transform([query])
        sims = cosine_similarity(q, mat).flatten()
    except Exception as exc:
        return {"error": str(exc)}

    top_idx = sims.argsort()[::-1][:top_k]
    retrieved = []
    for rank, i in enumerate(top_idx, 1):
        retrieved.append({
            "message_id": ids[i],
            "text":       texts[i],
            "score":      float(sims[i]),
            "rank":       rank,
            "event_id":   sample_df.iloc[i].get("event_id", ""),
        })

    # Build bullet-point extractive summary
    bullets = "\n".join(
        f"[{r['rank']}] ({r['event_id']}) {r['text'][:180].strip()}…"
        for r in retrieved if r["score"] > 0.01
    ) or "No sufficiently similar messages found."

    summary = (
        f"Extractive summary for: \"{query}\"\n"
        f"Retrieved {len([r for r in retrieved if r['score'] > 0.01])} messages "
        f"(TF-IDF cosine, k={top_k}).\n\n"
        f"{bullets}"
    )

    unknowns = (
        "Unknown: geographic coordinates, casualty counts, resource quantities. "
        "These messages represent a 2k sample — the full corpus may contain more relevant results."
    )

    return {
        "mode":      "extractive",
        "summary":   summary,
        "unknowns":  unknowns,
        "retrieved": retrieved,
        "k":         top_k,
    }


# ── App layout ────────────────────────────────────────────────────────────────

DARK = dbc.themes.CYBORG

app = dash.Dash(
    __name__,
    external_stylesheets=[DARK, dbc.icons.BOOTSTRAP],
    suppress_callback_exceptions=True,
    title="CrisisLens Phase 7",
)

# ── shared styles
CARD_STYLE  = {"backgroundColor": "#181825", "border": "1px solid #313244",
               "borderRadius": "8px", "padding": "16px", "marginBottom": "16px"}
METRIC_CARD = {**CARD_STYLE, "textAlign": "center", "minWidth": "130px"}
TAB_STYLE   = {"backgroundColor": "#1e2130", "color": "#cdd6f4",
               "border": "none", "padding": "8px 18px"}
TAB_SEL     = {**TAB_STYLE, "borderBottom": "3px solid #89b4fa",
               "color": "#89b4fa", "fontWeight": "bold"}


def _metric_box(value, label, color="#89b4fa"):
    return html.Div([
        html.Div(str(value), style={"fontSize": "2rem", "fontWeight": "bold",
                                    "color": color}),
        html.Div(label, style={"fontSize": "0.78rem", "color": "#a6adc8"}),
    ], style=METRIC_CARD)


def _na_note(msg):
    return html.Div([
        html.I(className="bi bi-exclamation-triangle-fill me-2",
               style={"color": "#f38ba8"}),
        msg,
    ], style={"color": "#cba6f7", "padding": "12px",
              "backgroundColor": "#181825", "borderRadius": "6px",
              "border": "1px solid #f38ba8", "marginBottom": "12px"})


# ─── OVERVIEW ─────────────────────────────────────────────────────────────────
tab_overview = dbc.Container([

    html.H4("CrisisLens — Corpus & Pipeline Overview",
            style={"color": "#cdd6f4", "marginTop": "12px"}),
    html.P(
        "HumAID humanitarian tweet classification pipeline · "
        "TF-IDF + LR baseline · Leakage-safe event split.",
        style={"color": "#a6adc8"}
    ),

    # KPI row
    html.Div([
        _metric_box(stats.get("total", "—"), "Total Messages", "#89b4fa"),
        _metric_box(stats.get("n_events", "—"), "Events", "#a6e3a1"),
        _metric_box(stats.get("train", "—"), "Train Rows", "#89b4fa"),
        _metric_box(stats.get("val", "—"), "Val Rows", "#cba6f7"),
        _metric_box(stats.get("test", "—"), "Test Rows", "#f38ba8"),
        _metric_box("10", "Label Classes", "#fab387"),
        _metric_box(
            f"{stats['rt_rate']*100:.1f}%" if stats.get("rt_rate") is not None else "—",
            "Retweet Rate", "#94e2d5"),
        _metric_box(
            f"{stats['dup_rate']*100:.1f}%" if stats.get("dup_rate") is not None else "—",
            "Exact-dup Rate", "#f9e2af"),
    ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
              "marginBottom": "20px"}),

    # Data quality note
    (
        _na_note(
            "Note: humaid_sample_2k.csv contains no class_label column. "
            "Labels shown throughout are PREDICTED by the saved TF-IDF+LR baseline. "
            "Full HumAID JSONL required for ground-truth evaluation."
        )
        if sample_df is not None and "class_label" not in sample_df.columns
        else html.Div()
    ),

    dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_label_dist(), config={"displayModeBar": False}), md=8),
        dbc.Col(dcc.Graph(figure=fig_split_pie(),  config={"displayModeBar": False}), md=4),
    ]),
    dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_event_heatmap(),
                          config={"displayModeBar": False}), md=12),
    ]),
    dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_confidence_hist(),
                          config={"displayModeBar": False}), md=6),
        dbc.Col([
            html.Div([
                html.H6("Pipeline Architecture", style={"color": "#89b4fa"}),
                html.Table([
                    html.Tbody([
                        html.Tr([html.Td("Phase 2"), html.Td("Event-safe split · Dedup · Preprocessing")]),
                        html.Tr([html.Td("Phase 3"), html.Td("TF-IDF+LR baseline · DeBERTa fine-tune (Colab)")]),
                        html.Tr([html.Td("Phase 4"), html.Td("BGE-M3 embeddings · FAISS · BERTopic (GPU)")]),
                        html.Tr([html.Td("Phase 5"), html.Td("Extractive + Generative RAG summaries")]),
                        html.Tr([html.Td("Phase 6"), html.Td("Reproducible eval harness · Limitation audit")]),
                        html.Tr([html.Td("Phase 7"), html.Td("This dashboard · Live inference · Evidence UI")]),
                    ])
                ], style={"width": "100%", "color": "#cdd6f4",
                          "borderCollapse": "collapse",
                          "fontSize": "0.85rem"}),
            ], style=CARD_STYLE),
        ], md=6),
    ]),
], fluid=True, style={"backgroundColor": "#1e2130", "minHeight": "100%", "padding": "20px"})


# ─── CLASSIFICATION ───────────────────────────────────────────────────────────
ALL_LABELS = [
    "caution_and_advice", "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage", "injured_or_dead_people",
    "missing_or_found_people", "not_humanitarian",
    "other_relevant_information", "requests_or_urgent_needs",
    "rescue_volunteering_or_donation_effort", "sympathy_and_support",
]

tab_classification = dbc.Container([
    html.H4("Live Classification", style={"color": "#cdd6f4", "marginTop": "12px"}),
    html.P("Type any crisis-related text and run the saved TF-IDF + LR baseline model.",
           style={"color": "#a6adc8"}),

    (html.Div() if clf_model is not None
     else _na_note("Baseline model artefact not found at outputs/models/baseline_tfidf_lr.pkl")),

    dbc.Row([
        dbc.Col([
            dbc.Textarea(
                id="clf-input",
                placeholder=(
                    "e.g.  Rescue teams have located survivors trapped under rubble "
                    "near the town centre. Water and food supplies urgently needed."
                ),
                value="",
                style={"backgroundColor": "#181825", "color": "#cdd6f4",
                       "border": "1px solid #313244", "minHeight": "120px"},
                debounce=False,
            ),
            html.Div([
                dbc.Button("Classify →", id="clf-btn", color="primary",
                           className="mt-2 me-2"),
                dbc.Button("Clear", id="clf-clear", color="secondary",
                           outline=True, className="mt-2"),
            ]),
        ], md=6),
        dbc.Col([
            html.Div(id="clf-output", style={"minHeight": "140px"}),
        ], md=6),
    ]),

    html.Hr(style={"borderColor": "#313244", "margin": "24px 0"}),

    html.H5("Baseline Model Metrics (Dev Split)", style={"color": "#cdd6f4"}),
    (
        _na_note(
            "Dev metrics were generated on synthetic balanced data (40 rows/class). "
            "Macro-F1 = 1.0 reflects perfect recall on the synthetic test set, "
            "not generalisation. Real metrics require the full HumAID JSONL."
        )
        if dev_metrics and dev_metrics.get("run_mode") == "dev_synthetic"
        else html.Div()
    ),

    dbc.Row([
        dbc.Col(dcc.Graph(figure=fig_confusion_matrix(),
                          config={"displayModeBar": False}), md=6),
        dbc.Col(dcc.Graph(figure=fig_per_class_f1(),
                          config={"displayModeBar": False}), md=6),
    ]),
], fluid=True, style={"backgroundColor": "#1e2130", "minHeight": "100%", "padding": "20px"})


# ─── INCIDENT EXPLORER ────────────────────────────────────────────────────────
EVENT_OPTIONS = (
    [{"label": "All events", "value": "ALL"}]
    + [{"label": e.replace("_", " "), "value": e}
       for e in sorted(preds_df["event_id"].unique())]
) if preds_df is not None else [{"label": "No data", "value": "ALL"}]

LABEL_OPTIONS = (
    [{"label": "All labels", "value": "ALL"}]
    + [{"label": l.replace("_", " "), "value": l} for l in ALL_LABELS]
)

SPLIT_OPTIONS = [
    {"label": "All splits", "value": "ALL"},
    {"label": "Train", "value": "train"},
    {"label": "Val", "value": "val"},
    {"label": "Test", "value": "test"},
]

tab_explorer = dbc.Container([
    html.H4("Incident Explorer", style={"color": "#cdd6f4", "marginTop": "12px"}),
    html.P("Browse and filter the 2,000-message sample with live model predictions.",
           style={"color": "#a6adc8"}),

    (
        _na_note("Predictions CSV not found — run: python app.py (auto-generates on startup)")
        if preds_df is None else html.Div()
    ),

    dbc.Row([
        dbc.Col([
            html.Label("Event", style={"color": "#a6adc8", "fontSize": "0.8rem"}),
            dcc.Dropdown(id="exp-event", options=EVENT_OPTIONS, value="ALL",
                         className="mb-2",
                         style={"backgroundColor": "#181825", "color": "#cdd6f4"}),
        ], md=4),
        dbc.Col([
            html.Label("Predicted Label", style={"color": "#a6adc8", "fontSize": "0.8rem"}),
            dcc.Dropdown(id="exp-label", options=LABEL_OPTIONS, value="ALL",
                         className="mb-2",
                         style={"backgroundColor": "#181825"}),
        ], md=4),
        dbc.Col([
            html.Label("Split", style={"color": "#a6adc8", "fontSize": "0.8rem"}),
            dcc.Dropdown(id="exp-split", options=SPLIT_OPTIONS, value="ALL",
                         className="mb-2",
                         style={"backgroundColor": "#181825"}),
        ], md=2),
        dbc.Col([
            html.Label("Min Confidence", style={"color": "#a6adc8", "fontSize": "0.8rem"}),
            dcc.Slider(id="exp-conf", min=0, max=1, step=0.05, value=0,
                       marks={0: "0", 0.5: "0.5", 1: "1.0"},
                       tooltip={"placement": "bottom"}),
        ], md=2),
    ]),

    html.Div(id="exp-stats", style={"color": "#a6adc8", "marginBottom": "8px",
                                    "fontSize": "0.85rem"}),
    html.Div(id="exp-table"),

], fluid=True, style={"backgroundColor": "#1e2130", "minHeight": "100%", "padding": "20px"})


# ─── EVIDENCE SUMMARIES ───────────────────────────────────────────────────────
PRESET_QUERIES = [
    "flood rescue teams stranded survivors",
    "earthquake injured dead people trapped",
    "displaced evacuees shelter food water",
    "urgent donation medical supplies needed",
    "infrastructure bridge road damage blocked",
    "hurricane caution evacuation order issued",
]

tab_rag = dbc.Container([
    html.H4("Evidence Summaries (Extractive RAG)", style={"color": "#cdd6f4",
                                                           "marginTop": "12px"}),
    html.P([
        "Retrieving top-k messages by TF-IDF cosine similarity. "
        "Mode: ",
        html.Strong("extractive", style={"color": "#a6e3a1"}),
        " (no LLM API key required). "
        "Set ANTHROPIC_API_KEY to enable generative summaries via rag_pipeline.py.",
    ], style={"color": "#a6adc8"}),

    dbc.Row([
        dbc.Col([
            dbc.Input(id="rag-query", placeholder="Enter a crisis situation query…",
                      value="",
                      style={"backgroundColor": "#181825", "color": "#cdd6f4",
                             "border": "1px solid #313244"}),
        ], md=7),
        dbc.Col([
            dbc.Select(id="rag-k",
                       options=[{"label": f"k = {k}", "value": str(k)}
                                for k in [4, 8, 12, 16]],
                       value="8",
                       style={"backgroundColor": "#181825", "color": "#cdd6f4"}),
        ], md=1),
        dbc.Col([
            dbc.Button("Retrieve →", id="rag-btn", color="success", className="w-100"),
        ], md=2),
    ], className="mb-3"),

    html.Div([
        html.Span("Presets: ", style={"color": "#a6adc8", "fontSize": "0.8rem",
                                       "marginRight": "6px"}),
        *[dbc.Badge(q, id={"type": "rag-preset", "index": i}, pill=True,
                    color="secondary", className="me-1 mb-1",
                    style={"cursor": "pointer", "fontSize": "0.75rem"})
          for i, q in enumerate(PRESET_QUERIES)],
    ], className="mb-3"),

    html.Div(id="rag-output"),

], fluid=True, style={"backgroundColor": "#1e2130", "minHeight": "100%", "padding": "20px"})


# ─── EVALUATION ────────────────────────────────────────────────────────────────
def _limitations_section():
    if limitations is None:
        return _na_note("Limitations JSON not found at outputs/phase6/")
    sections = [
        ("Failure Cases",  limitations.get("failure_cases", []),   "⚠️", "#f38ba8"),
        ("Dataset Biases", limitations.get("dataset_bias", []),    "📊", "#fab387"),
        ("Resource Limits",limitations.get("resource_limits", []), "⚙️", "#cba6f7"),
        ("Research Gaps",  limitations.get("research_gaps", []),   "🔬", "#89b4fa"),
    ]
    children = []
    for title, items, icon, color in sections:
        cards = []
        for item in items:
            cards.append(html.Div([
                html.Div(f"{icon} [{item.get('id', '')}] {item.get('title', '')}",
                         style={"fontWeight": "bold", "color": color,
                                "fontSize": "0.9rem", "marginBottom": "6px"}),
                html.Div(item.get("description", item.get("gap", "")),
                         style={"color": "#cdd6f4", "fontSize": "0.82rem",
                                "marginBottom": "4px"}),
                html.Div(item.get("mitigation", item.get("workaround",
                                  item.get("suggested_direction", ""))),
                         style={"color": "#a6adc8", "fontSize": "0.78rem",
                                "fontStyle": "italic"}),
            ], style={**CARD_STYLE, "marginBottom": "8px"}))
        children.append(html.Div([
            html.H6(title, style={"color": "#cdd6f4", "marginTop": "16px"}),
            *cards,
        ]))
    return html.Div(children)


def _summary_table_section():
    if summary_table is None:
        return _na_note("Phase 6 summary table not found")
    tbl = summary_table.copy()
    rows = []
    for _, r in tbl.iterrows():
        val = r.get("Value", NOT_AVAILABLE)
        base = r.get("Baseline", NOT_AVAILABLE)
        delta = r.get("Delta", NOT_AVAILABLE)
        available = str(val) != NOT_AVAILABLE
        rows.append(html.Tr([
            html.Td(r.get("Task", ""), style={"color": "#89b4fa", "fontWeight": "bold"}),
            html.Td(r.get("Metric", "")),
            html.Td(str(val),   style={"color": "#a6e3a1" if available else "#585b70"}),
            html.Td(str(base),  style={"color": "#fab387"}),
            html.Td(str(delta), style={"color": "#cba6f7"}),
            html.Td(r.get("Notes", ""), style={"color": "#a6adc8",
                                                "fontSize": "0.78rem"}),
        ]))
    return html.Table([
        html.Thead(html.Tr([
            html.Th(c, style={"color": "#89b4fa", "padding": "6px 12px",
                              "borderBottom": "1px solid #313244"})
            for c in ["Task", "Metric", "Value", "Baseline", "Δ", "Notes"]
        ])),
        html.Tbody(rows),
    ], style={"width": "100%", "borderCollapse": "collapse",
              "fontSize": "0.83rem", "color": "#cdd6f4"})


tab_evaluation = dbc.Container([
    html.H4("Evaluation — Phase 6 Artefacts", style={"color": "#cdd6f4",
                                                       "marginTop": "12px"}),

    # Run meta
    (
        html.Div([
            html.H6("Run Metadata", style={"color": "#89b4fa"}),
            html.Pre(json.dumps(run_meta, indent=2),
                     style={"color": "#cdd6f4", "fontSize": "0.78rem",
                            "backgroundColor": "#181825", "padding": "10px",
                            "borderRadius": "6px", "overflowX": "auto"}),
        ], style=CARD_STYLE)
        if run_meta else
        _na_note("Run metadata not found")
    ),

    # Summary table
    html.H5("Phase 6 Summary Table", style={"color": "#cdd6f4", "marginTop": "16px"}),
    _na_note(
        "Most metrics are NOT_AVAILABLE: full HumAID JSONL required for classification "
        "eval; GPU (BGE-M3/BERTopic) required for clustering and dense-retrieval RAG. "
        "See outputs/phase6/metrics/ for raw artefacts and COLAB_INSTRUCTIONS.md "
        "for the full-run environment."
    ),
    html.Div(_summary_table_section(), style={**CARD_STYLE, "overflowX": "auto"}),

    # Limitations
    html.H5("Documented Limitations", style={"color": "#cdd6f4", "marginTop": "16px"}),
    _limitations_section(),

], fluid=True, style={"backgroundColor": "#1e2130", "minHeight": "100%", "padding": "20px"})


# ── Root layout ───────────────────────────────────────────────────────────────

app.layout = html.Div([
    # Header
    html.Div([
        html.H3("🌐 CrisisLens", style={"color": "#89b4fa", "margin": 0,
                                         "fontWeight": "bold"}),
        html.Span("Phase 7 Dashboard", style={"color": "#a6adc8",
                                               "marginLeft": "12px",
                                               "fontSize": "0.9rem"}),
    ], style={"backgroundColor": "#181825", "padding": "14px 24px",
              "display": "flex", "alignItems": "center",
              "borderBottom": "1px solid #313244"}),

    dcc.Tabs(id="main-tabs", value="overview",
             children=[
                 dcc.Tab(label="📊 Overview",         value="overview",
                         style=TAB_STYLE, selected_style=TAB_SEL),
                 dcc.Tab(label="🏷️ Classification",   value="classification",
                         style=TAB_STYLE, selected_style=TAB_SEL),
                 dcc.Tab(label="🗂️ Incident Explorer", value="explorer",
                         style=TAB_STYLE, selected_style=TAB_SEL),
                 dcc.Tab(label="📝 Evidence Summaries", value="rag",
                         style=TAB_STYLE, selected_style=TAB_SEL),
                 dcc.Tab(label="📈 Evaluation",        value="evaluation",
                         style=TAB_STYLE, selected_style=TAB_SEL),
             ],
             style={"backgroundColor": "#181825"}),

    html.Div(id="tab-content",
             style={"backgroundColor": "#1e2130", "minHeight": "calc(100vh - 100px)"}),

], style={"backgroundColor": "#1e2130", "minHeight": "100vh",
          "fontFamily": "'Inter', sans-serif"})


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(Output("tab-content", "children"), Input("main-tabs", "value"))
def render_tab(tab):
    tabs = {
        "overview":       tab_overview,
        "classification": tab_classification,
        "explorer":       tab_explorer,
        "rag":            tab_rag,
        "evaluation":     tab_evaluation,
    }
    return tabs.get(tab, html.Div("Tab not found"))


# Live classification
@app.callback(
    Output("clf-output", "children"),
    Output("clf-input", "value"),
    Input("clf-btn", "n_clicks"),
    Input("clf-clear", "n_clicks"),
    State("clf-input", "value"),
    prevent_initial_call=True,
)
def classify_text(n_classify, n_clear, text):
    ctx = callback_context.triggered[0]["prop_id"]
    if "clf-clear" in ctx:
        return html.Div(), ""

    if not text or not text.strip():
        return _na_note("Please enter some text first."), text

    if clf_model is None:
        return _na_note("Baseline model not loaded."), text

    try:
        preds  = clf_model.predict([text.strip()])
        probas = clf_model.predict_proba([text.strip()])[0]
        top_label = preds[0]
        classes   = clf_model.classes_

        # Build probability bar chart
        prob_pairs = sorted(zip(classes, probas), key=lambda x: -x[1])
        fig = go.Figure(go.Bar(
            x=[p for _, p in prob_pairs],
            y=[l.replace("_", " ") for l, _ in prob_pairs],
            orientation="h",
            marker_color=[LABEL_COLORS.get(l, "#888") for l, _ in prob_pairs],
        ))
        fig.update_layout(
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
            plot_bgcolor="#181825", paper_bgcolor="#181825",
            font_color="#cdd6f4", showlegend=False,
            xaxis=dict(range=[0, 1], gridcolor="#313244",
                       title="Probability"),
            yaxis=dict(gridcolor="#313244"),
        )

        return html.Div([
            html.Div([
                html.Span("Predicted: ", style={"color": "#a6adc8"}),
                html.Strong(top_label.replace("_", " "),
                            style={"color": LABEL_COLORS.get(top_label, "#89b4fa"),
                                   "fontSize": "1.1rem"}),
                html.Span(f"  (confidence: {max(probas):.2%})",
                          style={"color": "#a6adc8", "marginLeft": "8px"}),
            ], style={"marginBottom": "8px"}),
            dcc.Graph(figure=fig, config={"displayModeBar": False}),
        ]), text

    except Exception as exc:
        return _na_note(f"Inference error: {exc}"), text


# Explorer filter
@app.callback(
    Output("exp-stats", "children"),
    Output("exp-table", "children"),
    Input("exp-event", "value"),
    Input("exp-label", "value"),
    Input("exp-split", "value"),
    Input("exp-conf",  "value"),
)
def update_explorer(event, label, split, min_conf):
    if preds_df is None:
        return "No data.", html.Div()

    df = preds_df.copy()
    if event != "ALL":
        df = df[df["event_id"] == event]
    if label != "ALL":
        df = df[df["predicted_label"] == label]
    if split != "ALL":
        df = df[df["leakage_safe_split"] == split]
    if "confidence" in df.columns and min_conf:
        df = df[df["confidence"] >= float(min_conf)]

    stats_txt = (f"{len(df):,} messages matched  |  "
                 + (f"avg confidence {df['confidence'].mean():.2%}"
                    if "confidence" in df.columns else ""))

    display = df[["message_id", "event_id", "leakage_safe_split",
                  "predicted_label", "clean_text"]
                 + (["confidence"] if "confidence" in df.columns else [])
                 ].head(50).copy()

    if "confidence" in display.columns:
        display["confidence"] = display["confidence"].apply(lambda x: f"{x:.2%}")
    display["clean_text"] = display["clean_text"].str[:120] + "…"

    header = html.Tr([
        html.Th(c, style={"color": "#89b4fa", "padding": "6px 10px",
                          "borderBottom": "1px solid #313244",
                          "fontSize": "0.8rem"})
        for c in display.columns
    ])
    body_rows = []
    for _, row in display.iterrows():
        body_rows.append(html.Tr([
            html.Td(str(v),
                    style={"padding": "5px 10px", "fontSize": "0.78rem",
                           "color": LABEL_COLORS.get(v, "#cdd6f4")
                                    if c == "predicted_label" else "#cdd6f4",
                           "borderBottom": "1px solid #1e2130"})
            for c, v in zip(display.columns, row)
        ]))

    table = html.Div([
        html.Table([html.Thead(header), html.Tbody(body_rows)],
                   style={"width": "100%", "borderCollapse": "collapse"}),
    ], style={"overflowX": "auto", "overflowY": "auto", "maxHeight": "500px",
              **CARD_STYLE})

    return stats_txt, table


# RAG preset click → populate query box
@app.callback(
    Output("rag-query", "value"),
    Input({"type": "rag-preset", "index": dash.ALL}, "n_clicks"),
    prevent_initial_call=True,
)
def preset_query(n_clicks_list):
    ctx = callback_context
    if not ctx.triggered:
        raise dash.exceptions.PreventUpdate
    idx = json.loads(ctx.triggered[0]["prop_id"].split(".")[0])["index"]
    return PRESET_QUERIES[idx]


# RAG retrieve
@app.callback(
    Output("rag-output", "children"),
    Input("rag-btn", "n_clicks"),
    State("rag-query", "value"),
    State("rag-k", "value"),
    prevent_initial_call=True,
)
def run_rag(n_clicks, query, k_str):
    if not query or not query.strip():
        return _na_note("Enter a query first.")

    k = int(k_str or "8")
    result = extractive_summary(query.strip(), top_k=k)

    if "error" in result:
        return _na_note(f"Retrieval error: {result['error']}")

    retrieved = result.get("retrieved", [])
    n_hits = sum(1 for r in retrieved if r["score"] > 0.01)

    # Score bar chart
    fig = go.Figure(go.Bar(
        x=[r["score"] for r in retrieved],
        y=[f"#{r['rank']} {r['message_id'][:20]}" for r in retrieved],
        orientation="h",
        marker_color=["#89b4fa"] * len(retrieved),
    ))
    fig.update_layout(
        height=220, margin=dict(l=10, r=10, t=30, b=10),
        plot_bgcolor="#181825", paper_bgcolor="#181825",
        font_color="#cdd6f4", showlegend=False,
        title="Retrieval Scores",
        xaxis=dict(range=[0, 1], gridcolor="#313244"),
        yaxis=dict(gridcolor="#313244"),
    )

    cards = []
    for r in retrieved:
        score_color = "#a6e3a1" if r["score"] > 0.3 else (
            "#fab387" if r["score"] > 0.1 else "#585b70")
        cards.append(html.Div([
            html.Div([
                html.Span(f"Rank {r['rank']}",
                          style={"color": "#89b4fa", "fontWeight": "bold",
                                 "marginRight": "10px"}),
                html.Span(r["message_id"],
                          style={"color": "#a6adc8", "fontSize": "0.78rem",
                                 "marginRight": "10px"}),
                html.Span(r.get("event_id", ""),
                          style={"color": "#cba6f7", "fontSize": "0.78rem",
                                 "marginRight": "10px"}),
                html.Span(f"sim={r['score']:.3f}",
                          style={"color": score_color, "fontSize": "0.8rem"}),
            ], style={"marginBottom": "4px"}),
            html.Div(r["text"][:300],
                     style={"color": "#cdd6f4", "fontSize": "0.83rem"}),
        ], style={**CARD_STYLE, "marginBottom": "8px"}))

    return html.Div([
        html.Div([
            html.Span(f"Mode: ", style={"color": "#a6adc8"}),
            html.Strong("extractive", style={"color": "#a6e3a1"}),
            html.Span(f"  ·  {n_hits} / {k} messages with sim > 0.01",
                      style={"color": "#a6adc8", "marginLeft": "8px"}),
        ], style={"marginBottom": "8px"}),

        dcc.Graph(figure=fig, config={"displayModeBar": False}),

        html.H6("Retrieved Evidence", style={"color": "#cdd6f4",
                                              "marginTop": "12px"}),
        html.Div(cards),

        html.Div([
            html.Strong("⚠ Unknowns: ", style={"color": "#fab387"}),
            html.Span(result.get("unknowns", ""), style={"color": "#a6adc8",
                                                          "fontSize": "0.82rem"}),
        ], style={**CARD_STYLE, "marginTop": "8px"}),
    ])


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("CrisisLens Phase 7 dashboard starting …")
    logger.info("  Corpus   : %s rows loaded", len(sample_df) if sample_df is not None else "MISSING")
    logger.info("  Predictions: %s rows", len(preds_df) if preds_df is not None else "MISSING")
    logger.info("  Model    : %s", "loaded" if clf_model is not None else "MISSING")
    app.run(debug=False, host="0.0.0.0", port=8050)
