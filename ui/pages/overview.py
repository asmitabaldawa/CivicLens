"""Sentiment and emotion dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.sentiment import build_sentiment_analyzer
from ui.components import (
    comment_block,
    download_frame,
    emotion_bar,
    metric_row,
    note,
    page_heading,
    plot,
    section,
    sentiment_badge,
    sentiment_by_group,
    sentiment_donut,
)
from utils.state import get_results
from utils.profiler import normalize_sentiment_labels
from utils.theme import INK_SCALE, MUTED, PRIMARY, SENTIMENT_COLORS, apply_plotly_theme


def _emotion_heatmap(frame: pd.DataFrame) -> go.Figure:
    if "emotion_label" not in frame.columns:
        return go.Figure()
    table = pd.crosstab(frame["emotion_label"], frame["sentiment_label"])
    table = table.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    totals = table.sum(axis=0).replace(0, np.nan)
    shares = table.div(totals, axis=1).fillna(0) * 100
    shares = shares.loc[shares.sum(axis=1).sort_values().index]
    fig = go.Figure(
        go.Heatmap(
            z=shares.values,
            x=[column.title() for column in shares.columns],
            y=[str(index).title() for index in shares.index],
            colorscale=INK_SCALE,
            text=np.round(shares.values, 1),
            texttemplate="%{text}%",
            hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Share within<br>sentiment %", thickness=8),
        )
    )
    return apply_plotly_theme(fig, height=360, showlegend=False)


def _confidence_chart(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label in ("positive", "neutral", "negative"):
        subset = frame[frame["sentiment_label"] == label]
        if len(subset) == 0:
            continue
        fig.add_trace(
            go.Box(
                y=subset["sentiment_confidence"],
                name=label.title(),
                marker_color=SENTIMENT_COLORS[label],
                boxpoints="outliers",
                line=dict(width=1),
            )
        )
    fig.update_layout(yaxis_title="Model confidence", xaxis_title="", showlegend=False)
    return apply_plotly_theme(fig, height=300)


def _render_sentiment(df: pd.DataFrame, summary: dict, profile) -> None:
    sentiment = summary.get("sentiment") or {}
    counts = sentiment.get("counts") or {}
    left, right = st.columns([1, 1.25])
    with left:
        section("Overall polarity")
        plot(sentiment_donut(counts), height=300, key="overview_sentiment_donut")
    with right:
        section("Reading the result")
        total = max(1, sentiment.get("total", len(df)))
        for label in ("positive", "neutral", "negative"):
            value = counts.get(label, 0)
            share = value / total * 100
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px">
<span style="width:78px;font-weight:500;font-size:0.76rem;color:{MUTED};letter-spacing:0.02em">{label.title()}</span>
<div style="flex:1;background:#F2EDE6;height:6px;overflow:hidden">
<div style="width:{share:.1f}%;background:{SENTIMENT_COLORS[label]};height:6px"></div></div>
<span style="width:92px;text-align:right;font-size:0.76rem;color:{MUTED}">{value:,} · {share:.1f}%</span>
</div>""",
                unsafe_allow_html=True,
            )
        st.write("")
        note(
            "Sentiment is a model output on the submitted text. It is <strong>not</strong> the same as support for, "
            "or opposition to, the policy. Read the source sentences before drawing a policy conclusion.",
            "info",
        )
        if "sentiment_confidence" in df.columns:
            st.caption(f"Mean confidence: {df['sentiment_confidence'].mean():.1%} · Mean polarity: {df['sentiment_score'].mean():+.3f}")

    group_col = None
    for candidate in (profile.category_col, profile.location_col, "channel"):
        if candidate and candidate in df.columns:
            group_col = candidate
            break
    if group_col:
        section("Sentiment by group", f"Grouped by `{group_col}`")
        plot(sentiment_by_group(df, group_col), height=360, key="overview_sentiment_group")
        grouped = (
            df.groupby(group_col)["sentiment_label"]
            .value_counts(normalize=True)
            .unstack(fill_value=0)
            .reindex(columns=["positive", "neutral", "negative"], fill_value=0)
            * 100
        ).round(1)
        grouped["comments"] = df.groupby(group_col).size()
        st.dataframe(grouped.reset_index(), width="stretch")

    if "sentiment_confidence" in df.columns:
        section("Confidence by predicted class")
        plot(_confidence_chart(df), height=280, key="overview_confidence")


def _render_emotion(df: pd.DataFrame, summary: dict) -> None:
    emotion = summary.get("emotion") or {}
    if not emotion:
        note("Emotion analysis was not enabled for this run.", "warn")
        return
    left, right = st.columns([1.1, 1])
    with left:
        section("Emotion distribution")
        plot(emotion_bar(emotion.get("counts")), height=330, key="overview_emotion_bar")
    with right:
        section("Emotion within each sentiment")
        plot(_emotion_heatmap(df), height=330, key="overview_emotion_heatmap")

    if "topic_label" in df.columns and df["topic_label"].notna().any():
        section("Emotion by topic")
        table = pd.crosstab(df["topic_label"], df["emotion_label"])
        table = table.loc[table.sum(axis=1).sort_values(ascending=False).head(10).index]
        st.dataframe(table.reset_index(), width="stretch")
        st.caption("Counts are raw comments. A blank cell means the emotion was not predicted for that theme.")


def _render_explorer(df: pd.DataFrame, profile) -> None:
    section("Comment explorer", "Filter the submitted evidence; every row keeps its original text.")
    c1, c2, c3 = st.columns([1.5, 1, 1])
    with c1:
        search = st.text_input("Search comments", placeholder="e.g. tenant, delay, portal", key="overview_search")
    with c2:
        sentiments = st.multiselect(
            "Sentiment",
            ["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
            key="overview_sentiments",
        )
    with c3:
        group_col = profile.category_col if profile and profile.category_col in df.columns else None
        if group_col:
            options = ["All"] + sorted(df[group_col].dropna().astype(str).unique().tolist())
            group = st.selectbox("Respondent category", options, key="overview_group")
        else:
            group = "All"

    filtered = df.copy()
    if sentiments:
        filtered = filtered[filtered["sentiment_label"].isin(sentiments)]
    else:
        filtered = filtered.iloc[0:0]
    if group != "All" and group_col:
        filtered = filtered[filtered[group_col].astype(str) == group]
    if search.strip():
        filtered = filtered[filtered["analysis_text"].str.contains(search.strip(), case=False, na=False)]

    st.caption(f"{len(filtered):,} comments match the current filters.")
    if len(filtered) == 0:
        note("No comments match these filters.", "warn")
        return

    columns = ["analysis_text", "sentiment_label", "sentiment_confidence", "emotion_label", "topic_label"]
    if "constructiveness_score" in filtered.columns:
        columns.append("constructiveness_score")
    if "matched_clause_id" in filtered.columns:
        columns.append("matched_clause_id")
    available = [column for column in columns if column in filtered.columns]
    st.dataframe(
        filtered[available].head(200).rename(columns={"analysis_text": "comment"}),
        width="stretch",
        height=300,
    )
    download_frame(filtered[available], "civiclens_filtered_comments.csv", "Download filtered comments", key="download_filtered_comments")

    st.write("")
    with st.expander("Read representative comments", expanded=True):
        for _, row in filtered.head(12).iterrows():
            meta = [
                f"Sentiment: {row.get('sentiment_label', 'n/a')}",
                f"Emotion: {row.get('emotion_label', 'n/a')}",
            ]
            if "topic_label" in row and pd.notna(row.get("topic_label")):
                meta.append(f"Theme: {row.get('topic_label')}")
            if "constructiveness_score" in row:
                meta.append(f"Constructiveness: {float(row.get('constructiveness_score', 0)):.2f}")
            accent = SENTIMENT_COLORS.get(str(row.get("sentiment_label")), PRIMARY)
            comment_block(row.get("analysis_text", ""), meta, accent=accent, max_chars=500)


def _render_model_comparison(df: pd.DataFrame, profile) -> None:
    """Run Project 1's side-by-side sentiment model comparison on demand."""
    section(
        "Sentiment model comparison",
        "Compare TF-IDF, BM25, RoBERTa, and DistilRoBERTa sentiment predictions side by side without replacing the saved analysis.",
    )
    options = ["tfidf", "bm25", "roberta", "distilroberta"]
    selected = st.multiselect(
        "Models to compare",
        options,
        default=["tfidf", "bm25", "roberta", "distilroberta"],
        format_func=lambda value: {
            "tfidf": "TF-IDF + Logistic Regression",
            "bm25": "BM25 + Logistic Regression",
            "roberta": "RoBERTa (Twitter sentiment)",
            "distilroberta": "DistilRoBERTa / DistilBERT sentiment",
        }[value],
        key="overview_model_comparison_models",
    )
    label_col = getattr(profile, "sentiment_label_col", None) if profile else None
    labels = None
    train_texts = None
    train_labels = None
    if label_col and label_col in df.columns:
        labels = normalize_sentiment_labels(df[label_col])
        mask = labels.notna() & df["analysis_text"].notna()
        train_texts = df.loc[mask, "analysis_text"].astype(str).tolist()
        train_labels = labels.loc[mask].astype(str).tolist()
        st.caption(f"Evaluation and supervised models use `{label_col}` ({len(train_labels):,} usable labels).")
    else:
        st.caption("No labelled sentiment column was detected. tf-idf/BM25 and accuracy evaluation require labels.")

    if not selected or not st.button("Run model comparison", type="primary", key="run_overview_model_comparison"):
        return

    rows = []
    predictions = {}
    for backend in selected:
        try:
            if backend in {"tfidf", "bm25"} and not train_texts:
                raise ValueError("needs a labelled sentiment column")
            analyzer, warnings = build_sentiment_analyzer(
                backend,
                texts=train_texts if backend in {"tfidf", "bm25"} else None,
                labels=train_labels if backend in {"tfidf", "bm25"} else None,
                transformer_model=(st.session_state.get("settings") or {}).get("transformer_model"),
            )
            result = analyzer.predict(df["analysis_text"].astype(str).tolist())
            predictions[backend] = result.labels
            row = {"model": backend, "status": "ok", "positive": result.labels.count("positive"),
                   "neutral": result.labels.count("neutral"), "negative": result.labels.count("negative"),
                   "mean_confidence": round(float(np.mean(result.confidence)), 3)}
            if labels is not None:
                valid = labels.notna().to_numpy()
                row["label_accuracy"] = round(float(np.mean(np.asarray(result.labels)[valid] == labels.to_numpy()[valid])), 3)
            rows.append(row)
            for warning in warnings:
                st.caption(f"{backend}: {warning}")
        except Exception as exc:
            rows.append({"model": backend, "status": f"unavailable: {exc}"})

    if rows:
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    if len(predictions) >= 2:
        comparison = pd.DataFrame(predictions)
        st.caption("Prediction agreement across models")
        st.dataframe(comparison.value_counts().reset_index(name="comments").head(20), width="stretch", hide_index=True)


def render(focus: str | None = None) -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    df: pd.DataFrame = results["df"]
    summary = results.get("summary", {})
    profile = results.get("profile")
    overview = summary.get("overview", {})
    sentiment = summary.get("sentiment") or {}
    emotion = summary.get("emotion") or {}
    constructiveness = summary.get("constructiveness") or {}

    page_heading(
        "Sentiment & emotion",
        "What is the overall tone, how confident is the model, and which emotions sit underneath the polarity?",
        icon="◔",
    )
    st.markdown(
        " ".join(
            [
                f"<span class='cl-chip'>{overview.get('dataset_name', 'dataset')}</span>",
                f"<span class='cl-chip'>Rows <strong>{results.get('n_analyzed', len(df)):,}</strong></span>",
                f"<span class='cl-chip'>Backend <strong>{overview.get('backends', {}).get('sentiment', 'n/a')}</strong></span>",
                f"<span class='cl-chip'>Runtime <strong>{results.get('elapsed_seconds', 0):.1f}s</strong></span>",
            ]
        ),
        unsafe_allow_html=True,
    )
    st.write("")
    metric_row(
        [
            {
                "label": "Negative share",
                "value": f"{(sentiment.get('percentages') or {}).get('negative', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('negative', 0):,} comments",
                "accent": "#B3402F",
            },
            {
                "label": "Positive share",
                "value": f"{(sentiment.get('percentages') or {}).get('positive', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('positive', 0):,} comments",
                "accent": "#2E7D5B",
            },
            {
                "label": "Neutral share",
                "value": f"{(sentiment.get('percentages') or {}).get('neutral', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('neutral', 0):,} comments",
                "accent": MUTED,
            },
            {
                "label": "Constructive",
                "value": f"{constructiveness.get('constructive_pct', 0):.1f}%",
                "sub": "regardless of sentiment",
                "accent": "#C46A2A",
            },
        ]
    )
    st.write("")
    if focus in (None, "sentiment"):
        _render_sentiment(df, summary, profile)
    if focus in (None, "emotion"):
        _render_emotion(df, summary)
    if focus in (None, "models"):
        _render_model_comparison(df, profile)
    if focus in (None, "explorer"):
        _render_explorer(df, profile)

    warnings = results.get("warnings") or []
    if warnings:
        with st.expander("Method notes and warnings", expanded=False):
            for warning in warnings:
                st.markdown(f"- {warning}")
