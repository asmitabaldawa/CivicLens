"""Groq-generated, evidence-grounded reporting with an offline fallback."""

from __future__ import annotations

import json

import streamlit as st

from llm import GroqClient, GroqError, REPORT_TYPES, build_evidence_bundle, build_local_report, evidence_to_text
from ui.components import (
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    section,
)
from utils.state import get_results, groq_api_key, groq_key_source, has_results, navigate
from utils.theme import FAINT, MUTED, PRIMARY

_REPORT_CHOICES = list(REPORT_TYPES.keys())


def _client() -> GroqClient:
    return GroqClient(
        api_key=groq_api_key(),
        model=st.session_state.get("groq_model") or None,
    )


def _store_report(text: str, meta: dict) -> None:
    st.session_state["groq_report"] = text
    st.session_state["groq_report_meta"] = meta


def _render_key_panel() -> None:
    key = groq_api_key()
    source = groq_key_source()
    if key:
        st.markdown(
            f"<span class='cl-badge ok'>Groq configured</span> &nbsp; key source: <strong>{source}</strong>",
            unsafe_allow_html=True,
        )
    else:
        note(
            "No Groq API key is configured. You can still generate the deterministic offline evidence report below, "
            "or add a key in Settings. The key is kept in this session only and is never written to disk by CivicLens.",
            "warn",
        )
    with st.expander("Use a key for this session", expanded=not bool(key)):
        entered = st.text_input("Groq API key", type="password", key="groq_key_input", placeholder="gsk_…")
        c1, c2, c3 = st.columns([1, 1, 1.4])
        with c1:
            if st.button("Use key", key="use_groq_key", disabled=not entered.strip()):
                st.session_state["groq_key"] = entered.strip()
                st.session_state["available_models"] = []
                st.session_state["toast"] = ("Groq key stored for this session.", "success")
                st.rerun()
        with c2:
            if st.button("Clear key", key="clear_groq_key", disabled=not st.session_state.get("groq_key")):
                st.session_state["groq_key"] = ""
                st.session_state["available_models"] = []
                st.session_state["toast"] = ("Session key cleared.", "info")
                st.rerun()
        with c3:
            st.caption(".env and Streamlit secrets are also supported. Settings has the same controls.")


def _discover_models() -> None:
    if not groq_api_key():
        return
    with st.spinner("Asking Groq which chat models this key can use…"):
        try:
            client = _client()
            models = client.list_models(refresh=True)
            chosen = client.choose_model()
            st.session_state["available_models"] = models
            st.session_state["groq_model"] = chosen
            st.session_state["toast"] = (f"Found {len(models)} chat model(s). Using {chosen}.", "success")
        except GroqError as exc:
            st.error(exc.user_message())
            if exc.detail:
                with st.expander("Technical detail"):
                    st.code(exc.detail)
        except Exception as exc:
            st.error(f"Could not discover models: {exc}")
    st.rerun()


def _generate(report_type: str, question: str, audience: str, *, stream: bool = False) -> None:
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    client = _client()
    try:
        with st.spinner("Groq is writing from the structured evidence…"):
            result = client.generate_report(
                bundle=bundle,
                report_type=report_type,
                question=question or None,
                audience=audience,
                model=st.session_state.get("groq_model") or None,
                stream=stream,
            )
        _store_report(
            result.text,
            {
                "backend": "groq",
                "model": result.model,
                "report_type": report_type,
                "latency_seconds": result.latency_seconds,
                "usage": result.usage,
                "warnings": result.warnings,
                "finish_reason": result.finish_reason,
                "question": question,
            },
        )
        st.session_state["toast"] = ("Groq report generated.", "success")
    except GroqError as exc:
        st.error(exc.user_message())
        if exc.detail:
            with st.expander("Technical detail from Groq", expanded=False):
                st.code(exc.detail[:3000])
        note(
            "No report was stored. You can retry, switch model in Settings, or generate the deterministic offline report.",
            "warn",
        )
    except Exception as exc:
        st.error(f"Groq reporting failed: {type(exc).__name__}: {exc}")
    st.rerun()


def _generate_structured(report_type: str, question: str) -> None:
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    client = _client()
    try:
        with st.spinner("Groq is assembling a structured brief…"):
            payload, result = client.generate_structured_report(
                bundle=bundle,
                report_type=report_type,
                question=question or None,
                model=st.session_state.get("groq_model") or None,
            )
        st.session_state["groq_structured"] = payload
        _store_report(
            json.dumps(payload, ensure_ascii=False, indent=2),
            {
                "backend": "groq-json",
                "model": result.model,
                "report_type": report_type,
                "latency_seconds": result.latency_seconds,
                "usage": result.usage,
                "warnings": result.warnings,
                "question": question,
            },
        )
        st.session_state["toast"] = ("Structured brief generated.", "success")
    except GroqError as exc:
        st.error(exc.user_message())
        if exc.detail:
            with st.expander("Technical detail from Groq"):
                st.code(exc.detail[:3000])
    except Exception as exc:
        st.error(f"Structured generation failed: {type(exc).__name__}: {exc}")
    st.rerun()


def _offline_report(report_type: str) -> None:
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    text = build_local_report(bundle, report_type)
    _store_report(
        text,
        {
            "backend": "offline",
            "model": "deterministic template",
            "report_type": report_type,
            "latency_seconds": 0.0,
            "usage": {},
            "warnings": ["This report was generated without a language model; it contains only pipeline evidence."],
        },
    )
    st.session_state["toast"] = ("Offline evidence report generated.", "success")
    st.rerun()


def _render_structured(payload: dict) -> None:
    title = payload.get("title")
    if title:
        st.markdown(f"### {title}")
    summary = payload.get("executive_summary")
    if summary:
        st.markdown(summary)
    findings = payload.get("key_findings")
    if isinstance(findings, list) and findings:
        section("Key findings")
        for item in findings:
            if not isinstance(item, dict):
                st.markdown(f"- {item}")
                continue
            st.markdown(
                f"""<div class="cl-card" style="margin-bottom:10px">
<div style="font-weight:500;margin-bottom:5px">{item.get('finding', '')}</div>
<div style="color:{MUTED};font-size:0.82rem;line-height:1.6">{item.get('evidence', '')}</div>
<div style="margin-top:8px;font-size:0.68rem;letter-spacing:0.05em;text-transform:uppercase;color:{FAINT}">Confidence: {item.get('confidence', 'n/a')} · Caveat: {item.get('caveat', 'n/a')}</div>
</div>""",
                unsafe_allow_html=True,
            )
    priorities = payload.get("clause_priorities")
    if isinstance(priorities, list) and priorities:
        section("Clause priorities")
        import pandas as pd

        st.dataframe(pd.DataFrame([item for item in priorities if isinstance(item, dict)]), width="stretch")
    blind = payload.get("potential_blind_spots")
    if isinstance(blind, list) and blind:
        section("Potential blind spots")
        for item in blind:
            if isinstance(item, dict):
                st.markdown(f"- **{item.get('theme', '')}** — {item.get('why_surfaced', '')} *Caution: {item.get('caution', '')}*")
            else:
                st.markdown(f"- {item}")
    for key, label in (("coordination_notes", "Coordination notes"), ("limitations", "Limitations"), ("review_questions", "Review questions")):
        values = payload.get(key)
        if isinstance(values, list) and values:
            section(label)
            for value in values:
                st.markdown(f"- {value}")
    with st.expander("Raw JSON"):
        st.code(json.dumps(payload, ensure_ascii=False, indent=2), language="json")


def render() -> None:
    if not has_results():
        empty_state(
            "Run the analysis first",
            "The reporting layer explains structured evidence produced by the local pipeline. Load a dataset and run the analysis to continue.",
            icon="✦",
            cta="Go to Data & profile",
            page="data",
        )
        return

    results = get_results()
    bundle = build_evidence_bundle(results)
    st.session_state["evidence_bundle"] = bundle
    evidence_text = evidence_to_text(bundle)

    page_heading(
        "Groq report",
        "The analytics pipeline finds the evidence. Groq explains it. Nothing is sent except the compact structured bundle on this page.",
        icon="✦",
    )
    metric_row(
        [
            {"label": "Evidence size", "value": f"{len(evidence_text):,}", "sub": "characters in the prompt bundle", "accent": PRIMARY},
            {"label": "Rows represented", "value": f"{results.get('n_analyzed', 0):,}", "sub": "aggregated, not raw upload", "accent": "#0EA5A4"},
            {"label": "Warnings carried", "value": f"{len(bundle.get('warnings', [])):,}", "sub": "ethical and method notes", "accent": "#F59E0B"},
            {"label": "Reporting backend", "value": "Groq + offline", "sub": "fallback always available", "accent": "#64748B"},
        ]
    )
    st.write("")
    _render_key_panel()

    st.write("")
    section("Report settings")
    left, right = st.columns([1, 1])
    with left:
        report_type = st.selectbox("Report type", _REPORT_CHOICES, index=0, key="report_type_select")
        st.caption(REPORT_TYPES[report_type]["description"])
        audience = st.text_input("Audience", value="policy analysts and decision-makers", key="report_audience")
    with right:
        question = st.text_area(
            "Specific question (optional)",
            key="report_question",
            height=104,
            placeholder="e.g. Which clause needs the most urgent review, and what evidence would help verify the concern?",
        )
        st.caption("The question is answered only from the evidence bundle. Missing evidence is reported as missing.")

    with st.expander("Groq model", expanded=False):
        key_ready = bool(groq_api_key())
        c1, c2, c3 = st.columns([1, 1, 1.4])
        with c1:
            if st.button("Discover models", key="discover_models", disabled=not key_ready):
                _discover_models()
        with c2:
            if st.button("Test connection", key="test_groq_connection", disabled=not key_ready):
                try:
                    info = _client().test_connection()
                    st.success(f"Connected. {len(info['models'])} chat model(s) available. Using {info['chosen']}.")
                except GroqError as exc:
                    st.error(exc.user_message())
                except Exception as exc:
                    st.error(f"Connection test failed: {exc}")
        with c3:
            models = st.session_state.get("available_models") or []
            if models:
                current = st.session_state.get("groq_model")
                if current not in models:
                    current = models[0]
                selected = st.selectbox("Model", models, index=models.index(current), key="groq_model_select")
                st.session_state["groq_model"] = selected
            else:
                typed = st.text_input(
                    "Model (blank = auto-discover)",
                    value=st.session_state.get("groq_model", ""),
                    key="groq_model_text",
                    placeholder="leave blank",
                )
                st.session_state["groq_model"] = typed.strip()
        st.caption("CivicLens asks the API which models the key can use, so it does not depend on a hard-coded model name that may be retired.")

    st.write("")
    enabled = bool(groq_api_key())
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    with c1:
        if st.button("Generate Groq report", type="primary", width="stretch", disabled=not enabled):
            _generate(report_type, question, audience)
    with c2:
        if st.button("Generate offline evidence report", width="stretch"):
            _offline_report(report_type)
    with c3:
        if st.button("Structured JSON brief", width="stretch", disabled=not enabled):
            _generate_structured(report_type, question)
    st.caption("The offline report is deterministic and uses no external service. Compare it with the Groq version to see what the model adds.")

    report = st.session_state.get("groq_report")
    meta = st.session_state.get("groq_report_meta") or {}
    structured = st.session_state.get("groq_structured")
    if report:
        st.write("")
        section("Report", f"{meta.get('report_type', '')} · {meta.get('backend', '')}")
        backend = str(meta.get("backend", ""))
        if backend == "offline":
            note("This is the deterministic offline report. No language model was called.", "info")
        elif backend.startswith("groq"):
            usage = meta.get("usage") or {}
            token_text = (
                f" · {usage.get('total_tokens', 0)} tokens"
                if usage.get("total_tokens") is not None
                else ""
            )
            st.caption(
                f"Model: {meta.get('model', 'n/a')} · latency {meta.get('latency_seconds', 0):.2f}s{token_text} · "
                "generated from the evidence bundle only"
            )
        if backend == "groq-json" and structured:
            _render_structured(structured)
        else:
            with st.container(border=True):
                st.markdown(report)
        st.download_button(
            "Download report (.md)",
            data=report.encode("utf-8"),
            file_name=f"civiclens_report_{meta.get('backend', 'report')}.md",
            mime="text/markdown",
            key="download_markdown_report",
        )
        if meta.get("warnings"):
            with st.expander("Generation warnings"):
                for warning in meta["warnings"]:
                    st.markdown(f"- {warning}")

    st.write("")
    with st.expander("Inspect the evidence bundle sent to Groq", expanded=False):
        st.caption(
            "Representative comments are trimmed, and only aggregated findings plus a small number of excerpts are included. "
            "The full raw dataset is never sent."
        )
        st.json(bundle)
        st.download_button(
            "Download evidence bundle (.json)",
            data=json.dumps(bundle, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
            file_name="civiclens_evidence_bundle.json",
            mime="application/json",
            key="download_evidence_bundle",
        )

    note(
        "Groq can make mistakes. Treat generated prose as a draft explanation of the evidence, not as a new source of facts. "
        "Every number should be checkable against the dashboard pages and the evidence bundle.",
        "warn",
    )
