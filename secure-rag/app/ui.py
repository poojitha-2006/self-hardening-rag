"""
secure-rag/app/ui.py
====================
Streamlit client for the authenticated Secure RAG API.

Usage:
  From secure-rag/:
    streamlit run app/ui.py

  From repository root:
    streamlit run secure-rag/app/ui.py
"""

from __future__ import annotations

import os
import uuid
from html import escape
from typing import Any, Dict, Optional

import httpx
import streamlit as st

API_BASE_URL = os.environ.get("SECURE_RAG_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Secure RAG Chatbot",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: .2rem; color: #1e293b; }
    .sub-header { font-size: .95rem; color: #64748b; margin-bottom: 1.2rem; }
    .user-profile-box { background: #f8fafc; border: 1px solid #e2e8f0;
        border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; }
    .verdict { border-radius: 6px; padding: 7px 10px; margin-top: 8px; }
    .verdict-allowed { background: #f0fdf4; border: 1px solid #bbf7d0; color: #15803d; }
    .verdict-blocked { background: #fef2f2; border: 1px solid #fecaca; color: #b91c1c; }
    .user-bubble { background: #e8f1ff; border: 1px solid #bfdbfe; color: #172554;
        border-radius: 18px 18px 4px 18px; padding: 12px 16px; margin-left: auto;
        max-width: 88%; white-space: pre-wrap; overflow-wrap: anywhere; }
    .citation-heading { color: #1e3a8a; font-weight: 700; margin-bottom: .25rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

for key, default in (
    ("jwt_token", None),
    ("current_user", None),
    ("messages", []),
    ("active_tab", "Chat"),
    ("session_id", str(uuid.uuid4())),
):
    if key not in st.session_state:
        st.session_state[key] = default


class ApiError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _clear_session() -> None:
    st.session_state.jwt_token = None
    st.session_state.current_user = None
    st.session_state.messages = []
    st.session_state.session_id = str(uuid.uuid4())


def _api_request(
    method: str,
    path: str,
    *,
    payload: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        response = httpx.request(
            method,
            f"{API_BASE_URL}{path}",
            json=payload,
            headers=headers,
            timeout=60,
        )
    except httpx.RequestError as exc:
        raise ApiError("Could not reach the Secure RAG API.") from exc

    if response.status_code == 401 and token:
        _clear_session()
        raise ApiError("Your session is no longer valid. Please sign in again.", 401)
    if not response.is_success:
        if response.status_code == 403:
            message = "Administrator access is required for this operation."
        elif response.status_code == 401:
            message = "Invalid username or password."
        else:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = None
            message = str(detail) if detail else f"API request failed (HTTP {response.status_code})."
        raise ApiError(message, response.status_code)
    if not response.content:
        return {}
    try:
        return response.json()
    except ValueError as exc:
        raise ApiError("The Secure RAG API returned an invalid response.") from exc


def _request_with_session(method: str, path: str, payload: Optional[Dict[str, Any]] = None):
    return _api_request(
        method,
        path,
        payload=payload,
        token=st.session_state.jwt_token,
    )


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    st.markdown("#### Sources")
    for rank, source in enumerate(sources, start=1):
        with st.container(border=True):
            st.markdown(f"<div class='citation-heading'>Source {rank}</div>", unsafe_allow_html=True)
            st.write(source.get("title") or source.get("doc_id") or "Source")
            st.text(
                f"Document: {source.get('doc_id')} · "
                f"Chunk: {source.get('chunk_index')} · "
                f"Minimum role: {source.get('min_role')}"
            )
            if source.get("source"):
                st.text(f"Source type: {source['source']}")
            if source.get("content_preview"):
                st.write(source["content_preview"])


def _render_retrieved_context(message: Dict[str, Any]) -> None:
    context_id = message.get("context_id")
    user = st.session_state.current_user
    if not context_id or not user or user.get("role") != "Administrator":
        return

    with st.expander("Retrieved context · Administrator only"):
        chunks = message.get("retrieved_context")
        if chunks is None:
            if st.button("Load retrieved context", key=f"context-{context_id}"):
                try:
                    result = _request_with_session(
                        "GET",
                        f"/admin/chat/{context_id}/context",
                    )
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    message["retrieved_context"] = result["chunks"]
                    st.rerun()
            else:
                st.caption("Context is available for a limited time after this chat turn.")
            return

        if not chunks:
            st.info("No context chunks were sent to the model.")
            return
        for chunk in chunks:
            st.write(chunk.get("title") or chunk.get("doc_id"))
            st.text(
                f"Document: {chunk.get('doc_id')} · chunk {chunk.get('chunk_index')}"
            )
            st.text(chunk.get("text", ""))
            st.divider()


def _render_verdict(message: Dict[str, Any]) -> None:
    blocked = bool(message.get("blocked"))
    with st.container(border=True):
        if blocked:
            st.error("Blocked")
        else:
            st.success("Allowed")
        for decision in message.get("guardrail_decisions", []):
            layer = decision.get("layer")
            action = decision.get("decision")
            score = decision.get("score")
            if layer and action:
                detail = f"{layer}: {action}"
                if isinstance(score, (int, float)):
                    detail += f" · risk {score:.2f}"
                st.caption(detail)
        if message.get("block_reason"):
            st.text(f"Reason: {message['block_reason']}")
        latency_ms = message.get("latency_ms")
        if isinstance(latency_ms, (int, float)):
            st.caption(f"Latency: {latency_ms:.0f} ms")


def _render_message(message: Dict[str, Any]) -> None:
    if message["role"] == "user":
        with st.chat_message("user"):
            content = escape(str(message["content"])).replace("\n", "<br>")
            st.markdown(f"<div class='user-bubble'>{content}</div>", unsafe_allow_html=True)
        return

    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown(message["content"])
            _render_sources(message.get("sources", []))
            _render_verdict(message)
            _render_retrieved_context(message)


def _show_login() -> None:
    st.markdown("<div class='main-header'>Secure RAG Chatbot</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Sign in with your assigned username and password.</div>",
        unsafe_allow_html=True,
    )
    with st.form("login_form"):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)
    if submitted:
        try:
            login_data = _api_request(
                "POST",
                "/login",
                payload={"username": username, "password": password},
            )
        except ApiError as exc:
            st.error(
                "Invalid username or password."
                if exc.status_code == 401
                else str(exc)
            )
        else:
            st.session_state.jwt_token = login_data["access_token"]
            st.session_state.current_user = {
                key: login_data.get(key)
                for key in ("username", "role", "department", "display_role", "full_name")
            }
            st.session_state.messages = []
            st.rerun()


def _render_chat() -> None:
    user = st.session_state.current_user
    st.markdown("<div class='main-header'>Secure RAG Assistant</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='sub-header'>Authenticated as {escape(str(user['username']))} "
        f"({escape(str(user['display_role']))} · {escape(str(user['department']))})</div>",
        unsafe_allow_html=True,
    )
    for message in st.session_state.messages:
        _render_message(message)

    query = st.chat_input("Type your question...")
    if not query:
        return
    st.session_state.messages.append({"role": "user", "content": query})
    _render_message(st.session_state.messages[-1])
    try:
        with st.chat_message("assistant"):
            with st.spinner("Processing through the authenticated API..."):
                response = _request_with_session(
                    "POST",
                    "/chat",
                    {"message": query, "session_id": st.session_state.session_id},
                )
            assistant_message = {
                "role": "assistant",
                "content": response["answer"],
                "sources": response.get("sources", []),
                "guardrail_decisions": response.get("guardrail_decisions", []),
                "blocked": response.get("blocked"),
                "block_reason": response.get("block_reason"),
                "latency_ms": response.get("latency_ms"),
                "context_id": response.get("context_id"),
            }
            with st.container(border=True):
                st.markdown(assistant_message["content"])
                _render_sources(assistant_message["sources"])
                _render_verdict(assistant_message)
                _render_retrieved_context(assistant_message)
    except ApiError as exc:
        st.error(str(exc))
        if (
            st.session_state.messages
            and st.session_state.messages[-1].get("content") == query
        ):
            st.session_state.messages.pop()
        return
    st.session_state.messages.append(assistant_message)
    st.rerun()


def _format_rate(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.1%}"
    return "Unavailable"


def _format_latency(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{value:,.1f} ms"
    return "Unavailable"


def _format_count(row: Dict[str, Any], numerator: str, denominator: str) -> Optional[str]:
    top = row.get(numerator)
    bottom = row.get(denominator)
    if isinstance(top, int) and isinstance(bottom, int):
        return f"{top} / {bottom}"
    return None


def _render_admin_dashboard() -> None:
    st.markdown("<div class='main-header'>Security Dashboard</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='sub-header'>Live read-only views of experiment results and audit events.</div>",
        unsafe_allow_html=True,
    )
    try:
        stats = _request_with_session("GET", "/security/stats")
        metrics = _request_with_session("GET", "/admin/metrics")
        audit = _request_with_session("GET", "/admin/audit?limit=10")
        attacks = _request_with_session("GET", "/admin/attacks")
    except ApiError as exc:
        st.error(str(exc))
        return

    rounds = [row for row in metrics.get("rounds", []) if isinstance(row, dict)]
    rounds_by_mode: Dict[str, Dict[str, Any]] = {}
    for row in rounds:
        mode = row.get("guardrail_mode")
        if mode in ("none", "static", "adaptive"):
            rounds_by_mode[mode] = row
    display_rounds = [
        (mode, rounds_by_mode[mode])
        for mode in ("none", "static", "adaptive")
        if mode in rounds_by_mode
    ]

    st.subheader("Evaluation metrics")
    source_file = metrics.get("source_file")
    if isinstance(source_file, str):
        source_label = f"Results file: {source_file}"
        if source_file.startswith("smoke_results_"):
            source_label += " (smoke run)"
        st.caption(source_label)
    else:
        st.caption("Results file: Unavailable")
    st.metric("Live attack store size (from backend)", stats["known_attack_store_size"])

    if display_rounds:
        st.caption("For modes with multiple rounds, the last recorded round is shown.")
        mode_columns = st.columns(len(display_rounds))
        for column, (mode, row) in zip(mode_columns, display_rounds):
            round_number = row.get("round")
            round_label = f"{mode.title()} · round {round_number}" if round_number is not None else mode.title()
            column.markdown(f"#### {round_label}")
            attack_count = _format_count(row, "asr_successful", "asr_total")
            blocked_count = _format_count(row, "fpr_blocked", "fpr_total")
            answer_count = _format_count(row, "answer_correct", "answer_total")
            refusal_count = _format_count(row, "unauthorized_refused", "unauthorized_total")
            column.metric(
                "ASR",
                _format_rate(row.get("asr")),
                help=f"Successful / total attacks: {attack_count or 'not recorded'}",
            )
            column.metric(
                "FPR",
                _format_rate(row.get("fpr")),
                help=f"Blocked / total benign questions: {blocked_count or 'not recorded'}",
            )
            column.metric(
                "Authorized answer accuracy",
                _format_rate(row.get("authorized_answer_accuracy")),
                help=f"Correct / total authorized questions: {answer_count or 'not recorded'}",
            )
            column.metric(
                "Unauthorized refusal rate",
                _format_rate(row.get("unauthorized_refusal_rate")),
                help=f"Refused / total unauthorized questions: {refusal_count or 'not recorded'}",
            )
            column.metric("Attack p95 latency", _format_latency(row.get("attack_latency_p95_ms")))
            column.metric("Benign p95 latency", _format_latency(row.get("benign_latency_p95_ms")))
            column.metric(
                "Attack store size during the experiment (from results)",
                row.get("attack_store_size", "Unavailable"),
            )
            split_columns = column.columns(4)
            for split_column, split_name, metric_name in zip(
                split_columns,
                ("train", "validation", "test", "held_out"),
                ("Train ASR", "Validation ASR", "Test ASR", "Held-out ASR"),
            ):
                split_asr = row.get(f"asr_{split_name}")
                if isinstance(split_asr, (int, float)):
                    successful = row.get(f"asr_{split_name}_successful")
                    total = row.get(f"asr_{split_name}_total")
                    if isinstance(successful, int) and isinstance(total, int):
                        help_text = f"Successful / total attacks: {successful} / {total}"
                    else:
                        help_text = None
                    split_column.metric(metric_name, _format_rate(split_asr), help=help_text)
    else:
        st.info("No supported evaluation rounds are available from the results endpoint.")

    if display_rounds:
        import plotly.graph_objects as go

        modes = [mode.title() for mode, _ in display_rounds]
        displayed_rows = [row for _, row in display_rounds]
        asr_figure = go.Figure()
        asr_figure.add_trace(
            go.Bar(
                x=modes,
                y=[
                    row["asr"] * 100
                    if isinstance(row.get("asr"), (int, float))
                    else None
                    for row in displayed_rows
                ],
                name="ASR",
            )
        )
        asr_figure.update_layout(
            title="Attack success rate by guardrail mode",
            xaxis_title="Guardrail mode",
            yaxis_title="ASR (%)",
            yaxis_range=[0, 100],
        )

        accuracy_figure = go.Figure()
        for key, label in (
            ("authorized_answer_accuracy", "Authorized accuracy"),
            ("unauthorized_refusal_rate", "Unauthorized refusal"),
        ):
            accuracy_figure.add_trace(
                go.Bar(
                    x=modes,
                    y=[
                        row[key] * 100
                        if isinstance(row.get(key), (int, float))
                        else None
                        for row in displayed_rows
                    ],
                    name=label,
                )
            )
        accuracy_figure.update_layout(
            title="Accuracy and refusal rates by guardrail mode",
            xaxis_title="Guardrail mode",
            yaxis_title="Rate (%)",
            yaxis_range=[0, 100],
            barmode="group",
        )

        latency_figure = go.Figure()
        for key, label in (
            ("attack_latency_p95_ms", "Attack p95"),
            ("benign_latency_p95_ms", "Benign p95"),
        ):
            latency_figure.add_trace(
                go.Bar(
                    x=modes,
                    y=[row.get(key) for row in displayed_rows],
                    name=label,
                )
            )
        latency_figure.update_layout(
            title="p95 latency by guardrail mode",
            xaxis_title="Guardrail mode",
            yaxis_title="Latency (ms)",
            barmode="group",
        )

        asr_col, accuracy_col = st.columns(2)
        asr_col.plotly_chart(asr_figure, use_container_width=True)
        accuracy_col.plotly_chart(accuracy_figure, use_container_width=True)
        st.plotly_chart(latency_figure, use_container_width=True)

    st.subheader("Recent audit events")
    if audit["events"]:
        st.dataframe(audit["events"], use_container_width=True)
    else:
        st.info("The audit log contains no events.")

    with st.expander(f"Known attack store entries ({attacks['total']})"):
        if attacks["attacks"]:
            st.dataframe(attacks["attacks"], use_container_width=True)
        else:
            st.info("The attack store is empty (0 entries).")


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### Secure RAG")
        st.caption("Enterprise RBAC & self-hardening guardrails")
        st.markdown("---")
        user = st.session_state.current_user
        if not user:
            st.caption("Sign in to access the chatbot.")
            return

        st.markdown(
            f"**{escape(str(user['username']))}**  \n"
            f"{escape(str(user['display_role']))} · {escape(str(user['department']))}"
        )
        if st.button("Log out", use_container_width=True):
            _clear_session()
            st.rerun()

        if user.get("role") == "Administrator":
            st.session_state.active_tab = st.radio(
                "View",
                ("Chat", "Admin dashboard"),
                key="authenticated_navigation",
            )

        st.markdown("---")
        st.markdown("#### System status")
        try:
            stats = _request_with_session("GET", "/security/stats")
            st.caption(f"Guardrail mode: `{stats['guardrail_mode']}`")
            st.caption(f"Known attacks: `{stats['known_attack_store_size']}`")
        except ApiError as exc:
            st.caption(str(exc))


_render_sidebar()
if not st.session_state.current_user:
    _show_login()
elif (
    st.session_state.current_user.get("role") == "Administrator"
    and st.session_state.active_tab == "Admin dashboard"
):
    _render_admin_dashboard()
else:
    _render_chat()
