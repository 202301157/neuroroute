# frontend/app.py

import html
import io
import time
import pandas as pd
import requests
import streamlit as st
from pypdf import PdfReader

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="NeuroRoute | Adaptive AI Inference Engine",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- CLEAN MODERN UI SYSTEM -----------------
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: #0f172a;
        background-color: #f8fafc;
    }
    code, pre, .mono {
        font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace !important;
    }

    /* Hide noisy Streamlit chrome while preserving sidebar toggle */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stDeployButton"] { display: none; }

    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    [data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }

    /* Airy Editorial Top Header */
    .nr-header {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
    }
    .nr-eyebrow {
        display: inline-block;
        font-size: 0.70rem;
        font-weight: 800;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #2563eb;
        background: #eff6ff;
        border: 1px solid #dbeafe;
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .nr-title {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: #0f172a;
        margin: 0;
        line-height: 1.15;
    }
    .nr-subtitle {
        font-size: 0.90rem;
        color: #64748b;
        margin: 5px 0 0 0;
        line-height: 1.45;
    }
    .nr-header-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .nr-tag {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        color: #475569;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 5px 11px;
        border-radius: 999px;
    }

    /* Sidebar Status & Specs */
    .sidebar-status {
        padding: 9px 12px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.83rem;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .status-online { background: #ecfdf5; color: #065f46; border: 1px solid #a7f3d0; }
    .status-degraded { background: #fffbeb; color: #92400e; border: 1px solid #fde68a; }
    .status-offline { background: #fef2f2; color: #991b1b; border: 1px solid #fecaca; }

    .tier-spec-item {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 9px 12px;
        margin-bottom: 8px;
    }
    .tier-spec-label {
        font-size: 0.79rem;
        font-weight: 700;
        color: #0f172a;
        display: block;
        margin-bottom: 2px;
    }
    .tier-spec-model {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #64748b;
    }

    /* Segmented Pill Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #eef2f6;
        padding: 4px;
        border-radius: 12px;
        gap: 4px;
        border: 1px solid #e2e8f0;
        margin-bottom: 1.25rem;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        padding: 6px 18px;
        font-size: 0.88rem;
        font-weight: 700;
        border-radius: 9px;
        color: #64748b;
        background-color: transparent;
        border: none;
        transition: all 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #0f172a;
        background-color: rgba(255, 255, 255, 0.6);
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px !important;
        font-weight: 700 !important;
        font-size: 0.86rem !important;
        min-height: 42px;
    }

    /* Journey Strip (Hop Summary Breadcrumb) */
    .journey-strip {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 10px 16px;
        margin-bottom: 14px;
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }
    .journey-label {
        font-size: 0.71rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #64748b;
        margin-right: 4px;
    }
    .journey-step {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.78rem;
        font-weight: 600;
        color: #1e293b;
        font-variant-numeric: tabular-nums;
    }
    .journey-arrow {
        color: #94a3b8;
        font-weight: 700;
        font-size: 0.82rem;
    }

    /* 4-Column Spacious KPI Grid */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 1.15rem;
    }
    @media (max-width: 980px) {
        .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 126px;
    }
    .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 10px;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #64748b;
    }
    .kpi-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
    }
    .kpi-main {
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #0f172a;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        font-weight: 500;
        margin-top: 8px;
        line-height: 1.35;
        font-variant-numeric: tabular-nums;
    }

    /* Progress Bar */
    .conf-track {
        width: 100%;
        height: 5px;
        background: #ede9fe;
        border-radius: 999px;
        margin-top: 8px;
        overflow: hidden;
    }
    .conf-fill {
        height: 100%;
        background: #7c3aed;
        border-radius: 999px;
    }

    /* Clean Pills */
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .pill-easy { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; }
    .pill-moderate { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
    .pill-high { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
    .pill-ok { background: #ecfdf5; color: #047857; border: 1px solid #a7f3d0; font-size: 0.75rem; padding: 3px 9px; border-radius: 999px; }
    .pill-esc { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; font-size: 0.75rem; padding: 3px 9px; border-radius: 999px; }
    .pill-neutral { background: #f1f5f9; color: #334155; border: 1px solid #e2e8f0; font-size: 0.75rem; padding: 3px 9px; border-radius: 999px; }

    /* Triage Preview Card */
    .triage-card {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 14px;
        padding: 16px 20px;
        margin: 0.9rem 0 1.1rem 0;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .triage-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding-bottom: 12px;
        border-bottom: 1px solid #f1f5f9;
        margin-bottom: 12px;
    }
    .triage-title {
        font-size: 0.90rem;
        font-weight: 800;
        color: #0f172a;
    }
    .triage-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 12px;
    }
    @media (max-width: 900px) {
        .triage-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .triage-cell {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 11px 14px;
    }
    .triage-cell-lbl {
        font-size: 0.69rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748b;
        margin-bottom: 5px;
    }
    .triage-cell-val {
        font-size: 1.0rem;
        font-weight: 800;
        color: #0f172a;
        font-variant-numeric: tabular-nums;
    }

    /* Answer Header */
    .answer-topbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        padding-bottom: 12px;
        margin-bottom: 14px;
        border-bottom: 1px solid #e2e8f0;
    }
    .answer-heading {
        font-size: 0.95rem;
        font-weight: 800;
        color: #0f172a;
    }
    .answer-meta {
        display: flex;
        align-items: center;
        gap: 8px;
        flex-wrap: wrap;
    }
    .model-chip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #dbeafe;
        padding: 3px 10px;
        border-radius: 999px;
    }

    /* Trace Hop Cards */
    .hop-chips {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
    }
    .hop-chip {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.77rem;
        color: #334155;
        font-weight: 600;
        font-variant-numeric: tabular-nums;
    }
    .critique-box {
        background: #f5f3ff;
        border: 1px solid #ddd6fe;
        border-left: 4px solid #7c3aed;
        border-radius: 8px;
        padding: 10px 14px;
        font-size: 0.85rem;
        color: #3b0764;
        margin: 8px 0 10px 0;
    }

    /* Benchmark Stat Cards */
    .bench-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .bench-lbl {
        font-size: 0.71rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 6px;
    }
    .bench-val {
        font-size: 1.65rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        font-variant-numeric: tabular-nums;
    }
    .bench-sub {
        font-size: 0.76rem;
        color: #64748b;
        margin-top: 4px;
        font-variant-numeric: tabular-nums;
    }

    /* Attachment Pill */
    .attach-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.79rem;
        font-weight: 600;
        margin-bottom: 8px;
    }

    /* FSM Legend */
    .legend-container {
        display: flex;
        flex-wrap: wrap;
        gap: 16px;
        padding: 10px 16px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        margin-bottom: 1rem;
        align-items: center;
    }
    .legend-item { display: flex; align-items: center; gap: 6px; font-size: 0.80rem; font-weight: 600; color: #334155; }
    .legend-dot { width: 9px; height: 9px; border-radius: 50%; }
</style>
""",
    unsafe_allow_html=True,
)


def parse_uploaded_file(uploaded_file) -> str:
    try:
        if uploaded_file.name.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(uploaded_file.read()))
            text = "\n".join([page.extract_text() or "" for page in reader.pages])
            return text.strip()
        elif uploaded_file.name.endswith((".txt", ".md")):
            return uploaded_file.read().decode("utf-8").strip()
    except Exception as e:
        st.error(f"Error parsing file: {e}")
        return ""
    return ""


def format_latency(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms"


def generate_fsm_graph(data: dict) -> str:
    trace_map = {step.get("step"): step for step in data.get("trace", [])}
    escalated = data.get("escalated", False)
    complexity = data.get("complexity", "moderate").upper()
    confidence = data.get("confidence", 0.0) * 100
    total_lat = data.get("total_latency_ms", 0.0)
    total_cost = data.get("total_cost_usd", 0.0)

    triage_info = trace_map.get("local_ml_triage", {})
    t_lat = triage_info.get("latency_ms", 0.0)
    t_cost = triage_info.get("cost_usd", 0.0)

    has_rag = "rag_retrieval" in trace_map
    rag_info = trace_map.get("rag_retrieval", {})
    r_lat = rag_info.get("latency_ms", 0.0)
    r_cost = rag_info.get("cost_usd", 0.0)
    r_comp = rag_info.get("component", "Document RAG")

    has_calc = "calculator" in trace_map
    calc_info = trace_map.get("calculator", {})
    c_lat = calc_info.get("latency_ms", 1.0)
    c_cost = calc_info.get("cost_usd", 0.0)

    prim_info = trace_map.get("primary_generation", {})
    p_comp = prim_info.get("component", "Primary LLM").split("/")[-1]
    p_lat = prim_info.get("latency_ms", 0.0)
    p_cost = prim_info.get("cost_usd", 0.0)

    ver_info = trace_map.get("verifier_audit", {})
    v_lat = ver_info.get("latency_ms", 0.0)
    v_cost = ver_info.get("cost_usd", 0.0)

    esc_info = trace_map.get("escalation_120b", {})
    e_lat = esc_info.get("latency_ms", 0.0)
    e_cost = esc_info.get("cost_usd", 0.0)

    lat_str = f"{total_lat/1000:.2f}s" if total_lat >= 1000 else f"{total_lat:.1f}ms"

    dot = [
        "digraph NeuroRouteFSM {",
        "  rankdir=LR;",
        '  bgcolor="transparent";',
        '  ranksep="0.75";',
        '  nodesep="0.45";',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=10.5, penwidth=1.8, margin="0.22,0.14"];',
        '  edge [fontname="Helvetica", fontsize=9.5, penwidth=1.8, color="#94A3B8"];',
        '  start [label="USER PROMPT\\nIngested", shape=ellipse, fillcolor="#EEF2FF", color="#4F46E5", fontcolor="#1E1B4B"];',
        f'  triage [label="S1 · LOCAL TRIAGE\\nMiniLM-L6-v2 (CPU)\\n{t_lat:.1f} ms  |  ${t_cost:.6f}\\nTier: {complexity}", fillcolor="#ECFDF5", color="#10B981", fontcolor="#064E3B"];',
    ]

    pre_nodes = []
    if has_rag:
        dot.append(
            f'  rag [label="S2 · DOCUMENT RAG\\n{r_comp}\\n{r_lat:.1f} ms  |  ${r_cost:.6f}", fillcolor="#FFFBEB", color="#F59E0B", fontcolor="#78350F"];'
        )
        pre_nodes.append(("rag", " RAG "))
    if has_calc:
        dot.append(
            f'  calc [label="S2 · CALCULATOR\\nDeterministic Math\\n{c_lat:.1f} ms  |  ${c_cost:.6f}", fillcolor="#FFFBEB", color="#F59E0B", fontcolor="#78350F"];'
        )
        pre_nodes.append(("calc", " Math "))

    dot.append(
        f'  primary [label="S3 · PRIMARY LLM\\n{p_comp}\\n{p_lat:.1f} ms  |  ${p_cost:.6f}", fillcolor="#EFF6FF", color="#2563EB", fontcolor="#1E3A8A"];'
    )
    dot.append(
        f'  verifier [label="S4 · AUDITOR\\nConfidence: {confidence:.1f}%\\n{v_lat:.1f} ms  |  ${v_cost:.6f}", fillcolor="#F5F3FF", color="#7C3AED", fontcolor="#4C1D95"];'
    )

    if escalated:
        dot.append(
            f'  escalate [label="S5 · ESCALATION\\nGroq 120B Fallback\\n{e_lat:.1f} ms  |  ${e_cost:.6f}", fillcolor="#FEF2F2", color="#DC2626", fontcolor="#7F1D1D"];'
        )
    else:
        dot.append(
            '  escalate [label="S5 · ESCALATION\\nGroq 120B (Bypassed)\\n$0.000000", fillcolor="#F8FAFC", color="#CBD5E1", fontcolor="#64748B", style="rounded,dashed"];'
        )

    dot.append(
        f'  finish [label="VERIFIED OUTPUT\\n{lat_str}  |  ${total_cost:.6f}", shape=doublecircle, fillcolor="#ECFDF5", color="#059669", fontcolor="#064E3B"];'
    )

    dot.append('  start -> triage [label=" Dispatch "];')
    if pre_nodes:
        prev = "triage"
        for node_id, edge_lbl in pre_nodes:
            dot.append(f'  {prev} -> {node_id} [label="{edge_lbl}", color="#F59E0B", fontcolor="#B45309"];')
            prev = node_id
        dot.append(f'  {prev} -> primary [label=" Context ", color="#F59E0B", fontcolor="#B45309"];')
    else:
        dot.append('  triage -> primary [label=" Direct ", color="#10B981", fontcolor="#047857"];')

    dot.append('  primary -> verifier [label=" Audit ", color="#2563EB", fontcolor="#1D4ED8"];')

    if escalated:
        dot.append('  verifier -> escalate [label=" < 80% ", color="#DC2626", fontcolor="#B91C1C"];')
        dot.append('  escalate -> finish [label=" Corrected ", color="#DC2626", fontcolor="#B91C1C"];')
        dot.append('  verifier -> finish [style=dotted, color="#CBD5E1"];')
    else:
        dot.append('  verifier -> finish [label=" Approved ", color="#059669", fontcolor="#047857"];')
        dot.append('  verifier -> escalate [style=dotted, color="#CBD5E1"];')

    dot.append("}")
    return "\n".join(dot)


# ----------------- SESSION STATE -----------------
if "prompt_text" not in st.session_state:
    st.session_state.prompt_text = ""
if "route_result" not in st.session_state:
    st.session_state.route_result = None
if "compare_result" not in st.session_state:
    st.session_state.compare_result = None
if "benchmark_result" not in st.session_state:
    st.session_state.benchmark_result = None
if "triage_preview" not in st.session_state:
    st.session_state.triage_preview = None


# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("### ⚡ NeuroRoute")
    st.caption("Adaptive Inference Engine · v2.1")

    try:
        health_resp = requests.get(f"{BACKEND_URL}/health", timeout=2)
        if health_resp.status_code == 200:
            st.markdown('<div class="sidebar-status status-online">● Engine Backend: Online</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="sidebar-status status-degraded">▲ Engine Backend: Degraded</div>', unsafe_allow_html=True)
    except Exception:
        st.markdown('<div class="sidebar-status status-offline">✕ Engine Backend: Offline (8000)</div>', unsafe_allow_html=True)

    st.markdown("#### Routing Topology")
    st.markdown(
        """
    <div class="tier-spec-item">
        <span class="tier-spec-label">Local CPU Triage ($0.00)</span>
        <span class="tier-spec-model">all-MiniLM-L6-v2 (&lt;10ms)</span>
    </div>
    <div class="tier-spec-item">
        <span class="tier-spec-label">Tier 1 · Easy</span>
        <span class="tier-spec-model">groq/openai/gpt-oss-20b</span>
    </div>
    <div class="tier-spec-item">
        <span class="tier-spec-label">Tier 2 · Moderate (RAG &amp; Math)</span>
        <span class="tier-spec-model">gemini/gemini-2.0-flash</span>
    </div>
    <div class="tier-spec-item">
        <span class="tier-spec-label">Tier 3 · High-Risk</span>
        <span class="tier-spec-model">groq/openai/gpt-oss-120b</span>
    </div>
    <div class="tier-spec-item">
        <span class="tier-spec-label">Auditor Verifier</span>
        <span class="tier-spec-model">LLM-as-a-Judge Quality Gate</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    try:
        mem_resp = requests.get(f"{BACKEND_URL}/memory/learned", timeout=2)
        if mem_resp.status_code == 200:
            m_count = mem_resp.json().get("learned_count", 0)
            st.markdown("#### Self-Optimizing Memory")
            st.metric("Learned Edge Cases", m_count)
            if st.button("Reset Learned Memory", use_container_width=True):
                requests.delete(f"{BACKEND_URL}/memory/reset")
                st.rerun()
    except Exception:
        pass


# ----------------- CLEAN HEADER -----------------
st.markdown(
    """
<div class="nr-header">
    <div>
        <span class="nr-eyebrow">Adaptive AI Inference Architecture</span>
        <h1 class="nr-title">NeuroRoute</h1>
        <p class="nr-subtitle">
            Dynamic model tiering, semantic document RAG, deterministic math, and self-auditing auto-escalation.
        </p>
    </div>
    <div class="nr-header-badges">
        <span class="nr-tag">CPU Triage &lt;10ms</span>
        <span class="nr-tag">Token Cost Tracking</span>
        <span class="nr-tag">Self-Healing 120B</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

presets = {
    "-- Custom Query (Type Below) --": "",
    "Easy · Simple Greeting & Tone Check": "Hello, can you write a two-sentence motivational message?",
    "Moderate · Company Policy RAG Search": "What is the refund policy for annual subscriptions?",
    "Moderate · Deterministic Math Calculation": "Calculate 15% discount on $450 and add $35 shipping fee.",
    "High-Risk · Distributed Concurrency & Deadlocks": "Explain the difference between optimistic concurrency control and pessimistic locking with a concrete deadlock scenario.",
    "High-Risk · Multi-Agent Logic Riddle": "A farmer has 17 sheep and all but 9 run away. Then he buys 3 more. How many sheep does he have now? Explain step by step.",
}


def apply_preset():
    selected = st.session_state.selected_preset_key
    if selected in presets and presets[selected]:
        st.session_state.prompt_text = presets[selected]
        st.session_state.triage_preview = None


# ----------------- PROMPT COMPOSER -----------------
with st.container(border=True):
    col_select, col_reset = st.columns([5.5, 1])
    with col_select:
        st.selectbox(
            "Benchmark Scenario Preset",
            options=list(presets.keys()),
            key="selected_preset_key",
            on_change=apply_preset,
        )
    with col_reset:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        if st.button("Clear", use_container_width=True):
            st.session_state.prompt_text = ""
            st.session_state.route_result = None
            st.session_state.compare_result = None
            st.session_state.triage_preview = None
            st.rerun()

    user_query = st.text_area(
        "Query Prompt",
        key="prompt_text",
        height=92,
        placeholder="Ask a question, paste a math problem, or attach a document below...",
        label_visibility="collapsed",
    )

    with st.expander("Attach Document for Semantic RAG (PDF, TXT, MD)", expanded=False):
        uploaded_file = st.file_uploader(
            "Upload document",
            type=["pdf", "txt", "md"],
            help="Uploading a document automatically routes your query through Tier 2 RAG.",
            label_visibility="collapsed",
        )

    doc_text = ""
    if uploaded_file is not None:
        doc_text = parse_uploaded_file(uploaded_file)
        word_count = len(doc_text.split())
        st.markdown(
            f'<span class="attach-chip">Document attached: {html.escape(uploaded_file.name)} ({word_count} words)</span>',
            unsafe_allow_html=True,
        )

    col_btn1, col_btn2, col_btn3 = st.columns([1.2, 1.3, 1.1])
    run_full = col_btn1.button("Route & Execute", type="primary", use_container_width=True)
    run_compare = col_btn2.button("Compare vs Frontier 120B", use_container_width=True)
    run_preview = col_btn3.button("Fast Local Triage", use_container_width=True)


# ----------------- ACTION: LOCAL CPU TRIAGE -----------------
if run_preview:
    if not user_query.strip():
        st.warning("Enter a prompt before running local triage.")
    else:
        with st.spinner("Running local CPU triage..."):
            try:
                start_t = time.perf_counter()
                resp = requests.post(f"{BACKEND_URL}/triage-only", json={"query": user_query}, timeout=15)
                elapsed = round((time.perf_counter() - start_t) * 1000, 2)
                if resp.status_code == 200:
                    triage = resp.json()
                    if doc_text:
                        triage["complexity"] = "moderate"
                        triage["needs_retrieval"] = True
                    st.session_state.triage_preview = {
                        "data": triage,
                        "elapsed_ms": elapsed,
                        "has_doc": bool(doc_text),
                    }
                else:
                    st.error(f"Triage error: {resp.text}")
            except Exception as e:
                st.error(f"Backend connection failed: {e}")

if st.session_state.triage_preview:
    tp = st.session_state.triage_preview
    triage = tp["data"]
    tier_key = str(triage.get("complexity", "moderate")).lower()
    if "easy" in tier_key:
        t_badge = '<span class="pill pill-easy">Tier 1 · Easy</span>'
    elif "high" in tier_key:
        t_badge = '<span class="pill pill-high">Tier 3 · High-Risk</span>'
    else:
        t_badge = '<span class="pill pill-moderate">Tier 2 · Moderate</span>'

    rag_needed = tp["has_doc"] or triage.get("needs_retrieval")
    rag_txt = "Required" if rag_needed else "Skipped"
    rag_color = "#047857" if rag_needed else "#64748b"

    calc_needed = triage.get("needs_calculator")
    calc_txt = "Required" if calc_needed else "Skipped"
    calc_color = "#b45309" if calc_needed else "#64748b"

    budget_val = f"${triage.get('max_budget_usd', 0.05):.4f}"

    if triage.get("learned_match", False):
        status_chip = (
            f'<span class="pill pill-moderate">Promoted from Memory · '
            f'{html.escape(str(triage.get("learned_source", "")))}</span>'
        )
    else:
        status_chip = f'<span class="pill pill-ok">{tp["elapsed_ms"]} ms · $0.00 Cost</span>'

    st.markdown(
        f"""
    <div class="triage-card">
        <div class="triage-header">
            <span class="triage-title">Local ML Triage Preview</span>
            {status_chip}
        </div>
        <div class="triage-grid">
            <div class="triage-cell">
                <div class="triage-cell-lbl">Predicted Tier</div>
                <div class="triage-cell-val">{t_badge}</div>
            </div>
            <div class="triage-cell">
                <div class="triage-cell-lbl">RAG Retrieval</div>
                <div class="triage-cell-val" style="color: {rag_color};">{rag_txt}</div>
            </div>
            <div class="triage-cell">
                <div class="triage-cell-lbl">Calculator Tool</div>
                <div class="triage-cell-val" style="color: {calc_color};">{calc_txt}</div>
            </div>
            <div class="triage-cell">
                <div class="triage-cell-lbl">Max Budget</div>
                <div class="triage-cell-val mono">{budget_val}</div>
            </div>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


# ----------------- ACTION: FULL ROUTE & EXECUTE -----------------
if run_full:
    if not user_query.strip():
        st.warning("Enter a prompt before executing the pipeline.")
    else:
        with st.spinner("Routing through NeuroRoute inference engine..."):
            try:
                payload = {
                    "query": user_query,
                    "document_text": doc_text if doc_text else None,
                    "document_name": uploaded_file.name if uploaded_file else None,
                }
                resp = requests.post(f"{BACKEND_URL}/route", json=payload, timeout=60)
                if resp.status_code == 200:
                    st.session_state.route_result = resp.json()
                    st.session_state.compare_result = None
                    st.session_state.triage_preview = None
                else:
                    st.error(f"Routing request failed (HTTP {resp.status_code}): {resp.text}")
            except Exception as e:
                st.error(f"Execution failed: {e}")


# ----------------- ACTION: LIVE SIDE-BY-SIDE COMPARISON -----------------
if run_compare:
    if not user_query.strip():
        st.warning("Enter a prompt before running a comparison.")
    else:
        with st.spinner("Running side-by-side comparison against Direct Frontier 120B..."):
            try:
                payload = {
                    "query": user_query,
                    "document_text": doc_text if doc_text else None,
                    "document_name": uploaded_file.name if uploaded_file else None,
                }
                resp = requests.post(f"{BACKEND_URL}/compare", json=payload, timeout=90)
                if resp.status_code == 200:
                    comp_data = resp.json()
                    st.session_state.compare_result = comp_data
                    st.session_state.route_result = comp_data["neuroroute"]
                    st.session_state.triage_preview = None
                else:
                    st.error(f"Comparison request failed (HTTP {resp.status_code}): {resp.text}")
            except Exception as e:
                st.error(f"Comparison execution failed: {e}")


# ----------------- FOUR TABS VIEW -----------------
st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
tab_telemetry, tab_fsm, tab_trace, tab_benchmark = st.tabs([
    "Overview & Response",
    "Routing Graph",
    "Execution Trace",
    "Compare & Benchmarks",
])


# ================= TAB 1: TELEMETRY & RESPONSE =================
with tab_telemetry:
    if st.session_state.route_result:
        data = st.session_state.route_result
        trace = data.get("trace", [])

        # Extract per-hop timing & model details for clean breakdown
        triage_step = next((s for s in trace if s.get("step") == "local_ml_triage"), {})
        prim_step = next((s for s in trace if s.get("step") == "primary_generation"), {})
        ver_step = next((s for s in trace if s.get("step") == "verifier_audit"), {})
        esc_step = next((s for s in trace if s.get("step") == "escalation_120b"), {})

        raw_ms = float(data.get("total_latency_ms", 0.0))
        formatted_latency = format_latency(raw_ms)

        lat_parts = [f"Triage {triage_step.get('latency_ms', 0):.0f}ms"]
        if prim_step:
            lat_parts.append(f"LLM {prim_step.get('latency_ms', 0):.0f}ms")
        if ver_step:
            lat_parts.append(f"Audit {ver_step.get('latency_ms', 0):.0f}ms")
        if esc_step:
            lat_parts.append(f"120B {esc_step.get('latency_ms', 0):.0f}ms")
        latency_breakdown = " · ".join(lat_parts)

        tier_raw = str(data.get("complexity", "moderate")).lower()
        prim_model_full = prim_step.get("component", "Routed Model")
        prim_model_short = prim_model_full.split("/")[-1]

        if "easy" in tier_raw:
            tier_pill = '<span class="pill pill-easy">Tier 1 · Easy</span>'
            tier_dot = "#10b981"
        elif "high" in tier_raw:
            tier_pill = '<span class="pill pill-high">Tier 3 · High-Risk</span>'
            tier_dot = "#ef4444"
        else:
            tier_pill = '<span class="pill pill-moderate">Tier 2 · Moderate</span>'
            tier_dot = "#f59e0b"

        cost_usd = float(data.get("total_cost_usd", 0.0))
        formatted_cost = f"${cost_usd:.6f}"
        tokens_info = data.get("token_usage") or {}
        total_tokens = int(tokens_info.get("total_tokens", 0))
        p_tok = int(tokens_info.get("prompt_tokens", 0))
        c_tok = int(tokens_info.get("completion_tokens", 0))

        conf_val = max(0.0, min(100.0, float(data.get("confidence", 0.0)) * 100))
        escalated = bool(data.get("escalated", False))
        audit_pill = (
            '<span class="pill-esc">Auto-Escalated → 120B</span>'
            if escalated
            else '<span class="pill-ok">First-Pass Approved</span>'
        )

        # Compact Pipeline Journey Strip
        journey_items = []
        for s in trace:
            s_name = s.get("step", "")
            s_ms = float(s.get("latency_ms", 0.0))
            if s_name == "local_ml_triage":
                lbl = f"Triage ({s_ms:.0f}ms)"
            elif s_name == "rag_retrieval":
                lbl = f"RAG ({s_ms:.0f}ms)"
            elif s_name == "calculator":
                lbl = f"Math ({s_ms:.1f}ms)"
            elif s_name == "primary_generation":
                lbl = f"{s.get('component', 'LLM').split('/')[-1]} ({s_ms:.0f}ms)"
            elif s_name == "verifier_audit":
                lbl = f"Auditor ({conf_val:.0f}%)"
            elif s_name == "escalation_120b":
                lbl = f"120B Fallback ({s_ms:.0f}ms)"
            else:
                lbl = f"{s_name} ({s_ms:.0f}ms)"
            journey_items.append(f'<span class="journey-step">{html.escape(lbl)}</span>')

        journey_html = '<span class="journey-arrow">→</span>'.join(journey_items)
        st.markdown(
            f'<div class="journey-strip"><span class="journey-label">Execution Path</span>{journey_html}</div>',
            unsafe_allow_html=True,
        )

        # Clean 4-Card KPI Row
        st.markdown(
            f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Routed Tier</span>
                    <span class="kpi-dot" style="background: {tier_dot};"></span>
                </div>
                <div class="kpi-main">{tier_pill}</div>
                <div class="kpi-sub mono">{html.escape(prim_model_short)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Total Latency</span>
                    <span class="kpi-dot" style="background: #3b82f6;"></span>
                </div>
                <div class="kpi-main">{formatted_latency}</div>
                <div class="kpi-sub">{html.escape(latency_breakdown)}</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Actual Token Cost</span>
                    <span class="kpi-dot" style="background: #10b981;"></span>
                </div>
                <div class="kpi-main">{formatted_cost}</div>
                <div class="kpi-sub">{total_tokens:,} tokens ({p_tok:,} in · {c_tok:,} out)</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-top">
                    <span class="kpi-label">Audit &amp; Confidence</span>
                    <span class="kpi-dot" style="background: #7c3aed;"></span>
                </div>
                <div class="kpi-main">{conf_val:.1f}%</div>
                <div class="conf-track"><div class="conf-fill" style="width: {conf_val:.1f}%;"></div></div>
                <div class="kpi-sub" style="margin-top: 8px;">{audit_pill}</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            active_model_display = esc_step.get("component", prim_model_full) if escalated else prim_model_full
            st.markdown(
                f"""
                <div class="answer-topbar">
                    <span class="answer-heading">Verified Response</span>
                    <div class="answer-meta">
                        <span class="model-chip">{html.escape(str(active_model_display))}</span>
                        {audit_pill}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(data.get("final_answer", "*No answer returned*"))
    else:
        st.info("Enter a prompt above or select a preset, then click **Route & Execute** or **Compare vs Frontier 120B**.")


# ================= TAB 2: FSM DIAGRAM =================
with tab_fsm:
    if st.session_state.route_result:
        data = st.session_state.route_result
        st.caption("Dynamic computational pathway generated for this request, from CPU triage to audited output.")
        st.markdown(
            """
        <div class="legend-container">
            <span style="font-weight: 700; font-size: 0.80rem; color: #0f172a;">Nodes:</span>
            <div class="legend-item"><div class="legend-dot" style="background:#10B981;"></div> Local Triage</div>
            <div class="legend-item"><div class="legend-dot" style="background:#F59E0B;"></div> RAG / Calculator</div>
            <div class="legend-item"><div class="legend-dot" style="background:#2563EB;"></div> Primary LLM</div>
            <div class="legend-item"><div class="legend-dot" style="background:#7C3AED;"></div> Auditor</div>
            <div class="legend-item"><div class="legend-dot" style="background:#DC2626;"></div> 120B Escalation</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
        dot_code = generate_fsm_graph(data)
        st.graphviz_chart(dot_code, use_container_width=True)
    else:
        st.info("Execute a query to visualize the dynamic routing graph.")


# ================= TAB 3: DEEP TRACE =================
with tab_trace:
    if st.session_state.route_result:
        data = st.session_state.route_result
        st.caption("Hop-by-hop latency, exact token accounting, and auditor evaluation logs.")
        for idx, step in enumerate(data.get("trace", []), start=1):
            s_name = step.get("step", "Step")
            s_comp = step.get("component", "Component")
            s_lat = float(step.get("latency_ms", 0.0))
            s_cost = float(step.get("cost_usd", 0.0))
            s_tok = step.get("tokens", {})

            with st.expander(
                f"{idx:02d} · {s_name} — {s_comp}  ({s_lat:,.1f} ms | ${s_cost:.6f})",
                expanded=(idx <= 2 or "critique" in step),
            ):
                tok_html = ""
                if isinstance(s_tok, dict) and (s_tok.get("prompt", 0) > 0 or s_tok.get("completion", 0) > 0):
                    tok_html = (
                        f'<span class="hop-chip">Tokens: {s_tok.get("prompt", 0):,} in · '
                        f'{s_tok.get("completion", 0):,} out</span>'
                    )
                conf_html = ""
                if "confidence" in step:
                    conf_html = f'<span class="hop-chip">Confidence: {step.get("confidence") * 100:.1f}%</span>'

                st.markdown(
                    f"""
                    <div class="hop-chips">
                        <span class="hop-chip">Component: {html.escape(str(s_comp))}</span>
                        <span class="hop-chip">Latency: {s_lat:,.1f} ms</span>
                        <span class="hop-chip">Cost: ${s_cost:.8f}</span>
                        {tok_html}
                        {conf_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if "critique" in step:
                    st.markdown(
                        f'<div class="critique-box"><strong>Auditor Critique:</strong> {html.escape(str(step.get("critique")))}</div>',
                        unsafe_allow_html=True,
                    )

                if "output" in step:
                    out = step["output"]
                    if isinstance(out, dict):
                        st.json(out)
                    else:
                        st.code(str(out), language="text")
    else:
        st.info("Execute a query to inspect hop-by-hop execution traces.")


# ================= TAB 4: BENCHMARK & COMPARISON =================
with tab_benchmark:
    if st.session_state.compare_result:
        cmp = st.session_state.compare_result
        nr = cmp["neuroroute"]
        base = cmp["baseline"]
        delta = cmp["comparison"]

        st.markdown("#### Live Query Comparison: NeuroRoute vs. Direct Frontier 120B")
        st.caption(f"Prompt: \"{cmp.get('query')}\"")

        c1, c2, c3 = st.columns(3)
        c1.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #10b981;">
                <div class="bench-lbl" style="color: #047857;">Cost Savings</div>
                <div class="bench-val" style="color: #047857;">{delta.get('savings_pct')}% saved</div>
                <div class="bench-sub">${nr['total_cost_usd']:.6f} vs ${base['total_cost_usd']:.6f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #2563eb;">
                <div class="bench-lbl" style="color: #1d4ed8;">Latency Speedup</div>
                <div class="bench-val" style="color: #1d4ed8;">{delta.get('speedup_pct')}% faster</div>
                <div class="bench-sub">{format_latency(nr['total_latency_ms'])} vs {format_latency(base['total_latency_ms'])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #7c3aed;">
                <div class="bench-lbl" style="color: #6d28d9;">Verified Quality</div>
                <div class="bench-val" style="color: #6d28d9;">{delta.get('neuro_conf')}% vs {delta.get('baseline_conf')}%</div>
                <div class="bench-sub">NeuroRoute vs Frontier confidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

        nr_prim = next((s for s in nr.get("trace", []) if s.get("step") == "primary_generation"), {})
        nr_model = nr_prim.get("component", "Selected Model").split("/")[-1]

        col_left, col_right = st.columns(2)
        with col_left:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="answer-topbar">
                        <span class="answer-heading" style="color: #1d4ed8;">NeuroRoute · {nr.get('complexity', '').upper()}</span>
                        <span class="model-chip">{html.escape(str(nr_model))} · ${nr['total_cost_usd']:.6f} · {format_latency(nr['total_latency_ms'])}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(nr.get("final_answer", ""))

        with col_right:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div class="answer-topbar">
                        <span class="answer-heading" style="color: #475569;">Direct Frontier (120B)</span>
                        <span class="pill pill-neutral mono">{html.escape(str(base['model']))} · ${base['total_cost_usd']:.6f} · {format_latency(base['total_latency_ms'])}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(base.get("final_answer", ""))

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    st.markdown("#### Standardized 6-Query Benchmark Suite")
    st.caption("Evaluate Easy, Moderate, and High-Risk prompts against an unrouted Frontier 120B baseline.")

    col_bench_btn, _ = st.columns([2, 3])
    with col_bench_btn:
        run_bench = st.button("Run Full Benchmark Suite (6 Prompts)", use_container_width=True)

    if run_bench:
        with st.spinner("Executing comparative benchmark suite..."):
            try:
                b_resp = requests.get(f"{BACKEND_URL}/benchmark/run", timeout=90)
                if b_resp.status_code == 200:
                    st.session_state.benchmark_result = b_resp.json()
                else:
                    st.error(f"Benchmark run failed: {b_resp.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")

    if st.session_state.benchmark_result:
        b_data = st.session_state.benchmark_result
        summ = b_data.get("summary", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #10b981;">
                <div class="bench-lbl" style="color: #047857;">Aggregate Savings</div>
                <div class="bench-val" style="color: #047857;">{summ.get('overall_cost_savings_pct', 0)}%</div>
                <div class="bench-sub">${summ.get('total_neuro_cost', 0):.6f} vs ${summ.get('total_baseline_cost', 0):.6f}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #2563eb;">
                <div class="bench-lbl" style="color: #1d4ed8;">Overall Speedup</div>
                <div class="bench-val" style="color: #1d4ed8;">{summ.get('overall_speedup_pct', 0)}%</div>
                <div class="bench-sub">{summ.get('avg_neuro_latency_ms', 0):.0f} ms vs {summ.get('avg_baseline_latency_ms', 0):.0f} ms</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c3.markdown(
            f"""
            <div class="bench-card" style="border-top: 4px solid #7c3aed;">
                <div class="bench-lbl" style="color: #6d28d9;">Quality Score</div>
                <div class="bench-val" style="color: #6d28d9;">{summ.get('avg_neuro_confidence', 0)}%</div>
                <div class="bench-sub">vs {summ.get('avg_baseline_confidence', 0)}% baseline</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c4.markdown(
            """
            <div class="bench-card" style="border-top: 4px solid #f59e0b;">
                <div class="bench-lbl" style="color: #b45309;">Efficiency Status</div>
                <div class="bench-val" style="color: #b45309;">Optimal</div>
                <div class="bench-sub">Parity quality · lower spend</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        rows = b_data.get("rows", [])
        if rows:
            df = pd.DataFrame(rows)
            df = df[
                [
                    "type",
                    "query",
                    "routed_tier",
                    "neuro_cost",
                    "baseline_cost",
                    "cost_savings_pct",
                    "neuro_latency_ms",
                    "baseline_latency_ms",
                ]
            ]
            df.columns = [
                "Category",
                "Query",
                "NeuroRoute Tier",
                "NeuroRoute ($)",
                "Frontier 120B ($)",
                "Cost Saved (%)",
                "NeuroRoute (ms)",
                "Frontier 120B (ms)",
            ]
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "NeuroRoute ($)": st.column_config.NumberColumn(format="$%.6f"),
                    "Frontier 120B ($)": st.column_config.NumberColumn(format="$%.6f"),
                    "Cost Saved (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    "NeuroRoute (ms)": st.column_config.NumberColumn(format="%.0f ms"),
                    "Frontier 120B (ms)": st.column_config.NumberColumn(format="%.0f ms"),
                },
            )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)
    st.markdown("#### Self-Optimizing Feedback Loop · Learned Memory")
    try:
        mem_resp = requests.get(f"{BACKEND_URL}/memory/learned", timeout=2)
        if mem_resp.status_code == 200:
            m_items = mem_resp.json().get("memory", [])
            if m_items:
                st.success(f"**{len(m_items)} edge cases learned dynamically** from past escalations.")
                for i, item in enumerate(reversed(m_items), 1):
                    with st.expander(f"Learned Failure #{i}: \"{item.get('query')}\""):
                        st.markdown(f"**Auditor Critique:** {item.get('critique', 'Low confidence trigger')}")
                        st.caption("Status: Centroid updated. Future similar queries route directly to High-Risk.")
            else:
                st.info("No failure escalations recorded yet. Hard prompts that trigger auto-escalation are automatically logged and learned here.")
    except Exception:
        pass
