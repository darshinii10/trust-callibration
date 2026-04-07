import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from envs.trust_env import TrustCalibrationEnv


st.set_page_config(
    page_title="Trust Calibration AI",
    layout="wide",
)

# -----------------------------
# Color palette from your image
# -----------------------------
BG = "#171F22"
CARD = "#636467"
CARD_ALT = "#666B64"
TEXT = "#C1D1CF"
ACCENT = "#748B91"
BORDER = "#748B91"

SUCCESS = "#16a34a"
WARNING = "#f59e0b"
DANGER = "#dc2626"
INFO = "#60a5fa"


ACTION_NAMES = [
    "Balanced",
    "Trust Detectors",
    "Trust Rules",
    "Suppress Unreliable",
    "Conservative",
    "Aggressive",
    "Defensive",
    "Evidence-Driven",
]


def inject_css():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: linear-gradient(180deg, {BG} 0%, #0f1518 100%);
            color: {TEXT};
        }}

        html, body, [class*="css"] {{
            color: {TEXT};
        }}

        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}

        h1, h2, h3, h4 {{
            color: {TEXT} !important;
            letter-spacing: 0.3px;
        }}

        .stCaption, p, label, div {{
            color: {TEXT};
        }}

        div[data-testid="stMetric"] {{
            background: rgba(99, 100, 103, 0.18);
            border: 1px solid rgba(116, 139, 145, 0.35);
            padding: 14px;
            border-radius: 16px;
            box-shadow: 0 0 16px rgba(116, 139, 145, 0.10);
        }}

        div[data-testid="stMetricLabel"] {{
            color: {TEXT} !important;
            opacity: 0.85;
        }}

        div[data-testid="stMetricValue"] {{
            color: #ffffff !important;
        }}

        .stButton > button {{
            width: 100%;
            border-radius: 14px;
            border: 1px solid {BORDER};
            background: linear-gradient(135deg, rgba(116,139,145,0.18), rgba(99,100,103,0.18));
            color: {TEXT};
            font-weight: 600;
            padding: 0.7rem 1rem;
            box-shadow: 0 0 14px rgba(116, 139, 145, 0.16);
        }}

        .stButton > button:hover {{
            border-color: {TEXT};
            color: white;
        }}

        div[data-baseweb="select"] > div {{
            background-color: rgba(99, 100, 103, 0.16) !important;
            border: 1px solid rgba(116, 139, 145, 0.35) !important;
            border-radius: 14px !important;
            color: {TEXT} !important;
        }}

        .stAlert {{
            border-radius: 16px;
            border: 1px solid rgba(116, 139, 145, 0.35);
            background-color: rgba(99, 100, 103, 0.16);
        }}

        hr {{
            border: none;
            border-top: 1px solid rgba(116, 139, 145, 0.25);
            margin: 1rem 0;
        }}

        .panel {{
            background: linear-gradient(135deg, rgba(99,100,103,0.18), rgba(102,107,100,0.10));
            border: 1px solid rgba(116, 139, 145, 0.28);
            border-radius: 18px;
            padding: 18px;
            margin-bottom: 16px;
            box-shadow: 0 0 18px rgba(116,139,145,0.08);
        }}

        .hero {{
            background: linear-gradient(135deg, rgba(99,100,103,0.20), rgba(23,31,34,0.95));
            border: 1px solid rgba(116, 139, 145, 0.35);
            border-radius: 22px;
            padding: 24px 28px;
            margin-bottom: 20px;
            box-shadow: 0 0 24px rgba(116,139,145,0.12);
        }}

        .decision-box {{
            border-radius: 18px;
            padding: 20px;
            text-align: center;
            font-size: 32px;
            font-weight: 800;
            color: white;
            border: 1px solid rgba(255,255,255,0.12);
            box-shadow: 0 0 22px rgba(116,139,145,0.16);
            margin-bottom: 12px;
        }}

        .source-card {{
            background: rgba(99,100,103,0.14);
            border: 1px solid rgba(116,139,145,0.28);
            border-radius: 16px;
            padding: 14px;
            margin-bottom: 12px;
        }}

        .small-label {{
            font-size: 12px;
            opacity: 0.75;
            margin-bottom: 6px;
        }}

        .big-value {{
            font-size: 26px;
            font-weight: 800;
            color: white;
        }}

        .graph-wrap {{
            background: rgba(99,100,103,0.10);
            border: 1px solid rgba(116,139,145,0.22);
            border-radius: 18px;
            padding: 12px 12px 4px 12px;
            margin-bottom: 14px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def safe_bool(value, default=False):
    try:
        return bool(value)
    except Exception:
        return default


def get_decision_color(decision: str) -> str:
    mapping = {
        "IGNORE": SUCCESS,
        "INVESTIGATE": WARNING,
        "ESCALATE": DANGER,
    }
    return mapping.get(str(decision).upper(), INFO)


def get_status_badge(label: str, value: str, color: str) -> str:
    return f"""
    <div class="panel">
        <div class="small-label">{label}</div>
        <div style="font-size: 24px; font-weight: 800; color: {color};">{value}</div>
    </div>
    """


def render_metric_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="panel">
            <div class="small-label">{label}</div>
            <div style="font-size: 24px; font-weight: 800; color: white;">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_state():
    if "env" not in st.session_state:
        st.session_state.env = TrustCalibrationEnv()
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "last_info" not in st.session_state:
        st.session_state.last_info = {}
    if "last_observation" not in st.session_state:
        st.session_state.last_observation = None
    if "has_reset" not in st.session_state:
        st.session_state.has_reset = False
    if "history" not in st.session_state:
        st.session_state.history = []


def run_reset():
    try:
        observation, info = st.session_state.env.reset()
        st.session_state.last_result = {
            "mode": "reset",
            "observation": observation.tolist() if hasattr(observation, "tolist") else observation,
            "info": info,
        }
        st.session_state.last_info = info or {}
        st.session_state.last_observation = observation
        st.session_state.has_reset = True
        st.session_state.history = []
        st.success("Environment reset successful.")
    except Exception as e:
        st.error(f"Reset failed: {e}")


def run_step(action: int):
    if not st.session_state.has_reset:
        st.warning("Reset the environment first.")
        return

    try:
        observation, reward, terminated, truncated, info = st.session_state.env.step(action)
        result = {
            "mode": "step",
            "action": action,
            "action_name": ACTION_NAMES[action] if 0 <= action < len(ACTION_NAMES) else str(action),
            "observation": observation.tolist() if hasattr(observation, "tolist") else observation,
            "reward": safe_float(reward),
            "terminated": safe_bool(terminated),
            "truncated": safe_bool(truncated),
            "info": info,
        }

        st.session_state.last_result = result
        st.session_state.last_info = info or {}
        st.session_state.last_observation = observation

        history_row = {
            "step": len(st.session_state.history) + 1,
            "reward": safe_float(reward),
            "conflict": safe_float(info.get("conflict", 0.0)),
            "uncertainty": safe_float(info.get("uncertainty", 0.0)),
            "fused_score": safe_float(info.get("fused_score", 0.0)),
            "ensemble_score": safe_float(info.get("ensemble_score", 0.0)),
        }

        trust_weights = info.get("trust_weights", {}) or {}
        for key, value in trust_weights.items():
            history_row[f"trust_{key}"] = safe_float(value)

        st.session_state.history.append(history_row)
        st.success("Step executed successfully.")
    except Exception as e:
        st.error(f"Step failed: {e}")


def render_source_section(info: dict):
    scores = info.get("source_scores", {}) or {}
    confidences = info.get("source_confidences", {}) or {}
    weights = info.get("trust_weights", {}) or {}
    suppression = info.get("suppression_flags", {}) or {}

    if not scores and not confidences and not weights:
        st.info("Source-level details will appear after stepping the environment.")
        return

    all_sources = list(scores.keys())
    if not all_sources:
        all_sources = list(confidences.keys()) or list(weights.keys()) or list(suppression.keys())

    cols = st.columns(2)
    for idx, source in enumerate(all_sources):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="source-card">
                    <div style="font-size: 18px; font-weight: 700; margin-bottom: 10px;">{source}</div>
                    <div class="small-label">Score</div>
                    <div class="big-value">{safe_float(scores.get(source)):.3f}</div>
                    <div class="small-label" style="margin-top: 10px;">Confidence</div>
                    <div class="big-value">{safe_float(confidences.get(source)):.3f}</div>
                    <div class="small-label" style="margin-top: 10px;">Trust Weight</div>
                    <div class="big-value">{safe_float(weights.get(source)):.3f}</div>
                    <div class="small-label" style="margin-top: 10px;">Suppressed</div>
                    <div style="font-weight: 700; color: {"#fca5a5" if suppression.get(source, False) else "#86efac"};">
                        {"Yes" if suppression.get(source, False) else "No"}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, safe_float(weights.get(source), 0.0))))


def render_reward_breakdown(info: dict):
    reward_breakdown = info.get("reward_breakdown", {}) or {}
    if not reward_breakdown:
        st.info("Reward breakdown will appear after stepping the environment.")
        return

    cols = st.columns(min(5, max(1, len(reward_breakdown))))
    for idx, (key, value) in enumerate(reward_breakdown.items()):
        with cols[idx % len(cols)]:
            st.metric(key.replace("_", " ").title(), f"{safe_float(value):.3f}")


def render_top_panel(result: dict, info: dict):
    decision = str(info.get("decision", "N/A"))
    decision_color = get_decision_color(decision)
    reward = safe_float(result.get("reward", 0.0))
    true_class = str(info.get("true_class", "N/A"))
    action_name = str(result.get("action_name", info.get("action_name", "N/A")))
    scenario_type = str(info.get("scenario_type", "N/A"))
    difficulty = str(info.get("difficulty", "N/A"))

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(get_status_badge("Final Decision", decision, decision_color), unsafe_allow_html=True)
    with c2:
        render_metric_card("Reward", f"{reward:.3f}")
    with c3:
        render_metric_card("True Class", true_class)

    c4, c5, c6 = st.columns(3)
    with c4:
        render_metric_card("Action Strategy", action_name)
    with c5:
        render_metric_card("Scenario", scenario_type)
    with c6:
        render_metric_card("Difficulty", difficulty)


def render_signal_summary(info: dict):
    fused_score = safe_float(info.get("fused_score", 0.0))
    conflict = safe_float(info.get("conflict", 0.0))
    uncertainty = safe_float(info.get("uncertainty", 0.0))
    ensemble_score = safe_float(info.get("ensemble_score", 0.0))

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Fused Score", f"{fused_score:.3f}")
        st.progress(max(0.0, min(1.0, fused_score)))
    with c2:
        st.metric("Conflict", f"{conflict:.3f}")
        st.progress(max(0.0, min(1.0, conflict)))
    with c3:
        st.metric("Uncertainty", f"{uncertainty:.3f}")
        st.progress(max(0.0, min(1.0, uncertainty)))
    with c4:
        st.metric("Ensemble Score", f"{ensemble_score:.3f}")
        st.progress(max(0.0, min(1.0, ensemble_score)))


def render_trend_graphs():
    history = st.session_state.history
    if not history:
        st.info("Graphs will appear after you take at least one step.")
        return

    df = pd.DataFrame(history)
    st.markdown("### Trend Graphs")

    graph_config = {
        "displaylogo": False,
        "responsive": True,
        "modeBarButtonsToRemove": [
            "lasso2d",
            "select2d",
            "autoScale2d",
            "toggleSpikelines",
        ],
    }

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="graph-wrap">', unsafe_allow_html=True)

        trust_cols = [c for c in df.columns if c.startswith("trust_")]
        if trust_cols:
            fig1 = go.Figure()
            for col in trust_cols:
                fig1.add_trace(
                    go.Scatter(
                        x=df["step"],
                        y=df[col],
                        mode="lines+markers",
                        name=col.replace("trust_", ""),
                    )
                )

            fig1.update_layout(
                title="Trust Weight Trends",
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(99,100,103,0.08)",
                font=dict(color=TEXT),
                xaxis=dict(
                    title="Step",
                    gridcolor="rgba(193,209,207,0.10)",
                    zeroline=False,
                ),
                yaxis=dict(
                    title="Trust Weight",
                    range=[0, 1],
                    gridcolor="rgba(193,209,207,0.10)",
                    zeroline=False,
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                    bgcolor="rgba(0,0,0,0)",
                ),
                margin=dict(l=40, r=20, t=80, b=40),
            )

            st.plotly_chart(fig1, use_container_width=True, config=graph_config)
        else:
            st.info("Trust weight data not available yet.")

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="graph-wrap">', unsafe_allow_html=True)

        fig2 = go.Figure()
        for col in ["reward", "conflict", "uncertainty"]:
            if col in df.columns:
                fig2.add_trace(
                    go.Scatter(
                        x=df["step"],
                        y=df[col],
                        mode="lines+markers",
                        name=col.replace("_", " ").title(),
                    )
                )

        fig2.update_layout(
            title="Reward / Conflict / Uncertainty",
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(99,100,103,0.08)",
            font=dict(color=TEXT),
            xaxis=dict(
                title="Step",
                gridcolor="rgba(193,209,207,0.10)",
                zeroline=False,
            ),
            yaxis=dict(
                title="Value",
                gridcolor="rgba(193,209,207,0.10)",
                zeroline=False,
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="left",
                x=0,
                bgcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=40, r=20, t=80, b=40),
        )

        st.plotly_chart(fig2, use_container_width=True, config=graph_config)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Episode Step Table")
    display_cols = ["step", "reward", "conflict", "uncertainty", "fused_score", "ensemble_score"]
    existing = [c for c in display_cols if c in df.columns]
    st.dataframe(df[existing], use_container_width=True, hide_index=True)


def main():
    init_state()
    inject_css()

    st.markdown(
        """
        <div class="hero">
            <div style="font-size: 46px; font-weight: 900; text-align:center; color: #C1D1CF;">
                Trust Calibration AI
            </div>
            <div style="text-align:center; font-size: 18px; opacity: 0.9; margin-top: 6px;">
                Adaptive decision intelligence under noisy, conflicting, and adversarial signals.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 2])

    with left:
        st.subheader("Controls")

        if st.button("Reset Environment", use_container_width=True):
            run_reset()

        action = st.selectbox(
            "Select Trust Strategy",
            list(range(8)),
            format_func=lambda x: f"{x} - {ACTION_NAMES[x]}",
        )

        if st.button("Step", use_container_width=True):
            run_step(action)

        st.markdown("---")
        st.subheader("How it works")
        st.markdown(
            """
            1. Reset the environment  
            2. Choose a trust strategy  
            3. Step once to see the decision outcome  
            """
        )

        if st.session_state.last_result is not None:
            st.markdown("---")
            st.subheader("Raw Output")
            st.json(st.session_state.last_result)

    with right:
        result = st.session_state.last_result
        info = st.session_state.last_info or {}

        if result is None:
            st.info("Reset the environment to start the demo.")
            return

        if result.get("mode") == "reset":
            st.subheader("Environment Initialized")
            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric_card("Scenario", str(info.get("scenario_type", "N/A")))
            with c2:
                render_metric_card("Difficulty", str(info.get("difficulty", "N/A")))
            with c3:
                render_metric_card("True Class", str(info.get("true_class", "N/A")))

            st.markdown("### Initial Observation")
            obs = result.get("observation", [])
            if isinstance(obs, list):
                st.write(f"Observation length: {len(obs)}")
                st.json(obs[:12] if len(obs) > 12 else obs)
            else:
                st.json(obs)
            return

        st.subheader("Decision Overview")
        render_top_panel(result, info)

        decision = str(info.get("decision", "N/A"))
        decision_color = get_decision_color(decision)
        st.markdown(
            f"""
            <div class="decision-box" style="background: linear-gradient(135deg, {decision_color}, rgba(23,31,34,0.95));">
                {decision}
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Signal Summary")
        render_signal_summary(info)

        explanation = info.get("explanation", "")
        if explanation:
            st.markdown("### Explanation")
            st.info(explanation)

        render_trend_graphs()

        st.markdown("### Source Analysis")
        render_source_section(info)

        st.markdown("### Reward Breakdown")
        render_reward_breakdown(info)

        st.markdown("### Outcome Flags")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Correct Decision", "Yes" if info.get("decision_correct", False) else "No")
        with c2:
            st.metric("False Escalation", "Yes" if info.get("false_escalation", False) else "No")
        with c3:
            st.metric("Missed Threat", "Yes" if info.get("missed_threat", False) else "No")


if __name__ == "__main__":
    main()