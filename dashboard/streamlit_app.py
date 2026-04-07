"""
Enhanced Streamlit dashboard for Trust Calibration visualization with perfect text visibility.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import json

from envs.trust_env import TrustCalibrationEnv
from agents.ppo_agent import PPOAgent
from training.baseline import BaselineAgent


# Page configuration
st.set_page_config(
    page_title="Trust Calibration AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for perfect visibility
st.markdown("""
<style>
    /* Main background */
    .main {
        background-color: #0E1117;
    }
    
    /* Sidebar styling */
    .css-1d391kg, [data-testid="stSidebar"] {
        background-color: #1a1f2e;
    }
    
    /* Headers */
    h1 {
        color: #00d4ff !important;
        font-size: 2.5rem !important;
        font-weight: 700 !important;
        text-shadow: 0 0 10px rgba(0, 212, 255, 0.3);
        margin-bottom: 0.5rem !important;
    }
    
    h2 {
        color: #4dd0e1 !important;
        font-size: 1.8rem !important;
        font-weight: 600 !important;
        margin-top: 2rem !important;
        margin-bottom: 1rem !important;
    }
    
    h3 {
        color: #80deea !important;
        font-size: 1.4rem !important;
        font-weight: 600 !important;
    }
    
    /* Metric cards */
    [data-testid="stMetricValue"] {
        color: #00ff88 !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: #b0bec5 !important;
        font-size: 1.1rem !important;
        font-weight: 500 !important;
    }
    
    /* Text elements */
    p, div, span, label {
        color: #e0e0e0 !important;
    }
    
    /* Strong emphasis */
    strong {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    /* Info boxes */
    .stAlert {
        background-color: rgba(0, 212, 255, 0.1) !important;
        border: 1px solid #00d4ff !important;
        color: #ffffff !important;
    }
    
    /* Success boxes */
    .stSuccess {
        background-color: rgba(0, 255, 136, 0.1) !important;
        border: 1px solid #00ff88 !important;
        color: #ffffff !important;
    }
    
    /* Warning boxes */
    .stWarning {
        background-color: rgba(255, 179, 0, 0.1) !important;
        border: 1px solid #ffb300 !important;
        color: #ffffff !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: #ffffff !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3) !important;
        transition: all 0.3s ease !important;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4) !important;
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        background-color: #2d3748 !important;
        color: #ffffff !important;
        border: 1px solid #4a5568 !important;
        font-size: 1rem !important;
    }
    
    /* Radio buttons */
    .stRadio > label {
        color: #e0e0e0 !important;
        font-size: 1.1rem !important;
        font-weight: 500 !important;
    }
    
    /* Dataframe */
    .dataframe {
        color: #ffffff !important;
        font-size: 0.95rem !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #2d3748 !important;
        color: #ffffff !important;
        font-size: 1.1rem !important;
        font-weight: 600 !important;
    }
    
    /* Code blocks */
    code {
        background-color: #2d3748 !important;
        color: #00ff88 !important;
        padding: 0.2rem 0.4rem !important;
        border-radius: 4px !important;
        font-size: 0.95rem !important;
    }
    
    /* Custom metric cards */
    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #2d3748 100%);
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #4a5568;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        margin-bottom: 1rem;
    }
    
    .metric-title {
        color: #b0bec5;
        font-size: 0.9rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.5rem;
    }
    
    .metric-value {
        color: #00ff88;
        font-size: 2.5rem;
        font-weight: 700;
        line-height: 1;
    }
    
    .metric-subtitle {
        color: #80deea;
        font-size: 0.85rem;
        margin-top: 0.5rem;
    }
    
    /* Decision badge */
    .decision-badge {
        display: inline-block;
        padding: 0.75rem 1.5rem;
        border-radius: 8px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        margin: 1rem 0;
    }
    
    .decision-ignore {
        background: linear-gradient(135deg, #00c853 0%, #00e676 100%);
        color: #000000;
    }
    
    .decision-investigate {
        background: linear-gradient(135deg, #ffa726 0%, #ffb74d 100%);
        color: #000000;
    }
    
    .decision-escalate {
        background: linear-gradient(135deg, #e53935 0%, #ef5350 100%);
        color: #ffffff;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize session state variables."""
    if 'env' not in st.session_state:
        st.session_state.env = None
    if 'ppo_agent' not in st.session_state:
        st.session_state.ppo_agent = None
    if 'baseline_agent' not in st.session_state:
        st.session_state.baseline_agent = BaselineAgent()
    if 'episode_history' not in st.session_state:
        st.session_state.episode_history = []
    if 'current_obs' not in st.session_state:
        st.session_state.current_obs = None
    if 'current_info' not in st.session_state:
        st.session_state.current_info = {}


def load_ppo_model(model_path: str):
    """Load PPO model."""
    if Path(model_path).exists():
        agent = PPOAgent(observation_dim=27, action_dim=8, hidden_dim=128)
        agent.load(model_path)
        agent.eval_mode()
        return agent
    return None


def create_source_gauge(source_name: str, score: float, confidence: float):
    """Create an individual source gauge chart."""
    fig = go.Figure()
    
    # Score gauge
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=score,
        title={'text': f"<b>{source_name.replace('_', ' ').title()}</b><br><span style='font-size:0.8em;color:#b0bec5'>Threat Score</span>", 
               'font': {'size': 16, 'color': '#ffffff'}},
        number={'font': {'size': 28, 'color': '#00ff88'}, 'suffix': ''},
        gauge={
            'axis': {'range': [0, 1], 'tickwidth': 2, 'tickcolor': '#4a5568'},
            'bar': {'color': '#00ff88', 'thickness': 0.75},
            'bgcolor': '#1a1f2e',
            'borderwidth': 2,
            'bordercolor': '#4a5568',
            'steps': [
                {'range': [0, 0.3], 'color': 'rgba(0, 200, 83, 0.2)'},
                {'range': [0.3, 0.6], 'color': 'rgba(255, 167, 38, 0.2)'},
                {'range': [0.6, 1], 'color': 'rgba(229, 57, 53, 0.2)'}
            ],
            'threshold': {
                'line': {'color': '#ffffff', 'width': 3},
                'thickness': 0.75,
                'value': confidence
            }
        }
    ))
    
    fig.update_layout(
        height=220,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#ffffff'}
    )
    
    return fig


def create_trust_weights_radar(trust_weights: dict, suppression_flags: dict):
    """Create radar chart for trust weights."""
    sources = list(trust_weights.keys())
    weights = list(trust_weights.values())
    
    # Color based on suppression
    colors = ['#ff4444' if suppression_flags.get(s, False) else '#00ff88' for s in sources]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=weights,
        theta=[s.replace('_', ' ').title() for s in sources],
        fill='toself',
        fillcolor='rgba(0, 255, 136, 0.2)',
        line=dict(color='#00ff88', width=3),
        marker=dict(size=10, color=colors, line=dict(color='#ffffff', width=2)),
        name='Trust Weights'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor='#4a5568',
                tickfont=dict(size=12, color='#b0bec5')
            ),
            angularaxis=dict(
                gridcolor='#4a5568',
                linecolor='#4a5568',
                tickfont=dict(size=12, color='#ffffff', family='Arial Black')
            ),
            bgcolor='rgba(0,0,0,0)'
        ),
        showlegend=False,
        height=350,
        margin=dict(l=80, r=80, t=40, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#ffffff'}
    )
    
    return fig


def create_fused_score_gauge(fused_score: float):
    """Create main fused score gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=fused_score,
        title={'text': "<b>Weighted Ensemble Score</b>", 'font': {'size': 20, 'color': '#ffffff'}},
        number={'font': {'size': 48, 'color': '#00d4ff'}, 'valueformat': '.3f'},
        gauge={
            'axis': {'range': [0, 1], 'tickwidth': 3, 'tickcolor': '#ffffff'},
            'bar': {'color': '#00d4ff', 'thickness': 0.8},
            'bgcolor': '#1a1f2e',
            'borderwidth': 3,
            'bordercolor': '#00d4ff',
            'steps': [
                {'range': [0, 0.3], 'color': 'rgba(0, 200, 83, 0.3)', 'name': 'LOW'},
                {'range': [0.3, 0.6], 'color': 'rgba(255, 179, 0, 0.3)', 'name': 'MEDIUM'},
                {'range': [0.6, 1], 'color': 'rgba(229, 57, 53, 0.3)', 'name': 'HIGH'}
            ],
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=40, r=40, t=80, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#ffffff'}
    )
    
    return fig


def create_metrics_gauge(value: float, title: str, color: str):
    """Create compact metric gauge."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        title={'text': f"<b>{title}</b>", 'font': {'size': 14, 'color': '#ffffff'}},
        number={'font': {'size': 24, 'color': color}},
        gauge={
            'axis': {'range': [0, 1], 'tickwidth': 2, 'tickcolor': '#4a5568'},
            'bar': {'color': color, 'thickness': 0.7},
            'bgcolor': '#1a1f2e',
            'borderwidth': 2,
            'bordercolor': '#4a5568',
        }
    ))
    
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#ffffff'}
    )
    
    return fig


def main():
    """Main dashboard function."""
    initialize_session_state()
    
    # Title with icon
    st.markdown("<h1>🛡️ Trust Calibration AI Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color: #b0bec5; font-size: 1.1rem; margin-bottom: 2rem;'>Multi-Source Threat Decision-Making Environment</p>", unsafe_allow_html=True)
    
    # Sidebar Configuration
    with st.sidebar:
        st.markdown("## ⚙️ Configuration")
        st.markdown("---")
        
        # Difficulty
        st.markdown("<p style='color: #e0e0e0; font-weight: 600; margin-bottom: 0.5rem;'>Difficulty Level</p>", unsafe_allow_html=True)
        difficulty = st.selectbox(
            "difficulty_selector",
            ["easy", "medium", "hard"],
            index=1,
            label_visibility="collapsed"
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Seed
        st.markdown("<p style='color: #e0e0e0; font-weight: 600; margin-bottom: 0.5rem;'>Random Seed</p>", unsafe_allow_html=True)
        seed = st.number_input("seed_input", value=42, min_value=0, label_visibility="collapsed")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Model Path
        st.markdown("<p style='color: #e0e0e0; font-weight: 600; margin-bottom: 0.5rem;'>PPO Model Path</p>", unsafe_allow_html=True)
        model_path = st.text_input("model_path_input", value="outputs/best_model.pth", label_visibility="collapsed")
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Agent Type
        st.markdown("<p style='color: #e0e0e0; font-weight: 600; margin-bottom: 0.5rem;'>Agent Type</p>", unsafe_allow_html=True)
        agent_type = st.radio(
            "agent_type_selector",
            ["PPO", "Baseline", "Manual"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        # Load PPO model if needed
        if agent_type == "PPO" and st.session_state.ppo_agent is None:
            with st.spinner("🔄 Loading PPO model..."):
                st.session_state.ppo_agent = load_ppo_model(model_path)
                if st.session_state.ppo_agent is None:
                    st.warning(f"⚠️ Model not found at {model_path}")
                else:
                    st.success("✅ PPO model loaded successfully!")
        
        # Reset button
        if st.button("🔄 Reset Environment", use_container_width=True):
            st.session_state.env = TrustCalibrationEnv(difficulty=difficulty, max_steps=20)
            st.session_state.env.seed(seed)
            obs, info = st.session_state.env.reset()
            st.session_state.current_obs = obs
            st.session_state.current_info = info
            st.session_state.episode_history = []
            st.success("✅ Environment reset successfully!")
            st.rerun()
    
    # Main content
    if st.session_state.env is None:
        st.info("👆 Click **Reset Environment** in the sidebar to begin")
        return
    
    info = st.session_state.current_info
    
    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Scenario Type</div>
            <div class="metric-value" style="font-size: 1.3rem; color: #00d4ff;">{info.get("scenario_type", "Unknown").replace('_', ' ').title()}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">True Class</div>
            <div class="metric-value" style="font-size: 1.3rem; color: #ffb300;">{info.get("true_class", "Unknown")}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Episode Step</div>
            <div class="metric-value" style="font-size: 1.8rem; color: #00ff88;">{info.get("step", 0)}</div>
            <div class="metric-subtitle">/ 20 max</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        decision_correct = info.get("decision_correct", False)
        status_color = "#00ff88" if decision_correct else "#ff4444"
        status_text = "✓ CORRECT" if decision_correct else "✗ INCORRECT"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Decision Status</div>
            <div class="metric-value" style="font-size: 1.3rem; color: {status_color};">{status_text}</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Decision Output Section
    st.markdown("## 🎯 Decision Output")
    
    decision = info.get("decision", "N/A")
    decision_classes = {
        "IGNORE": "decision-ignore",
        "INVESTIGATE": "decision-investigate",
        "ESCALATE": "decision-escalate"
    }
    decision_class = decision_classes.get(decision, "")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown(f"""
        <div class="decision-badge {decision_class}">
            {decision}
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div style="margin-top: 1rem;">
            <p style="color: #b0bec5; font-size: 0.9rem; margin-bottom: 0.5rem;"><strong>Action Strategy:</strong></p>
            <p style="color: #00d4ff; font-size: 1.2rem; font-weight: 600;">{info.get("action_name", "N/A")}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("<p style='color: #b0bec5; font-size: 0.9rem; font-weight: 600; margin-bottom: 0.5rem;'>REASONING EXPLANATION</p>", unsafe_allow_html=True)
        explanation = info.get("explanation", "No explanation available")
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1a1f2e 0%, #2d3748 100%); 
                    border-radius: 8px; padding: 1rem; border: 1px solid #4a5568;
                    color: #e0e0e0; font-size: 0.95rem; line-height: 1.6;">
            {explanation.replace('\n', '<br>')}
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Signal Sources Section
    st.markdown("## 📡 Signal Sources")
    
    if "source_scores" in info and "source_confidences" in info:
        cols = st.columns(4)
        sources = ["anomaly_detector", "network_monitor", "rule_engine", "unreliable_feed"]
        
        for idx, source in enumerate(sources):
            with cols[idx]:
                score = info["source_scores"].get(source, 0.0)
                confidence = info["source_confidences"].get(source, 0.0)
                fig = create_source_gauge(source, score, confidence)
                st.plotly_chart(fig, use_container_width=True)
                
                # Confidence display
                st.markdown(f"""
                <div style="text-align: center; margin-top: -1rem;">
                    <p style="color: #b0bec5; font-size: 0.85rem; margin-bottom: 0.25rem;">Confidence</p>
                    <p style="color: #00d4ff; font-size: 1.2rem; font-weight: 700;">{confidence:.2f}</p>
                </div>
                """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Trust & Fusion Section
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("## 🎚️ Adaptive Trust Weights")
        if "trust_weights" in info and "suppression_flags" in info:
            fig = create_trust_weights_radar(info["trust_weights"], info["suppression_flags"])
            st.plotly_chart(fig, use_container_width=True)
            
            # Legend
            st.markdown("""
            <div style="text-align: center; margin-top: -1rem;">
                <span style="color: #00ff88; font-weight: 600;">● Active</span> &nbsp;&nbsp;
                <span style="color: #ff4444; font-weight: 600;">● Suppressed</span>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("## ⚖️ Evidence Fusion")
        fused_score = info.get("fused_score", 0.0)
        fig = create_fused_score_gauge(fused_score)
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Analysis Metrics
    st.markdown("## 📊 Analysis Metrics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        conflict = info.get("conflict", 0.0)
        fig = create_metrics_gauge(conflict, "Conflict Score", "#ff6b6b")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        uncertainty = info.get("uncertainty", 0.0)
        fig = create_metrics_gauge(uncertainty, "Uncertainty", "#ffa726")
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        ensemble_score = info.get("ensemble_score", 0.0)
        fig = create_metrics_gauge(ensemble_score, "Ensemble Vote", "#9c27b0")
        st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Action Selection
    st.markdown("## 🎮 Take Action")
    
    if agent_type == "Manual":
        action_names = TrustCalibrationEnv.ACTION_NAMES
        st.markdown("<p style='color: #e0e0e0; font-weight: 600; margin-bottom: 0.5rem;'>Select Trust Strategy:</p>", unsafe_allow_html=True)
        action = st.selectbox(
            "action_selector",
            range(8),
            format_func=lambda x: f"{x}: {action_names[x]}",
            label_visibility="collapsed"
        )
    elif agent_type == "PPO":
        if st.session_state.ppo_agent is not None:
            action = st.session_state.ppo_agent.select_action(st.session_state.current_obs, deterministic=True)
            st.info(f"🤖 **PPO Agent Selected:** Action {action} - {TrustCalibrationEnv.ACTION_NAMES[action]}")
        else:
            st.error("❌ PPO model not loaded")
            action = 0
    else:  # Baseline
        action = st.session_state.baseline_agent.select_action(st.session_state.current_obs, info)
        st.info(f"📊 **Baseline Agent Selected:** Action {action} - {TrustCalibrationEnv.ACTION_NAMES[action]}")
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("▶️ Execute Step", use_container_width=True):
            obs, reward, terminated, truncated, step_info = st.session_state.env.step(action)
            st.session_state.current_obs = obs
            st.session_state.current_info = step_info
            
            st.session_state.episode_history.append({
                "step": step_info.get("step", 0),
                "action": action,
                "action_name": TrustCalibrationEnv.ACTION_NAMES[action],
                "reward": reward,
                "decision": step_info.get("decision", ""),
                "correct": step_info.get("decision_correct", False),
                "conflict": step_info.get("conflict", 0.0),
                "uncertainty": step_info.get("uncertainty", 0.0)
            })
            
            st.success(f"✅ **Reward:** {reward:.3f}")
            
            if terminated or truncated:
                total_reward = sum([h["reward"] for h in st.session_state.episode_history])
                accuracy = sum([h["correct"] for h in st.session_state.episode_history]) / len(st.session_state.episode_history)
                st.warning(f"🏁 **Episode Finished!** Total Reward: {total_reward:.2f} | Accuracy: {accuracy:.1%}")
            
            st.rerun()
    
    with col2:
        if st.button("🔄 New Episode", use_container_width=True):
            obs, info = st.session_state.env.reset()
            st.session_state.current_obs = obs
            st.session_state.current_info = info
            st.session_state.episode_history = []
            st.rerun()
    
    # Episode History
    if st.session_state.episode_history:
        st.markdown("<br><br>", unsafe_allow_html=True)
        st.markdown("## 📈 Episode History")
        
        df = pd.DataFrame(st.session_state.episode_history)
        
        # Format dataframe
        df_display = df.copy()
        df_display['reward'] = df_display['reward'].apply(lambda x: f"{x:.3f}")
        df_display['conflict'] = df_display['conflict'].apply(lambda x: f"{x:.3f}")
        df_display['uncertainty'] = df_display['uncertainty'].apply(lambda x: f"{x:.3f}")
        df_display['correct'] = df_display['correct'].apply(lambda x: "✓" if x else "✗")
        
        st.dataframe(
            df_display,
            use_container_width=True,
            height=300
        )
        
        # Reward chart
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df['step'],
            y=df['reward'],
            mode='lines+markers',
            name='Reward',
            line=dict(color='#00ff88', width=3),
            marker=dict(size=8, color='#00ff88', line=dict(color='#ffffff', width=2))
        ))
        
        fig.update_layout(
            title="<b>Reward per Step</b>",
            xaxis_title="Step",
            yaxis_title="Reward",
            height=300,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(26, 31, 46, 0.5)',
            font={'color': '#ffffff'},
            xaxis=dict(gridcolor='#4a5568'),
            yaxis=dict(gridcolor='#4a5568')
        )
        
        st.plotly_chart(fig, use_container_width=True)
    
    # Comparison Section
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## 🏆 PPO vs Baseline Comparison")
    
    eval_path = Path("outputs/evaluation_summary.json")
    if eval_path.exists():
        with open(eval_path, 'r') as f:
            results = json.load(f)
        
        col1, col2, col3 = st.columns(3)
        
        metrics_to_show = [
            ("avg_reward", "Average Reward", "#00ff88"),
            ("avg_accuracy", "Decision Accuracy", "#00d4ff"),
            ("adversarial_robustness", "Adversarial Robustness", "#ffa726")
        ]
        
        for idx, (key, label, color) in enumerate(metrics_to_show):
            with [col1, col2, col3][idx]:
                ppo_val = results['ppo'][key]
                baseline_val = results['baseline'][key]
                improvement = ((ppo_val - baseline_val) / baseline_val * 100) if baseline_val != 0 else 0
                
                if 'accuracy' in key or 'robustness' in key:
                    ppo_str = f"{ppo_val:.1%}"
                    baseline_str = f"{baseline_val:.1%}"
                else:
                    ppo_str = f"{ppo_val:.3f}"
                    baseline_str = f"{baseline_val:.3f}"
                
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">{label}</div>
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-top: 0.5rem;">
                        <div>
                            <p style="color: #b0bec5; font-size: 0.8rem; margin: 0;">PPO</p>
                            <p style="color: {color}; font-size: 1.5rem; font-weight: 700; margin: 0;">{ppo_str}</p>
                        </div>
                        <div>
                            <p style="color: #b0bec5; font-size: 0.8rem; margin: 0;">Baseline</p>
                            <p style="color: #9e9e9e; font-size: 1.5rem; font-weight: 700; margin: 0;">{baseline_str}</p>
                        </div>
                    </div>
                    <div style="text-align: center; margin-top: 0.5rem;">
                        <span style="color: {'#00ff88' if improvement > 0 else '#ff4444'}; font-size: 1.1rem; font-weight: 700;">
                            {'+' if improvement > 0 else ''}{improvement:.1f}%
                        </span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
    else:
        st.info("📊 Run evaluation to see performance comparison metrics")


if __name__ == "__main__":
    main()
