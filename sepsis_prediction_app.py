import streamlit as st
import numpy as np
import pandas as pd
import pickle
import joblib
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Sepsis Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  –  dark clinical aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    background-color: #0d1117;
    color: #e6edf3;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b22;
    border-right: 1px solid #21262d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Headers */
h1 { font-family: 'IBM Plex Mono', monospace !important; color: #58a6ff !important; letter-spacing: -1px; }
h2, h3 { font-family: 'IBM Plex Mono', monospace !important; color: #79c0ff !important; }

/* Number inputs */
input[type="number"] {
    background: #21262d !important;
    color: #e6edf3 !important;
    border: 1px solid #30363d !important;
    border-radius: 6px !important;
}

/* Metric boxes */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 12px 16px;
}
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.78rem !important; text-transform: uppercase; letter-spacing: 1px; }
[data-testid="stMetricValue"] { color: #58a6ff !important; font-family: 'IBM Plex Mono', monospace !important; }

/* Buttons */
.stButton > button {
    background: #238636 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
    padding: 0.55rem 2rem !important;
    width: 100%;
    transition: background 0.2s;
}
.stButton > button:hover { background: #2ea043 !important; }

/* Risk badge containers */
.risk-high   { background:#3d1a1a; border:2px solid #f85149; border-radius:12px; padding:20px; text-align:center; }
.risk-mod    { background:#2d2200; border:2px solid #e3b341; border-radius:12px; padding:20px; text-align:center; }
.risk-low    { background:#0d2a1d; border:2px solid #3fb950; border-radius:12px; padding:20px; text-align:center; }
.risk-label  { font-family:'IBM Plex Mono',monospace; font-size:1.6rem; font-weight:700; margin:0; }
.risk-prob   { font-family:'IBM Plex Mono',monospace; font-size:2.4rem; font-weight:700; margin:4px 0 0; }
.risk-sub    { font-size:0.8rem; color:#8b949e; margin-top:6px; }

/* Info cards */
.info-card {
    background:#161b22; border:1px solid #21262d; border-radius:10px;
    padding:14px 18px; margin-bottom:10px;
}
.info-card .icon { font-size:1.3rem; margin-right:8px; }
.info-card .title { font-weight:600; color:#79c0ff; font-size:0.9rem; text-transform:uppercase; letter-spacing:0.5px; }
.info-card .body  { color:#c9d1d9; font-size:0.88rem; margin-top:4px; line-height:1.5; }

/* Divider */
hr { border-color: #21262d !important; }

/* Tabs */
[data-baseweb="tab"] { font-family:'IBM Plex Mono',monospace !important; }
[data-baseweb="tab-list"] { background:#161b22 !important; border-radius:8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
#  LOAD MODEL + SCALER
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    def smart_load(path):
        """Try joblib first (most common for sklearn/lgbm), then pickle."""
        try:
            return joblib.load(path)
        except Exception:
            pass
        try:
            with open(path, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            raise RuntimeError(
                f"Could not load '{path}' with joblib or pickle.\n"
                f"Details: {e}\n\n"
                "Please re-save your files from the original training environment:\n"
                "  joblib.dump(model,  'sepsis_prediction_model.pkl')\n"
                "  joblib.dump(scaler, 'sepsis_scaler.pkl')"
            )
    model  = smart_load("sepsis_prediction_model.pkl")
    scaler = smart_load("sepsis_scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
    model_loaded = True
except Exception as e:
    model_loaded = False
    missing = str(e)


# ─────────────────────────────────────────────
#  FEATURE NAMES
# ─────────────────────────────────────────────
BASE_FEATURES    = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
                    "WBC", "Lactate", "Platelets", "Age", "ICULOS"]
DERIVED_FEATURES = ["ShockIndex", "PulsePressure", "Resp_Shock", "OxygenStress"]
ALL_FEATURES     = BASE_FEATURES + DERIVED_FEATURES


# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("# 🩺 Sepsis Early Warning System")
st.markdown("<p style='color:#8b949e;margin-top:-12px;font-size:0.9rem;'>LightGBM · SHAP Explainability · Real-time Risk Stratification</p>", unsafe_allow_html=True)

if not model_loaded:
    st.error(f"⚠️  Could not load model artifacts — {missing}\n\nPlace **sepsis_prediction_model.pkl** and **sepsis_scaler.pkl** in the same directory as this script, then restart.")
    st.stop()

st.markdown("---")


# ─────────────────────────────────────────────
#  SIDEBAR  –  INPUT PANEL
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📋 Patient Vitals Input")
    st.markdown("<p style='color:#8b949e;font-size:0.8rem;'>Enter current patient measurements</p>", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**Cardiovascular**")
    HR  = st.number_input("Heart Rate (HR) [bpm]",       min_value=0.0, max_value=300.0, value=88.0,  step=1.0)
    SBP = st.number_input("Systolic BP (SBP) [mmHg]",    min_value=0.0, max_value=300.0, value=110.0, step=1.0)
    DBP = st.number_input("Diastolic BP (DBP) [mmHg]",   min_value=0.0, max_value=200.0, value=70.0,  step=1.0)
    MAP = st.number_input("Mean Arterial P (MAP) [mmHg]",min_value=0.0, max_value=200.0, value=83.0,  step=1.0)

    st.markdown("---")
    st.markdown("**Respiratory & Metabolic**")
    O2Sat   = st.number_input("O₂ Saturation [%]",       min_value=0.0, max_value=100.0, value=97.0,  step=0.1)
    Temp    = st.number_input("Temperature [°C]",         min_value=30.0,max_value=45.0,  value=37.2,  step=0.1)
    Resp    = st.number_input("Respiratory Rate [/min]",  min_value=0.0, max_value=80.0,  value=18.0,  step=1.0)
    Lactate = st.number_input("Lactate [mmol/L]",         min_value=0.0, max_value=20.0,  value=1.5,   step=0.1)

    st.markdown("---")
    st.markdown("**Labs & Demographics**")
    WBC       = st.number_input("WBC [×10³/μL]",          min_value=0.0, max_value=100.0, value=9.5,   step=0.1)
    Platelets = st.number_input("Platelets [×10³/μL]",    min_value=0.0, max_value=800.0, value=220.0, step=1.0)
    Age       = st.number_input("Age [years]",             min_value=0,   max_value=120,   value=58,    step=1)
    ICULOS    = st.number_input("ICU Length of Stay [hrs]",min_value=0,   max_value=500,   value=12,    step=1)

    st.markdown("---")
    predict_btn = st.button("⚡  Run Prediction")


# ─────────────────────────────────────────────
#  SESSION STATE  – store results across reruns
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
#  PREDICTION LOGIC
# ─────────────────────────────────────────────
def build_features(hr, o2, temp, sbp, map_, dbp, resp, wbc, lac, plt_, age, icu):
    si  = hr / sbp if sbp > 0 else 0.0
    pp  = sbp - dbp
    rs  = resp * hr
    os_ = hr / o2 if o2 > 0 else 0.0
    row = [hr, o2, temp, sbp, map_, dbp, resp, wbc, lac, plt_, age, icu, si, pp, rs, os_]
    return np.array(row).reshape(1, -1)

def risk_category(prob):
    if prob >= 0.7:
        return "HIGH RISK",     "#f85149", "risk-high"
    elif prob >= 0.4:
        return "MODERATE RISK", "#e3b341", "risk-mod"
    else:
        return "LOW RISK",      "#3fb950", "risk-low"


# ─────────────────────────────────────────────
#  TABS LAYOUT
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔬 Prediction", "📊 SHAP Explanation", "📈 Vital Trends", "🧠 Clinical Notes"])

# ── TAB 1: PREDICTION ──────────────────────────
with tab1:
    if predict_btn:
        X_raw = build_features(HR, O2Sat, Temp, SBP, MAP, DBP, Resp, WBC, Lactate, Platelets, Age, ICULOS)
        df_raw = pd.DataFrame(X_raw, columns=ALL_FEATURES)

        X_scaled = scaler.transform(X_raw)
        prob = float(model.predict_proba(X_scaled)[0][1])
        label, color, css_cls = risk_category(prob)

        # Store for trend graph
        st.session_state.history.append({
            "HR": HR, "MAP": MAP, "Resp": Resp, "Prob": prob
        })

        # Store for SHAP tab
        st.session_state["last_X_scaled"] = X_scaled
        st.session_state["last_X_raw"]    = X_raw
        st.session_state["last_df_raw"]   = df_raw
        st.session_state["last_prob"]     = prob
        st.session_state["last_label"]    = label
        st.session_state["last_color"]    = color

        # Risk badge
        col_badge, col_metrics = st.columns([1, 2])
        with col_badge:
            st.markdown(f"""
            <div class="{css_cls}">
                <p class="risk-label" style="color:{color}">{label}</p>
                <p class="risk-prob"  style="color:{color}">{prob:.1%}</p>
                <p class="risk-sub">Sepsis Probability</p>
            </div>
            """, unsafe_allow_html=True)

        with col_metrics:
            c1, c2, c3 = st.columns(3)
            si_val  = HR / SBP if SBP > 0 else 0
            pp_val  = SBP - DBP
            rs_val  = Resp * HR
            os_val  = HR / O2Sat if O2Sat > 0 else 0
            c1.metric("Shock Index",    f"{si_val:.2f}",  help="HR / SBP  (normal < 0.7)")
            c2.metric("Pulse Pressure", f"{pp_val:.0f} mmHg", help="SBP − DBP")
            c1.metric("Resp × HR",      f"{rs_val:.0f}", help="Systemic stress index")
            c2.metric("O₂ Stress",      f"{os_val:.2f}", help="HR / O₂Sat")
            c3.metric("Lactate",        f"{Lactate} mmol/L")
            c3.metric("MAP",            f"{MAP} mmHg")

        # Feature table
        with st.expander("🔍 Full feature vector"):
            st.dataframe(df_raw.T.rename(columns={0: "Value"}), use_container_width=True)

    else:
        st.info("👈  Enter patient vitals in the sidebar and click **Run Prediction**.")

# ── TAB 2: SHAP ────────────────────────────────
with tab2:
    if "last_X_scaled" not in st.session_state:
        st.info("Run a prediction first to see SHAP explanations.")
    else:
        X_scaled = st.session_state["last_X_scaled"]
        X_raw    = st.session_state["last_X_raw"]

        with st.spinner("Computing SHAP values…"):
            try:
                explainer   = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_scaled)

                # Handle binary classifiers that return list of arrays
                if isinstance(shap_values, list):
                    sv = shap_values[1][0]
                    ev = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                else:
                    sv = shap_values[0]
                    ev = explainer.expected_value

                col_w, col_b = st.columns(2)

                # ── Waterfall plot
                with col_w:
                    st.markdown("### Waterfall – Single Prediction")
                    fig_wf, ax_wf = plt.subplots(figsize=(6, 5))
                    fig_wf.patch.set_facecolor("#0d1117")
                    ax_wf.set_facecolor("#161b22")

                    sorted_idx  = np.argsort(np.abs(sv))[::-1][:10]
                    sorted_sv   = sv[sorted_idx]
                    sorted_feat = [ALL_FEATURES[i] for i in sorted_idx]

                    colors = ["#f85149" if v > 0 else "#3fb950" for v in sorted_sv]
                    ax_wf.barh(sorted_feat[::-1], sorted_sv[::-1], color=colors[::-1], edgecolor="#21262d", linewidth=0.5)
                    ax_wf.axvline(0, color="#8b949e", linewidth=0.8, linestyle="--")
                    ax_wf.set_xlabel("SHAP value", color="#8b949e", fontsize=9)
                    ax_wf.tick_params(colors="#c9d1d9", labelsize=8)
                    for spine in ax_wf.spines.values(): spine.set_edgecolor("#21262d")
                    ax_wf.set_title("Feature Contributions (red=↑risk, green=↓risk)", color="#79c0ff", fontsize=9, pad=8)

                    red_p   = mpatches.Patch(color="#f85149", label="Increases risk")
                    green_p = mpatches.Patch(color="#3fb950", label="Decreases risk")
                    ax_wf.legend(handles=[red_p, green_p], fontsize=7,
                                 facecolor="#161b22", labelcolor="#c9d1d9", edgecolor="#21262d")
                    plt.tight_layout()
                    st.pyplot(fig_wf)
                    plt.close(fig_wf)

                # ── Bar summary plot
                with col_b:
                    st.markdown("### Global Feature Importance")
                    fig_bar, ax_bar = plt.subplots(figsize=(6, 5))
                    fig_bar.patch.set_facecolor("#0d1117")
                    ax_bar.set_facecolor("#161b22")

                    abs_sv      = np.abs(sv)
                    sorted_abs  = np.argsort(abs_sv)[::-1][:12]
                    feat_names  = [ALL_FEATURES[i] for i in sorted_abs]
                    feat_vals   = abs_sv[sorted_abs]

                    bar_colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(feat_vals)))[::-1]
                    ax_bar.barh(feat_names[::-1], feat_vals[::-1], color=bar_colors[::-1], edgecolor="#21262d", linewidth=0.5)
                    ax_bar.set_xlabel("|SHAP value| — mean impact", color="#8b949e", fontsize=9)
                    ax_bar.tick_params(colors="#c9d1d9", labelsize=8)
                    for spine in ax_bar.spines.values(): spine.set_edgecolor("#21262d")
                    ax_bar.set_title("Top Feature Importance", color="#79c0ff", fontsize=9, pad=8)
                    plt.tight_layout()
                    st.pyplot(fig_bar)
                    plt.close(fig_bar)

            except Exception as e:
                st.error(f"SHAP computation failed: {e}")

# ── TAB 3: VITAL TRENDS ────────────────────────
with tab3:
    history = st.session_state.history
    if not history:
        st.info("Run at least one prediction to populate the vital trend chart.")
    else:
        df_hist = pd.DataFrame(history)
        df_hist.index = [f"Reading {i+1}" for i in range(len(df_hist))]

        st.markdown("### Vital Sign Trends Over Readings")

        fig_t, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=False)
        fig_t.patch.set_facecolor("#0d1117")

        vitals_cfg = [
            ("HR",   "#58a6ff", "Heart Rate (bpm)",     [60, 100]),
            ("MAP",  "#3fb950", "Mean Art. Pressure (mmHg)", [70, 100]),
            ("Resp", "#e3b341", "Respiratory Rate (/min)", [12, 20]),
        ]

        for ax, (col, clr, ylabel, normal) in zip(axes, vitals_cfg):
            ax.set_facecolor("#161b22")
            ax.plot(df_hist.index, df_hist[col], color=clr, linewidth=2.2,
                    marker="o", markersize=6, markerfacecolor=clr, markeredgecolor="#0d1117", markeredgewidth=1.5)
            ax.axhspan(normal[0], normal[1], alpha=0.08, color=clr)
            ax.set_title(ylabel, color="#79c0ff", fontsize=9, pad=6)
            ax.tick_params(colors="#8b949e", labelsize=7.5)
            for spine in ax.spines.values(): spine.set_edgecolor("#21262d")
            if len(df_hist) > 1:
                ax.set_xticks(range(len(df_hist)))
                ax.set_xticklabels(df_hist.index, rotation=30, ha="right", fontsize=7)
            ax.yaxis.tick_right()

        fig_t.suptitle("Patient Vital Trends  (shaded band = normal range)", color="#8b949e", fontsize=8.5, y=1.01)
        plt.tight_layout()
        st.pyplot(fig_t)
        plt.close(fig_t)

        # Probability trend
        st.markdown("### Sepsis Probability Trend")
        fig_p, ax_p = plt.subplots(figsize=(10, 2.8))
        fig_p.patch.set_facecolor("#0d1117")
        ax_p.set_facecolor("#161b22")

        probs = df_hist["Prob"].values
        x     = range(len(probs))
        ax_p.fill_between(x, probs, alpha=0.18, color="#f85149")
        ax_p.plot(x, probs, color="#f85149", linewidth=2.2, marker="o",
                  markersize=6, markerfacecolor="#f85149", markeredgecolor="#0d1117", markeredgewidth=1.5)
        ax_p.axhline(0.7, color="#f85149", linewidth=0.8, linestyle="--", alpha=0.6, label="High threshold (0.7)")
        ax_p.axhline(0.4, color="#e3b341", linewidth=0.8, linestyle="--", alpha=0.6, label="Mod threshold (0.4)")
        ax_p.set_ylim(0, 1)
        ax_p.set_xticks(list(x))
        ax_p.set_xticklabels(df_hist.index, rotation=20, ha="right", fontsize=7.5, color="#8b949e")
        ax_p.tick_params(colors="#8b949e", labelsize=8)
        for spine in ax_p.spines.values(): spine.set_edgecolor("#21262d")
        ax_p.legend(fontsize=7.5, facecolor="#161b22", labelcolor="#c9d1d9", edgecolor="#21262d", loc="upper left")
        plt.tight_layout()
        st.pyplot(fig_p)
        plt.close(fig_p)

        if len(history) > 1:
            col_clr = st.columns(3)
            col_clr[0].metric("Latest HR",   f"{history[-1]['HR']:.0f} bpm",  delta=f"{history[-1]['HR']-history[-2]['HR']:.0f}")
            col_clr[1].metric("Latest MAP",  f"{history[-1]['MAP']:.0f} mmHg",delta=f"{history[-1]['MAP']-history[-2]['MAP']:.0f}")
            col_clr[2].metric("Latest Resp", f"{history[-1]['Resp']:.0f} /min",delta=f"{history[-1]['Resp']-history[-2]['Resp']:.0f}")

        if st.button("🗑️  Clear trend history"):
            st.session_state.history = []
            st.rerun()

# ── TAB 4: CLINICAL INTERPRETATION ─────────────
with tab4:
    st.markdown("### Clinical Interpretation Guide")

    prob_now = st.session_state.get("last_prob", None)

    # Dynamic alerts
    if prob_now is not None:
        lbl, clr, _ = risk_category(prob_now)
        st.markdown(f"""
        <div style="background:#1c2128;border-left:4px solid {clr};border-radius:6px;padding:14px 18px;margin-bottom:18px;">
            <span style="font-family:'IBM Plex Mono',monospace;color:{clr};font-weight:700;font-size:1.1rem;">
                Current patient: {lbl} ({prob_now:.1%})
            </span>
        </div>
        """, unsafe_allow_html=True)

    # Lactate card
    lactate_flag = "⚠️ Elevated" if (prob_now and Lactate > 2.0) else "ℹ️"
    st.markdown(f"""
    <div class="info-card">
      <span class="icon">🧪</span><span class="title">Lactate — Tissue Oxygenation</span>
      <div class="body">
        <strong>Normal:</strong> &lt; 2.0 mmol/L &nbsp;|&nbsp; <strong>Sepsis concern:</strong> &gt; 2.0 mmol/L &nbsp;|&nbsp; <strong>Septic shock:</strong> &gt; 4.0 mmol/L<br>
        Elevated lactate indicates <em>anaerobic metabolism due to tissue hypoperfusion</em>. Serial lactate measurements guide fluid resuscitation and vasopressor use.
        {"<br><strong style='color:#f85149;'>"+lactate_flag+f": Current Lactate = {Lactate} mmol/L — tissue hypoxia likely</strong>" if prob_now and Lactate > 2.0 else ""}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # HR & Resp card
    sirs_flag = HR > 90 or Resp > 20
    st.markdown(f"""
    <div class="info-card">
      <span class="icon">❤️</span><span class="title">HR & Respiratory Rate — SIRS Criteria</span>
      <div class="body">
        <strong>SIRS thresholds:</strong> HR &gt; 90 bpm &nbsp;|&nbsp; RR &gt; 20 /min<br>
        Simultaneous tachycardia and tachypnea are hallmarks of <em>Systemic Inflammatory Response Syndrome (SIRS)</em>.
        They reflect increased sympathetic drive, catecholamine surge, and impaired tissue oxygenation.
        {"<br><strong style='color:#e3b341;'>⚠️ SIRS criteria met (HR="+str(HR)+", Resp="+str(Resp)+")</strong>" if prob_now and sirs_flag else ""}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # MAP card
    map_flag = MAP < 65
    st.markdown(f"""
    <div class="info-card">
      <span class="icon">💉</span><span class="title">MAP — Organ Perfusion Pressure</span>
      <div class="body">
        <strong>Target:</strong> MAP ≥ 65 mmHg (Surviving Sepsis Campaign guidelines)<br>
        MAP &lt; 65 mmHg despite adequate fluid resuscitation meets criteria for <em>septic shock</em>.
        Low MAP reduces coronary, cerebral, and renal perfusion — increasing risk of multi-organ failure.
        {"<br><strong style='color:#f85149;'>🚨 MAP = "+str(MAP)+" mmHg — BELOW safe threshold. Consider vasopressors (norepinephrine).</strong>" if prob_now and map_flag else ""}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Shock Index card
    si_now = HR / SBP if SBP > 0 else 0
    si_flag = si_now > 1.0
    st.markdown(f"""
    <div class="info-card">
      <span class="icon">⚡</span><span class="title">Shock Index = HR / SBP</span>
      <div class="body">
        <strong>Normal:</strong> 0.5–0.7 &nbsp;|&nbsp; <strong>Concerning:</strong> &gt; 0.9 &nbsp;|&nbsp; <strong>Severe shock:</strong> &gt; 1.0<br>
        Shock Index &gt; 1.0 correlates with haemodynamic instability, increased need for vasopressors, and higher 28-day mortality.
        {"<br><strong style='color:#f85149;'>🚨 Shock Index = "+f"{si_now:.2f}"+" — haemodynamic instability indicated.</strong>" if prob_now and si_flag else ""}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # WBC card
    st.markdown("""
    <div class="info-card">
      <span class="icon">🔬</span><span class="title">WBC — Immune Response Indicator</span>
      <div class="body">
        <strong>Normal:</strong> 4–11 ×10³/μL &nbsp;|&nbsp; <strong>Leukocytosis:</strong> &gt; 12 ×10³/μL &nbsp;|&nbsp; <strong>Leukopenia:</strong> &lt; 4 ×10³/μL<br>
        Both extremes are SIRS criteria. Leukopenia in sepsis can indicate immunosuppression or bone marrow failure and carries a worse prognosis.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Recommended actions
    st.markdown("### 🏥 Recommended Actions by Risk Level")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div style="background:#0d2a1d;border:1px solid #3fb950;border-radius:10px;padding:14px;">
          <p style="color:#3fb950;font-weight:700;font-family:'IBM Plex Mono',monospace;margin:0">LOW RISK  &lt; 40%</p>
          <ul style="color:#c9d1d9;font-size:0.82rem;margin-top:8px;padding-left:16px">
            <li>Continue routine monitoring</li>
            <li>Repeat vitals in 2–4 hrs</li>
            <li>Maintain adequate hydration</li>
            <li>Document trends</li>
          </ul>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div style="background:#2d2200;border:1px solid #e3b341;border-radius:10px;padding:14px;">
          <p style="color:#e3b341;font-weight:700;font-family:'IBM Plex Mono',monospace;margin:0">MODERATE  40–70%</p>
          <ul style="color:#c9d1d9;font-size:0.82rem;margin-top:8px;padding-left:16px">
            <li>Increase monitoring frequency</li>
            <li>Obtain blood cultures × 2</li>
            <li>Consider IV fluid bolus (30 ml/kg)</li>
            <li>Order lactate, CBC, CMP</li>
            <li>Alert senior clinician</li>
          </ul>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div style="background:#3d1a1a;border:1px solid #f85149;border-radius:10px;padding:14px;">
          <p style="color:#f85149;font-weight:700;font-family:'IBM Plex Mono',monospace;margin:0">HIGH RISK  &gt; 70%</p>
          <ul style="color:#c9d1d9;font-size:0.82rem;margin-top:8px;padding-left:16px">
            <li>Activate Sepsis Protocol (SEP-1)</li>
            <li>Broad-spectrum antibiotics within 1 hr</li>
            <li>Aggressive fluid resuscitation</li>
            <li>Vasopressors if MAP &lt; 65 mmHg</li>
            <li>ICU transfer / critical care consult</li>
            <li>Continuous monitoring</li>
          </ul>
        </div>""", unsafe_allow_html=True)

    st.markdown("""
    <br>
    <p style='color:#8b949e;font-size:0.75rem;border-top:1px solid #21262d;padding-top:12px;'>
    ⚕️  <strong>Disclaimer:</strong> This tool is intended as a <em>clinical decision support aid</em> only.
    All predictions should be interpreted in the context of the full clinical picture by a qualified healthcare professional.
    This software does not replace clinical judgment.
    </p>
    """, unsafe_allow_html=True)