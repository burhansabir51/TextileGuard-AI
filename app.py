"""
TextileGuard AI - Smart Factory Anomaly Detection & Predictive Maintenance
Run with:  streamlit run app.py
"""
import io
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from core.config import (APP_NAME, FAULT_LABEL, FAULTS, MACHINES, MEANS, PLANT_NAME,
                         SENSOR_LABELS, SENSORS, STDS)
from core.data_generator import df_to_z
from core.diagnosis import diagnose
from core.live import LiveSimulator
from core.models import (ALL_MODELS, MODEL_NAMES, build_bundle, evaluate,
                         health_from_score, recall_by_fault, sensitivity_sweep)
from core.reports import alerts_dataframe, build_pdf
from core.ui import clean_cols, pretty_cols, tc
import real_tab

st.set_page_config(page_title=f"{APP_NAME} | Smart Factory AI", page_icon="🧵", layout="wide")

GREEN, AMBER, RED, BLUE = "#22c55e", "#f59e0b", "#ef4444", "#38bdf8"
STATUS_COLOR = {"HEALTHY": GREEN, "WATCH": AMBER, "ALERT": AMBER, "FAULT": RED}
PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")

st.markdown("""
<style>
.block-container {padding-top: 1.4rem;}
.hero {background: linear-gradient(120deg,#0f766e 0%,#0e7490 55%,#1d4ed8 100%);
       padding: 18px 24px; border-radius: 14px; margin-bottom: 14px;}
.hero h1 {margin:0; font-size: 1.7rem; color:#fff;}
.hero p {margin:2px 0 0 0; color:#d1fae5; font-size:.92rem;}
.mcard {background: rgba(148,163,184,.10); border-radius: 12px; padding: 12px 16px; margin-bottom: 8px;}
.mname {font-weight:700; font-size:1.05rem;}
.mtype {opacity:.7; font-size:.78rem;}
.mhealth {font-size:1.9rem; font-weight:800; line-height:1.15;}
.mstat {font-size:.78rem; font-weight:700; letter-spacing:.06em;}
.bar {height:6px; border-radius:4px; background:rgba(148,163,184,.25); margin-top:6px;}
.bar > div {height:6px; border-radius:4px;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Training the AI models (first run only, ~15 seconds)...")
def get_bundle():
    path = os.path.join("artifacts", "bundle.joblib")
    if os.path.exists(path):
        try:
            return joblib.load(path)
        except Exception:
            pass
    bundle = build_bundle()
    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


bundle = get_bundle()
engine, test_df, raw_test = bundle["engine"], bundle["test"], bundle["raw_test"]
y_test = test_df["is_anomaly"].values

if "sim" not in st.session_state:
    st.session_state.sim = LiveSimulator(engine)
sim: LiveSimulator = st.session_state.sim

# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(f"## 🧵 {APP_NAME}")
    st.caption(PLANT_NAME)
    running = st.toggle("▶ Live Simulation", value=True)
    refresh = st.select_slider("Update Every (Seconds)", options=[0.5, 1, 2, 3], value=1)
    sim.auto = st.toggle("🎲 Auto Demo Mode (Random Faults)", value=False,
                         help="Randomly creates faults and repairs them, so the dashboard never gets boring.")
    st.divider()
    st.markdown("**Detection Settings**")
    sim.q = st.slider("Alarm Threshold (Percentile Of Normal Data)", 0.95, 0.999, 0.99, 0.001,
                      format="%.3f",
                      help="Higher = fewer false alarms but slightly later detection. "
                           "0.99 means the alarm level is the 99th percentile of healthy behaviour.")
    sim.model = st.selectbox("Model Used For Alerts", ALL_MODELS, index=3)
    st.divider()
    st.markdown("**💥 Fault Injection**")
    f_machine = st.selectbox("Machine", list(MACHINES))
    f_type = st.selectbox("Fault Type", list(FAULTS), format_func=lambda k: FAULT_LABEL[k])
    c1, c2 = st.columns(2)
    if c1.button("Inject", type="primary", width="stretch"):
        sim.inject(f_machine, f_type)
    if c2.button("Repair", width="stretch"):
        sim.repair(f_machine)
    c3, c4 = st.columns(2)
    if c3.button("Repair All", width="stretch"):
        sim.repair_all()
    if c4.button("Reset", width="stretch", help="Restart the whole simulation"):
        st.session_state.sim = LiveSimulator(engine)
        st.rerun()
    with st.expander("💰 Business Assumptions"):
        cost_per_hour = st.number_input("Downtime Cost Per Hour (PKR)", 10_000, 5_000_000, 250_000, 10_000)
        st.caption("Illustrative value, not a real factory figure.")

st.markdown(f"""<div class="hero"><h1>🧵 {APP_NAME}</h1>
<p>AI-powered anomaly detection and predictive maintenance for a textile mill ·
{len(MACHINES)} machines · {len(SENSORS)} sensors each · 3 unsupervised models</p></div>""",
            unsafe_allow_html=True)

tabs = st.tabs(["🏭 Live Monitor", "🚨 Alerts", "📊 Analytics", "🧠 Model Lab", "🌍 Real Data Lab",
                "📁 Upload & Score", "📄 Reports", "ℹ️ About"])


# ------------------------------------------------------------- live monitor
def sensor_figure(machine):
    df = pd.DataFrame(sim.hist[machine])
    fig = make_subplots(rows=len(SENSORS), cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        subplot_titles=[SENSOR_LABELS[s] for s in SENSORS])
    for i, s in enumerate(SENSORS, start=1):
        mu, sd = MEANS[machine][i - 1], STDS[machine][i - 1]
        fig.add_hrect(y0=mu - 3 * sd, y1=mu + 3 * sd, fillcolor="rgba(34,197,94,.08)",
                      line_width=0, row=i, col=1)
        fig.add_trace(go.Scatter(x=df["time"], y=df[s], mode="lines", line=dict(color=BLUE, width=1.6),
                                 showlegend=False), row=i, col=1)
        bad = df[df["anomaly"]]
        fig.add_trace(go.Scatter(x=bad["time"], y=bad[s], mode="markers", marker=dict(color=RED, size=6),
                                 showlegend=False), row=i, col=1)
    fig.update_layout(height=640, margin=dict(l=10, r=10, t=30, b=10), **PLOT)
    fig.update_annotations(font_size=11, x=0.01, xanchor="left")
    return fig


def gauge(value, status):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value, number=dict(suffix="%", font=dict(size=38)),
        gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=STATUS_COLOR[status]),
                   steps=[dict(range=[0, 40], color="rgba(239,68,68,.25)"),
                          dict(range=[40, 70], color="rgba(245,158,11,.22)"),
                          dict(range=[70, 100], color="rgba(34,197,94,.20)")])))
    fig.update_layout(height=190, margin=dict(l=20, r=20, t=10, b=0), **PLOT)
    return fig


def live_body():
    if running:
        sim.tick()
    stt = sim.stats(cost_per_hour)
    k = st.columns(6)
    k[0].metric("Plant Health", f"{stt['avg_health']:.0f}%")
    k[1].metric("Active Alerts", stt["open_alerts"])
    k[2].metric("Faults Caught", f"{stt['detected']}/{stt['injected']}")
    k[3].metric("Avg Detection Delay",
                f"{stt['avg_delay']:.1f} readings" if stt["avg_delay"] is not None else "-")
    k[4].metric("False Alarms", stt["false_alarms"])
    k[5].metric("Downtime Avoided", f"{stt['hours_saved']} h")
    k[5].caption(f"≈ PKR {stt['money_saved']:,.0f}")

    cols = st.columns(3)
    for i, m in enumerate(MACHINES):
        s = sim.machine_state(m)
        c = STATUS_COLOR[s["status"]]
        with cols[i % 3]:
            st.markdown(
                f"""<div class="mcard" style="border-left:6px solid {c}">
                <div class="mname">{m} <span class="mtype">· {MACHINES[m]['type']}</span></div>
                <div class="mhealth" style="color:{c}">{s['health']:.0f}%</div>
                <div class="mstat" style="color:{c}">{s['status'].title()}</div>
                <div class="bar"><div style="width:{s['health']:.0f}%;background:{c}"></div></div></div>""",
                unsafe_allow_html=True)

    st.divider()
    sel = st.radio("Inspect Machine", list(MACHINES), horizontal=True, key="sel_machine")
    state = sim.machine_state(sel)
    left, right = st.columns([2.2, 1])
    with left:
        st.plotly_chart(sensor_figure(sel), key="live_sensors", width="stretch")
        st.caption("Green band = normal range (±3σ). Red dots = readings flagged as anomalies.")
    with right:
        st.plotly_chart(gauge(state["health"], state["status"]), key="live_gauge", width="stretch")
        last = state["last"]
        for i, s in enumerate(SENSORS):
            st.metric(SENSOR_LABELS[s], f"{last[s]:.1f}", f"{last[s] - MEANS[sel][i]:+.1f} Vs Normal",
                      delta_color="off")
        sc = pd.DataFrame({"Model": MODEL_NAMES + ["Ensemble"],
                           "Score": [last[f"score_{k}"] for k in MODEL_NAMES + ["Ensemble"]]})
        fig = px.bar(sc, x="Score", y="Model", orientation="h", color="Score",
                     color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"], range_color=[0, 2])
        fig.add_vline(x=1, line_dash="dash", line_color="white")
        fig.update_layout(height=210, margin=dict(l=0, r=0, t=22, b=0), coloraxis_showscale=False,
                          title=dict(text="Anomaly Score (>1 = Alarm)", font_size=12), **PLOT)
        st.plotly_chart(fig, key="live_scores", width="stretch")

    alert = sim.open_alert.get(sel)
    if alert and "cause" in alert:
        st.error(f"**{alert['level']} · {sel}** — most likely **{alert['cause']}** "
                 f"({100 * alert['confidence']:.0f}% pattern match)\n\n"
                 f"Evidence: {alert['evidence']}\n\nRecommended action: {alert['action']}")
    elif state["status"] == "WATCH":
        st.warning(f"{sel} is drifting from its normal behaviour. Keep an eye on it.")
    else:
        st.success(f"{sel} is operating normally.")


with tabs[0]:
    st.fragment(run_every=(refresh if running else None))(live_body)()


# -------------------------------------------------------------------- alerts
def alerts_body():
    df = alerts_dataframe(sim)
    c = st.columns(4)
    c[0].metric("Total Alerts", len(df))
    c[1].metric("Open Now", len(sim.open_alert))
    c[2].metric("Critical", int((df["Level"] == "Critical").sum()) if len(df) else 0)
    c[3].metric("Resolved", int((df["Status"] == "Resolved").sum()) if len(df) else 0)
    if df.empty:
        st.info("No alerts yet. Inject a fault from the sidebar, or switch on Auto demo mode.")
        return
    f1, f2 = st.columns(2)
    status_f = f1.multiselect("Status", ["Open", "Resolved"], default=["Open", "Resolved"], key="al_status")
    mach_f = f2.multiselect("Machine", list(MACHINES), default=list(MACHINES), key="al_mach")
    view = df[df["Status"].isin(status_f) & df["Machine"].isin(mach_f)].iloc[::-1]
    st.dataframe(view, width="stretch", hide_index=True, column_config={
        "Match %": st.column_config.ProgressColumn("Match %", min_value=0, max_value=100, format="%.0f"),
        "Peak Score": st.column_config.NumberColumn("Peak Score", format="%.2f")})
    st.download_button("⬇ Download Alerts (CSV)", df.to_csv(index=False).encode(),
                       "alerts.csv", "text/csv")
    for a in sim.open_alert.values():
        if "cause" in a:
            st.warning(f"**{a['machine']}** · {a['cause']} · {a['evidence']}  \n→ {a['action']}")


with tabs[1]:
    st.fragment(run_every=(refresh if running else None))(alerts_body)()


# ----------------------------------------------------------------- analytics
with tabs[2]:
    scores = engine.normalize(raw_test, sim.q)
    hist = test_df.copy()
    hist["score"] = scores[sim.model]
    hist["flag"] = (hist["score"] > 1).astype(int)
    st.subheader("7-Day Plant History (Offline Test Data)")
    a1, a2 = st.columns([1, 1])
    m_sel = a1.selectbox("Machine", list(MACHINES), key="an_machine")
    s_sel = a2.selectbox("Sensor", SENSORS, format_func=lambda s: SENSOR_LABELS[s], key="an_sensor")
    h = hist[hist["machine"] == m_sel]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["timestamp"], y=h[s_sel], mode="lines", name="Reading",
                             line=dict(color=BLUE, width=1)))
    fl = h[h["flag"] == 1]
    fig.add_trace(go.Scatter(x=fl["timestamp"], y=fl[s_sel], mode="markers", name="Flagged By AI",
                             marker=dict(color=RED, size=5)))
    tr = h[h["is_anomaly"] == 1]
    fig.add_trace(go.Scatter(x=tr["timestamp"], y=tr[s_sel], mode="markers", name="True Fault",
                             marker=dict(color="rgba(0,0,0,0)", size=10, line=dict(color=AMBER, width=1))))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Time",
                      yaxis_title=SENSOR_LABELS[s_sel], **PLOT)
    st.plotly_chart(fig, width="stretch", key="an_timeline")

    b1, b2 = st.columns(2)
    with b1:
        corr = hist.loc[hist["is_anomaly"] == 0, SENSORS].corr()
        corr.index = corr.columns = [tc(c) for c in SENSORS]
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        title="Sensor Correlation (Healthy Data)")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="an_corr")
    with b2:
        samp = hist.sample(3500, random_state=1)
        proj = PCA(n_components=2, random_state=0).fit_transform(df_to_z(samp))
        pc = pd.DataFrame(proj, columns=["PC1", "PC2"])
        pc["State"] = np.where(samp["flag"].values == 1, "Flagged Anomaly", "Normal")
        fig = px.scatter(pc, x="PC1", y="PC2", color="State", opacity=.65,
                         color_discrete_map={"Normal": BLUE, "Flagged Anomaly": RED},
                         title="PCA View: Normal Vs Anomaly")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="an_pca")

    c1, c2 = st.columns(2)
    with c1:
        by_m = hist.groupby("machine")["flag"].sum().reset_index(name="Flagged Readings").rename(columns={"machine": "Machine"})
        fig = px.bar(by_m, x="Machine", y="Flagged Readings", color="Flagged Readings",
                     color_continuous_scale="Teal", title="Flagged Readings Per Machine")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False, **PLOT)
        st.plotly_chart(fig, width="stretch", key="an_bar")
    with c2:
        rf = pretty_cols(pd.DataFrame(recall_by_fault(hist, hist["flag"].values)))
        fig = px.bar(rf, x="Fault", y="Recall", color="Recall", range_y=[0, 1],
                     color_continuous_scale="Teal", title="Detection Rate By Fault Type")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False, **PLOT)
        st.plotly_chart(fig, width="stretch", key="an_recall")


# ----------------------------------------------------------------- model lab
with tabs[3]:
    results, _ = evaluate(engine, raw_test, y_test, sim.q)
    st.subheader("Model Comparison")
    st.caption(f"Tested on {len(test_df):,} readings that the models never saw "
               f"({int(y_test.sum()):,} real fault readings). Alarm percentile = {sim.q:.3f}.")
    tbl = pd.DataFrame({k: dict(Accuracy=v["accuracy"], Precision=v["precision"], Recall=v["recall"], F1=v["f1"],
                                AUC=v["auc"], **{"Train Time (Sec)": v["train_seconds"]})
                        for k, v in results.items()}).T
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    healthy = (test_df["fault"] == "none").values
    far = float((scores[sim.model][healthy] > 1).mean())
    st.info(f"False-alarm rate on completely healthy readings: **{100 * far:.2f}%**. "
            "Some of the 'false positives' in the table are readings at the very start of a fault, when the "
            "machine is already drifting but our ground-truth label still says normal.")

    m1, m2 = st.columns(2)
    with m1:
        long = tbl.reset_index().rename(columns={"index": "Model"}).melt(
            id_vars="Model", value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Model", y="Score", color="Metric", barmode="group",
                     title="Precision / Recall / F1", range_y=[0, 1])
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), xaxis_title=None, **PLOT)
        st.plotly_chart(fig, width="stretch", key="ml_bars")
    with m2:
        fig = go.Figure()
        for k, v in results.items():
            fig.add_trace(go.Scatter(x=v["fpr"], y=v["tpr"], mode="lines", name=f"{k} (AUC {v['auc']:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess",
                                 line=dict(dash="dash", color="grey")))
        fig.update_layout(height=340, title="ROC Curves", xaxis_title="False Positive Rate",
                          yaxis_title="True Positive Rate", margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="ml_roc")

    n1, n2 = st.columns(2)
    with n1:
        cm_model = st.selectbox("Confusion Matrix For", ALL_MODELS, index=3, key="cm_model")
        cm = results[cm_model]["cm"]
        fig = px.imshow(cm, text_auto=True, x=["Pred Normal", "Pred Anomaly"], y=["Actual Normal", "Actual Anomaly"],
                        color_continuous_scale="Teal")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False, **PLOT)
        st.plotly_chart(fig, width="stretch", key="ml_cm")
    with n2:
        sw = pretty_cols(pd.DataFrame(sensitivity_sweep(engine, raw_test, y_test)))
        long = sw.melt(id_vars="Percentile", value_vars=["Precision", "Recall", "F1"], var_name="Metric", value_name="Score")
        fig = px.line(long, x="Percentile", y="Score", color="Metric", markers=True,
                      title="Effect Of The Alarm Threshold (Ensemble)")
        fig.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="ml_sweep")

    with st.expander("How Does Each Model Work? (Simple Words)"):
        st.markdown("""
- **Isolation Forest** - builds many random decision trees. A strange reading is separated from the rest in very few splits, so it gets a high anomaly score.
- **One-Class SVM** - learns a smooth boundary around healthy data. Anything outside the boundary is an anomaly.
- **Local Outlier Factor** - checks whether a reading lives in a much emptier neighbourhood than its closest neighbours.
- **Ensemble** - average of the three normalised scores. Different models make different mistakes, so the average is usually steadier.
""")


# ------------------------------------------------------------------ real data
with tabs[4]:
    real_tab.render(sim.q, sim.model)


# ------------------------------------------------------------- upload & score
with tabs[5]:
    st.subheader("Score Your Own Sensor File")
    st.caption("Upload a CSV with these columns: " + ", ".join(tc(c) for c in SENSORS) +
               " (optional: Machine, Timestamp). Column names can be written as 'Motor Current' or 'motor_current'.")
    sample = test_df.sample(300, random_state=4).sort_values("timestamp")[["timestamp", "machine"] + SENSORS]
    st.download_button("⬇ Download A Sample CSV", pretty_cols(sample, {"rpm": "RPM"}).to_csv(index=False).encode(),
                       "sample_sensor_data.csv", "text/csv")
    up = st.file_uploader("Upload CSV", type=["csv"])
    default_machine = st.selectbox("Machine Profile (Used If The File Has No 'Machine' Column)",
                                   list(MACHINES), key="up_machine")
    if up is not None:
        try:
            data = clean_cols(pd.read_csv(up))
        except Exception as e:
            st.error(f"Could not read the file: {e}")
            data = None
        if data is not None:
            missing = [c for c in SENSORS if c not in data.columns]
            if missing:
                st.error(f"Missing Columns: {', '.join(tc(m) for m in missing)}")
            else:
                if "machine" not in data.columns:
                    data["machine"] = default_machine
                bad_m = sorted(set(data["machine"]) - set(MACHINES))
                if bad_m:
                    st.warning(f"Unknown machines {bad_m} were scored with the {default_machine} profile.")
                    data["machine"] = data["machine"].where(data["machine"].isin(MACHINES), default_machine)
                data[SENSORS] = data[SENSORS].apply(pd.to_numeric, errors="coerce")
                data = data.dropna(subset=SENSORS).reset_index(drop=True)
                sc = engine.score(df_to_z(data), sim.q)
                score = sc[sim.model]
                zs = df_to_z(data)
                out = data.copy()
                out["anomaly_score"] = np.round(score, 3)
                out["health_%"] = health_from_score(score).round(1)
                flag = score > 1
                out["status"] = np.where(flag, "Anomaly", "Normal")
                out["probable_cause"] = [diagnose(z)["cause_label"] if a else "-" for z, a in zip(zs, flag)]
                out.insert(0, "row", np.arange(1, len(out) + 1))
                show = pretty_cols(out, {"health_%": "Health %", "rpm": "RPM"})

                u = st.columns(4)
                u[0].metric("Rows Scored", f"{len(out):,}")
                u[1].metric("Anomalies", int(flag.sum()))
                u[2].metric("Normal Rows", int((~flag).sum()))
                u[3].metric("Anomaly Rate", f"{100 * flag.mean():.1f}%")

                fig = px.scatter(show, x="Row", y="Anomaly Score", color="Status",
                                 color_discrete_map={"Normal": BLUE, "Anomaly": RED},
                                 hover_data=["Machine", "Health %", "Probable Cause"],
                                 title="Anomaly Score Per Row")
                fig.add_hline(y=1, line_dash="dash", line_color="white", annotation_text="Alarm Level",
                              annotation_position="top left")
                fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="Status",
                                  xaxis_title="Row Number", yaxis_title="Anomaly Score", **PLOT)
                st.plotly_chart(fig, width="stretch", key="up_scatter")

                if out["machine"].nunique() > 1 and flag.any():
                    bm = (out[flag].groupby("machine").size().reset_index(name="Anomalies")
                          .rename(columns={"machine": "Machine"}))
                    fig = px.bar(bm, x="Machine", y="Anomalies", color="Anomalies", color_continuous_scale="Teal",
                                 title="Anomalies By Machine")
                    fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False, **PLOT)
                    st.plotly_chart(fig, width="stretch", key="up_bar")

                view = st.radio("Show Rows", ["All Rows", "Anomalies Only", "Normal Only"], horizontal=True, key="up_filter")
                if view == "Anomalies Only":
                    shown = show[show["Status"] == "Anomaly"]
                elif view == "Normal Only":
                    shown = show[show["Status"] == "Normal"]
                else:
                    shown = show
                st.caption(f"Showing {min(len(shown), 500):,} of {len(shown):,} rows")
                st.dataframe(shown.head(500), width="stretch", hide_index=True, column_config={
                    "Health %": st.column_config.ProgressColumn("Health %", min_value=0, max_value=100, format="%.0f"),
                    "Anomaly Score": st.column_config.NumberColumn("Anomaly Score", format="%.2f"),
                    "Temperature": st.column_config.NumberColumn("Temperature", format="%.1f"),
                    "Vibration": st.column_config.NumberColumn("Vibration", format="%.2f"),
                    "Pressure": st.column_config.NumberColumn("Pressure", format="%.2f"),
                    "RPM": st.column_config.NumberColumn("RPM", format="%.0f"),
                    "Motor Current": st.column_config.NumberColumn("Motor Current", format="%.2f")})
                st.download_button("⬇ Download Scored File", show.to_csv(index=False).encode(),
                                   "scored_sensor_data.csv", "text/csv")


# ------------------------------------------------------------------- reports
with tabs[6]:
    st.subheader("Reports And Exports")
    res_r, _ = evaluate(engine, raw_test, y_test, sim.q)
    stt = sim.stats(cost_per_hour)
    r1, r2 = st.columns(2)
    with r1:
        st.markdown("**PDF Plant Report**")
        st.caption("Summary, machine status, model comparison and alert log of this session.")
        if st.button("Generate PDF Report", type="primary"):
            pdf = build_pdf(sim, res_r, stt)
            if pdf is None:
                st.error("PDF needs reportlab:  pip install reportlab")
            else:
                st.session_state.pdf = pdf
        if st.session_state.get("pdf"):
            st.download_button("⬇ Download PDF", st.session_state.pdf, "textileguard_report.pdf",
                               "application/pdf")
    with r2:
        st.markdown("**Raw Data Exports**")
        frames = [pd.DataFrame(sim.hist[m]) for m in MACHINES]
        live = pd.concat(frames, ignore_index=True).drop(columns=[c for c in
                         ["score_Isolation Forest", "score_One-Class SVM", "score_Local Outlier Factor"]], errors="ignore")
        st.download_button("⬇ Live Readings (CSV)", pretty_cols(live, {"t": "Tick"}).to_csv(index=False).encode(), "live_readings.csv", "text/csv")
        st.download_button("⬇ 7-Day Test History (CSV)", pretty_cols(test_df).to_csv(index=False).encode(), "history.csv", "text/csv")
    st.markdown("**Business Impact (Illustrative)**")
    st.write(f"Faults caught this session: **{stt['detected']}**, "
             f"estimated downtime avoided: **{stt['hours_saved']} hours** "
             f"≈ **PKR {stt['money_saved']:,.0f}** at PKR {cost_per_hour:,}/hour.")
    st.caption("Downtime hours per fault type are assumptions set in core/config.py.")


# --------------------------------------------------------------------- about
with tabs[7]:
    st.subheader("How The System Works")
    st.markdown("""
**Pipeline**

1. **Sensors → data.** Every machine reports temperature, vibration, pressure, RPM and motor current.
   (In this project the data is simulated, because real factory data is private.)
2. **Normalise.** Each reading is converted to a z-score against that machine's own healthy baseline, so one model can watch every machine.
3. **Learn normal.** Three unsupervised models train on *healthy data only*. They never see a fault during training.
4. **Score.** New readings get an anomaly score. Scores are calibrated so that **1.0 = alarm level**.
5. **Alert.** Three anomalous readings in a row open an alert (this avoids reacting to single noisy spikes). Six normal readings close it.
6. **Diagnose.** The pattern of deviating sensors is compared with known fault signatures to suggest the likely cause and the maintenance action.
7. **Report.** Health scores, alerts, model metrics and a PDF report.

**Limitations**

- Data is synthetic. A real deployment needs real sensor history from the plant for training.
- Fault signatures in the diagnosis step are assumptions, not measured from real machines.
- The business-impact numbers are illustrative.
""")
    st.markdown("**Fault Library**")
    st.dataframe(pd.DataFrame([dict(Fault=v["label"],
                                    Signature=", ".join(f"{k} {'+' if d > 0 else ''}{d}σ" for k, d in v["shifts"].items()),
                                    Action=v["action"]) for v in FAULTS.values()]),
                 width="stretch", hide_index=True)
