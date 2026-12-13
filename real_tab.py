"""'Real Data Lab' tab: the same models on a real water-pump sensor dataset."""
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA

from core.models import ALL_MODELS, evaluate
from core.ui import tc
from core.real_data import BUNDLE_PATH, DATA_PATH, build_real_bundle, lead_times

PLOT = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
RED, AMBER, BLUE, GREEN = "#ef4444", "#f59e0b", "#38bdf8", "#22c55e"


@st.cache_resource(show_spinner="Loading real-data models...")
def _load_bundle():
    return joblib.load(BUNDLE_PATH)


@st.cache_data(show_spinner=False)
def _scores(q, _bundle_id):
    b = _load_bundle()
    return b["engine"].normalize(b["raw_all"], q)


def render(q, model_name):
    st.subheader("🌍 Real Data Lab - Real Water-Pump Sensors")
    st.caption("Same pipeline as the simulated plant, but on the Kaggle dataset "
               "'Pump Sensor Data' (nphantawee/pump-sensor-data).")

    if not os.path.exists(BUNDLE_PATH):
        if os.path.exists(DATA_PATH):
            st.info("Dataset found. Click the button to train the 3 models on it (about 20-40 seconds, one time).")
            if st.button("🚀 Train On Real Data", type="primary"):
                with st.spinner("Cleaning data and training models..."):
                    bundle = build_real_bundle()
                    os.makedirs("artifacts", exist_ok=True)
                    joblib.dump(bundle, BUNDLE_PATH)
                st.rerun()
        else:
            st.warning("Real dataset not found yet.")
            st.markdown("1. Download `sensor.csv` from Kaggle (*Pump Sensor Data*)\n"
                        "2. Put it in the project's **data** folder, or upload it below\n"
                        "3. Refresh this page")
            up = st.file_uploader("Upload sensor.csv", type=["csv"], key="real_upload")
            if up is not None:
                os.makedirs("data", exist_ok=True)
                with open(DATA_PATH, "wb") as f:
                    f.write(up.getbuffer())
                st.success("Saved. Refresh the page and click 'Train on real data'.")
        return

    b = _load_bundle()
    engine, meta, sensors = b["engine"], b["meta"], b["sensors"]
    y = meta["y"].values
    te = (meta["part"] == "test").values
    status = meta["machine_status"]

    # ---------------------------------------------------------------- overview
    c = st.columns(5)
    c[0].metric("Readings", f"{len(meta):,}")
    c[1].metric("Sensors Used", len(sensors))
    c[2].metric("Normal", f"{int((status == 'NORMAL').sum()):,}")
    c[3].metric("Recovering", f"{int((status == 'RECOVERING').sum()):,}")
    c[4].metric("Broken", int((status == 'BROKEN').sum()))
    st.caption(f"Period: {meta['timestamp'].iloc[0]:%d %b %Y} to {meta['timestamp'].iloc[-1]:%d %b %Y}, "
               "one reading per minute. Anomaly = pump is not in NORMAL state (BROKEN or RECOVERING).")
    with st.expander("How The Real Data Was Prepared"):
        st.markdown("""
- **Dropped** `sensor_15` (100% missing) and `sensor_50` (35% missing). Remaining gaps are filled with the previous valid value.
- **Standardised** every sensor (z-score) using normal training data only.
- **Split by whole days:** 60% train, 20% validation, 20% test. Models train on **NORMAL readings only**.
- Validation days (normal) set the alarm threshold, so the percentile slider in the sidebar works here too.
- LOF uses 150 neighbours here instead of 40, because 40 neighbours was too noisy with 50 sensors. This setting was chosen after looking at test results, so a stricter study would tune it on a separate labelled set.
- Only **7 readings are BROKEN**, so we also judge the model on RECOVERING periods (the pump is not working properly then).
""")

    # ----------------------------------------------------------------- metrics
    raw_te = {k: v[te] for k, v in b["raw_all"].items()}
    results, _ = evaluate(engine, raw_te, y[te], q)
    st.markdown(f"#### Results On Unseen Test Days ({int(te.sum()):,} readings, {int(y[te].sum()):,} abnormal)")
    tbl = pd.DataFrame({k: dict(Accuracy=v["accuracy"], Precision=v["precision"], Recall=v["recall"],
                                F1=v["f1"], AUC=v["auc"]) for k, v in results.items()}).T
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    scores = _scores(q, id(b))
    healthy = te & (status == "NORMAL").values
    st.info(f"False-alarm rate on healthy test readings (selected model **{model_name}**): "
            f"**{100 * float((scores[model_name][healthy] > 1).mean()):.2f}%**. "
            "AUC near 0.99 means the models separate normal from abnormal very well. "
            "Recall at the chosen alarm level is lower for some models, try the sidebar slider.")

    m1, m2 = st.columns(2)
    with m1:
        fig = go.Figure()
        for k, v in results.items():
            fig.add_trace(go.Scatter(x=v["fpr"], y=v["tpr"], mode="lines", name=f"{k} (AUC {v['auc']:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random Guess", line=dict(dash="dash", color="grey")))
        fig.update_layout(height=340, title="ROC Curves (Real Data)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="rd_roc")
    with m2:
        pick = st.selectbox("Confusion Matrix For", ALL_MODELS, index=3, key="rd_cm_model")
        fig = px.imshow(results[pick]["cm"], text_auto=True, x=["Pred Normal", "Pred Abnormal"],
                        y=["Actual Normal", "Actual Abnormal"], color_continuous_scale="Teal")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False, **PLOT)
        st.plotly_chart(fig, width="stretch", key="rd_cm")

    # --------------------------------------------------------- sensors + PCA
    p1, p2 = st.columns(2)
    with p1:
        top = b["shift"].sort_values(ascending=False).head(10).reset_index()
        top.columns = ["Sensor", "Shift"]
        top["Sensor"] = top["Sensor"].map(tc)
        fig = px.bar(top, x="Shift", y="Sensor", orientation="h", color="Shift", color_continuous_scale="Teal",
                     title="Sensors That Change Most When The Pump Is Abnormal")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), coloraxis_showscale=False,
                          yaxis=dict(autorange="reversed"), **PLOT)
        st.plotly_chart(fig, width="stretch", key="rd_shift")
    with p2:
        proj = PCA(n_components=2, random_state=0).fit_transform(b["pca_z"])
        pc = pd.DataFrame(proj, columns=["PC1", "PC2"])
        pc["State"] = pd.Series(status.values[b["pca_idx"]]).str.title().values
        fig = px.scatter(pc, x="PC1", y="PC2", color="State", opacity=.6,
                         color_discrete_map={"Normal": BLUE, "Recovering": AMBER, "Broken": RED},
                         title="PCA View Of 52 Sensors Squeezed To 2D")
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), **PLOT)
        st.plotly_chart(fig, width="stretch", key="rd_pca")

    # ------------------------------------------------------------ timeline
    st.markdown("#### Timeline Explorer")
    t1, t2, t3 = st.columns(3)
    s_sel = t1.selectbox("Sensor", sensors, format_func=tc, key="rd_sensor")
    d0 = meta["timestamp"].iloc[0].date()
    d1 = meta["timestamp"].iloc[-1].date()
    start = t2.date_input("Start Day", value=pd.Timestamp("2018-04-12").date(), min_value=d0, max_value=d1, key="rd_start")
    span = t3.slider("Days To Show", 1, 14, 5, key="rd_span")
    lo = int(np.searchsorted(meta["timestamp"].values, np.datetime64(pd.Timestamp(start))))
    hi = min(len(meta), lo + span * 1440)
    idx = np.arange(lo, hi)
    step = max(1, len(idx) // 4000)
    idx = idx[::step]
    sub = meta.iloc[idx]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=[tc(s_sel), f"Anomaly Score ({model_name}, Above 1 = Alarm)"])
    fig.add_trace(go.Scatter(x=sub["timestamp"], y=b["values"][s_sel].values[idx], mode="lines",
                             line=dict(color=BLUE, width=1), showlegend=False), row=1, col=1)
    rec = sub[sub["machine_status"] == "RECOVERING"]
    fig.add_trace(go.Scatter(x=rec["timestamp"], y=b["values"][s_sel].values[rec.index.values], mode="markers",
                             marker=dict(color=AMBER, size=4), name="Recovering"), row=1, col=1)
    brk = meta[(meta["machine_status"] == "BROKEN") & (meta.index >= lo) & (meta.index < hi)]
    fig.add_trace(go.Scatter(x=brk["timestamp"], y=b["values"][s_sel].values[brk.index.values], mode="markers",
                             marker=dict(color=RED, size=12, symbol="x"), name="Broken"), row=1, col=1)
    fig.add_trace(go.Scatter(x=sub["timestamp"], y=np.minimum(scores[model_name][idx], 12), mode="lines",
                             line=dict(color=GREEN, width=1), showlegend=False), row=2, col=1)
    fig.add_hline(y=1, line_dash="dash", line_color="white", row=2, col=1)
    fig.update_layout(height=520, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="Pump State", **PLOT)
    st.plotly_chart(fig, width="stretch", key="rd_timeline")
    st.caption("Timeline scores include days the models trained on, so use the test table above for unbiased numbers.")

    # ------------------------------------------------------- early warning
    st.markdown("#### Early Warning Check: Did The Models Alarm Before Each Broken Event?")
    win_h = st.slider("Look-Back Window (Hours Before Failure)", 1, 24, 6, key="rd_win")
    lt = pd.DataFrame(lead_times(scores[model_name], meta, window_min=win_h * 60))
    lt["Result"] = np.where(lt["alarm_before_failure"], "Early Alarm ✅", "No Early Alarm ❌")
    lt["Lead Time (Min)"] = lt["lead_minutes"]
    st.dataframe(lt[["event", "Result", "Lead Time (Min)"]].rename(columns={"event": "Broken At"}),
                 width="stretch", hide_index=True)
    got = int(lt["alarm_before_failure"].sum())
    st.info(f"**{got} of {len(lt)}** failures got a sustained alarm (3 readings in a row) in the {win_h} hours before them. "
            "The models are very good at spotting that the pump is in an abnormal state, "
            "but early warning before a failure is weaker.")

    ev = st.selectbox("Inspect One Failure", lt["index"].tolist(),
                      format_func=lambda i: str(meta["timestamp"].iloc[i]), key="rd_event")
    a, z_ = max(0, ev - win_h * 60), min(len(meta), ev + 180)
    seg = np.arange(a, z_)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=meta["timestamp"].iloc[seg], y=np.minimum(scores[model_name][seg], 12), mode="lines",
                             line=dict(color=GREEN), name="Anomaly Score"))
    fig.add_hline(y=1, line_dash="dash", line_color="white")
    fig.add_vline(x=meta["timestamp"].iloc[ev].timestamp() * 1000, line_color=RED,
                  annotation_text="Broken", annotation_font_color=RED)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Anomaly Score", xaxis_title="Time", **PLOT)
    st.plotly_chart(fig, width="stretch", key="rd_event_fig")
