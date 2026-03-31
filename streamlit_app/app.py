"""
app.py  (Streamlit UI)
-----------------------
Interactive web dashboard for the Federated Learning Heart Disease project.

Launch with:
  cd federated_heart_disease
  streamlit run streamlit_app/app.py

Features
--------
• Visual explanation of the FL architecture
• Single-patient heart disease prediction using the trained global model
• Live training (run FL rounds from the browser)
• Interactive metric charts
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys, os

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.utils.data_preprocessor import (
    load_and_preprocess,
    split_into_hospital_shards,
    get_feature_and_target_columns,
)
from src.client.hospital_client   import HospitalClient
from src.server.federated_server  import FederatedServer
from src.utils.metrics            import compute_metrics
from src.utils.visualizer         import (
    plot_fl_rounds, plot_comparison, plot_confusion_matrix
)
from src.models.centralized_baseline import train_centralized


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FL Heart Disease",
    page_icon="🫀",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp {
    background:
      radial-gradient(circle at 10% 20%, rgba(56, 139, 253, 0.08), transparent 30%),
      radial-gradient(circle at 85% 10%, rgba(63, 185, 80, 0.08), transparent 28%),
      linear-gradient(160deg, #0d1117 0%, #111827 100%);
    color: #e6edf3;
  }
  .main { color: #e6edf3; }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .fade-up { animation: fadeUp 0.65s ease-out both; }
  .metric-card {
    background: #161b22; border: 1px solid #30363d;
    border-radius: 12px; padding: 16px; text-align: center;
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.22);
    transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
  }
  .metric-card:hover {
    transform: translateY(-4px);
    border-color: #58a6ff;
    box-shadow: 0 16px 26px rgba(31, 111, 235, 0.16);
  }
  .metric-val { font-size: 2rem; font-weight: bold; color: #3fb950; }
  .metric-lbl { font-size: 0.85rem; color: #8b949e; }
  .hospital-card {
    background: #161b22; border-left: 4px solid #58a6ff;
    border-radius: 6px; padding: 12px; margin: 4px 0;
  }
  .risk-shell {
    margin-top: 10px;
    border: 1px solid #30363d;
    border-radius: 999px;
    overflow: hidden;
    background: #21262d;
    height: 12px;
  }
  .risk-fill {
    height: 100%;
    width: var(--risk-width);
    transition: width 0.7s ease-in-out;
    background: linear-gradient(90deg, #3fb950 0%, #f78166 100%);
  }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🫀 FL Heart Disease")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", [
    "🏠 Overview",
    "🏥 Hospital Setup",
    "🔄 Train Federated Model",
    "🩺 Predict Heart Disease",
    "📊 Compare Models",
    "🔐 Privacy Explained",
])

DATA_PATH = os.path.join(BASE_DIR, "data", "heart_disease_risk_dataset_earlymed.csv")


# ── Cached data loading ────────────────────────────────────────────────────────
@st.cache_data
def load_data(n_hospitals=5, non_iid=False):
    X, y, scaler = load_and_preprocess(DATA_PATH)
    shards, X_test, y_test = split_into_hospital_shards(
        X, y, n_hospitals=n_hospitals, iid=not non_iid
    )
    return X, y, scaler, shards, X_test, y_test


@st.cache_data
def load_raw_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def get_prediction_artifacts(n_hospitals=3, n_rounds=3, local_epochs=2):
    """
    Train once and cache model artifacts for fast interactive prediction.
    """
    X, y, scaler, shards, X_test, y_test = load_data(n_hospitals)
    raw_df = load_raw_dataset()
    feature_cols, _ = get_feature_and_target_columns(raw_df)

    clients = [
        HospitalClient(i + 1, Xh, yh, local_epochs=local_epochs)
        for i, (Xh, yh) in enumerate(shards)
    ]
    server = FederatedServer(X.shape[1], X_test, y_test)
    server.run(clients, n_rounds=n_rounds)
    return scaler, feature_cols, server


def save_prediction_bundle(scaler, feature_cols, server, source_label):
    """
    Persist latest trained prediction artifacts in session state.
    """
    st.session_state["prediction_bundle"] = {
        "scaler": scaler,
        "feature_cols": feature_cols,
        "weights": [w.copy() for w in server.global_weights],
        "source": source_label,
    }


def load_prediction_bundle():
    """
    Load latest in-session prediction artifacts if available, else fallback cache.
    """
    bundle = st.session_state.get("prediction_bundle")
    if bundle is not None:
        X, y, _, _, X_test, y_test = load_data(3)
        server = FederatedServer(X.shape[1], X_test, y_test)
        server.global_weights = [w.copy() for w in bundle["weights"]]
        server.global_model.set_weights(server.global_weights)
        return bundle["scaler"], bundle["feature_cols"], server, bundle["source"]

    scaler, feature_cols, server = get_prediction_artifacts(
        n_hospitals=3,
        n_rounds=3,
        local_epochs=2,
    )
    save_prediction_bundle(scaler, feature_cols, server, "Default cached model")
    return scaler, feature_cols, server, "Default cached model"


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: Overview
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🫀 Federated Learning for Heart Disease Prediction")
    st.markdown("<div class='fade-up'>", unsafe_allow_html=True)
    st.markdown("""
    > **Privacy-preserving AI for hospitals** — multiple hospitals collaborate 
    > to train a shared model **without ever sharing raw patient data**.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    df_raw = load_raw_dataset()
    feature_cols, _ = get_feature_and_target_columns(df_raw)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='metric-card'>
          <div class='metric-val'>{}</div>
          <div class='metric-lbl'>Patient Records</div>
        </div>""".format(len(df_raw)), unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
          <div class='metric-val'>{}</div>
          <div class='metric-lbl'>Clinical Features</div>
        </div>""".format(len(feature_cols)), unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
          <div class='metric-val'>5</div>
          <div class='metric-lbl'>Simulated Hospitals</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("🔄 How Federated Learning Works")
    summary_plot = os.path.join(BASE_DIR, "outputs", "summary_dashboard.png")
    if os.path.exists(summary_plot):
        st.image(
            summary_plot,
            caption="FL Training Summary (run main.py first to generate)",
            use_container_width=True,
        )
    else:
        st.info("Run `python main.py` first to generate plots.")

    st.markdown("""
    ### FL Steps:
    1. **Server** initialises a global model and broadcasts weights to all hospitals
    2. Each **Hospital** trains locally on its own patients (data never leaves!)
    3. Each hospital sends only the **model weight updates** back to the server
    4. **Server** aggregates updates using FedAvg (weighted average)
    5. Repeat for N rounds until convergence
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: Hospital Setup
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏥 Hospital Setup":
    st.title("🏥 Hospital Data Silos")

    n_hospitals = st.sidebar.slider("Number of Hospitals", 2, 8, 5)
    non_iid = st.sidebar.checkbox("Non-IID split (realistic demographics)")

    with st.spinner("Loading dataset …"):
        X, y, scaler, shards, X_test, y_test = load_data(n_hospitals, non_iid)

    st.markdown(f"**{len(X)} total patients** split across **{n_hospitals} hospitals**")
    st.markdown(f"**{len(X_test)} patients** reserved for global evaluation")

    rows = []
    for i, (Xh, yh) in enumerate(shards):
        rows.append({
            "Hospital": f"Hospital {i+1}",
            "Patients": len(Xh),
            "Heart Disease (%)": f"{yh.mean()*100:.1f}%",
            "No Disease (%)": f"{(1-yh.mean())*100:.1f}%",
        })
    df_dist = pd.DataFrame(rows)
    st.dataframe(df_dist, use_container_width=True)

    if os.path.exists(os.path.join(BASE_DIR, "outputs", "hospital_distribution.png")):
        st.image(os.path.join(BASE_DIR, "outputs", "hospital_distribution.png"),
                 use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: Train Federated Model
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔄 Train Federated Model":
    st.title("🔄 Federated Training")

    col1, col2 = st.columns(2)
    with col1:
        n_hospitals   = st.slider("Hospitals",       2, 8, 5)
        n_rounds      = st.slider("FL Rounds",       5, 30, 10)
    with col2:
        local_epochs  = st.slider("Local Epochs",    1, 20, 5)
        dp_noise      = st.slider("DP Noise (0=off)", 0.0, 0.05, 0.0, 0.001)

    if st.button("🚀 Start Federated Training", type="primary"):
        with st.spinner("Loading data …"):
            X, y, scaler, shards, X_test, y_test = load_data(n_hospitals)
            raw_df = load_raw_dataset()
            feature_cols, _ = get_feature_and_target_columns(raw_df)

        clients = [
            HospitalClient(i+1, Xh, yh,
                           local_epochs=local_epochs,
                           dp_noise_scale=dp_noise,
                           dp_clip_norm=1.0 if dp_noise > 0 else 0.0)
            for i, (Xh, yh) in enumerate(shards)
        ]

        server = FederatedServer(X.shape[1], X_test, y_test)
        progress = st.progress(0)
        log_box  = st.empty()
        chart_placeholder = st.empty()

        round_logs = []
        for r in range(1, n_rounds + 1):
            for client in clients:
                client.receive_global_weights(server.global_weights)
            updates = []
            for client in clients:
                w, loss, n = client.local_train()
                updates.append((w, n))
            server.global_weights = server.aggregate(updates)
            server.global_model.set_weights(server.global_weights)

            y_pred = server.global_model.predict(X_test)
            y_prob = server.global_model.predict_proba(X_test)
            metrics = compute_metrics(y_test, y_pred, y_prob)
            round_logs.append({"round": r, "accuracy": metrics["accuracy"],
                                "f1": metrics["f1"],
                                "avg_client_loss": np.mean([loss for _, loss, _ in
                                    [(c.local_train()) for c in clients[:1]]]),
                                "roc_auc": metrics.get("roc_auc"),
                                "precision": metrics["precision"],
                                "recall": metrics["recall"]})

            progress.progress(r / n_rounds)
            log_box.text(f"Round {r}/{n_rounds} — Accuracy: {metrics['accuracy']:.4f}  "
                         f"F1: {metrics['f1']:.4f}")

        # Show final metrics
        final = round_logs[-1]
        st.success(f"Training complete! Final Accuracy: **{final['accuracy']:.4f}**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{final['accuracy']:.4f}")
        c2.metric("Precision", f"{final['precision']:.4f}")
        c3.metric("Recall",    f"{final['recall']:.4f}")
        c4.metric("F1-Score",  f"{final['f1']:.4f}")

        # Plot
        rounds_list = [r["round"] for r in round_logs]
        acc_list    = [r["accuracy"] for r in round_logs]
        fig, ax = plt.subplots(figsize=(9, 3.5),
                               facecolor="#0d1117")
        ax.set_facecolor("#161b22")
        ax.plot(rounds_list, acc_list, color="#3fb950", marker="o")
        ax.fill_between(rounds_list, acc_list, alpha=0.1, color="#3fb950")
        ax.set_xlabel("Round", color="#e6edf3")
        ax.set_ylabel("Accuracy", color="#e6edf3")
        ax.set_title("Global Model Accuracy per Round",
                     color="#e6edf3", fontweight="bold")
        ax.tick_params(colors="#8b949e")
        st.pyplot(fig)
        plt.close(fig)

        save_prediction_bundle(
            scaler=scaler,
            feature_cols=feature_cols,
            server=server,
            source_label=f"Train page ({n_hospitals} hospitals, {n_rounds} rounds, {local_epochs} local epochs)",
        )
        st.info("Latest trained model has been stored for the prediction page.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4: Predict Heart Disease
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🩺 Predict Heart Disease":
    st.title("🩺 Heart Disease Prediction")
    st.markdown("Enter patient risk signals to predict heart disease probability.")

    with st.spinner("Loading cached prediction model (first run may take a minute) …"):
        scaler, feature_cols, server, model_source = load_prediction_bundle()
        raw_df = load_raw_dataset()

    st.success(f"✅ Prediction model ready. Source: {model_source}")
    if st.button("♻️ Retrain prediction model cache"):
        get_prediction_artifacts.clear()
        st.session_state.pop("prediction_bundle", None)
        st.rerun()
    st.markdown("---")

    st.markdown("### Patient Profile")
    cols = st.columns(3)
    feature_values = {}
    for idx, col_name in enumerate(feature_cols):
        with cols[idx % 3]:
            values = raw_df[col_name].dropna().astype(float)
            unique_values = np.sort(values.unique())
            label = col_name.replace("_", " ")
            is_binary = len(unique_values) <= 2 and set(np.round(unique_values).tolist()).issubset({0.0, 1.0})
            if is_binary:
                default_yes = int(round(float(values.mode().iloc[0]))) == 1
                feature_values[col_name] = 1.0 if st.toggle(label, value=default_yes, key=f"toggle_{col_name}") else 0.0
            else:
                min_v = float(values.min())
                max_v = float(values.max())
                default_v = float(values.median())
                step = 1.0 if np.allclose(unique_values, np.round(unique_values)) else 0.1
                feature_values[col_name] = st.slider(
                    label,
                    min_value=float(min_v),
                    max_value=float(max_v),
                    value=float(default_v),
                    step=float(step),
                    key=f"slider_{col_name}",
                )

    features = np.array([[feature_values[c] for c in feature_cols]], dtype=np.float32)
    features_scaled = scaler.transform(features)

    if st.button("🔍 Predict", type="primary"):
        prob = server.global_model.predict_proba(features_scaled)[0]
        pred = int(prob >= 0.5)

        st.markdown("---")
        if pred == 1:
            st.error(f"⚠️ **High Risk** — Probability: **{prob*100:.1f}%**")
            st.markdown("> This patient shows elevated risk for heart disease. "
                        "Recommend further diagnostic workup.")
        else:
            st.success(f"✅ **Low Risk** — Probability: **{prob*100:.1f}%**")
            st.markdown("> This patient shows low risk for heart disease. "
                        "Recommend routine monitoring.")

        st.markdown(
            f"<div class='risk-shell'><div class='risk-fill' style='--risk-width:{prob*100:.1f}%;'></div></div>",
            unsafe_allow_html=True,
        )

        # Gauge chart
        fig, ax = plt.subplots(figsize=(5, 3), facecolor="#0d1117")
        ax.set_facecolor("#0d1117")
        color = "#f78166" if pred == 1 else "#3fb950"
        ax.barh(["Risk"], [prob], color=color, height=0.4)
        ax.barh(["Risk"], [1 - prob], left=[prob],
                color="#21262d", height=0.4)
        ax.set_xlim(0, 1)
        ax.axvline(0.5, color="#e6edf3", linestyle="--", alpha=0.5)
        ax.set_title(f"Heart Disease Probability: {prob*100:.1f}%",
                     color="#e6edf3", fontweight="bold")
        ax.tick_params(colors="#8b949e")
        st.pyplot(fig)
        plt.close(fig)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5: Compare Models
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Compare Models":
    st.title("📊 Centralized vs Federated Comparison")

    if os.path.exists(os.path.join(BASE_DIR, "outputs", "comparison.png")):
        st.image(os.path.join(BASE_DIR, "outputs", "comparison.png"),
                 use_container_width=True)
        st.image(os.path.join(BASE_DIR, "outputs", "confusion_matrix.png"),
                 caption="Federated Global Model — Confusion Matrix",
                 use_container_width=True)
    else:
        st.info("Run `python main.py` first to generate comparison plots.")

    st.markdown("""
    ### Key Takeaway
    | Aspect | Centralized | Federated |
    |--------|-------------|-----------|
    | **Privacy** | ❌ Raw data shared | ✅ Only weights shared |
    | **Accuracy** | Slightly higher | Comparable (~1-3% gap) |
    | **Legal compliance** | ⚠️ Requires data sharing agreements | ✅ HIPAA / GDPR friendly |
    | **Data breach risk** | High (single server) | Low (distributed) |
    | **Real-world deployable** | ❌ Hospitals rarely agree | ✅ Practical |
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6: Privacy Explained
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔐 Privacy Explained":
    st.title("🔐 Privacy Mechanisms")

    st.markdown("""
    ## How Federated Learning Protects Patient Privacy

    ### 1. 🏥 Data Stays Local
    Patient records **never leave** the hospital. Each hospital trains its 
    own local model and only shares model weight updates with the server.
    
    ### 2. 🔢 Weight Updates ≠ Raw Data
    Model weights are high-dimensional floating point arrays. It's 
    computationally infeasible to reconstruct individual patient records 
    from aggregated weight updates alone.

    ### 3. 📊 FedAvg Aggregation
    The server averages weights from all hospitals. Even if an attacker 
    intercepts the communication, they see only a mathematical average — 
    not any individual patient's data.
    """)

    with st.expander("🔬 Differential Privacy (Advanced)"):
        st.markdown("""
        ### Differential Privacy (DP)
        
        For even stronger guarantees, we can add **calibrated Gaussian noise** 
        to weight updates before sending them to the server.
        
        **Mechanism:**
        1. Clip each weight tensor's L2 norm to a bound C
        2. Add noise ~ N(0, σ²·C²·I) to the clipped weights
        
        **Privacy guarantee:**
        This provides **(ε, δ)-differential privacy** — mathematically proving 
        that no single patient's data can significantly influence the output.
        
        **Trade-off:** Higher noise = stronger privacy, but slightly lower accuracy.
        
        Enable with: `python main.py --dp_noise 0.005`
        """)

    with st.expander("🔒 Secure Aggregation (Theoretical)"):
        st.markdown("""
        ### Secure Aggregation
        
        In production FL systems (e.g., Google's), **cryptographic protocols** 
        like **Shamir's Secret Sharing** or **homomorphic encryption** can be used 
        so the server only sees the *sum* of weights, never individual updates.
        
        This is computationally expensive but provides the strongest privacy guarantee.
        
        **For this project:** We demonstrate the conceptual framework. Production 
        deployment would add a cryptographic library like PySyft or OpenMined.
        """)

    st.markdown("""
    ### Regulatory Compliance
    | Regulation | Requirement | FL Solution |
    |-----------|-------------|-------------|
    | **HIPAA** | PHI must not leave hospital systems | ✅ Data stays local |
    | **GDPR** | Right to data minimisation | ✅ Only aggregated weights shared |
    | **DISHA** (India) | Health data localisation | ✅ Data never centralised |
    """)
