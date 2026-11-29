
# ============================================================
# AI FRAUD DETECTION LAB
# Streamlit Workshop Application
# Classification | Anomaly Detection | Explainable AI
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Fraud Detection Lab",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ AI Fraud Detection Lab")
st.markdown(
    """
    **Interactive AI for Finance Workshop**

    Explore fraud detection using machine learning, anomaly detection,
    explainable AI, class imbalance, threshold optimization,
    and transaction risk simulation.
    """
)

# ============================================================
# SIDEBAR SETTINGS
# ============================================================

st.sidebar.header("⚙️ Simulation Settings")

n_samples = st.sidebar.slider(
    "Number of Transactions",
    min_value=1000,
    max_value=30000,
    value=10000,
    step=1000
)

fraud_rate = st.sidebar.slider(
    "Fraud Percentage (%)",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5
)

random_seed = st.sidebar.number_input(
    "Random Seed",
    min_value=1,
    max_value=99999,
    value=42
)

threshold = st.sidebar.slider(
    "Classification Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.40,
    step=0.05
)

# ============================================================
# SYNTHETIC DATA GENERATOR
# ============================================================

@st.cache_data(show_spinner=False)
def generate_data(n, fraud_pct, seed):

    rng = np.random.default_rng(int(seed))

    fraud_count = max(1, int(n * fraud_pct / 100))
    legitimate_count = n - fraud_count

    fraud_labels = np.concatenate([
        np.zeros(legitimate_count, dtype=int),
        np.ones(fraud_count, dtype=int)
    ])

    rng.shuffle(fraud_labels)

    is_fraud = fraud_labels == 1

    # --------------------------------------------------------
    # Transaction amount
    # --------------------------------------------------------

    amount = np.where(
        is_fraud,
        rng.lognormal(
            mean=8.1,
            sigma=1.15,
            size=n
        ),
        rng.lognormal(
            mean=6.0,
            sigma=0.85,
            size=n
        )
    )

    amount = np.clip(amount, 10, 500000)

    # --------------------------------------------------------
    # Transaction hour
    # FIXED: probability distributions are normalized
    # --------------------------------------------------------

    fraud_hour_weights = np.array([
        12, 11, 10, 8, 4, 2, 2, 2, 2, 2, 3, 3,
        3, 3, 3, 3, 3, 4, 4, 5, 5, 5, 5, 5
    ], dtype=float)

    fraud_hour_weights = (
        fraud_hour_weights / fraud_hour_weights.sum()
    )

    normal_hour_weights = np.array([
        1, 0.5, 0.5, 0.5, 0.5, 1, 2, 4, 6, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 6, 5, 4, 2
    ], dtype=float)

    normal_hour_weights = (
        normal_hour_weights / normal_hour_weights.sum()
    )

    # Additional safety normalization
    fraud_hour_weights /= fraud_hour_weights.sum()
    normal_hour_weights /= normal_hour_weights.sum()

    # Safety checks
    assert np.isclose(fraud_hour_weights.sum(), 1.0)
    assert np.isclose(normal_hour_weights.sum(), 1.0)

    hour = np.where(
        is_fraud,
        rng.choice(
            np.arange(24),
            size=n,
            p=fraud_hour_weights
        ),
        rng.choice(
            np.arange(24),
            size=n,
            p=normal_hour_weights
        )
    )

    # --------------------------------------------------------
    # Location distance
    # --------------------------------------------------------

    location_distance = np.where(
        is_fraud,
        rng.gamma(
            shape=5,
            scale=300,
            size=n
        ),
        rng.gamma(
            shape=2,
            scale=30,
            size=n
        )
    )

    # --------------------------------------------------------
    # Device familiarity
    # --------------------------------------------------------

    known_device = np.where(
        is_fraud,
        rng.binomial(1, 0.18, n),
        rng.binomial(1, 0.93, n)
    )

    # --------------------------------------------------------
    # Online transaction
    # --------------------------------------------------------

    online = np.where(
        is_fraud,
        rng.binomial(1, 0.94, n),
        rng.binomial(1, 0.65, n)
    )

    # --------------------------------------------------------
    # Transaction velocity
    # --------------------------------------------------------

    transaction_velocity = np.where(
        is_fraud,
        rng.poisson(5, n),
        rng.poisson(1, n)
    )

    # --------------------------------------------------------
    # Account age
    # --------------------------------------------------------

    account_age = np.where(
        is_fraud,
        rng.gamma(2, 100, n),
        rng.gamma(4, 300, n)
    )

    account_age = np.clip(account_age, 1, 5000)

    # --------------------------------------------------------
    # International transactions
    # --------------------------------------------------------

    international = np.where(
        is_fraud,
        rng.binomial(1, 0.45, n),
        rng.binomial(1, 0.08, n)
    )

    # --------------------------------------------------------
    # Failed transactions
    # --------------------------------------------------------

    failed_transactions = np.where(
        is_fraud,
        rng.poisson(3, n),
        rng.poisson(0.2, n)
    )

    # --------------------------------------------------------
    # Spending deviation
    # --------------------------------------------------------

    spending_deviation = np.where(
        is_fraud,
        rng.normal(4.0, 2.0, n),
        rng.normal(1.0, 0.6, n)
    )

    spending_deviation = np.clip(
        spending_deviation,
        0,
        20
    )

    # --------------------------------------------------------
    # Transaction channel
    # --------------------------------------------------------

    channels = np.where(
        online == 1,
        rng.choice(["Mobile", "Web"], size=n),
        rng.choice(["POS", "ATM"], size=n)
    )

    # --------------------------------------------------------
    # Transaction location
    # --------------------------------------------------------

    locations = rng.choice(
        [
            "Mumbai",
            "Delhi",
            "Kolkata",
            "Chennai",
            "Bengaluru",
            "Hyderabad",
            "Other"
        ],
        size=n
    )

    # --------------------------------------------------------
    # Assemble dataset
    # --------------------------------------------------------

    df = pd.DataFrame({
        "Transaction_ID": [
            f"TX{i:07d}" for i in range(n)
        ],
        "Amount": amount,
        "Hour": hour,
        "Location_Distance_km": location_distance,
        "Known_Device": known_device,
        "Online": online,
        "Transaction_Velocity": transaction_velocity,
        "Account_Age_Days": account_age,
        "International": international,
        "Failed_Transactions": failed_transactions,
        "Spending_Deviation": spending_deviation,
        "Channel": channels,
        "Location": locations,
        "Fraud": fraud_labels
    })

    # Time categories
    df["Hour_Category"] = pd.cut(
        df["Hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=[
            "Night",
            "Morning",
            "Afternoon",
            "Evening"
        ]
    )

    # Amount categories
    df["Amount_Category"] = pd.cut(
        df["Amount"],
        bins=[
            0,
            500,
            2000,
            10000,
            50000,
            1000000
        ],
        labels=[
            "Very Low",
            "Low",
            "Medium",
            "High",
            "Very High"
        ]
    )

    df["Fraud_Label"] = df["Fraud"].map({
        0: "Legitimate",
        1: "Fraud"
    })

    return df


# ============================================================
# MACHINE LEARNING FEATURES
# ============================================================

FEATURES = [
    "Amount",
    "Hour",
    "Location_Distance_km",
    "Known_Device",
    "Online",
    "Transaction_Velocity",
    "Account_Age_Days",
    "International",
    "Failed_Transactions",
    "Spending_Deviation"
]


# ============================================================
# MODEL TRAINING
# ============================================================

@st.cache_resource(show_spinner="Training AI models...")
def train_models(data):

    X = data[FEATURES]
    y = data["Fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    classifier = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    classifier.fit(X_train, y_train)

    probabilities = classifier.predict_proba(X_test)[:, 1]

    # --------------------------------------------------------
    # Isolation Forest
    # --------------------------------------------------------

    anomaly_model = IsolationForest(
        n_estimators=150,
        contamination=max(0.005, min(float(y.mean()), 0.10)),
        random_state=42,
        n_jobs=-1
    )

    anomaly_model.fit(X_train)

    anomaly_scores = -anomaly_model.score_samples(X_test)

    # --------------------------------------------------------
    # Base predictions (0.50 threshold)
    # --------------------------------------------------------

    predictions = (
        probabilities >= 0.50
    ).astype(int)

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = {
        "accuracy": accuracy_score(
            y_test, predictions
        ),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),
        "pr_auc": average_precision_score(
            y_test, probabilities
        )
    }

    results = pd.DataFrame({
        "Actual": y_test.values,
        "Probability": probabilities,
        "Prediction": predictions,
        "Anomaly_Score": anomaly_scores
    })

    return (
        classifier,
        anomaly_model,
        X_train,
        X_test,
        y_train,
        y_test,
        probabilities,
        predictions,
        results,
        metrics
    )


# ============================================================
# INITIALIZE DATA AND MODELS
# ============================================================

data = generate_data(
    n_samples,
    fraud_rate,
    random_seed
)

(
    model,
    anomaly_model,
    X_train,
    X_test,
    y_train,
    y_test,
    probabilities,
    predictions,
    results,
    metrics
) = train_models(data)

# Apply currently selected threshold
results["Prediction"] = (
    results["Probability"] >= threshold
).astype(int)


# ============================================================
# NAVIGATION
# ============================================================

page = st.sidebar.radio(
    "Select Dashboard",
    [
        "🏠 Dashboard",
        "🧪 Transaction Simulator",
        "📊 Data Explorer",
        "🤖 Model Evaluation",
        "⚖️ Threshold Lab",
        "🔍 Explainable AI",
        "🎓 Learning Center"
    ]
)


# ============================================================
# 1. MAIN DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.header("📊 Fraud Detection Dashboard")

    total_transactions = len(data)

    fraud_transactions = int(
        data["Fraud"].sum()
    )

    legitimate_transactions = (
        total_transactions - fraud_transactions
    )

    fraud_percentage = (
        fraud_transactions / total_transactions * 100
    )

    # --------------------------------------------------------
    # KPI cards
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )

    c2.metric(
        "Fraud Transactions",
        f"{fraud_transactions:,}"
    )

    c3.metric(
        "Legitimate Transactions",
        f"{legitimate_transactions:,}"
    )

    c4.metric(
        "Fraud Rate",
        f"{fraud_percentage:.2f}%"
    )

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Accuracy",
        f"{metrics['accuracy']:.3f}"
    )

    c2.metric(
        "Precision",
        f"{metrics['precision']:.3f}"
    )

    c3.metric(
        "Recall",
        f"{metrics['recall']:.3f}"
    )

    c4.metric(
        "F1 Score",
        f"{metrics['f1']:.3f}"
    )

    st.divider()

    # --------------------------------------------------------
    # Fraud distribution
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fraud_distribution = data["Fraud_Label"].value_counts()

        fig = px.pie(
            values=fraud_distribution.values,
            names=fraud_distribution.index,
            hole=0.45,
            title="Fraud vs Legitimate Transactions"
        )

        fig.update_traces(
            textinfo="label+percent+value"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # Fraud rate by channel
    # --------------------------------------------------------

    with col2:

        channel_analysis = (
            data.groupby("Channel", observed=True)
            .agg(
                Transactions=("Fraud", "count"),
                Fraud_Count=("Fraud", "sum"),
                Fraud_Rate=("Fraud", "mean")
            )
            .reset_index()
        )

        channel_analysis["Fraud_Rate"] *= 100

        fig = px.bar(
            channel_analysis,
            x="Channel",
            y="Fraud_Rate",
            color="Channel",
            text="Fraud_Rate",
            title="Fraud Rate by Channel"
        )

        fig.update_traces(
            texttemplate="%{text:.2f}%",
            textposition="outside"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # Amount distribution
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            data,
            x="Amount",
            color="Fraud_Label",
            nbins=60,
            title="Transaction Amount Distribution",
            log_y=True,
            marginal="box"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        fig = px.box(
            data,
            x="Fraud_Label",
            y="Amount",
            color="Fraud_Label",
            title="Transaction Amount: Fraud vs Legitimate"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    # --------------------------------------------------------
    # Fraud rate by hour
    # --------------------------------------------------------

    hourly = (
        data.groupby("Hour")
        .agg(
            Total=("Fraud", "count"),
            Fraud_Count=("Fraud", "sum"),
            Fraud_Rate=("Fraud", "mean")
        )
        .reset_index()
    )

    hourly["Fraud_Rate"] *= 100

    fig = px.line(
        hourly,
        x="Hour",
        y="Fraud_Rate",
        markers=True,
        title="Fraud Rate by Hour of Day"
    )

    fig.update_layout(
        xaxis_title="Hour of Day",
        yaxis_title="Fraud Rate (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Location fraud analysis
    # --------------------------------------------------------

    location_analysis = (
        data.groupby("Location")
        .agg(
            Transactions=("Fraud", "count"),
            Fraud_Count=("Fraud", "sum"),
            Fraud_Rate=("Fraud", "mean")
        )
        .reset_index()
    )

    location_analysis["Fraud_Rate"] *= 100

    fig = px.bar(
        location_analysis.sort_values(
            "Fraud_Rate",
            ascending=False
        ),
        x="Location",
        y="Fraud_Rate",
        color="Location",
        title="Fraud Rate by Location"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Feature distributions
    # --------------------------------------------------------

    st.subheader("📈 Transaction Behaviour Analysis")

    features_to_plot = [
        "Location_Distance_km",
        "Transaction_Velocity",
        "Account_Age_Days",
        "Failed_Transactions",
        "Spending_Deviation"
    ]

    for feature in features_to_plot:

        fig = px.histogram(
            data,
            x=feature,
            color="Fraud_Label",
            barmode="overlay",
            opacity=0.60,
            title=f"{feature}: Fraud vs Legitimate"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# 2. TRANSACTION SIMULATOR
# ============================================================

elif page == "🧪 Transaction Simulator":

    st.header("🧪 Transaction Risk Simulator")

    st.write(
        "Change the transaction details and examine how the "
        "AI model responds to different transaction patterns."
    )

    # --------------------------------------------------------
    # Input controls
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:

        amount = st.number_input(
            "Transaction Amount (₹)",
            min_value=10.0,
            max_value=5000000.0,
            value=85000.0,
            step=500.0
        )

        hour = st.slider(
            "Transaction Hour",
            0,
            23,
            2
        )

        location_distance = st.number_input(
            "Distance from Previous Location (km)",
            min_value=0.0,
            max_value=20000.0,
            value=1500.0
        )

    with col2:

        known_device = st.selectbox(
            "Known Device?",
            ["No", "Yes"]
        )

        channel = st.selectbox(
            "Transaction Channel",
            ["Online", "POS", "ATM"]
        )

        international = st.selectbox(
            "International Transaction?",
            ["No", "Yes"]
        )

    with col3:

        velocity = st.slider(
            "Transactions in Previous Hour",
            0,
            30,
            5
        )

        failed = st.slider(
            "Failed Transactions in Previous 24 Hours",
            0,
            20,
            2
        )

        account_age = st.slider(
            "Account Age (Days)",
            1,
            5000,
            180
        )

        spending_deviation = st.slider(
            "Spending Deviation from Normal",
            0.0,
            20.0,
            4.0
        )

    # --------------------------------------------------------
    # Feature encoding
    # --------------------------------------------------------

    online_value = 1 if channel == "Online" else 0

    known_value = (
        1 if known_device == "Yes" else 0
    )

    international_value = (
        1 if international == "Yes" else 0
    )

    scenario = pd.DataFrame([{
        "Amount": amount,
        "Hour": hour,
        "Location_Distance_km": location_distance,
        "Known_Device": known_value,
        "Online": online_value,
        "Transaction_Velocity": velocity,
        "Account_Age_Days": account_age,
        "International": international_value,
        "Failed_Transactions": failed,
        "Spending_Deviation": spending_deviation
    }])

    # --------------------------------------------------------
    # Model prediction
    # --------------------------------------------------------

    probability = model.predict_proba(
        scenario[FEATURES]
    )[0][1]

    anomaly_score = -anomaly_model.score_samples(
        scenario[FEATURES]
    )[0]

    anomaly_prediction = anomaly_model.predict(
        scenario[FEATURES]
    )[0]

    # --------------------------------------------------------
    # Risk classification
    # --------------------------------------------------------

    if probability >= 0.75:

        risk = "CRITICAL"
        recommendation = "BLOCK AND VERIFY"

    elif probability >= 0.50:

        risk = "HIGH"
        recommendation = "STEP-UP AUTHENTICATION"

    elif probability >= 0.25:

        risk = "MEDIUM"
        recommendation = "ADDITIONAL VERIFICATION"

    else:

        risk = "LOW"
        recommendation = "TRANSACTION APPEARS NORMAL"

    st.divider()

    # --------------------------------------------------------
    # KPI results
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Fraud Probability",
        f"{probability*100:.2f}%"
    )

    c2.metric(
        "Risk Category",
        risk
    )

    c3.metric(
        "Recommendation",
        recommendation
    )

    c4.metric(
        "Anomaly Detection",
        "Anomaly" if anomaly_prediction == -1 else "Normal Pattern"
    )

    # --------------------------------------------------------
    # Risk gauge
    # --------------------------------------------------------

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            title={
                "text": "Fraud Risk Score"
            },
            number={
                "suffix": "%"
            },
            gauge={
                "axis": {
                    "range": [0, 100]
                },
                "steps": [
                    {"range": [0, 25]},
                    {"range": [25, 50]},
                    {"range": [50, 75]},
                    {"range": [75, 100]}
                ],
                "threshold": {
                    "line": {
                        "width": 4
                    },
                    "value": threshold * 100
                }
            }
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        f"**Model recommendation:** {recommendation}\n\n"
        f"**Selected threshold:** {threshold:.2f}"
    )

    st.warning(
        "This is a synthetic educational model. Its probability "
        "is not a validated real-world fraud probability."
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Model Feature Importance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Scenario comparison
    # --------------------------------------------------------

    st.subheader("🔄 Normal vs Suspicious Transaction")

    normal_scenario = pd.DataFrame([{
        "Amount": 850,
        "Hour": 19,
        "Location_Distance_km": 5,
        "Known_Device": 1,
        "Online": 1,
        "Transaction_Velocity": 1,
        "Account_Age_Days": 1500,
        "International": 0,
        "Failed_Transactions": 0,
        "Spending_Deviation": 1
    }])

    suspicious_scenario = pd.DataFrame([{
        "Amount": 85000,
        "Hour": 2,
        "Location_Distance_km": 1500,
        "Known_Device": 0,
        "Online": 1,
        "Transaction_Velocity": 8,
        "Account_Age_Days": 30,
        "International": 1,
        "Failed_Transactions": 5,
        "Spending_Deviation": 8
    }])

    normal_prob = model.predict_proba(
        normal_scenario[FEATURES]
    )[0][1]

    suspicious_prob = model.predict_proba(
        suspicious_scenario[FEATURES]
    )[0][1]

    comparison = pd.DataFrame({
        "Scenario": [
            "Normal Transaction",
            "Suspicious Transaction"
        ],
        "Fraud Probability": [
            normal_prob * 100,
            suspicious_prob * 100
        ]
    })

    fig = px.bar(
        comparison,
        x="Scenario",
        y="Fraud Probability",
        color="Scenario",
        text="Fraud Probability",
        title="Scenario Risk Comparison"
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Normal Transaction Risk",
        f"{normal_prob*100:.2f}%"
    )

    c2.metric(
        "Suspicious Transaction Risk",
        f"{suspicious_prob*100:.2f}%"
    )


# ============================================================
# 3. DATA EXPLORER
# ============================================================

elif page == "📊 Data Explorer":

    st.header("📊 Transaction Data Explorer")

    st.write(
        "Explore, filter, analyze, and download the generated "
        "synthetic transaction dataset."
    )

    col1, col2 = st.columns(2)

    with col1:

        fraud_filter = st.selectbox(
            "Transaction Class",
            [
                "All",
                "Legitimate",
                "Fraud"
            ]
        )

    with col2:

        channel_filter = st.multiselect(
            "Transaction Channel",
            options=data["Channel"].unique().tolist(),
            default=data["Channel"].unique().tolist()
        )

    filtered = data.copy()

    filtered = filtered[
        filtered["Channel"].isin(channel_filter)
    ]

    if fraud_filter == "Fraud":

        filtered = filtered[
            filtered["Fraud"] == 1
        ]

    elif fraud_filter == "Legitimate":

        filtered = filtered[
            filtered["Fraud"] == 0
        ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Filtered Transactions",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Fraud Transactions",
        f"{filtered['Fraud'].sum():,}"
    )

    c3.metric(
        "Filtered Fraud Rate",
        f"{filtered['Fraud'].mean()*100:.2f}%"
        if len(filtered) > 0 else "N/A"
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        height=400
    )

    st.download_button(
        "⬇️ Download Filtered Dataset",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="fraud_transactions.csv",
        mime="text/csv"
    )

    st.divider()

    # --------------------------------------------------------
    # Correlation heatmap
    # --------------------------------------------------------

    numeric_data = data[
        FEATURES + ["Fraud"]
    ]

    correlation = numeric_data.corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Feature Correlation Heatmap"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Treemap
    # --------------------------------------------------------

    fig = px.treemap(
        data,
        path=["Channel", "Fraud_Label"],
        values="Amount",
        title="Transaction Amount by Channel and Class"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Sunburst
    # --------------------------------------------------------

    fig = px.sunburst(
        data,
        path=["Location", "Channel", "Fraud_Label"],
        values="Amount",
        title="Transaction Hierarchy"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Fraud rate by transaction amount
    # --------------------------------------------------------

    amount_bins = pd.qcut(
        data["Amount"],
        q=10,
        duplicates="drop"
    )

    amount_analysis = (
        data.groupby(amount_bins, observed=True)["Fraud"]
        .mean()
        .reset_index()
    )

    amount_analysis.columns = [
        "Amount_Bin",
        "Fraud_Rate"
    ]

    amount_analysis["Amount_Bin"] = (
        amount_analysis["Amount_Bin"].astype(str)
    )

    amount_analysis["Fraud_Rate"] *= 100

    fig = px.line(
        amount_analysis,
        x="Amount_Bin",
        y="Fraud_Rate",
        markers=True,
        title="Fraud Rate Across Transaction Amount Quantiles"
    )

    fig.update_layout(
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Distance box plot
    # --------------------------------------------------------

    fig = px.box(
        data,
        x="Fraud_Label",
        y="Location_Distance_km",
        color="Fraud_Label",
        title="Location Distance: Fraud vs Legitimate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Velocity box plot
    # --------------------------------------------------------

    fig = px.box(
        data,
        x="Fraud_Label",
        y="Transaction_Velocity",
        color="Fraud_Label",
        title="Transaction Velocity: Fraud vs Legitimate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ============================================================
# 4. MODEL EVALUATION
# ============================================================

elif page == "🤖 Model Evaluation":

    st.header("🤖 Machine Learning Model Evaluation")

    st.write(
        "Evaluate the Random Forest classifier using several "
        "performance metrics."
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    evaluation_predictions = (
        probabilities >= threshold
    ).astype(int)

    eval_accuracy = accuracy_score(
        y_test,
        evaluation_predictions
    )

    eval_precision = precision_score(
        y_test,
        evaluation_predictions,
        zero_division=0
    )

    eval_recall = recall_score(
        y_test,
        evaluation_predictions,
        zero_division=0
    )

    eval_f1 = f1_score(
        y_test,
        evaluation_predictions,
        zero_division=0
    )

    eval_roc_auc = roc_auc_score(
        y_test,
        probabilities
    )

    eval_pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{eval_accuracy:.3f}"
    )

    c2.metric(
        "Precision",
        f"{eval_precision:.3f}"
    )

    c3.metric(
        "Recall",
        f"{eval_recall:.3f}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "F1-Score",
        f"{eval_f1:.3f}"
    )

    c2.metric(
        "ROC-AUC",
        f"{eval_roc_auc:.3f}"
    )

    c3.metric(
        "PR-AUC",
        f"{eval_pr_auc:.3f}"
    )

    st.divider()

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        evaluation_predictions,
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Legitimate", "Fraud"],
        y=["Legitimate", "Fraud"],
        labels={
            "x": "Predicted",
            "y": "Actual",
            "color": "Count"
        },
        title="Confusion Matrix"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    tn, fp, fn, tp = cm.ravel()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "True Negatives",
        f"{tn:,}"
    )

    c2.metric(
        "False Positives",
        f"{fp:,}"
    )

    c3.metric(
        "False Negatives",
        f"{fn:,}"
    )

    c4.metric(
        "True Positives",
        f"{tp:,}"
    )

    # --------------------------------------------------------
    # ROC curve
    # --------------------------------------------------------

    fpr, tpr, roc_thresholds = roc_curve(
        y_test,
        probabilities
    )

    roc_df = pd.DataFrame({
        "False Positive Rate": fpr,
        "True Positive Rate": tpr
    })

    fig = px.area(
        roc_df,
        x="False Positive Rate",
        y="True Positive Rate",
        title=f"ROC Curve | AUC = {eval_roc_auc:.3f}"
    )

    fig.add_shape(
        type="line",
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line=dict(dash="dash")
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Precision Recall curve
    # --------------------------------------------------------

    precision_curve, recall_curve, pr_thresholds = (
        precision_recall_curve(
            y_test,
            probabilities
        )
    )

    pr_df = pd.DataFrame({
        "Recall": recall_curve,
        "Precision": precision_curve
    })

    fig = px.area(
        pr_df,
        x="Recall",
        y="Precision",
        title=f"Precision-Recall Curve | AP = {eval_pr_auc:.3f}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Random Forest Feature Importance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        importance,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Feature Importance",
        importance.to_csv(index=False).encode("utf-8"),
        "feature_importance.csv",
        "text/csv"
    )

    # --------------------------------------------------------
    # Download evaluation report
    # --------------------------------------------------------

    report = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "ROC-AUC",
            "PR-AUC",
            "Threshold",
            "True Positives",
            "True Negatives",
            "False Positives",
            "False Negatives"
        ],
        "Value": [
            eval_accuracy,
            eval_precision,
            eval_recall,
            eval_f1,
            eval_roc_auc,
            eval_pr_auc,
            threshold,
            tp,
            tn,
            fp,
            fn
        ]
    })

    st.download_button(
        "⬇️ Download Model Evaluation Report",
        report.to_csv(index=False).encode("utf-8"),
        "model_evaluation_report.csv",
        "text/csv"
    )


# ============================================================
# 5. THRESHOLD LAB
# ============================================================

elif page == "⚖️ Threshold Lab":

    st.header("⚖️ Classification Threshold Laboratory")

    st.write(
        "Examine how the classification threshold affects "
        "precision, recall, F1-score, accuracy, and business costs."
    )

    threshold_values = np.linspace(
        0.01,
        0.99,
        60
    )

    threshold_rows = []

    for t in threshold_values:

        pred_t = (
            probabilities >= t
        ).astype(int)

        threshold_rows.append({
            "Threshold": t,
            "Precision": precision_score(
                y_test,
                pred_t,
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                pred_t,
                zero_division=0
            ),
            "F1": f1_score(
                y_test,
                pred_t,
                zero_division=0
            ),
            "Accuracy": accuracy_score(
                y_test,
                pred_t
            )
        })

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    # --------------------------------------------------------
    # Metric curves
    # --------------------------------------------------------

    fig = px.line(
        threshold_df,
        x="Threshold",
        y=[
            "Precision",
            "Recall",
            "F1",
            "Accuracy"
        ],
        title="Performance Metrics vs Classification Threshold"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # False positives and false negatives
    # --------------------------------------------------------

    error_rows = []

    for t in threshold_values:

        pred_t = (
            probabilities >= t
        ).astype(int)

        tn_t, fp_t, fn_t, tp_t = (
            confusion_matrix(
                y_test,
                pred_t,
                labels=[0, 1]
            ).ravel()
        )

        error_rows.append({
            "Threshold": t,
            "False Positives": fp_t,
            "False Negatives": fn_t,
            "True Positives": tp_t,
            "True Negatives": tn_t
        })

    error_df = pd.DataFrame(
        error_rows
    )

    fig = px.line(
        error_df,
        x="Threshold",
        y=[
            "False Positives",
            "False Negatives"
        ],
        title="False Positives vs False Negatives"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Business cost model
    # --------------------------------------------------------

    st.subheader("💰 Business Cost Simulation")

    col1, col2 = st.columns(2)

    with col1:

        fraud_cost = st.number_input(
            "Cost of Missed Fraud (₹)",
            min_value=0,
            value=10000,
            step=1000
        )

    with col2:

        false_alarm_cost = st.number_input(
            "Cost of False Positive (₹)",
            min_value=0,
            value=300,
            step=100
        )

    cost_rows = []

    for t in threshold_values:

        pred_t = (
            probabilities >= t
        ).astype(int)

        tn_t, fp_t, fn_t, tp_t = (
            confusion_matrix(
                y_test,
                pred_t,
                labels=[0, 1]
            ).ravel()
        )

        total_cost = (
            fn_t * fraud_cost
            + fp_t * false_alarm_cost
        )

        cost_rows.append({
            "Threshold": t,
            "False Positives": fp_t,
            "False Negatives": fn_t,
            "Estimated Cost": total_cost,
            "True Positives": tp_t,
            "True Negatives": tn_t
        })

    cost_df = pd.DataFrame(
        cost_rows
    )

    best_row = cost_df.loc[
        cost_df["Estimated Cost"].idxmin()
    ]

    c1, c2 = st.columns(2)

    c1.metric(
        "Cost-Minimizing Threshold",
        f"{best_row['Threshold']:.3f}"
    )

    c2.metric(
        "Estimated Minimum Cost",
        f"₹{best_row['Estimated Cost']:,.0f}"
    )

    fig = px.line(
        cost_df,
        x="Threshold",
        y="Estimated Cost",
        markers=True,
        title="Estimated Cost vs Classification Threshold"
    )

    fig.add_vline(
        x=best_row["Threshold"],
        line_dash="dash"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        cost_df,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Threshold Analysis",
        cost_df.to_csv(index=False).encode("utf-8"),
        "threshold_analysis.csv",
        "text/csv"
    )


# ============================================================
# 6. EXPLAINABLE AI
# ============================================================

elif page == "🔍 Explainable AI":

    st.header("🔍 Explainable AI and Anomaly Detection")

    st.subheader("Global Feature Importance")

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    # --------------------------------------------------------
    # Bar chart
    # --------------------------------------------------------

    fig = px.bar(
        importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Pie chart
    # --------------------------------------------------------

    fig = px.pie(
        importance,
        names="Feature",
        values="Importance",
        hole=0.4,
        title="Feature Importance Share"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Radar chart
    # --------------------------------------------------------

    radar_data = importance.head(8)

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=radar_data["Importance"],
            theta=radar_data["Feature"],
            fill="toself",
            name="Feature Importance"
        )
    )

    fig.update_layout(
        title="Feature Importance Radar Chart",
        polar={
            "radialaxis": {
                "visible": True
            }
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Global feature importance describes how features contribute "
        "to the Random Forest model overall. It does not explain "
        "the causal reason for an individual prediction."
    )

    st.divider()

    # --------------------------------------------------------
    # Isolation Forest
    # --------------------------------------------------------

    st.subheader("🚨 Isolation Forest Anomaly Detection")

    st.write(
        "Isolation Forest identifies unusual observations based on "
        "their feature patterns. An anomaly is not necessarily fraud."
    )

    sample_size = min(
        3000,
        len(data)
    )

    sample = data.sample(
        sample_size,
        random_state=int(random_seed)
    ).copy()

    anomaly_model_demo = IsolationForest(
        n_estimators=150,
        contamination=max(
            0.005,
            min(fraud_rate / 100, 0.10)
        ),
        random_state=int(random_seed),
        n_jobs=-1
    )

    anomaly_model_demo.fit(
        sample[FEATURES]
    )

    sample["Anomaly_Prediction"] = (
        anomaly_model_demo.predict(
            sample[FEATURES]
        )
    )

    sample["Anomaly"] = (
        sample["Anomaly_Prediction"] == -1
    )

    sample["Anomaly_Score"] = (
        -anomaly_model_demo.score_samples(
            sample[FEATURES]
        )
    )

    # --------------------------------------------------------
    # Scatter plot
    # --------------------------------------------------------

    fig = px.scatter(
        sample,
        x="Amount",
        y="Anomaly_Score",
        color="Fraud_Label",
        symbol="Anomaly",
        hover_data=[
            "Hour",
            "Location",
            "Channel",
            "Transaction_Velocity"
        ],
        title="Transaction Anomaly Scores"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # --------------------------------------------------------
    # Anomaly metrics
    # --------------------------------------------------------

    detected_anomalies = int(
        sample["Anomaly"].sum()
    )

    actual_fraud = int(
        sample["Fraud"].sum()
    )

    fraud_captured = int(
        (
            (sample["Fraud"] == 1)
            & (sample["Anomaly"])
        ).sum()
    )

    legitimate_anomalies = int(
        (
            (sample["Fraud"] == 0)
            & (sample["Anomaly"])
        ).sum()
    )

    anomaly_precision = (
        fraud_captured / detected_anomalies
        if detected_anomalies > 0 else 0
    )

    anomaly_recall = (
        fraud_captured / actual_fraud
        if actual_fraud > 0 else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Detected Anomalies",
        f"{detected_anomalies:,}"
    )

    c2.metric(
        "Fraud Captured",
        f"{fraud_captured:,}"
    )

    c3.metric(
        "Anomaly Precision",
        f"{anomaly_precision*100:.2f}%"
    )

    c4.metric(
        "Fraud Recall",
        f"{anomaly_recall*100:.2f}%"
    )

    anomaly_summary = pd.DataFrame({
        "Metric": [
            "Sample Transactions",
            "Actual Fraud",
            "Detected Anomalies",
            "Fraud Captured",
            "Legitimate Transactions Flagged",
            "Anomaly Precision",
            "Fraud Recall"
        ],
        "Value": [
            len(sample),
            actual_fraud,
            detected_anomalies,
            fraud_captured,
            legitimate_anomalies,
            f"{anomaly_precision*100:.2f}%",
            f"{anomaly_recall*100:.2f}%"
        ]
    })

    st.dataframe(
        anomaly_summary,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Anomaly Analysis",
        sample.to_csv(index=False).encode("utf-8"),
        "anomaly_analysis.csv",
        "text/csv"
    )


# ============================================================
# 7. LEARNING CENTER
# ============================================================

elif page == "🎓 Learning Center":

    st.header("🎓 AI Fraud Detection Learning Center")

    st.markdown(
        """
        ## 1. Classification

        Classification is a supervised machine-learning problem.

        The model predicts a category:

        - **0:** Legitimate transaction
        - **1:** Fraudulent transaction

        The Random Forest algorithm learns from synthetic transaction
        data and uses the learned patterns to predict fraud probability.

        ---

        ## 2. Class Imbalance

        Fraudulent transactions are generally much less frequent
        than legitimate transactions.

        For example:

        - Legitimate transactions: 99%
        - Fraud transactions: 1%

        A model predicting every transaction as legitimate could
        achieve 99% accuracy while detecting absolutely no fraud.

        ---

        ## 3. Accuracy

        Accuracy measures the proportion of predictions that are correct.

        \\\\[
        Accuracy = \\\\frac{TP+TN}{TP+TN+FP+FN}
        \\\\]

        Accuracy alone can be misleading for imbalanced datasets.

        ---

        ## 4. Precision

        Precision answers:

        **Among transactions flagged as fraud, how many were actually fraud?**

        \\\\[
        Precision = \\\\frac{TP}{TP+FP}
        \\\\]

        Higher precision means fewer legitimate transactions are
        incorrectly flagged.

        ---

        ## 5. Recall

        Recall answers:

        **Among all fraudulent transactions, how many did the model detect?**

        \\\\[
        Recall = \\\\frac{TP}{TP+FN}
        \\\\]

        High recall means fewer fraudulent transactions go undetected.

        ---

        ## 6. F1-Score

        The F1-score is the harmonic mean of precision and recall.

        \\\\[
        F1 = 2 \\\\frac{Precision \\\\times Recall}
        {Precision + Recall}
        \\\\]

        It balances precision and recall.

        ---

        ## 7. False Positive

        A legitimate transaction incorrectly classified as fraud.

        Possible consequences:

        - Transaction declined
        - Customer inconvenience
        - Additional authentication
        - Customer dissatisfaction
        - Increased operational costs

        ---

        ## 8. False Negative

        A fraudulent transaction classified as legitimate.

        Possible consequences:

        - Financial losses
        - Fraud claims
        - Reputational damage
        - Regulatory concerns

        ---

        ## 9. Anomaly Detection

        Isolation Forest identifies observations that appear unusual
        relative to other transactions.

        It does not require fraud labels during training.

        However:

        **An unusual transaction is not necessarily a fraudulent transaction.**

        ---

        ## 10. Classification Threshold

        The threshold determines when a transaction is classified
        as fraud.

        Lower threshold:

        - Usually increases recall
        - Usually increases false positives
        - May detect more fraud

        Higher threshold:

        - Usually increases precision
        - May reduce false positives
        - May miss more fraud

        ---

        ## 11. ROC-AUC

        ROC-AUC evaluates the model's ability to rank fraud and
        legitimate transactions across different thresholds.

        ---

        ## 12. PR-AUC

        Precision-Recall AUC focuses on the precision-recall
        relationship.

        It is often particularly informative for highly
        imbalanced classification problems.

        ---

        ## 13. Explainable AI

        Feature importance helps identify which features contribute
        most to the model's predictions overall.

        It does not necessarily establish causality or explain
        an individual prediction.

        ---

        ## 14. Model Limitations

        This application is an educational simulation.

        Real fraud detection systems require:

        - Real-world representative datasets
        - Rigorous validation
        - Model calibration
        - Fraud pattern monitoring
        - Concept drift detection
        - Privacy and data security
        - Fairness assessment
        - Human oversight
        - Appropriate regulatory compliance
        """
    )

    st.divider()

    st.subheader("🧠 Classroom Experiments")

    st.markdown(
        """
        1. Set fraud prevalence to 1%.
        2. Examine accuracy and recall.
        3. Increase the classification threshold.
        4. Observe false positives and false negatives.
        5. Reduce the threshold.
        6. Compare ROC-AUC and PR-AUC.
        7. Modify the transaction amount.
        8. Change the transaction hour.
        9. Switch from unknown device to known device.
        10. Increase transaction velocity.
        11. Compare Random Forest with Isolation Forest.
        12. Change the costs of false positives and false negatives.
        13. Identify the threshold with minimum estimated cost.
        14. Discuss why an anomaly is not always fraud.
        """
    )

# ============================================================
# SIDEBAR FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.markdown(
    """
    ### 🛡️ AI Fraud Detection Lab

    **Educational simulation**

    All transactions are synthetically generated.

    No real customer or banking information is used.

    This application is not designed for actual financial
    decision-making or real-time fraud prevention.
    """
)
