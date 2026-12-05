import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Car Fault Diagnosis", page_icon="🚗", layout="wide")

NUMERIC_COLUMNS = ["temperature", "pressure", "engine_speed",
                   "rpm", "acceleration", "brake_force"]
DBN_VARIABLES = ["TemperatureState", "PressureState", "RPMState", "FaultStatus"]
MAX_GAP_MINUTES = 30


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_data(file):
    df = pd.read_csv(file)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["sensor_reading_num"] = pd.to_numeric(df["sensor_reading"], errors="coerce")
    for c in ["temperature", "pressure", "rpm"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def any_component_fault(labels):
    return "Fault" if (labels == "Fault").any() else "NoFault"


@st.cache_data(show_spinner=False)
def build_vehicle_time(df):
    vt = (
        df.groupby(["vehicle_id", "timestamp"], as_index=False)
          .agg(Temperature=("temperature", "median"),
               Pressure=("pressure", "median"),
               RPM=("rpm", "median"),
               FaultStatus=("component_label", any_component_fault),
               ComponentRecords=("component_label", "size"))
          .sort_values(["vehicle_id", "timestamp"])
          .reset_index(drop=True)
    )
    for src, dst in [("Temperature", "TemperatureState"),
                     ("Pressure", "PressureState"),
                     ("RPM", "RPMState")]:
        vt[dst] = pd.qcut(vt[src].rank(method="first"), q=3,
                          labels=["Low", "Medium", "High"]).astype(str)
    return vt


@st.cache_data(show_spinner=False)
def build_transitions(vt):
    rows = []
    for vid, g in vt.groupby("vehicle_id"):
        g = g.sort_values("timestamp").reset_index(drop=True)
        for i in range(len(g) - 1):
            cur, nxt = g.iloc[i], g.iloc[i + 1]
            gap = (nxt["timestamp"] - cur["timestamp"]).total_seconds() / 60
            if 0 < gap <= MAX_GAP_MINUTES:
                row = {}
                for v in DBN_VARIABLES:
                    row[(v, 0)] = cur[v]
                    row[(v, 1)] = nxt[v]
                rows.append(row)
    data = pd.DataFrame(rows)
    data = data[[(v, t) for t in [0, 1] for v in DBN_VARIABLES]]
    return data


@st.cache_resource(show_spinner=False)
def train_dbn(dbn_data):
    from pgmpy.models import DynamicBayesianNetwork as DBN
    edges = [
        (("TemperatureState", 0), ("FaultStatus", 0)),
        (("PressureState", 0), ("FaultStatus", 0)),
        (("RPMState", 0), ("FaultStatus", 0)),
        (("TemperatureState", 0), ("TemperatureState", 1)),
        (("PressureState", 0), ("PressureState", 1)),
        (("RPMState", 0), ("RPMState", 1)),
        (("FaultStatus", 0), ("FaultStatus", 1)),
        (("TemperatureState", 0), ("FaultStatus", 1)),
        (("PressureState", 0), ("FaultStatus", 1)),
        (("RPMState", 0), ("FaultStatus", 1)),
    ]
    model = DBN(edges)
    model.fit(dbn_data, estimator="MLE")
    return model, model.get_constant_bn()


@st.cache_resource(show_spinner=False)
def train_tree(df):
    features = ["sensor_type", "sensor_reading_num", "temperature", "pressure",
                "engine_speed", "rpm", "acceleration", "brake_force"]
    num = [f for f in features if f != "sensor_type"]
    X, y = df[features].copy(), df["component_label"].copy()
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OneHotEncoder(handle_unknown="ignore"))]),
         ["sensor_type"]),
    ])
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline([("pre", pre),
                      ("clf", DecisionTreeClassifier(
                          max_depth=3, random_state=42, class_weight="balanced"))])
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return model, yte, pred, len(Xtr), len(Xte)


# ---------------------------------------------------------------- UI
st.title("🚗 Car Fault Diagnosis using Dynamic Bayesian Network")
st.caption("Vehicle telemetry analysis, Decision Tree baseline and DBN-based next-step fault prediction")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload data.csv (optional)", type="csv")

source = uploaded if uploaded is not None else ("data.csv" if os.path.exists("data.csv") else None)
if source is None:
    st.warning("data.csv kidaikkala. Sidebar la upload pannunga, illa GitHub repo la data.csv add pannunga.")
    st.stop()

df = load_data(source)
vt = build_vehicle_time(df)
dbn_data = build_transitions(vt)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Data", "📊 EDA", "🌳 Decision Tree", "🔗 DBN", "🔮 Predict"])

# ---- Data
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Vehicles", df["vehicle_id"].nunique())
    st.subheader("Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.subheader("Missing values")
    st.dataframe(df.isnull().sum().rename("missing"), use_container_width=True)
    st.subheader("Target distribution")
    st.write(df["component_label"].value_counts())
    st.subheader("Vehicle-wise labels")
    st.dataframe(pd.crosstab(df["vehicle_id"], df["component_label"]))

# ---- EDA
with tab2:
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="component_label", ax=ax)
        ax.set_title("Fault vs NoFault Record Count")
        st.pyplot(fig)
    with col2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="vehicle_id", hue="component_label", ax=ax)
        ax.set_title("Fault Labels by Vehicle")
        st.pyplot(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    df["sensor_type"].value_counts().head(15).sort_values().plot(kind="barh", ax=ax)
    ax.set_title("Top 15 Sensor Types")
    st.pyplot(fig)

    cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    fig = plt.figure(figsize=(12, 7))
    for i, c in enumerate(cols, 1):
        ax = fig.add_subplot(2, 3, i)
        pd.to_numeric(df[c], errors="coerce").hist(ax=ax, bins=12)
        ax.set_title(c)
    fig.suptitle("Vehicle Telemetry Feature Distributions")
    fig.tight_layout()
    st.pyplot(fig)

# ---- Decision Tree
with tab3:
    model, yte, pred, ntr, nte = train_tree(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Training records", ntr)
    c2.metric("Testing records", nte)
    c3.metric("Accuracy", f"{accuracy_score(yte, pred) * 100:.2f}%")
    st.subheader("Classification report")
    st.dataframe(pd.DataFrame(classification_report(yte, pred, output_dict=True)).T)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        yte, pred, display_labels=model.classes_, cmap="Blues", ax=ax)
    ax.set_title("Decision Tree Confusion Matrix")
    st.pyplot(fig)
    st.info("Note: idhu random row split. Unseen vehicle evaluation illa. "
            "Dataset la ella Fault records um oru vehicle ku mattum dhaan.")

# ---- DBN
with tab4:
    st.write("**Vehicle-time dataset**", vt.shape)
    st.dataframe(vt.head(15), use_container_width=True)
    st.write("Valid consecutive transitions:", len(dbn_data))
    if len(dbn_data) == 0:
        st.error("Transitions illa. MAX_GAP_MINUTES check pannunga.")
        st.stop()

    try:
        dbn_model, two_slice_bn = train_dbn(dbn_data)
        st.success(f"DBN trained. Two-slice network valid: {two_slice_bn.check_model()}")

        fig, ax = plt.subplots(figsize=(11, 7))
        pos = nx.circular_layout(two_slice_bn)
        nx.draw_networkx(two_slice_bn, pos, ax=ax, node_size=2600,
                         font_size=8, arrows=True, arrowsize=18)
        ax.set_title("Two-Slice Dynamic Bayesian Network")
        ax.axis("off")
        st.pyplot(fig)

        with st.expander("Conditional Probability Distributions"):
            for cpd in dbn_model.get_cpds():
                st.text(str(cpd))
    except Exception as e:
        st.error(f"DBN training error: {e}")

# ---- Predict
with tab5:
    st.subheader("Next-step fault probability")
    try:
        _, two_slice_bn = train_dbn(dbn_data)
        from pgmpy.inference import VariableElimination
        infer = VariableElimination(two_slice_bn)

        mode = st.radio("Evidence", ["Current fault status only", "Fault status + sensor states"],
                        horizontal=True)
        status = st.selectbox("Current FaultStatus", ["NoFault", "Fault"])
        evidence = {"FaultStatus_0": status}
        if mode == "Fault status + sensor states":
            c1, c2, c3 = st.columns(3)
            evidence["TemperatureState_0"] = c1.selectbox("Temperature", ["Low", "Medium", "High"])
            evidence["PressureState_0"] = c2.selectbox("Pressure", ["Low", "Medium", "High"])
            evidence["RPMState_0"] = c3.selectbox("RPM", ["Low", "Medium", "High"])

        if st.button("Predict"):
            res = infer.query(variables=["FaultStatus_1"], evidence=evidence, show_progress=False)
            states = res.state_names["FaultStatus_1"]
            out = pd.DataFrame({"FaultStatus_1": states, "Probability": res.values})
            st.dataframe(out, use_container_width=True)
            st.bar_chart(out.set_index("FaultStatus_1"))
    except Exception as e:
        st.error(f"Prediction error: {e}. Indha combination training data la illaama irukkalaam, vera values try pannunga.")
