import streamlit as st
import pandas as pd
import plotly.express as px
from databricks import sql

# -------------------------
# Streamlit Page Config
# -------------------------
st.set_page_config(
    page_title="IoT Sensor Anomaly Dashboard",
    layout="wide"
)

# -------------------------
# Read Databricks credentials from text files
# -------------------------

with open("ServerHostName.txt", "r") as f:
    DATABRICKS_HOST = f.read().strip()

with open("HTTPPath.txt", "r") as f:
    DATABRICKS_HTTP_PATH = f.read().strip()

with open("Token.txt", "r") as f:
    DATABRICKS_TOKEN = f.read().strip()

# -------------------------
# Databricks SQL Connection
# -------------------------

conn = sql.connect(
    server_hostname=DATABRICKS_HOST,
    http_path=DATABRICKS_HTTP_PATH,
    access_token=DATABRICKS_TOKEN
)

# -------------------------
# Load IoT Anomaly Data
# -------------------------

@st.cache_data(ttl=300)
def load_data():
    query = """
        SELECT *
        FROM sensor_anomalies
        ORDER BY timestamp
    """
    df = pd.read_sql(query, conn)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)
    return df

df = load_data()

# -------------------------
# Sidebar Controls
# -------------------------

st.sidebar.title("⚙️ Controls")

severity_filter = st.sidebar.multiselect(
    "Severity Level",
    options=["low", "medium", "high"],
    default=["low", "medium", "high"]
)

df = df[df["severity"].isin(severity_filter)]

# -------------------------
# Main Dashboard Title
# -------------------------

st.title("📡 IoT Sensor Anomaly Dashboard")
st.write("Cloud-powered **Hybrid Anomaly Detection** using Databricks SQL")

# -------------------------
# Sensor Time-Series Chart
# -------------------------

fig = px.line(
    df,
    x=df.index,
    y="value",
    title="Sensor Readings with Detected Anomalies",
    labels={"value": "Sensor Value", "timestamp": "Time"}
)

anomalies = df[df["final_anomaly"] == True]

fig.add_scatter(
    x=anomalies.index,
    y=anomalies["value"],
    mode="markers",
    name="Anomaly",
    marker=dict(size=10, symbol="x")
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------
# Root Cause Analysis Table
# -------------------------

st.subheader("🧠 Root Cause Analysis")

st.dataframe(
    anomalies[["value", "hybrid_score", "severity", "rca"]].head(50),
    use_container_width=True
)

# -------------------------
# Summary Metrics
# -------------------------

st.subheader("📊 Summary")

col1, col2, col3 = st.columns(3)

col1.metric("Total Anomalies", len(anomalies))

col2.metric(
    "High Severity",
    len(anomalies[anomalies["severity"] == "high"])
)

col3.metric(
    "Most Common RCA",
    anomalies["rca"].mode()[0] if not anomalies.empty else "--"
)
