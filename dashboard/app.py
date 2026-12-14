
# Import the required Python libraries
import streamlit as st
import pandas as pd
from pathlib import Path

# Find the main project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_DIR / "reports"

# Configure the dashboard page
st.set_page_config(
    page_title="AI-Based Intrusion Detection System",
    page_icon="🛡️",
    layout="wide"
)

# Dashboard heading
st.title("🛡️ AI-Based Intrusion Detection System")
st.subheader("Network Traffic Anomaly Detection Dashboard")

st.write(
    "This dashboard presents the evaluation results of "
    "Random Forest, Isolation Forest, and Hybrid models "
    "using the NSL-KDD dataset."
)

st.info(
    "This is an offline benchmark evaluation dashboard. "
    "It does not monitor live network traffic."
)

# Display overall project metrics
st.header("📊 Hybrid Model Performance")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", "82.72%")
col2.metric("Precision", "95.46%")
col3.metric("Recall", "73.12%")
col4.metric("F1-Score", "82.81%")

# Display model comparison
st.header("📈 Model Performance Comparison")

comparison_file = REPORTS_DIR / "model_performance_comparison.csv"

if comparison_file.exists():
    comparison_df = pd.read_csv(comparison_file)

    st.write("Complete model comparison results:")
    st.dataframe(comparison_df, use_container_width=True)

else:
    st.warning("Model comparison CSV file was not found.")

# Display generated graphs
st.header("📉 Performance Graphs")

graph_files = [
    ("Model Accuracy Comparison", "model_accuracy_comparison.png"),
    ("Attack Recall Comparison", "attack_recall_comparison.png"),
    ("Missed Attacks Comparison", "missed_attacks_comparison.png"),
    ("Feature Importance", "feature_importance.png")
]

for graph_title, graph_name in graph_files:
    graph_path = REPORTS_DIR / graph_name

    if graph_path.exists():
        st.subheader(graph_title)
        st.image(str(graph_path), use_container_width=True)
    else:
        st.warning(f"Graph not found: {graph_name}")

# Display unseen attack results
st.header("🔍 Unseen Attack Detection")

st.metric("Total Unseen Attack Records", "3,750")
st.metric("Detected Attacks", "2,338")
st.metric("Missed Attacks", "1,412")
st.metric("Detection Rate", "62.35%")

unseen_file = REPORTS_DIR / "hybrid_unseen_attack_results.csv"

if unseen_file.exists():
    unseen_df = pd.read_csv(unseen_file)
    st.write("Unseen attack evaluation details:")
    st.dataframe(unseen_df, use_container_width=True)

# Display the evaluation report
st.header("📄 Complete Evaluation Report")

report_file = REPORTS_DIR / "evaluation_report.md"

if report_file.exists():
    report_text = report_file.read_text(encoding="utf-8")
    st.markdown(report_text)
else:
    st.warning("Evaluation report was not found.")

# Footer
st.divider()
st.caption(
    "AI-Based Intrusion Detection System | "
    "Python | Scikit-learn | Streamlit | NSL-KDD"
)
