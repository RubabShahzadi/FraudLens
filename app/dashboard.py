
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

st.set_page_config(
    page_title="FraudLens | Research Analytics",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    .stApp {
        background:
            radial-gradient(circle at 85% 0%, #211b42 0%, transparent 30%),
            #0b1020;
        color: #e8eaf3;
        font-family: 'DM Sans', sans-serif;
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stSidebar"] {
        display: none;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #f4f2ff !important;
    }

    p {
        color: #c0c7d9;
    }

    /* Brand */

    .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 29px;
        font-weight: 700;
        color: white;
        line-height: 1.2;
    }

    .brand-subtitle {
        color: #9ba5bd;
        font-size: 10px;
        letter-spacing: 2px;
        font-weight: 600;
    }

    .status-pill {
        background: #302754;
        border: 1px solid #514079;
        color: #c4b5fd;
        padding: 8px 13px;
        border-radius: 20px;
        font-size: 11px;
        font-weight: 700;
        text-align: center;
    }

    /* Hero */

    .hero {
        background: linear-gradient(120deg, #191c36, #252044);
        border: 1px solid #343052;
        border-radius: 18px;
        padding: 25px 28px;
        margin: 12px 0 25px 0;
    }

    .hero-label {
        color: #b6a5ff;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        color: white;
        font-size: 34px;
        font-weight: 700;
        margin: 8px 0;
    }

    .hero-description {
        color: #b9bfd2;
        font-size: 14px;
        line-height: 1.8;
        max-width: 850px;
    }

    /* KPI cards */

    .metric-card {
        background: linear-gradient(145deg, #171f35, #17182e);
        border: 1px solid #303957;
        border-radius: 15px;
        padding: 18px;
        min-height: 112px;
    }

    .metric-label {
        color: #a6aec5;
        font-size: 12px;
        font-weight: 600;
        margin-bottom: 9px;
    }

    .metric-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 29px;
        font-weight: 700;
        color: #f5f3ff;
    }

    .metric-caption {
        color: #a78bfa;
        font-size: 11px;
        margin-top: 5px;
    }

    /* Panels */

    .info-panel {
        background: #151d31;
        border: 1px solid #2c3652;
        padding: 20px;
        border-radius: 14px;
        line-height: 1.8;
    }

    .section-note {
        color: #9ba5bd;
        font-size: 13px;
    }

    /* Navigation */

    div[role="radiogroup"] {
        gap: 8px;
        flex-wrap: wrap;
    }

    div[role="radiogroup"] label {
        background: #151d31;
        border: 1px solid #303957;
        border-radius: 10px;
        padding: 9px 15px;
        color: #b9bfd2;
    }

    div[role="radiogroup"] label:hover {
        border-color: #a78bfa;
        color: white;
    }

    div[role="radiogroup"] label[data-checked="true"] {
        background: #302754;
        border-color: #8b75d7;
        color: white;
    }

    div[role="radiogroup"] label > div:first-child {
        display: none;
    }

    /* Streamlit widgets */

    div[data-testid="stMetric"] {
        background: #171f35;
        border: 1px solid #303957;
        border-radius: 14px;
        padding: 15px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a6aec5;
    }

    div[data-testid="stMetricValue"] {
        color: #f4f2ff;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #303957;
        border-radius: 12px;
        overflow: hidden;
    }

    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        background: #151d31;
        border-color: #303957;
        color: white;
    }

    .stDownloadButton button {
        background: #49366e;
        border: 1px solid #7155a8;
        color: white;
        border-radius: 9px;
        font-weight: 600;
    }

    .stDownloadButton button:hover {
        background: #60468e;
        border-color: #a78bfa;
        color: white;
    }

    hr {
        border-color: #29324a;
    }

    .footer {
        text-align: center;
        color: #8792ac;
        font-size: 12px;
        padding: 20px 5px;
        line-height: 1.9;
    }

    .footer strong {
        color: #c4b5fd;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# LOAD REPORTS
# ============================================================

@st.cache_data
def load_report(filename):
    path = REPORTS / filename

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


baseline = load_report("baseline_results.csv")
feature_stats = load_report("feature_statistics.csv")
graph_results = load_report("graph_experiment_results.csv")
relation_results = load_report("relation_ablation_results.csv")
robustness = load_report("robustness_seed_results.csv")
leakage_results = load_report("leakage_aware_seed_results.csv")
error_predictions = load_report("error_analysis_predictions.csv")
error_summary = load_report("error_analysis_summary.csv")
confusion_data = load_report("error_analysis_confusion_matrices.csv")


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def metric_card(label, value, caption=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, description=None):
    st.subheader(title)

    if description:
        st.caption(description)


def dark_chart(fig, height=370):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color="#cbd2e5",
        ),
        margin=dict(l=25, r=25, t=45, b=25),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            borderwidth=0,
        ),
    )

    return fig


def show_missing_report(filename):
    st.warning(f"Report not found: reports/{filename}")


# ============================================================
# TOP BRAND HEADER
# ============================================================

header_left, header_right = st.columns([5, 1.5])

with header_left:
    st.markdown("🔎")
    st.markdown(
        '<div class="brand-name">FraudLens</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="brand-subtitle">RESEARCH & ANALYTICS PLATFORM</div>',
        unsafe_allow_html=True,
    )

with header_right:
    st.markdown(
        '<div class="status-pill">● RESEARCH PROTOTYPE</div>',
        unsafe_allow_html=True,
    )

st.divider()


# ============================================================
# HORIZONTAL NAVIGATION
# ============================================================

page = st.radio(
    "Navigation",
    [
        "Overview",
        "Dataset Explorer",
        "Model Performance",
        "Graph Analysis",
        "Error Analysis",
        "Research Findings",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

st.divider()


# ============================================================
# HERO SECTION - NATIVE STREAMLIT CONTENT
# ============================================================

with st.container(border=True):

    st.caption("MACHINE LEARNING RESEARCH · YELPCHI")

    st.markdown(
        """
        # FraudLens Analytics

        Exploring graph-derived review relationship features for
        suspicious online review detection through machine learning,
        experimental evaluation, and error analysis.
        """
    )


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    st.title("Research Overview")

    st.caption(
        "A high-level view of the dataset, experimental setup, "
        "and graph-enhanced model performance."
    )

    cols = st.columns(4)

    with cols[0]:
        metric_card("Review Instances", "45,954", "YelpChi benchmark")

    with cols[1]:
        metric_card("Original Features", "32", "Numerical features")

    with cols[2]:
        metric_card("Graph Relations", "03", "RUR · RTR · RSR")

    with cols[3]:
        metric_card("Combined Features", "140", "32 original + 108 graph")

    st.write("")

    section_heading(
        "Research Performance",
        "Five-seed train-neighbor-only evaluation.",
    )

    cols = st.columns(4)

    with cols[0]:
        metric_card("Original F1", "0.6792")

    with cols[1]:
        metric_card("Combined F1", "0.7376")

    with cols[2]:
        metric_card("Original PR-AUC", "0.7910")

    with cols[3]:
        metric_card("Combined PR-AUC", "0.8554")

    st.write("")

    section_heading("Research Objective")

    with st.container(border=True):

        st.markdown("**Research Question**")

        st.write(
            "Can graph-derived review relationship features improve "
            "suspicious-review detection beyond conventional "
            "feature-based machine learning?"
        )

        st.write("")

        tag_cols = st.columns(4)

        tags = [
            "Machine Learning",
            "Graph Feature Engineering",
            "Robustness Evaluation",
            "Error Analysis",
        ]

        for col, tag in zip(tag_cols, tags):
            with col:
                st.caption(f"✦ {tag}")

    st.write("")

    section_heading("Dataset Label Distribution")

    labels = pd.DataFrame(
        {
            "Label": ["Negative", "Positive"],
            "Count": [39277, 6677],
        }
    )

    fig = px.pie(
        labels,
        names="Label",
        values="Count",
        hole=0.68,
        color="Label",
        color_discrete_map={
            "Negative": "#64748b",
            "Positive": "#a78bfa",
        },
    )

    fig.update_traces(
        textinfo="label+percent",
        textfont_size=13,
    )

    st.plotly_chart(
        dark_chart(fig, 370),
        use_container_width=True,
    )

    st.caption(
        "Positive labels represent benchmark-provided suspicious-review "
        "labels, not independently verified real-world fraud."
    )


# ============================================================
# PAGE 2: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":

    st.title("Dataset Explorer")

    st.caption(
        "Explore dataset composition and descriptive statistics "
        "of the original numerical features."
    )

    cols = st.columns(3)

    with cols[0]:
        metric_card("Total Instances", "45,954")

    with cols[1]:
        metric_card("Negative Labels", "39,277", "85.47%")

    with cols[2]:
        metric_card("Positive Labels", "6,677", "14.53%")

    st.write("")

    section_heading(
        "Original Feature Statistics",
        "Descriptive statistics of the original 32 numerical features.",
    )

    if feature_stats.empty:

        show_missing_report("feature_statistics.csv")

    else:

        stats = feature_stats.copy()
        feature_column = stats.columns[0]

        stats = stats.rename(
            columns={feature_column: "Feature"}
        )

        stats["Feature"] = stats["Feature"].astype(str)

        numeric_columns = [
            col for col in [
                "count", "mean", "std", "min",
                "25%", "50%", "75%", "max",
            ]
            if col in stats.columns
        ]

        st.dataframe(
            stats[["Feature"] + numeric_columns],
            use_container_width=True,
            hide_index=True,
        )

        if "mean" in stats.columns:

            top_features = stats.copy()

            top_features["mean"] = pd.to_numeric(
                top_features["mean"],
                errors="coerce",
            )

            top_features = (
                top_features
                .dropna(subset=["mean"])
                .sort_values("mean", ascending=False)
                .head(12)
            )

            fig = px.bar(
                top_features.sort_values("mean"),
                x="mean",
                y="Feature",
                orientation="h",
                title="Feature Means — Top 12",
                color="mean",
                color_continuous_scale="Purples",
            )

            st.plotly_chart(
                dark_chart(fig, 450),
                use_container_width=True,
            )

    st.write("")

    section_heading("Relationship Networks")

    network_info = pd.DataFrame(
        {
            "Relation": ["RUR", "RTR", "RSR"],
            "Description": [
                "RUR relationship network",
                "RTR relationship network",
                "RSR relationship network",
            ],
        }
    )

    st.dataframe(
        network_info,
        use_container_width=True,
        hide_index=True,
    )

    st.info(
        "The dataset contains numerical features and graph relationships, "
        "but no raw review text. This dashboard does not perform "
        "text classification."
    )


# ============================================================
# PAGE 3: MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")

    st.caption(
        "Compare conventional machine-learning baselines with "
        "graph-enhanced feature configurations."
    )

    if not baseline.empty:

        section_heading("Baseline Model Comparison")

        st.dataframe(
            baseline.round(4),
            use_container_width=True,
            hide_index=True,
        )

        required = [
            "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"
        ]

        available = [
            col for col in required if col in baseline.columns
        ]

        if "Model" in baseline.columns and available:

            baseline_long = baseline.melt(
                id_vars="Model",
                value_vars=available,
                var_name="Metric",
                value_name="Score",
            )

            fig = px.bar(
                baseline_long,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                title="Baseline Model Performance",
                color_discrete_sequence=[
                    "#a78bfa",
                    "#38bdf8",
                    "#34d399",
                ],
            )

            fig.update_yaxes(range=[0, 1])

            st.plotly_chart(
                dark_chart(fig, 420),
                use_container_width=True,
            )

    else:

        show_missing_report("baseline_results.csv")

    st.divider()

    section_heading(
        "Train-Neighbor-Only Evaluation",
        "Mean performance across five stratified random splits.",
    )

    if not leakage_results.empty:

        metric = st.selectbox(
            "Select evaluation metric",
            ["F1", "Precision", "Recall", "ROC_AUC", "PR_AUC"],
        )

        if metric in leakage_results.columns:

            chart_data = (
                leakage_results
                .groupby("Feature_Set")[metric]
                .mean()
                .reset_index()
                .sort_values(metric, ascending=False)
            )

            fig = px.bar(
                chart_data,
                x="Feature_Set",
                y=metric,
                color=metric,
                color_continuous_scale="Purples",
                title=f"Mean {metric} Across Five Seeds",
                text_auto=".4f",
            )

            fig.update_yaxes(range=[0, 1])

            st.plotly_chart(
                dark_chart(fig, 420),
                use_container_width=True,
            )

        metric_columns = [
            col for col in [
                "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"
            ]
            if col in leakage_results.columns
        ]

        grouped = (
            leakage_results
            .groupby("Feature_Set")[metric_columns]
            .agg(["mean", "std"])
        )

        grouped.columns = [
            f"{metric_name}_{stat}"
            for metric_name, stat in grouped.columns
        ]

        section_heading("Five-Seed Summary")

        st.dataframe(
            grouped.round(4),
            use_container_width=True,
        )

        st.caption(
            "Repeated random splits from one benchmark dataset; "
            "not independent external validation."
        )

    else:

        show_missing_report("leakage_aware_seed_results.csv")

    st.divider()

    section_heading("Original vs Graph-Enhanced Performance")

    if not graph_results.empty:

        if "Model" in graph_results.columns:

            xgb_results = graph_results[
                graph_results["Model"] == "XGBoost"
            ]

            if not xgb_results.empty:

                available_metrics = [
                    col for col in [
                        "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"
                    ]
                    if col in xgb_results.columns
                ]

                comparison = xgb_results.melt(
                    id_vars="Feature_Set",
                    value_vars=available_metrics,
                    var_name="Metric",
                    value_name="Score",
                )

                fig = px.bar(
                    comparison,
                    x="Metric",
                    y="Score",
                    color="Feature_Set",
                    barmode="group",
                    title="XGBoost Feature Configuration Comparison",
                    color_discrete_sequence=[
                        "#64748b",
                        "#a78bfa",
                        "#38bdf8",
                    ],
                )

                fig.update_yaxes(range=[0, 1])

                st.plotly_chart(
                    dark_chart(fig, 430),
                    use_container_width=True,
                )


# ============================================================
# PAGE 4: GRAPH ANALYSIS
# ============================================================

elif page == "Graph Analysis":

    st.title("Graph Relationship Analysis")

    st.caption(
        "Investigate the contribution of individual relationship "
        "networks and combined graph-derived features."
    )

    if relation_results.empty:

        show_missing_report("relation_ablation_results.csv")

    else:

        section_heading("Relation-Wise Ablation")

        if "Model" in relation_results.columns:

            xgb = relation_results[
                relation_results["Model"] == "XGBoost"
            ].copy()

            if not xgb.empty:

                selected_metric = st.selectbox(
                    "Choose evaluation metric",
                    ["F1", "Precision", "Recall", "ROC_AUC", "PR_AUC"],
                    key="graph_metric",
                )

                if selected_metric in xgb.columns:

                    fig = px.bar(
                        xgb.sort_values(
                            selected_metric,
                            ascending=False,
                        ),
                        x="Feature_Set",
                        y=selected_metric,
                        color=selected_metric,
                        color_continuous_scale="Purples",
                        text_auto=".4f",
                        title=f"XGBoost — {selected_metric} by Feature Set",
                    )

                    fig.update_yaxes(range=[0, 1])

                    st.plotly_chart(
                        dark_chart(fig, 430),
                        use_container_width=True,
                    )

                display_columns = [
                    col for col in [
                        "Feature_Set",
                        "Feature_Count",
                        "Precision",
                        "Recall",
                        "F1",
                        "ROC_AUC",
                        "PR_AUC",
                    ]
                    if col in xgb.columns
                ]

                st.dataframe(
                    xgb[display_columns].round(4),
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()

    section_heading("Graph Feature Composition")

    graph_composition = pd.DataFrame(
        {
            "Component": [
                "Original numerical features",
                "RUR graph features",
                "RTR graph features",
                "RSR graph features",
            ],
            "Feature Count": [32, 36, 36, 36],
        }
    )

    fig = px.bar(
        graph_composition,
        x="Component",
        y="Feature Count",
        color="Component",
        title="Combined Feature Representation",
        color_discrete_sequence=[
            "#64748b",
            "#a78bfa",
            "#38bdf8",
            "#34d399",
        ],
    )

    st.plotly_chart(
        dark_chart(fig, 370),
        use_container_width=True,
    )

    st.info(
        "Graph features are engineered structural and neighbor-aggregation "
        "features. The current implementation does not use a GNN."
    )


# ============================================================
# PAGE 5: ERROR ANALYSIS
# ============================================================

elif page == "Error Analysis":

    st.title("Prediction Error Analysis")

    st.caption(
        "Inspect false positives, false negatives, confusion matrices, "
        "and prediction-level outputs."
    )

    if error_summary.empty or confusion_data.empty:

        st.error("Error-analysis reports could not be loaded.")

    else:

        selected_seed = st.selectbox(
            "Select evaluation seed",
            ["All seeds", 21, 42, 63, 84, 105],
        )

        if selected_seed == "All seeds":

            selected_summary = error_summary.copy()

            selected_confusion = (
                confusion_data[["TN", "FP", "FN", "TP"]].sum()
            )

        else:

            selected_summary = error_summary[
                error_summary["Seed"] == selected_seed
            ]

            row = confusion_data[
                confusion_data["Seed"] == selected_seed
            ]

            selected_confusion = (
                row.iloc[0][["TN", "FP", "FN", "TP"]]
                if not row.empty
                else None
            )

        if not selected_summary.empty:

            total_fp = int(
                selected_summary["False_Positives"].sum()
            )

            total_fn = int(
                selected_summary["False_Negatives"].sum()
            )

            total_tp = int(
                selected_summary["True_Positives"].sum()
            )

            total_tn = int(
                selected_summary["True_Negatives"].sum()
            )

            total_errors = total_fp + total_fn

            fp_share = (
                total_fp / total_errors * 100
                if total_errors else 0
            )

            cols = st.columns(4)

            with cols[0]:
                metric_card("False Positives", f"{total_fp:,}")

            with cols[1]:
                metric_card("False Negatives", f"{total_fn:,}")

            with cols[2]:
                metric_card("True Positives", f"{total_tp:,}")

            with cols[3]:
                metric_card("True Negatives", f"{total_tn:,}")

            st.write("")

            section_heading("Confusion Matrix")

            if selected_confusion is not None:

                matrix = [
                    [
                        int(selected_confusion["TN"]),
                        int(selected_confusion["FP"]),
                    ],
                    [
                        int(selected_confusion["FN"]),
                        int(selected_confusion["TP"]),
                    ],
                ]

                fig = go.Figure(
                    data=go.Heatmap(
                        z=matrix,
                        x=[
                            "Predicted Negative",
                            "Predicted Positive",
                        ],
                        y=[
                            "Actual Negative",
                            "Actual Positive",
                        ],
                        text=matrix,
                        texttemplate="%{text:,}",
                        colorscale=[
                            [0, "#202b45"],
                            [0.5, "#6d50a7"],
                            [1, "#b69aff"],
                        ],
                        showscale=True,
                    )
                )

                fig.update_layout(
                    title="Actual vs Predicted Labels",
                    xaxis_title="Predicted Label",
                    yaxis_title="Actual Label",
                )

                st.plotly_chart(
                    dark_chart(fig, 410),
                    use_container_width=True,
                )

            st.metric(
                "False Positives as Share of Errors",
                f"{fp_share:.1f}%",
            )

            st.caption(
                "When All seeds is selected, counts are aggregated across "
                "five overlapping test splits and do not represent unique "
                "observations."
            )

            st.divider()

            section_heading("Per-Seed Error Summary")

            st.dataframe(
                selected_summary.round(4),
                use_container_width=True,
                hide_index=True,
            )

    st.divider()

    section_heading("Prediction-Level Explorer")

    if not error_predictions.empty:

        filter_seed = st.selectbox(
            "Prediction seed",
            ["All seeds", 21, 42, 63, 84, 105],
            key="prediction_seed",
        )

        if "Prediction_Type" in error_predictions.columns:

            filter_type = st.multiselect(
                "Prediction type",
                ["TP", "TN", "FP", "FN"],
                default=["FP", "FN"],
            )

            filtered = error_predictions.copy()

            if filter_seed != "All seeds":

                filtered = filtered[
                    filtered["Seed"] == filter_seed
                ]

            if filter_type:

                filtered = filtered[
                    filtered["Prediction_Type"].isin(filter_type)
                ]

            st.caption(
                f"{len(filtered):,} matching prediction records"
            )

            st.dataframe(
                filtered.head(1000),
                use_container_width=True,
                hide_index=True,
            )

            csv = filtered.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Filtered Predictions",
                data=csv,
                file_name="fraudlens_filtered_predictions.csv",
                mime="text/csv",
            )

            st.caption(
                "The table displays up to 1,000 rows for browser performance. "
                "The download includes all matching rows."
            )

        else:

            st.warning(
                "Prediction_Type column was not found in the predictions report."
            )

    else:

        show_missing_report("error_analysis_predictions.csv")


# ============================================================
# PAGE 6: RESEARCH FINDINGS
# ============================================================

elif page == "Research Findings":

    st.title("Research Findings")

    st.caption(
        "Methodology, experimental interpretation, limitations, "
        "and future research directions."
    )

    with st.container(border=True):

        st.subheader("Principal Finding")

        st.write(
            "Combining original numerical features with engineered graph "
            "relationship features improved mean XGBoost performance "
            "under the train-neighbor-only evaluation protocol."
        )

        finding_cols = st.columns(3)

        with finding_cols[0]:
            st.metric("Original Mean F1", "0.6792")

        with finding_cols[1]:
            st.metric("Combined Mean F1", "0.7376")

        with finding_cols[2]:
            st.metric("Absolute Improvement", "+0.0584")

    st.write("")

    section_heading("Research Methodology")

    methodology = [
        "Load and examine the YelpChi benchmark dataset.",
        "Establish conventional machine-learning baselines.",
        "Construct structural and neighbor-aggregation features from RUR, RTR, and RSR networks.",
        "Compare original, graph-only, and combined feature sets.",
        "Conduct relation-wise ablation and five-seed evaluations.",
        "Evaluate graph features with a train-neighbor-only protocol.",
        "Inspect prediction errors and confusion matrices.",
    ]

    for i, item in enumerate(methodology, 1):
        st.markdown(f"**{i}.** {item}")

    st.divider()

    section_heading("Limitations")

    limitations = [
        "Experiments use one benchmark dataset.",
        "Repeated random splits are not independent external validation.",
        "Benchmark labels are not independently verified real-world fraud.",
        "The dataset does not provide raw review text.",
        "The approach uses engineered graph features, not a GNN.",
        "The train-neighbor-only protocol assumes observed graph connectivity.",
        "The classification threshold is fixed at 0.5.",
    ]

    for item in limitations:
        st.markdown(f"- {item}")

    st.divider()

    section_heading("Future Research Directions")

    future_work = [
        "Temporal evaluation.",
        "Stricter inductive graph evaluation.",
        "External dataset validation.",
        "Graph neural network comparisons.",
        "Probability calibration and threshold analysis.",
        "Further investigation of false-positive patterns.",
    ]

    for item in future_work:
        st.markdown(f"- {item}")

    st.divider()

    summary_path = REPORTS / "research_summary.md"

    if summary_path.exists():

        section_heading("Complete Research Summary")

        with st.expander("Read Research Summary"):

            st.markdown(
                summary_path.read_text(encoding="utf-8")
            )

        st.download_button(
            "Download Research Summary",
            data=summary_path.read_bytes(),
            file_name="FraudLens_Research_Summary.md",
            mime="text/markdown",
        )

    else:

        st.warning("Research summary file was not found.")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        <strong>FraudLens</strong> · Independent Machine Learning Research Project
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<style>[data-testid='stCaptionContainer'] {text-align: center; margin-top: -10px;}</style>",
    unsafe_allow_html=True
)
st.caption(
    "Developed by Rubab Shahzadi · Benchmark-based analysis · "
    "Not a real-world fraud verification system"
)
