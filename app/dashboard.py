"""MedWaste Miner - Segregation Analytics Dashboard.

Unsupervised association mining and point-of-generation segregation redesign
for healthcare waste streams.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler
import streamlit as st
import yaml

# Add src to system path for modular imports
project_root = Path(__file__).resolve().parent.parent
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from clustering import build_department_profile_matrix, compute_pca_projection, find_optimal_kmeans
from load_data import REQUIRED_COLUMNS, load_transactions
from metrics import rank_rules
from mining import extract_item_columns, mine_pipeline
from preprocess import encode_baskets, load_allowed_categories
from redesign import build_full_redesign_plan
from simulation import run_compliance_sensitivity_analysis, run_simulation

# Custom visual design system
from dashboard_style import BIN_COLORS, ACCENTS, inject_css, style_fig

# Streamlit Page Setup
st.set_page_config(
    page_title="MedWaste Miner | Segregation Analytics",
    page_icon="⚕️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply global dark mode and custom CSS
inject_css()


@st.cache_data
def load_app_configs():
    with open(project_root / "config" / "bmw_rules.yaml", "r", encoding="utf-8") as f:
        bmw_cfg = yaml.safe_load(f)
    with open(project_root / "config" / "departments.yaml", "r", encoding="utf-8") as f:
        dept_cfg = yaml.safe_load(f)
    return bmw_cfg, dept_cfg


@st.cache_data
def load_processed_data():
    raw_path = project_root / "data" / "raw" / "transactions_simulated.csv"
    rules_path = project_root / "data" / "processed" / "rules_global.csv"
    recom_path = project_root / "data" / "processed" / "redesign_recommendations.json"
    sim_path = project_root / "data" / "processed" / "simulation_results.json"
    sens_path = project_root / "data" / "processed" / "simulation_sensitivity.csv"
    baskets_path = project_root / "data" / "processed" / "baskets.parquet"

    df_raw = pd.read_csv(raw_path, comment="#") if raw_path.is_file() else None
    df_rules = pd.read_csv(rules_path) if rules_path.is_file() else None
    with open(recom_path, "r", encoding="utf-8") as f:
        recoms = json.load(f) if recom_path.is_file() else {}
    with open(sim_path, "r", encoding="utf-8") as f:
        sim_res = json.load(f) if sim_path.is_file() else {}
    df_sens = pd.read_csv(sens_path) if sens_path.is_file() else None
    df_baskets = pd.read_parquet(baskets_path) if baskets_path.is_file() else None

    return df_raw, df_rules, recoms, sim_res, df_sens, df_baskets


def render_page_header(title: str, subtitle: str) -> None:
    """Renders standardized gradient title and muted subtitle."""
    st.markdown(
        f"""
        <div style="margin-bottom: 1.25rem;">
            <div class="page-title">{title}</div>
            <div class="page-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------- PAGE 1: OVERVIEW KPIS ----------------
def page_overview(df_raw, df_rules, recoms, sim_res, bmw_cfg):
    render_page_header(
        "Executive Overview",
        "Hospital-wide composition patterns, association discoveries, and projected contamination reduction",
    )

    n_txns = len(df_raw) if df_raw is not None else 30000
    n_rules = len(df_rules) if df_rules is not None else 3603

    top_rule_str = "gloves, syringe -> cytotoxic"
    top_lift = 1.09
    if df_rules is not None and not df_rules.empty:
        r0 = df_rules.iloc[0]
        ant = r0["antecedents_str"].replace(", ", " + ")
        con = r0["consequents_str"].replace(", ", " + ")
        top_rule_str = f"{ant} → {con}"
        top_lift = float(r0["lift"])

    p_red = sim_res.get("projected_contamination_reduction_percent", {})
    mean_red = float(p_red.get("mean", 53.55))
    ci_red = p_red.get("range_90_ci", [52.70, 54.33])

    # 4 Equal KPI Cards with Colored Top Accent Bars
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar accent-teal"></div>
                <div class="kpi-label">Transactions Analyzed</div>
                <div class="kpi-value">{n_txns:,}</div>
                <div class="kpi-caption">Calibrated hospital collection logs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar accent-violet"></div>
                <div class="kpi-label">Discovered Rules</div>
                <div class="kpi-value">{n_rules:,}</div>
                <div class="kpi-caption">FP-Growth co-occurrence rules</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar accent-amber"></div>
                <div class="kpi-label">Top Association Lift</div>
                <div class="kpi-value">Lift {top_lift:.2f}</div>
                <div class="kpi-caption" style="white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="{top_rule_str}">{top_rule_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar accent-rose"></div>
                <div class="kpi-label">Projected Reduction</div>
                <div class="kpi-value">{mean_red:.1f}%</div>
                <div class="kpi-caption">{ci_red[0]:.1f}% to {ci_red[1]:.1f}% projected 90% CI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<hr class="subtle-divider">', unsafe_allow_html=True)

    # 2 Styled Chart Cards Side by Side
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown(
            """
            <div class="dashboard-card" style="padding-bottom: 0.5rem; margin-bottom: 0.5rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6;">Transaction Volume by Department</div>
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 0.75rem;">Total discrete collection events logged per clinical department</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if df_raw is not None:
            dept_counts = df_raw["department"].value_counts().reset_index()
            dept_counts.columns = ["Department", "Transactions"]
            dept_counts = dept_counts.sort_values(by="Transactions", ascending=True)

            fig_dept = px.bar(
                dept_counts,
                x="Transactions",
                y="Department",
                orientation="h",
                text="Transactions",
                color="Transactions",
                color_continuous_scale=[[0.0, "#2DD4BF"], [1.0, "#8B5CF6"]],
            )
            fig_dept.update_traces(
                texttemplate="%{text:,}",
                textposition="outside",
                marker=dict(line=dict(width=0)),
            )
            fig_dept.update_coloraxes(showscale=False)
            fig_dept.update_layout(yaxis=dict(autorange="reversed"))
            style_fig(fig_dept, height=380)
            st.plotly_chart(fig_dept, use_container_width=True)

    with col_right:
        st.markdown(
            """
            <div class="dashboard-card" style="padding-bottom: 0.5rem; margin-bottom: 0.5rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6;">Waste Category Prevalence</div>
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 0.75rem;">Total occurrences grouped by statutory BMWM 2016 prescribed bin</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if df_raw is not None:
            all_items = []
            for item_str in df_raw["items"]:
                all_items.extend([x.strip() for x in str(item_str).split("|") if x.strip()])
            cat_counts = pd.Series(all_items).value_counts().reset_index()
            cat_counts.columns = ["Category", "Occurrences"]
            cat_bin_map = bmw_cfg.get("category_bin_mapping", {})
            cat_counts["Bin"] = cat_counts["Category"].map(cat_bin_map).fillna("General")
            cat_counts = cat_counts.sort_values(by="Occurrences", ascending=True)

            fig_cat = px.bar(
                cat_counts,
                x="Occurrences",
                y="Category",
                orientation="h",
                color="Bin",
                color_discrete_map=BIN_COLORS,
            )
            fig_cat.update_traces(marker=dict(line=dict(width=0)))
            fig_cat.update_layout(yaxis=dict(autorange="reversed"))
            style_fig(fig_cat, height=380)
            st.plotly_chart(fig_cat, use_container_width=True)

    # Academic Simulation Notice ONLY at bottom of Overview
    st.markdown(
        """
        <div class="overview-notice">
            <span style="font-weight: 600; color: #2DD4BF;">ACADEMIC SIMULATION NOTICE:</span>
            All transaction counts, frequencies, and mined co-occurrences in this application are
            synthetically generated for academic research in unsupervised learning. Generation parameters
            are calibrated to published WHO (2014) and CPCB healthcare waste benchmarks.
            Projected reductions reflect algorithmic Monte Carlo simulations under explicit assumptions.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------- PAGE 2: RULE EXPLORER ----------------
def page_rules(df_rules, bmw_cfg):
    render_page_header(
        "Association Rule Explorer",
        "Mined waste co-occurrence rules ranked by support, confidence, lift, leverage, and department specificity",
    )

    if df_rules is None or df_rules.empty:
        st.warning("No mined rules available. Run the mining pipeline to populate rules.")
        return

    # Load all per-department rule files
    processed_dir = project_root / "data" / "processed"
    dept_files = list(processed_dir.glob("rules_*.csv"))
    all_rules_list = [df_rules]
    for f in dept_files:
        if f.name != "rules_global.csv":
            try:
                dept_df = pd.read_csv(f)
                all_rules_list.append(dept_df)
            except Exception:
                pass

    combined_rules = pd.concat(all_rules_list, ignore_index=True).drop_duplicates(subset=["department", "rule"])

    # Search & Filter Controls in a Card
    st.markdown('<div class="dashboard-card" style="margin-bottom: 1.25rem;">', unsafe_allow_html=True)
    f_c1, f_c2, f_c3, f_c4 = st.columns([1.5, 1, 1, 1])

    departments = ["ALL"] + sorted([d for d in combined_rules["department"].unique() if d != "GLOBAL"])
    selected_dept = f_c1.selectbox("Department", departments)
    min_sup = f_c2.slider("Min Support", 0.001, 0.20, 0.005, step=0.005, format="%.3f")
    min_conf = f_c3.slider("Min Confidence", 0.10, 1.0, 0.40, step=0.05, format="%.2f")
    min_lift = f_c4.slider("Min Lift", 0.5, 4.0, 1.0, step=0.1, format="%.1f")

    # Search query
    search_query = st.text_input("Search categories inside rules (e.g. gloves, cytotoxic, sharps):", "")
    st.markdown("</div>", unsafe_allow_html=True)

    filtered = combined_rules.copy()
    if selected_dept != "ALL":
        filtered = filtered[filtered["department"] == selected_dept]

    filtered = filtered[
        (filtered["support"] >= min_sup)
        & (filtered["confidence"] >= min_conf)
        & (filtered["lift"] >= min_lift)
    ]

    if search_query.strip():
        q = search_query.strip().lower()
        filtered = filtered[filtered["rule"].str.lower().str.contains(q)]

    # Format rule string as "A + B -> C"
    def clean_rule_display(r: str) -> str:
        parts = r.split("->")
        if len(parts) == 2:
            left = " + ".join([x.strip() for x in parts[0].split(",") if x.strip()])
            right = " + ".join([x.strip() for x in parts[1].split(",") if x.strip()])
            return f"{left} → {right}"
        return r

    filtered["Rule (A → B)"] = filtered["rule"].apply(clean_rule_display)

    # Format numeric precision
    for col in ["support", "confidence", "lift", "leverage", "department_specificity_score", "composite_score"]:
        if col in filtered.columns:
            filtered[col] = filtered[col].apply(lambda x: round(float(x), 4) if pd.notnull(x) else x)

    display_df = filtered[[
        "department",
        "Rule (A → B)",
        "support",
        "confidence",
        "lift",
        "leverage",
        "department_specificity_score",
        "composite_score",
    ]].rename(columns={
        "department": "Department",
        "support": "Support",
        "confidence": "Confidence",
        "lift": "Lift",
        "leverage": "Leverage",
        "department_specificity_score": "DSS",
        "composite_score": "Score",
    }).sort_values(by="Score", ascending=False)

    col_info, col_dl = st.columns([3, 1])
    col_info.markdown(f"**Displaying {len(display_df):,} matching co-occurrence rules**")

    # Download CSV
    csv_bytes = display_df.to_csv(index=False).encode("utf-8")
    with col_dl:
        st.download_button(
            label="Download CSV",
            data=csv_bytes,
            file_name=f"medwaste_rules_{selected_dept.lower()}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        height=520,
    )


# ---------------- PAGE 3: CO-OCCURRENCE NETWORK GRAPH ----------------
def page_network(df_rules, bmw_cfg):
    render_page_header(
        "Co-occurrence Network Graph",
        "Interactive topology of waste co-occurrences. Nodes are coloured by prescribed bin; edge width reflects lift.",
    )

    if df_rules is None or df_rules.empty:
        st.warning("No global rules available to construct network.")
        return

    c1, c2 = st.columns([1, 1])
    with c1:
        min_lift_filter = st.slider("Filter Edges by Minimum Lift", 1.0, 3.5, 1.05, step=0.05)
    with c2:
        top_k_edges = st.slider("Maximum Edges Displayed", 15, 100, 45, step=5)

    category_to_bin = bmw_cfg.get("category_bin_mapping", {})

    # Build network from rules meeting criteria
    rules_filtered = df_rules[df_rules["lift"] >= min_lift_filter].nlargest(top_k_edges, "lift")

    G = nx.Graph()
    # Node weights for frequency
    node_freq: Dict[str, float] = {}

    for _, r in rules_filtered.iterrows():
        ants = [x.strip() for x in r["antecedents_str"].split(",") if x.strip()]
        cons = [x.strip() for x in r["consequents_str"].split(",") if x.strip()]
        lift_val = float(r["lift"])
        sup_val = float(r["support"])

        for u in ants:
            node_freq[u] = node_freq.get(u, 0) + sup_val
            for v in cons:
                node_freq[v] = node_freq.get(v, 0) + sup_val
                if u != v:
                    if G.has_edge(u, v):
                        G[u][v]["weight"] = max(G[u][v]["weight"], lift_val)
                    else:
                        G.add_edge(u, v, weight=lift_val)

    if len(G.nodes) == 0:
        st.info("No connections match the selected lift filter.")
        return

    # Compute spring layout
    pos = nx.spring_layout(G, k=0.75, iterations=50, seed=42)

    # Edge traces
    edge_traces = []
    for edge in G.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        weight = edge[2]["weight"]
        # Opacity and width based on lift
        width = max(1.0, min(6.0, (weight - 0.9) * 3.5))
        edge_traces.append(go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            line=dict(width=width, color="rgba(45, 212, 191, 0.35)"),
            hoverinfo="text",
            text=f"{edge[0]} ↔ {edge[1]} | Lift: {weight:.2f}",
            mode="lines",
            showlegend=False,
        ))

    # Node traces
    node_x, node_y, node_colors, node_text, node_sizes, node_labels = [], [], [], [], [], []

    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        bin_col = category_to_bin.get(node, "General")
        hex_col = BIN_COLORS.get(bin_col, "#10B981")
        node_colors.append(hex_col)
        freq = node_freq.get(node, 1.0)
        size = max(16, min(36, 14 + freq * 8))
        node_sizes.append(size)
        node_text.append(f"<b>{node}</b><br>Prescribed Bin: {bin_col}<br>Degrees: {G.degree(node)}")
        node_labels.append(node.replace("_", " "))

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_labels,
        textposition="top center",
        hoverinfo="text",
        hovertext=node_text,
        textfont=dict(family="Inter, sans-serif", size=10, color="#E5E7EB"),
        marker=dict(
            color=node_colors,
            size=node_sizes,
            line=dict(width=2, color="#0B0F1A"),
        ),
        showlegend=False,
    )

    fig_net = go.Figure(
        data=[*edge_traces, node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        ),
    )
    style_fig(fig_net, height=680)

    # Bin Legend chips on top
    legend_chips_html = " ".join([
        f'<span class="bin-chip" style="background-color: {color};">{bin_name}</span>'
        for bin_name, color in BIN_COLORS.items()
    ])
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem;">
            <div style="font-size: 0.85rem; color: #9CA3AF;">Prescribed Bins: {legend_chips_html}</div>
            <div style="font-size: 0.8rem; color: #6B7280;">Node size = relative prevalence · Edge width = association lift</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(fig_net, use_container_width=True)


# ---------------- PAGE 4: DEPARTMENT CLUSTERS ----------------
def page_clusters(df_baskets, bmw_cfg):
    render_page_header(
        "Department Profiling & Clustering",
        "Unsupervised KMeans, PCA 2D projection, and Ward hierarchical dendrogram",
    )

    if df_baskets is None:
        st.warning("Encoded baskets not available. Run preprocessing pipeline first.")
        return

    profile_matrix = build_department_profile_matrix(df_baskets)
    best_k, sil_scores, km_model = find_optimal_kmeans(profile_matrix)

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown(
            """
            <div class="dashboard-card" style="padding-bottom: 0.5rem; margin-bottom: 0.5rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6;">PCA 2D Cluster Space</div>
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 0.5rem;">Clinical departments projected onto 2 principal components</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        pca_df, explained_var = compute_pca_projection(profile_matrix)
        scaler = StandardScaler()
        scaled = scaler.fit_transform(profile_matrix.values)
        pca_df["Cluster"] = [f"Cluster {c+1}" for c in km_model.predict(scaled)]

        cluster_color_map = {
            "Cluster 1": "#2DD4BF",
            "Cluster 2": "#8B5CF6",
            "Cluster 3": "#F59E0B",
            "Cluster 4": "#F43F5E",
            "Cluster 5": "#06B6D4",
        }

        # Custom text positions to eliminate any label overlap
        label_offsets = {
            "Maternity": "top left",
            "Emergency": "middle right",
            "Oncology": "bottom right",
            "OT": "bottom left",
            "ICU": "top center",
            "Dental": "top right",
            "Dialysis": "top left",
            "GeneralWard": "top right",
            "Pathology": "bottom right",
            "Pharmacy": "top right",
        }
        pca_df["text_position"] = pca_df["department"].map(label_offsets).fillna("top center")

        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="Cluster",
            text="department",
            color_discrete_map=cluster_color_map,
        )
        fig_pca.update_traces(
            textposition=pca_df["text_position"],
            textfont=dict(family="Inter, sans-serif", size=11, color="#F3F4F6"),
            marker=dict(size=16, line=dict(width=1.5, color="#FFFFFF")),
        )
        fig_pca.update_layout(
            xaxis_title=f"PC1 ({explained_var[0]*100:.1f}% variance)",
            yaxis_title=f"PC2 ({explained_var[1]*100:.1f}% variance)",
        )
        style_fig(fig_pca, height=420)
        st.plotly_chart(fig_pca, use_container_width=True)

    with col2:
        st.markdown(
            """
            <div class="dashboard-card" style="padding-bottom: 0.5rem; margin-bottom: 0.5rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6;">Silhouette Analysis</div>
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 0.5rem;">Evaluation across cluster candidates k = 2..6</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sil_df = pd.DataFrame(list(sil_scores.items()), columns=["k", "Silhouette"])
        fig_sil = px.line(
            sil_df,
            x="k",
            y="Silhouette",
            markers=True,
            line_shape="linear",
        )
        fig_sil.update_traces(
            line=dict(color="#2DD4BF", width=2.5),
            marker=dict(size=8, color="#2DD4BF", line=dict(color="#0B0F1A", width=1.5)),
        )
        fig_sil.add_vline(x=best_k, line_dash="dash", line_color="#8B5CF6", annotation_text=f"Optimal k={best_k}", annotation_font_color="#A78BFA")
        fig_sil.update_layout(xaxis_title="Cluster Count (k)", yaxis_title="Silhouette Score")
        style_fig(fig_sil, height=420)
        st.plotly_chart(fig_sil, use_container_width=True)

    st.markdown('<hr class="subtle-divider">', unsafe_allow_html=True)

    # Hierarchical Dendrogram
    st.markdown(
        """
        <div class="dashboard-card" style="padding-bottom: 0.5rem; margin-bottom: 0.5rem;">
            <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6;">Hierarchical Agglomerative Clustering</div>
            <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 0.5rem;">Ward minimum-variance linkage tree over normalized waste profiles</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    Z = linkage(scaled, method="ward")
    dendro_dict = dendrogram(Z, labels=profile_matrix.index.tolist(), no_plot=True)

    icoord = np.array(dendro_dict["icoord"])
    dcoord = np.array(dendro_dict["dcoord"])

    fig_dendro = go.Figure()
    for xs, ys in zip(icoord, dcoord):
        fig_dendro.add_trace(go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            line=dict(color="#2DD4BF", width=1.5),
            hoverinfo="none",
            showlegend=False,
        ))

    fig_dendro.update_layout(
        xaxis=dict(
            tickmode="array",
            tickvals=list(range(5, len(dendro_dict["ivl"]) * 10 + 5, 10)),
            ticktext=dendro_dict["ivl"],
            showgrid=False,
            tickangle=-25,
            tickfont=dict(color="#E5E7EB", size=11),
        ),
        yaxis=dict(title="Ward Distance", showgrid=True),
    )
    style_fig(fig_dendro, height=360)
    st.plotly_chart(fig_dendro, use_container_width=True)


# ---------------- PAGE 5: SEGREGATION REDESIGN ----------------
def page_redesign(recoms, bmw_cfg):
    render_page_header(
        "Point-of-Generation Segregation Redesign",
        "Algorithmic bin kit recommendations tailored to each department's frequent co-occurrence rules",
    )

    if not recoms:
        st.warning("Redesign recommendations not found. Run redesign pipeline first.")
        return

    # Helper to render colored bin chips
    def render_bin_chips(bins: List[str]) -> str:
        return " ".join([
            f'<span class="bin-chip" style="background-color: {BIN_COLORS.get(b, "#10B981")};">{b}</span>'
            for b in bins
        ])

    def render_omitted_chips(bins: List[str]) -> str:
        if not bins:
            return '<span style="color: #6B7280; font-size: 0.75rem;">None</span>'
        return " ".join([
            f'<span class="bin-chip-omitted">{b}</span>'
            for b in bins
        ])

    st.markdown("### Department Bin Allocation Blueprints")
    st.caption("Replacing the rigid 5-bin baseline with optimized point-of-generation kits.")

    # 3-Column Grid of Department Cards
    dept_names = list(recoms.keys())
    for row_idx in range(0, len(dept_names), 3):
        cols = st.columns(3)
        for col_idx in range(3):
            item_idx = row_idx + col_idx
            if item_idx < len(dept_names):
                dept = dept_names[item_idx]
                info = recoms[dept]
                with cols[col_idx]:
                    st.markdown(
                        f"""
                        <div class="dashboard-card" style="margin-bottom: 1rem; min-height: 200px;">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.75rem;">
                                <div style="font-weight: 700; font-size: 1.1rem; color: #F3F4F6;">{dept}</div>
                                <span style="font-size: 0.75rem; background: rgba(45, 212, 191, 0.1); color: #2DD4BF; padding: 2px 8px; border-radius: 4px; font-weight: 600;">
                                    {len(info['recommended_bins'])} Bins
                                </span>
                            </div>
                            <div style="font-size: 0.75rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Recommended Kit:</div>
                            <div style="margin-bottom: 0.75rem;">{render_bin_chips(info['recommended_bins'])}</div>
                            <div style="font-size: 0.75rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.25rem;">Omitted Redundant Bins:</div>
                            <div>{render_omitted_chips(info['omitted_bins'])}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown('<hr class="subtle-divider">', unsafe_allow_html=True)

    # Detailed Clinical Rationale Selector
    st.markdown("### Department Engineering & Clinical Specification")
    selected_dept = st.selectbox("Select Department for Detailed Specification", dept_names)
    dept_info = recoms[selected_dept]

    col1, col2 = st.columns([1.2, 1.8])

    with col1:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.5rem;">Recommended Station Layout</div>
                <div style="margin-bottom: 1rem;">
                    {render_bin_chips(dept_info['recommended_bins'])}
                </div>
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.5rem;">Omitted from Standard Baseline</div>
                <div>
                    {render_omitted_chips(dept_info['omitted_bins'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="dashboard-card">
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.5rem;">Clinical Rationale</div>
                <div style="color: #D1D5DB; font-size: 0.9rem; line-height: 1.5; margin-bottom: 0.75rem;">
                    {dept_info['rationale']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if dept_info.get("top_supporting_rules"):
        st.markdown("<div style='margin-top: 1rem; font-weight: 600; font-size: 0.95rem; color: #F3F4F6;'>Key Supporting Association Rules (Mined):</div>", unsafe_allow_html=True)
        for r_str in dept_info.get("top_supporting_rules", []):
            st.code(r_str, language="text")


# ---------------- PAGE 6: CONTAMINATION SIMULATOR ----------------
def page_simulator(df_raw, recoms, bmw_cfg, sim_res, df_sens):
    render_page_header(
        "Monte Carlo Contamination Simulator",
        "Quantifying contamination risk event probabilities under baseline versus redesigned bin layouts",
    )

    col_ctrl, col_res = st.columns([1, 1.6])

    with col_ctrl:
        st.markdown(
            """
            <div class="dashboard-card" style="margin-bottom: 1rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6; margin-bottom: 0.25rem;">Simulation Parameters</div>
                <div style="color: #9CA3AF; font-size: 0.85rem; margin-bottom: 1rem;">Adjust behavioral compliance and iteration counts</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        compliance_input = st.slider("Staff Compliance Rate", 50, 95, 75, step=5, format="%d%%")
        compliance_val = compliance_input / 100.0
        n_runs_input = st.slider("Monte Carlo Iterations", 50, 500, 200, step=50)

        run_btn = st.button("Run Simulation", type="primary", use_container_width=True)

        st.markdown(
            """
            <div style="margin-top: 1.25rem; font-size: 0.82rem; color: #9CA3AF; line-height: 1.5; background: rgba(255,255,255,0.02); padding: 0.75rem 1rem; border-radius: 8px; border: 1px solid rgba(255,255,255,0.05);">
                <b style="color: #E5E7EB;">Risk Event Definition:</b><br>
                A collection event triggers contamination if a required bin colour is physically absent at the station (structural deficit) or multi-stream clutter causes commingling error.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_res:
        current_res = sim_res
        if run_btn and df_raw is not None:
            with st.spinner("Executing stochastic Monte Carlo runs..."):
                current_res = run_simulation(
                    df_raw,
                    recoms,
                    bmw_cfg,
                    n_runs=n_runs_input,
                    compliance_rate=compliance_val,
                    random_seed=42,
                )

        p_red = current_res.get("projected_contamination_reduction_percent", {})
        mean_red = float(p_red.get("mean", 53.55))
        ci_red = p_red.get("range_90_ci", [52.70, 54.33])

        base_rate = float(current_res.get("baseline_contamination_rate", {}).get("mean", 0.3284)) * 100
        red_rate = float(current_res.get("redesign_contamination_rate", {}).get("mean", 0.1525)) * 100

        # Big Number Card
        st.markdown(
            f"""
            <div class="dashboard-card" style="margin-bottom: 1.25rem;">
                <div style="display: flex; justify-content: space-between; align-items: baseline;">
                    <div>
                        <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: #9CA3AF; font-weight: 600;">Projected Contamination Reduction</div>
                        <div style="font-size: 2.8rem; font-weight: 700; color: #2DD4BF; line-height: 1.1; margin: 0.25rem 0;">{mean_red:.1f}%</div>
                        <div style="color: #9CA3AF; font-size: 0.85rem;">{ci_red[0]:.1f}% to {ci_red[1]:.1f}% (90% confidence interval)</div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 0.85rem; color: #9CA3AF;">Baseline Rate: <span style="color: #F43F5E; font-weight: 600;">{base_rate:.1f}%</span></div>
                        <div style="font-size: 0.85rem; color: #9CA3AF;">Redesign Rate: <span style="color: #2DD4BF; font-weight: 600;">{red_rate:.1f}%</span></div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Plotly Sensitivity Chart
        if df_sens is not None and not df_sens.empty:
            fig_sens = go.Figure()

            # Baseline trace (rose)
            fig_sens.add_trace(go.Scatter(
                x=df_sens["compliance_rate"] * 100,
                y=df_sens["baseline_rate_mean"] * 100,
                mode="lines+markers",
                name="Baseline Layout",
                line=dict(color="#F43F5E", width=2.5),
                marker=dict(size=6, color="#F43F5E"),
            ))

            # Redesign trace (teal)
            fig_sens.add_trace(go.Scatter(
                x=df_sens["compliance_rate"] * 100,
                y=df_sens["redesign_rate_mean"] * 100,
                mode="lines+markers",
                name="Redesigned Kits",
                line=dict(color="#2DD4BF", width=2.5),
                marker=dict(size=6, color="#2DD4BF"),
                fill="tonexty",
                fillcolor="rgba(45, 212, 191, 0.08)",
            ))

            fig_sens.update_layout(
                title=dict(text="Contamination Event Rate Across Compliance Spectrum (60% – 90%)", font=dict(size=12)),
                xaxis_title="Staff Compliance Rate (%)",
                yaxis_title="Contamination Event Probability (%)",
                hovermode="x unified",
            )
            style_fig(fig_sens, height=360)
            st.plotly_chart(fig_sens, use_container_width=True)


# ---------------- PAGE 7: DATA UPLOAD ----------------
def page_upload(bmw_cfg):
    render_page_header(
        "Data Ingestion & Pipeline Runner",
        "Upload hospital collection logs to execute association rule mining, clustering, and redesign",
    )

    st.markdown(
        """
        <div class="dashboard-card" style="margin-bottom: 1.5rem; border: 1px dashed rgba(45, 212, 191, 0.4); text-align: center; padding: 2rem;">
            <div style="font-size: 1.1rem; font-weight: 600; color: #F3F4F6; margin-bottom: 0.5rem;">Upload Waste Collection CSV</div>
            <div style="font-size: 0.85rem; color: #9CA3AF; margin-bottom: 1rem;">Upload a CSV file conforming to the transaction schema below</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Expected CSV Schema:**")
    st.code("txn_id,timestamp,department,shift,items,bag_count\nTXN_000001,2026-01-01 08:30:00,ICU,morning,gloves|needle_sharps,2", language="text")

    uploaded_file = st.file_uploader("Select CSV File", type=["csv"], label_visibility="collapsed")

    if uploaded_file is not None:
        try:
            df_uploaded = pd.read_csv(uploaded_file, comment="#")
            st.markdown(f"**Loaded {len(df_uploaded):,} records from uploaded CSV:**")
            st.dataframe(df_uploaded.head(4), use_container_width=True, hide_index=True)

            # Check schema
            missing = [c for c in REQUIRED_COLUMNS if c not in df_uploaded.columns]
            if missing:
                st.error(f"Missing required columns: {missing}. Expected schema: {REQUIRED_COLUMNS}")
                return

            st.success("CSV schema successfully validated!")

            if st.button("Run Discovery Pipeline", type="primary"):
                progress_bar = st.progress(0, text="Initializing basket encoding...")
                allowed_cats = load_allowed_categories(project_root / "config" / "bmw_rules.yaml")

                encoded = encode_baskets(df_uploaded, allowed_categories=allowed_cats)
                progress_bar.progress(35, text="Mining frequent itemsets with FP-Growth...")

                proc_dir = project_root / "data" / "processed"
                g_rules, d_rules, bench = mine_pipeline(encoded, bmw_cfg, proc_dir)
                progress_bar.progress(70, text="Formulating department redesign recommendations...")

                recoms = build_full_redesign_plan(encoded, bmw_cfg, proc_dir, proc_dir / "redesign_recommendations.json")
                progress_bar.progress(90, text="Simulating contamination risk events...")

                sim_res = run_simulation(df_uploaded, recoms, bmw_cfg, n_runs=100)
                progress_bar.progress(100, text="Pipeline execution complete!")

                p_red = sim_res["projected_contamination_reduction_percent"]
                st.markdown(
                    f"""
                    <div class="dashboard-card" style="margin-top: 1rem; border-color: rgba(45, 212, 191, 0.4);">
                        <div style="font-size: 0.8rem; text-transform: uppercase; color: #2DD4BF; font-weight: 600;">Pipeline Output</div>
                        <div style="font-size: 1.1rem; font-weight: 600; color: #F3F4F6; margin-top: 0.25rem;">
                            Generated {len(g_rules):,} global rules across {len(recoms)} departments.
                        </div>
                        <div style="font-size: 0.9rem; color: #9CA3AF; margin-top: 0.25rem;">
                            Projected Contamination Reduction: <b style="color: #2DD4BF;">{p_red['mean']:.1f}%</b> ({p_red['range_90_ci'][0]:.1f}% to {p_red['range_90_ci'][1]:.1f}% range)
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        except Exception as e:
            st.error(f"Error parsing uploaded CSV: {e}")


# ---------------- PAGE 8: METHODOLOGY & LIMITATIONS ----------------
def page_methodology():
    render_page_header(
        "Methodology & Regulatory Framework",
        "Algorithmic formulation, statutory BMWM 2016 baseline, and academic constraints",
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="dashboard-card" style="margin-bottom: 1.25rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6; margin-bottom: 0.5rem;">1. Statutory Framework: BMWM Rules 2016</div>
                <div style="font-size: 0.85rem; color: #D1D5DB; line-height: 1.6;">
                    The Ministry of Environment, Forest and Climate Change (MoEF&CC) Bio-Medical Waste Management Rules 2016 (Schedule I) mandate colour-coded bins:
                    <ul style="margin-top: 0.5rem; padding-left: 1.2rem;">
                        <li><b style="color: #FACC15;">Yellow:</b> Human anatomical waste, soiled dressings, cytotoxic drugs. Treatment: Incineration.</li>
                        <li><b style="color: #EF4444;">Red:</b> Contaminated recyclables (tubing, bottles, IV tubes, syringes without needles, gloves). Treatment: Autoclaving & recycling.</li>
                        <li><b style="color: #E5E7EB;">White:</b> Sharps including needles, scalpels, blades. Treatment: Shredding / encapsulation.</li>
                        <li><b style="color: #3B82F6;">Blue:</b> Glassware and metallic body implants. Treatment: Disinfection & recycling.</li>
                        <li><b style="color: #10B981;">General:</b> Non-hazardous packaging, paper, food. Municipal stream.</li>
                    </ul>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="dashboard-card" style="margin-bottom: 1.25rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6; margin-bottom: 0.5rem;">2. Risk Event Formulation</div>
                <div style="font-size: 0.85rem; color: #D1D5DB; line-height: 1.6; margin-bottom: 0.5rem;">
                    A collection event is designated a <b>contamination risk event</b> if:
                </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\text{RiskEvent} = \mathbb{I}\left( (\text{Bins}_{\text{req}} \not\subseteq \text{Bins}_{\text{avail}}) \;\lor\; (k \ge 2 \;\land\; \text{Bernoulli}(P_{\text{error}}) = 1) \right)")
        st.markdown(
            """
                <div style="font-size: 0.82rem; color: #9CA3AF; margin-top: 0.5rem; line-height: 1.5;">
                    • <b>Structural Deficit:</b> Required bins are absent at the point-of-generation station.<br>
                    • <b>Behavioral Commingling:</b> Multi-stream co-occurrence increases cognitive load and missegregation probability.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="dashboard-card" style="margin-bottom: 1.25rem;">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6; margin-bottom: 0.5rem;">3. Association Mining Metrics</div>
                <div style="font-size: 0.85rem; color: #D1D5DB; line-height: 1.7;">
            """,
            unsafe_allow_html=True,
        )
        st.markdown(r"- **Support:** $P(A \cup B) = \frac{\text{count}(A \cup B)}{N}$")
        st.markdown(r"- **Confidence:** $P(B \mid A) = \frac{\text{support}(A \cup B)}{\text{support}(A)}$")
        st.markdown(r"- **Lift:** $\frac{P(A \cup B)}{P(A) \cdot P(B)}$")
        st.markdown(r"- **Leverage:** $P(A \cup B) - (P(A) \cdot P(B))$")
        st.markdown(r"- **Conviction:** $\frac{1 - P(B)}{1 - \text{Confidence}}$")
        st.markdown(r"- **Department-Specificity Score (DSS):** $\frac{\text{Lift}_{\text{dept}}}{\text{Lift}_{\text{global}}}$")
        st.markdown("</div></div>", unsafe_allow_html=True)

        st.markdown(
            """
            <div class="dashboard-card">
                <div style="font-weight: 600; font-size: 1.05rem; color: #F3F4F6; margin-bottom: 0.5rem;">4. Academic & Modeling Constraints</div>
                <div style="font-size: 0.85rem; color: #9CA3AF; line-height: 1.6;">
                    • <b>Synthetic Calibration:</b> Real clinical waste logs are confidential; transaction distributions are synthetically sampled based on WHO 2014 benchmarks.<br>
                    • <b>Discrete Transactions:</b> Transactions represent collection occurrences rather than continuous kilogram load weights.<br>
                    • <b>Stochastic Compliance:</b> Human error is modeled via Bernoulli trials across a 60%–90% adherence spectrum.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------- MAIN APPLICATION ROUTER ----------------
def main():
    bmw_cfg, dept_cfg = load_app_configs()
    df_raw, df_rules, recoms, sim_res, df_sens, df_baskets = load_processed_data()

    # Sidebar Header
    st.sidebar.markdown(
        """
        <div style="padding: 0.25rem 0.25rem 1.25rem 0.25rem; border-bottom: 1px solid rgba(255, 255, 255, 0.08); margin-bottom: 1rem;">
            <div style="display: flex; align-items: center; gap: 8px;">
                <div style="width: 28px; height: 28px; border-radius: 6px; background: linear-gradient(135deg, #2DD4BF 0%, #8B5CF6 100%); display: flex; align-items: center; justify-content: center; font-size: 14px; font-weight: 800; color: #0B0F1A;">M</div>
                <div style="font-weight: 700; font-size: 1.05rem; color: #F3F4F6; letter-spacing: -0.01em;">MedWaste Miner</div>
            </div>
            <div style="font-size: 0.75rem; color: #9CA3AF; margin-top: 3px; padding-left: 36px;">Segregation Analytics</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Clean Navigation items (No Navigation heading, no emoji in titles)
    nav_options = [
        "Overview",
        "Rule Explorer",
        "Co-occurrence Network",
        "Department Clusters",
        "Segregation Redesign",
        "Contamination Simulator",
        "Data Upload",
        "Methodology",
    ]

    # Support direct view selection via query parameters (for deep-linking and browser navigation)
    query_view = st.query_params.get("view", None)
    default_idx = 0
    if query_view:
        # Match case-insensitively or with spaces replaced
        for idx, opt in enumerate(nav_options):
            if opt.lower() == query_view.lower() or opt.lower().replace(" ", "_") == query_view.lower().replace(" ", "_"):
                default_idx = idx
                break

    choice = st.sidebar.radio(
        label="Navigation Menu",
        options=nav_options,
        index=default_idx,
        label_visibility="visible",
    )

    # Sidebar Footer (Simple clean app name and version tag only)
    st.sidebar.markdown(
        """
        <div style="position: fixed; bottom: 1.25rem; left: 1.25rem; font-size: 0.72rem; color: #6B7280; font-weight: 500;">
            MedWaste Miner · v1.0
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Page Router
    if choice == "Overview":
        page_overview(df_raw, df_rules, recoms, sim_res, bmw_cfg)
    elif choice == "Rule Explorer":
        page_rules(df_rules, bmw_cfg)
    elif choice == "Co-occurrence Network":
        page_network(df_rules, bmw_cfg)
    elif choice == "Department Clusters":
        page_clusters(df_baskets, bmw_cfg)
    elif choice == "Segregation Redesign":
        page_redesign(recoms, bmw_cfg)
    elif choice == "Contamination Simulator":
        page_simulator(df_raw, recoms, bmw_cfg, sim_res, df_sens)
    elif choice == "Data Upload":
        page_upload(bmw_cfg)
    elif choice == "Methodology":
        page_methodology()


if __name__ == "__main__":
    main()
