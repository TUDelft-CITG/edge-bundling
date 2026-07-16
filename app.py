import streamlit as st
import pickle
import pandas as pd
import geopandas as gpd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib as mpl
from cmcrameri import cm

# --- Page Configuration ---
st.set_page_config(
    page_title="SVD Rhine Waterway Visualization",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium dark styling
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
        color: #e0e0e0;
    }
    h1, h2, h3 {
        color: #ffffff;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #1e222b;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        color: #a0aabf;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #2e3440;
        color: #ffffff;
        border-bottom: 2px solid #5e81ac;
    }
    .css-1542z7x {
        background-color: #1b1e26;
    }
    </style>
""", unsafe_allow_html=True)

# --- Data Loading (Cached) ---
@st.cache_resource
def load_svd_data():
    with open("data/svd_rhine_nuts3_by_ccr.pickle", "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_spatial_data():
    gdf_nuts = gpd.read_file("data/nuts3_boundaries.gpkg")
    gdf_edges = gpd.read_file("data/network_edges.gpkg")
    df_mapping = pd.read_csv("data/od_edge_mapping.csv.gz")
    return gdf_nuts, gdf_edges, df_mapping

svd_data = load_svd_data()
gdf_nuts, gdf_edges, df_mapping = load_spatial_data()

# --- Crameri Color Schemes ---
berlin_colors = [mpl.colors.rgb2hex(cm.berlin(i)) for i in range(256)]
acton_colors = [mpl.colors.rgb2hex(cm.acton(i)) for i in range(256)]

# --- Sidebar Inputs ---
st.sidebar.title("SVD Controller")
st.sidebar.markdown("Explore the singular dimensions of Rhine waterway trade flows.")

# Available years
years = sorted(list(set(k[0] for k in svd_data.keys())))
selected_year = st.sidebar.selectbox("Select Year", years, index=years.index(2024) if 2024 in years else len(years)-1)

# Available commodities for the selected year
selected_year_keys = [k for k in svd_data.keys() if k[0] == selected_year]
commodity_options = ["Total"] + sorted([str(k[1]) for k in selected_year_keys if k[1] is not None])
selected_commodity_str = st.sidebar.selectbox("Select Commodity Group", commodity_options)
selected_commodity = None if selected_commodity_str == "Total" else selected_commodity_str

# Load selected year and commodity SVD arrays
year_data = svd_data[(selected_year, selected_commodity)]
s = year_data['s']
U = year_data['U']
Vt = year_data['Vt']
origins = year_data['origins']
destinations = year_data['destinations']
k_eff = year_data['k_eff']

# Select Dimension
selected_dim = st.sidebar.slider(
    "Singular Dimension (Rank)",
    min_value=1,
    max_value=int(k_eff),
    value=1,
    help="Select which singular dimension to analyze. Lower ranks contain the major flow patterns."
)
dim_idx = selected_dim - 1

# Display Sidebar Metrics
s_val = s[dim_idx]
total_variance = np.sum(s**2)
dim_variance = (s_val**2) / total_variance * 100

st.sidebar.metric(
    label=f"Singular Value (s_{selected_dim})",
    value=f"{s_val:,.2f}"
)
st.sidebar.metric(
    label="Variance Explained",
    value=f"{dim_variance:.2f}%"
)

# --- SVD Mathematical Explanation ---
st.sidebar.markdown("---")
st.sidebar.markdown("""
**Negative Flow Interpretation:**
In SVD, the flow contribution is calculated as:
$$Flow = s_i \\cdot u_i(o) \\cdot v_i(d)$$
- **Positive Flows (Blue/Cyan)**: Occur when origin weight $u_i$ and destination weight $v_i$ have the *same sign*.
- **Negative Flows (Red/Orange)**: Occur when they have *opposite signs*, representing opposing logistical patterns or flow correction.
""")

# --- Main App Headers ---
st.title("Rhine Waterway SVD Visualization")
st.markdown(f"**Year: {selected_year} | Singular Dimension: {selected_dim}** (Explaining {dim_variance:.2f}% of variance)")

# --- SVD Computation & Routing ---
# 1. Compute full OD SVD flow matrix
u_vec = U[:, dim_idx]
v_vec = Vt[dim_idx, :]
flow_matrix = s_val * np.outer(u_vec, v_vec)

# Build OD flow dataframe
grid_o, grid_d = np.meshgrid(origins, destinations, indexing='ij')
df_flows = pd.DataFrame({
    'nuts3_herkomst': grid_o.ravel(),
    'nuts3_bestemming': grid_d.ravel(),
    'flow': flow_matrix.ravel()
})

# Filter out negligible flows to keep routing efficient
df_flows_active = df_flows[df_flows['flow'].abs() > 1e-2].copy()

# Route flows onto network edges
df_flow_routed = pd.merge(df_flows_active, df_mapping, on=['nuts3_herkomst', 'nuts3_bestemming'])
df_edge_flows = df_flow_routed.groupby('edge_id')['flow'].sum().reset_index()

# Merge flows back with network geometries
gdf_edges_flow = gdf_edges.merge(df_edge_flows, on='edge_id', how='left').fillna({'flow': 0.0})

# --- Dashboard Layout (Tabs) ---
tab1, tab2, tab3 = st.tabs(["Waterway Network Map", "Regional Weights (U / V)", "Scree Space (Variance)"])

with tab1:
    st.subheader("Waterway Network Flow Projection")
    st.markdown("This map shows the SVD flow projected onto the physical network channels. Hover over the waterways to view flow values.")
    
    # Render network edges using optimized binning to prevent Plotly browser lag
    num_bins = 10
    active_edges = gdf_edges_flow[gdf_edges_flow['flow'] != 0.0].copy()
    
    fig_net = go.Figure()
    
    if not active_edges.empty:
        min_flow = active_edges['flow'].min()
        max_flow = active_edges['flow'].max()
        has_negative = min_flow < -1e-2
        
        # Generate beautiful bins using matplotlib's tick locator
        from matplotlib.ticker import MaxNLocator
        if has_negative:
            max_abs_flow = max(abs(min_flow), abs(max_flow))
            if max_abs_flow == 0 or np.isnan(max_abs_flow):
                max_abs_flow = 1.0
            locator = MaxNLocator(nbins=16, symmetric=True)
            bins = locator.tick_values(-max_abs_flow, max_abs_flow)
            colorscale = berlin_colors
        else:
            locator = MaxNLocator(nbins=8, symmetric=False)
            bins = locator.tick_values(0, max_flow)
            # Ensure bins start exactly at 0
            if len(bins) > 0 and bins[0] > 0:
                bins = np.insert(bins, 0, 0.0)
            colorscale = acton_colors
            
        num_bins = len(bins) - 1
        active_edges['bin'] = pd.cut(active_edges['flow'], bins=bins, labels=False, include_lowest=True)
        
        # Color mapping
        colors = []
        for i in range(num_bins):
            c_idx = int(i * 255 / (num_bins - 1)) if num_bins > 1 else 128
            colors.append(colorscale[c_idx])
            
        for b in range(num_bins):
            gdf_bin = active_edges[active_edges['bin'] == b]
            
            lons = []
            lats = []
            for _, row in gdf_bin.iterrows():
                geom = row.geometry
                if geom.geom_type == 'LineString':
                    coords = list(geom.coords)
                    for c in coords:
                        lons.append(c[0])
                        lats.append(c[1])
                    lons.append(None)
                    lats.append(None)
                elif geom.geom_type == 'MultiLineString':
                    for line in geom.geoms:
                        coords = list(line.coords)
                        for c in coords:
                            lons.append(c[0])
                            lats.append(c[1])
                        lons.append(None)
                        lats.append(None)
                        
            fig_net.add_trace(go.Scattermapbox(
                lon=lons,
                lat=lats,
                mode='lines',
                line=dict(width=3.5, color=colors[b]),
                name=f"Flow: {bins[b]:,.0f} to {bins[b+1]:,.0f}",
                hoverinfo='text',
                hovertext=[f"Flow Intensity: {bins[b]:,.0f} to {bins[b+1]:,.0f}"] * len(lons)
            ))
            
    fig_net.update_layout(
        mapbox_style="carto-darkmatter",
        mapbox=dict(
            center=dict(lat=51.5, lon=6.5),
            zoom=6
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(30, 34, 43, 0.8)",
            font=dict(color="#ffffff")
        ),
        height=650
    )
    
    st.plotly_chart(fig_net, use_container_width=True)

with tab2:
    st.subheader("Regional Weights (Left/Right Singular Vectors)")
    st.markdown("Compare the Loading weights (Origins $U$) and Unloading weights (Destinations $V^T$) across NUTS3 regions.")
    
    col1, col2 = st.columns(2)
    
    # 1. Left Singular Vector Map (U)
    df_u = pd.DataFrame({'NUTS_ID': origins, 'Weight': u_vec})
    gdf_u = gdf_nuts.merge(df_u, on='NUTS_ID', how='inner')
    
    with col1:
        st.markdown("#### Origin Weights ($U$)")
        u_min = gdf_u['Weight'].min()
        u_max = gdf_u['Weight'].max()
        has_neg_u = u_min < -1e-4
        
        if has_neg_u:
            u_limit = max(abs(u_min), abs(u_max))
            if u_limit == 0 or np.isnan(u_limit):
                u_limit = 1.0
            range_color = [-u_limit, u_limit]
            scale_u = berlin_colors
        else:
            range_color = [0, u_max]
            scale_u = acton_colors
            
        fig_u = px.choropleth_mapbox(
            gdf_u,
            geojson=gdf_u.__geo_interface__,
            locations='NUTS_ID',
            color='Weight',
            color_continuous_scale=scale_u,
            range_color=range_color,
            mapbox_style="carto-darkmatter",
            center=dict(lat=51.5, lon=6.5),
            zoom=5.5,
            featureidkey="properties.NUTS_ID",
            height=500
        )
        fig_u.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            coloraxis_colorbar=dict(title="Weight", tickfont=dict(color="#ffffff")),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_u, use_container_width=True)
        
    # 2. Right Singular Vector Map (Vt)
    df_v = pd.DataFrame({'NUTS_ID': destinations, 'Weight': v_vec})
    gdf_v = gdf_nuts.merge(df_v, on='NUTS_ID', how='inner')
    
    with col2:
        st.markdown("#### Destination Weights ($V^T$)")
        v_min = gdf_v['Weight'].min()
        v_max = gdf_v['Weight'].max()
        has_neg_v = v_min < -1e-4
        
        if has_neg_v:
            v_limit = max(abs(v_min), abs(v_max))
            if v_limit == 0 or np.isnan(v_limit):
                v_limit = 1.0
            range_color = [-v_limit, v_limit]
            scale_v = berlin_colors
        else:
            range_color = [0, v_max]
            scale_v = acton_colors
            
        fig_v = px.choropleth_mapbox(
            gdf_v,
            geojson=gdf_v.__geo_interface__,
            locations='NUTS_ID',
            color='Weight',
            color_continuous_scale=scale_v,
            range_color=range_color,
            mapbox_style="carto-darkmatter",
            center=dict(lat=51.5, lon=6.5),
            zoom=5.5,
            featureidkey="properties.NUTS_ID",
            height=500
        )
        fig_v.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            coloraxis_colorbar=dict(title="Weight", tickfont=dict(color="#ffffff")),
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )
        st.plotly_chart(fig_v, use_container_width=True)
        
    # Data tables showing top regions
    st.markdown("### Top Contributing NUTS3 Regions")
    tab_col1, tab_col2 = st.columns(2)
    
    with tab_col1:
        st.markdown("**Origins with Strongest Weights**")
        df_u_sorted = df_u.sort_values(by="Weight", key=abs, ascending=False).head(10)
        # Add NUTS names
        df_u_sorted = df_u_sorted.merge(gdf_nuts[['NUTS_ID', 'NUTS_NAME']], on='NUTS_ID', how='left')
        st.dataframe(df_u_sorted[['NUTS_ID', 'NUTS_NAME', 'Weight']], use_container_width=True)
        
    with tab_col2:
        st.markdown("**Destinations with Strongest Weights**")
        df_v_sorted = df_v.sort_values(by="Weight", key=abs, ascending=False).head(10)
        # Add NUTS names
        df_v_sorted = df_v_sorted.merge(gdf_nuts[['NUTS_ID', 'NUTS_NAME']], on='NUTS_ID', how='left')
        st.dataframe(df_v_sorted[['NUTS_ID', 'NUTS_NAME', 'Weight']], use_container_width=True)

with tab3:
    st.subheader("Singular Value Distribution (Scree Space)")
    st.markdown("Check the overall distribution of singular values to understand how many dimensions capture the primary dynamics.")
    
    # Prepare scree plot data
    df_scree = pd.DataFrame({
        'Rank': np.arange(1, len(s) + 1),
        'Singular Value': s,
        'Variance Explained (%)': (s**2) / total_variance * 100,
        'Cumulative Variance (%)': np.cumsum(s**2) / total_variance * 100
    })
    
    # Bar Chart for Singular Value
    fig_scree = px.bar(
        df_scree,
        x='Rank',
        y='Variance Explained (%)',
        color='Variance Explained (%)',
        color_continuous_scale=acton_colors,
        text=df_scree['Variance Explained (%)'].apply(lambda x: f"{x:.1f}%"),
        title="Scree Plot: Percentage of Variance Explained per Dimension"
    )
    
    # Highlight selected rank
    fig_scree.update_traces(
        marker_line_color='rgb(255,255,255)',
        marker_line_width=np.where(df_scree['Rank'] == selected_dim, 2, 0).tolist(),
        textposition='outside'
    )
    
    fig_scree.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=450
    )
    
    st.plotly_chart(fig_scree, use_container_width=True)
    
    # Cumulative Variance Line Chart
    fig_cum = px.line(
        df_scree,
        x='Rank',
        y='Cumulative Variance (%)',
        markers=True,
        title="Cumulative Variance Explained"
    )
    fig_cum.update_traces(line_color='#5e81ac')
    fig_cum.update_layout(
        template="plotly_dark",
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350
    )
    st.plotly_chart(fig_cum, use_container_width=True)
