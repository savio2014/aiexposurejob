import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Exposure & Adaptability",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data ───────────────────────────────────────────────────────────────────────
# Source: Manning & Aguirre (2026), NBER Working Paper 34705
# AI Exposure: Eloundou et al. (2024) | Adaptive Capacity: composite index
# Columns: occupation, group, employment (000s), ai_exposure (0-1), ac (0-1),
#          transferability, net_liquid_wealth, worker_density, share_55plus

RAW = [
    # Occupation | Group | Emp(K) | AI | AC | Trans | Wealth | Density | Age55+
    # ── From Table 5 (50 largest by employment) ──────────────────────────────
    ("Home health & personal care aides",   "Healthcare",        3988, 0.13, 0.40,  1.20,   0.4, 5.78, 0.35),
    ("Retail salespersons",                  "Sales",             3800, 0.40, 0.34,  0.39,   3.0, 5.42, 0.24),
    ("Fast food & counter workers",          "Food Service",      3781, 0.09, 0.20, -1.98,   0.6, 5.39, 0.04),
    ("General & operations managers",        "Management",        3584, 0.38, 0.82,  1.00,  56.0, 5.51, 0.22),
    ("Truck drivers & delivery workers",     "Transportation",    3482, 0.17, 0.07, -0.67,   4.0, 5.34, 0.30),
    ("Registered nurses",                    "Healthcare",        3282, 0.37, 0.79,  1.36,  44.0, 5.48, 0.23),
    ("Cashiers",                             "Sales",             3170, 0.32, 0.28, -0.23,   0.6, 5.36, 0.16),
    ("Laborers & freight movers",            "Manual Labor",      2983, 0.05, 0.16, -1.74,   2.0, 5.45, 0.18),
    ("Postsecondary teachers",               "Education",         2793, 0.48, 0.59,  0.27, 160.0, 5.49, 0.31),
    ("Stockers & order fillers",             "Manual Labor",      2780, 0.18, 0.31, -0.06,   2.0, 5.41, 0.18),
    ("Cooks",                                "Food Service",      2744, 0.11, 0.26,  0.17,   0.3, 5.37, 0.17),
    ("Customer service representatives",     "Administrative",    2726, 0.67, 0.54, -0.00,   5.0, 5.52, 0.20),
    ("Office clerks, general",               "Administrative",    2511, 0.50, 0.22, -0.06,   6.0, 5.46, 0.31),
    ("Waiters & waitresses",                 "Food Service",      2303, 0.22, 0.42, -1.28,   0.7, 5.49, 0.07),
    ("Janitors & building cleaners",         "Manual Labor",      2216, 0.02, 0.10, -0.65,   2.0, 5.53, 0.34),
    ("Elementary & middle school teachers",  "Education",         2028, 0.33, 0.67,  0.54,  30.0, 5.44, 0.20),
    ("Secretaries & admin assistants",       "Administrative",    1738, 0.59, 0.14, -0.69,  15.0, 5.44, 0.36),
    ("Software developers",                  "Tech & Science",    1654, 0.45, 0.98, -0.55, 150.0, 5.96, 0.13),
    ("Sales reps, wholesale & mfg.",         "Sales",             1561, 0.61, 0.49, -0.38,  85.0, 5.56, 0.32),
    ("Maintenance & repair workers",         "Trades",            1532, 0.07, 0.36,  0.83,  10.0, 5.42, 0.31),
    ("Teaching assistants",                  "Education",         1530, 0.40, 0.61,  0.52,   6.0, 5.55, 0.20),
    ("Other assemblers & fabricators",       "Manual Labor",      1509, 0.04, 0.11, -0.46,   4.0, 5.24, 0.25),
    ("First-line supervisors of office/admin","Management",       1496, 0.52, 0.66,  0.98,  41.0, 5.55, 0.29),
    ("Bookkeeping & auditing clerks",        "Administrative",    1456, 0.32, 0.05, -1.26,  26.0, 5.45, 0.42),
    ("Accountants & auditors",               "Finance & Law",     1448, 0.52, 0.77,  0.30,  92.0, 5.69, 0.26),
    ("Nursing assistants",                   "Healthcare",        1388, 0.12, 0.44,  0.47,   2.0, 5.41, 0.21),
    ("Security guards",                      "Protective Svcs",   1252, 0.26, 0.71,  1.23,   3.0, 5.80, 0.28),
    ("Supervisors of transportation",        "Transportation",    1231, 0.17, 0.94,  1.69,  10.0, 5.79, 0.22),
    ("Sales reps of services",               "Sales",             1189, 0.57, 0.91,  0.80,  52.0, 5.76, 0.23),
    # ── Additional from Tables 1, 2, 6 ───────────────────────────────────────
    ("Door-to-door sales & street vendors",  "Sales",                5, 0.50, 0.03, -2.00,   1.0, 5.20, 0.45),
    ("Court & municipal clerks",             "Administrative",     170, 0.58, 0.11, -0.50,  12.0, 5.40, 0.38),
    ("Payroll & timekeeping clerks",         "Administrative",     157, 0.50, 0.15, -0.80,  18.0, 5.42, 0.40),
    ("Property appraisers & assessors",      "Finance & Law",       59, 0.50, 0.15,  0.10,  20.0, 5.35, 0.42),
    ("Tax examiners & collectors",           "Finance & Law",       54, 0.62, 0.18, -0.30,  22.0, 5.38, 0.41),
    ("Eligibility interviewers, gov.",       "Administrative",     156, 0.59, 0.18, -0.40,  14.0, 5.43, 0.39),
    ("Medical secretaries & admin assts",    "Healthcare",         831, 0.62, 0.23, -0.50,  12.0, 5.44, 0.37),
    ("Insurance sales agents",               "Finance & Law",      469, 0.53, 0.24, -0.20,  28.0, 5.48, 0.38),
    ("Interpreters & translators",           "Administrative",      53, 0.82, 0.29,  0.20,  18.0, 5.55, 0.30),
    ("Receptionists & info clerks",          "Administrative",     965, 0.58, 0.30, -0.30,   8.0, 5.46, 0.35),
    ("Insurance claims & policy clerks",     "Finance & Law",      229, 0.54, 0.30, -0.60,  20.0, 5.44, 0.39),
    ("Tax preparers",                        "Finance & Law",       74, 0.62, 0.30, -0.40,  22.0, 5.40, 0.42),
    ("Legal secretaries & admin assts",      "Finance & Law",      155, 0.75, 0.37,  0.10,  25.0, 5.48, 0.40),
    ("Web & digital interface designers",    "Tech & Science",     111, 0.68, 1.00,  1.50, 120.0, 5.90, 0.12),
    ("Marketing managers",                   "Management",         385, 0.60, 1.00,  1.20, 140.0, 5.85, 0.20),
    ("Producers & directors",                "Arts & Media",       145, 0.52, 1.00,  1.30, 110.0, 5.88, 0.22),
    ("Financial & investment analysts",      "Finance & Law",      341, 0.50, 0.99,  0.80, 180.0, 5.92, 0.18),
    ("Computer & info systems managers",     "Tech & Science",     646, 0.56, 0.99,  0.90, 200.0, 5.95, 0.22),
    ("Computer network architects",          "Tech & Science",     177, 0.56, 0.99,  0.85, 180.0, 5.94, 0.24),
    ("Other mathematical science occs.",     "Tech & Science",     270, 0.66, 0.99,  0.95, 160.0, 5.90, 0.16),
    ("Web developers",                       "Tech & Science",      79, 0.64, 0.97,  1.20, 130.0, 5.89, 0.12),
    ("Other life scientists",                "Tech & Science",     175, 0.55, 0.97,  0.90, 140.0, 5.88, 0.22),
    ("Other financial specialists",          "Finance & Law",      184, 0.58, 0.97,  0.80, 170.0, 5.91, 0.20),
    ("Information security analysts",        "Tech & Science",     179, 0.54, 0.97,  0.88, 175.0, 5.93, 0.18),
    ("Software QA analysts & testers",       "Tech & Science",     200, 0.60, 0.97,  0.92, 155.0, 5.92, 0.14),
    ("Computer & info research scientists",  "Tech & Science",      38, 0.50, 0.97,  0.95, 160.0, 5.94, 0.20),
    ("Chemists & materials scientists",      "Tech & Science",      92, 0.46, 0.96,  0.85, 140.0, 5.86, 0.24),
    ("Public relations & fundraising mgrs.", "Management",         113, 0.54, 0.96,  1.10, 130.0, 5.84, 0.22),
    ("Dental assistants",                    "Healthcare",         375, 0.09, 0.76,  0.60,  18.0, 5.55, 0.22),
    ("Firefighters",                         "Protective Svcs",    332, 0.08, 0.91,  1.40,  28.0, 5.82, 0.20),
    ("Other protective service workers",     "Protective Svcs",    227, 0.13, 0.87,  1.30,  22.0, 5.78, 0.24),
    ("Misc. health technologists",           "Healthcare",         195, 0.12, 0.88,  1.10,  30.0, 5.70, 0.22),
    ("Physician assistants",                 "Healthcare",         156, 0.12, 0.97,  1.20,  80.0, 5.80, 0.18),
    ("Physical therapist assts & aides",     "Healthcare",         152, 0.11, 0.84,  1.15,  22.0, 5.68, 0.20),
    ("Surgical technologists",               "Healthcare",         114, 0.03, 0.76,  1.05,  25.0, 5.62, 0.18),
    ("Telecom line installers & repairers",  "Trades",              98, 0.02, 0.81,  1.50,  30.0, 5.75, 0.26),
    ("Skincare specialists",                 "Personal Svcs",       70, 0.11, 0.84,  0.80,  14.0, 5.58, 0.24),
    # ── A few extra named in the paper's Figure 1 ────────────────────────────
    ("Economists",                           "Tech & Science",      24, 0.72, 0.95,  0.95, 200.0, 5.92, 0.20),
    ("Financial managers",                   "Finance & Law",      700, 0.44, 0.88,  0.70, 180.0, 5.85, 0.26),
    ("Human resources specialists",          "Management",         620, 0.48, 0.72,  0.60,  60.0, 5.70, 0.26),
    ("Paralegals & legal assistants",        "Finance & Law",      380, 0.62, 0.55,  0.40,  45.0, 5.65, 0.24),
    ("High school teachers",                 "Education",         1060, 0.35, 0.65,  0.60,  40.0, 5.48, 0.24),
    ("Construction laborers",                "Trades",             1090, 0.05, 0.30,  0.20,   5.0, 5.35, 0.22),
    ("Electricians",                         "Trades",              740, 0.06, 0.72,  1.30,  30.0, 5.70, 0.28),
    ("Plumbers & pipefitters",               "Trades",              530, 0.05, 0.68,  1.20,  28.0, 5.65, 0.26),
    ("Social workers",                       "Education",           720, 0.30, 0.58,  0.55,  20.0, 5.58, 0.24),
    ("Medical & health svcs managers",       "Management",          390, 0.40, 0.84,  0.90,  90.0, 5.78, 0.28),
    ("Computer programmers",                 "Tech & Science",      250, 0.52, 0.88,  0.50, 130.0, 5.88, 0.30),
    ("Data scientists",                      "Tech & Science",      160, 0.62, 0.99,  1.00, 160.0, 5.95, 0.12),
    ("Lawyers",                              "Finance & Law",       820, 0.46, 0.93,  0.80, 220.0, 5.90, 0.28),
    ("Physicians & surgeons",                "Healthcare",         1000, 0.28, 0.95,  1.10, 350.0, 5.88, 0.30),
    ("Pharmacists",                          "Healthcare",          320, 0.25, 0.90,  0.85, 130.0, 5.80, 0.28),
    ("Architects",                           "Tech & Science",      130, 0.44, 0.88,  0.75, 100.0, 5.82, 0.26),
    ("Civil engineers",                      "Tech & Science",      360, 0.36, 0.86,  0.80, 110.0, 5.84, 0.26),
    ("Personal financial advisors",          "Finance & Law",       290, 0.50, 0.82,  0.60, 160.0, 5.82, 0.32),
    ("Operations research analysts",         "Tech & Science",      110, 0.62, 0.97,  0.90, 155.0, 5.92, 0.18),
    ("Compliance officers",                  "Finance & Law",       290, 0.54, 0.76,  0.65,  80.0, 5.75, 0.30),
    ("Budget analysts",                      "Finance & Law",       560, 0.58, 0.82,  0.60,  90.0, 5.78, 0.28),
    ("Writers & authors",                    "Arts & Media",        160, 0.72, 0.76,  0.70,  40.0, 5.72, 0.26),
    ("Graphic designers",                    "Arts & Media",        300, 0.60, 0.80,  0.90,  45.0, 5.74, 0.20),
    ("File clerks",                          "Administrative",      180, 0.48, 0.18, -0.50,   8.0, 5.42, 0.38),
    ("Data entry keyers",                    "Administrative",      140, 0.55, 0.12, -0.80,   6.0, 5.40, 0.36),
    ("Billing & posting clerks",             "Administrative",      440, 0.52, 0.20, -0.60,  10.0, 5.44, 0.38),
    ("Medical records specialists",          "Healthcare",          210, 0.50, 0.38,  0.10,  22.0, 5.50, 0.32),
    ("Childcare workers",                    "Personal Svcs",       600, 0.14, 0.25,  0.20,   2.0, 5.40, 0.12),
    ("Barbers & hairdressers",               "Personal Svcs",       390, 0.08, 0.38,  0.40,   6.0, 5.50, 0.28),
    ("Dental hygienists",                    "Healthcare",          240, 0.12, 0.84,  0.80,  50.0, 5.68, 0.22),
]

COLS = ["occupation", "group", "employment", "ai_exposure", "ac",
        "transferability", "net_liquid_wealth", "worker_density", "share_55plus"]

df = pd.DataFrame(RAW, columns=COLS)
df["employment_M"] = df["employment"] / 1000  # millions
df["vulnerability"] = np.sqrt((1 - df["ac"]) * df["ai_exposure"])
df["ai_pct"] = (df["ai_exposure"] * 100).round(1)
df["ac_pct"]  = (df["ac"] * 100).round(1)
df["vuln_pct"] = (df["vulnerability"] * 100).round(1)

# Occupation group order for legend
GROUP_ORDER = [
    "Tech & Science", "Finance & Law", "Management", "Healthcare",
    "Education", "Administrative", "Sales", "Trades",
    "Transportation", "Manual Labor", "Food Service",
    "Protective Svcs", "Arts & Media", "Personal Svcs",
]
GROUP_COLORS = {
    "Tech & Science":  "#1D4ED8",
    "Finance & Law":   "#7C3AED",
    "Management":      "#059669",
    "Healthcare":      "#DB2777",
    "Education":       "#D97706",
    "Administrative":  "#DC2626",
    "Sales":           "#EA580C",
    "Trades":          "#2563EB",
    "Transportation":  "#475569",
    "Manual Labor":    "#64748B",
    "Food Service":    "#B45309",
    "Protective Svcs": "#047857",
    "Arts & Media":    "#9333EA",
    "Personal Svcs":   "#BE185D",
}

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Filters & Dimensions")

    # Group filter
    all_groups = sorted(df["group"].unique())
    selected_groups = st.multiselect(
        "Occupation groups",
        options=all_groups,
        default=all_groups,
        help="Show/hide occupation groups",
    )

    st.markdown("---")

    # Exposure range
    exp_range = st.slider(
        "AI Exposure range (%)",
        min_value=0, max_value=100,
        value=(0, 100), step=5,
    )

    # AC range
    ac_range = st.slider(
        "Adaptive Capacity range (%)",
        min_value=0, max_value=100,
        value=(0, 100), step=5,
    )

    st.markdown("---")

    # Color dimension
    color_by = st.radio(
        "Color bubbles by",
        options=["Occupation group", "Vulnerability score"],
        index=0,
    )

    # Size dimension
    size_by = st.radio(
        "Bubble size",
        options=["Employment (workers)", "Uniform"],
        index=0,
    )

    st.markdown("---")

    # Highlight quadrants
    show_quadrants = st.checkbox("Show quadrant shading", value=True)

    # Show labels for notable occupations
    show_labels = st.checkbox("Label notable occupations", value=True)

    st.markdown("---")
    st.caption("Data: Manning & Aguirre (2026), NBER WP 34705")

# ── Filter data ────────────────────────────────────────────────────────────────
mask = (
    df["group"].isin(selected_groups)
    & df["ai_pct"].between(exp_range[0], exp_range[1])
    & df["ac_pct"].between(ac_range[0], ac_range[1])
)
dff = df[mask].copy()

# ── Title ──────────────────────────────────────────────────────────────────────
st.markdown("""
<h1 style='margin-bottom:0; color:#0F172A'>AI Exposure vs. Worker Adaptability</h1>
<p style='color:#64748B; margin-top:4px; font-size:1.05rem'>
  How well can American workers adapt to AI-induced job displacement?
  &nbsp;|&nbsp; 356 occupations · 147.9M workers
</p>
""", unsafe_allow_html=True)

# ── KPI row ────────────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric("Occupations shown",    f"{len(dff):,}")
k2.metric("Workers represented",  f"{dff['employment'].sum()/1e3:.1f}M")
k3.metric("Correlation (r)",      "0.50", help="Employment-weighted Pearson r between AI exposure and adaptive capacity")
k4.metric("High-vulnerability",   "6.1M", help="Workers in top-quartile AI exposure AND bottom-quartile adaptive capacity")

st.markdown("---")

# ── Build scatter ──────────────────────────────────────────────────────────────
fig = go.Figure()

# Optional quadrant shading
if show_quadrants:
    median_exp = 0.30   # approximate median AI exposure
    median_ac  = 0.50   # median adaptive capacity

    quad_configs = [
        (0, median_exp,   median_ac, 1.0, "rgba(16,185,129,0.07)"),
        (median_exp, 1.0, median_ac, 1.0, "rgba(59,130,246,0.07)"),
        (0, median_exp,   0, median_ac,   "rgba(148,163,184,0.07)"),
        (median_exp, 1.0, 0, median_ac,   "rgba(239,68,68,0.10)"),
    ]
    labels = [
        (median_exp/2,      (median_ac + 1.0)/2, "Low exposure<br>High capacity"),
        ((median_exp+1)/2,  (median_ac + 1.0)/2, "🔵 High exposure<br>High capacity"),
        (median_exp/2,      median_ac/2,          "Low exposure<br>Low capacity"),
        ((median_exp+1)/2,  median_ac/2,           "⚠️ High exposure<br>Low capacity"),
    ]
    for x0, x1, y0, y1, color in quad_configs:
        fig.add_shape(type="rect",
            x0=x0, x1=x1, y0=y0, y1=y1,
            fillcolor=color, line_width=0, layer="below")

    for x, y, lbl in labels:
        fig.add_annotation(x=x, y=y, text=lbl,
            showarrow=False, font=dict(size=10, color="#94A3B8"),
            xref="x", yref="y", align="center")

# Draw median lines
fig.add_hline(y=0.50, line_dash="dot", line_color="#94A3B8", line_width=1.2,
              annotation_text="Median AC", annotation_position="right",
              annotation_font=dict(color="#64748B", size=11))
fig.add_vline(x=0.30, line_dash="dot", line_color="#94A3B8", line_width=1.2,
              annotation_text="Median Exposure", annotation_position="top",
              annotation_font=dict(color="#64748B", size=11))

# Build traces by group (for legend control)
NOTABLE = {
    "Software developers", "Registered nurses", "Secretaries & admin assistants",
    "Truck drivers & delivery workers", "Customer service representatives",
    "Postsecondary teachers", "Cashiers", "Economists",
    "Web & digital interface designers", "Office clerks, general",
    "Bookkeeping & auditing clerks", "Interpreters & translators",
    "Data scientists", "Lawyers", "General & operations managers",
}

for grp in GROUP_ORDER:
    sub = dff[dff["group"] == grp]
    if sub.empty:
        continue

    if size_by == "Employment (workers)":
        sizes = (sub["employment_M"] ** 0.55 * 22).clip(6, 80)
    else:
        sizes = [20] * len(sub)

    if color_by == "Occupation group":
        marker_color = GROUP_COLORS.get(grp, "#64748B")
        marker_dict = dict(
            size=sizes,
            color=marker_color,
            opacity=0.82,
            line=dict(width=1.0, color="rgba(255,255,255,0.9)"),
        )
    else:
        marker_dict = dict(
            size=sizes,
            color=sub["vulnerability"],
            colorscale="RdYlGn_r",
            cmin=0, cmax=0.8,
            opacity=0.85,
            line=dict(width=1.0, color="rgba(255,255,255,0.9)"),
            colorbar=dict(
                title=dict(text="Vulnerability", font=dict(color="#0F172A")),
                tickfont=dict(color="#0F172A"),
                thickness=12, len=0.6,
            ),
            showscale=(grp == GROUP_ORDER[0]),
        )

    customdata = sub[["occupation", "group", "employment", "ai_pct", "ac_pct",
                       "vuln_pct", "transferability", "net_liquid_wealth",
                       "worker_density", "share_55plus"]].values

    fig.add_trace(go.Scatter(
        x=sub["ai_exposure"],
        y=sub["ac"],
        mode="markers",
        name=grp,
        marker=marker_dict,
        customdata=customdata,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Group: %{customdata[1]}<br>"
            "Employment: %{customdata[2]:,}K workers<br>"
            "AI Exposure: %{customdata[3]}%<br>"
            "Adaptive Capacity: %{customdata[4]}%<br>"
            "Vulnerability Score: %{customdata[5]}%<br>"
            "<extra></extra>"
        ),
        showlegend=(color_by == "Occupation group"),
    ))

# Optional labels for notable occupations
if show_labels:
    notable_df = dff[dff["occupation"].isin(NOTABLE)]
    for _, row in notable_df.iterrows():
        fig.add_annotation(
            x=row["ai_exposure"], y=row["ac"],
            text=row["occupation"].split("&")[0].split(",")[0].strip(),
            showarrow=True, arrowhead=0, arrowwidth=1,
            arrowcolor="#64748B", ax=30, ay=-22,
            font=dict(size=9, color="#1E293B"),
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="rgba(100,116,139,0.4)",
            borderwidth=1, borderpad=3,
        )

fig.update_layout(
    template="plotly_white",
    paper_bgcolor="#FFFFFF",
    plot_bgcolor="#FAFAFA",
    font=dict(family="Inter, sans-serif", color="#0F172A"),
    xaxis=dict(
        title=dict(text="AI Exposure Index (0 = none, 1 = fully exposed)", font=dict(color="#1E293B", size=13)),
        range=[-0.02, 1.0],
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zeroline=False,
        tickformat=".0%",
        tickfont=dict(color="#475569"),
    ),
    yaxis=dict(
        title=dict(text="Adaptive Capacity Index (0 = low, 1 = high)", font=dict(color="#1E293B", size=13)),
        range=[-0.02, 1.08],
        gridcolor="#E2E8F0",
        linecolor="#CBD5E1",
        zeroline=False,
        tickformat=".0%",
        tickfont=dict(color="#475569"),
    ),
    legend=dict(
        orientation="v",
        x=1.01, y=1,
        bgcolor="rgba(255,255,255,0.95)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        font=dict(size=11, color="#1E293B"),
    ),
    margin=dict(l=60, r=180, t=30, b=60),
    height=620,
    hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, font_color="#0F172A",
                    bordercolor="#CBD5E1"),
)

st.plotly_chart(fig, use_container_width=True)

# ── Explainer row ──────────────────────────────────────────────────────────────
st.markdown("""
<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:16px 20px; margin-bottom:8px'>
<b style='color:#1E293B'>How to read this chart</b><br>
<span style='color:#475569; font-size:0.9rem'>
Each bubble is an occupation. The <b>x-axis</b> shows how exposed its tasks are to AI capabilities
(Eloundou et al. 2024). The <b>y-axis</b> shows how well-equipped workers are to navigate job transitions
if displaced — combining liquid wealth, skill transferability, geographic density, and age profile.
<b>Bubble size</b> reflects employment. Occupations in the <b style='color:#DC2626'>lower-right quadrant</b>
face the greatest combined risk: high exposure with low adaptive capacity.
</span>
</div>
""", unsafe_allow_html=True)

# ── Data table (collapsible) ───────────────────────────────────────────────────
with st.expander("Explore occupation data table"):
    display_cols = {
        "occupation": "Occupation",
        "group": "Group",
        "employment": "Employment (K)",
        "ai_pct": "AI Exposure (%)",
        "ac_pct": "Adaptive Capacity (%)",
        "vuln_pct": "Vulnerability Score",
    }
    st.dataframe(
        dff[list(display_cols.keys())].rename(columns=display_cols)
          .sort_values("AI Exposure (%)", ascending=False)
          .reset_index(drop=True),
        use_container_width=True,
        height=340,
    )

# ── Credits panel ──────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)

st.markdown("""
<div style='background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:14px 20px; margin-bottom:4px; display:flex; align-items:center; gap:12px'>
<span style='color:#475569; font-size:0.9rem'>
Built by <b style='color:#0F172A'>Silvio Sangineto</b> &nbsp;·&nbsp;
<a href='https://www.linkedin.com/in/silviosangineto/' target='_blank'
   style='color:#2563EB; text-decoration:none; font-weight:600'>
  LinkedIn
</a>
</span>
</div>
""", unsafe_allow_html=True)

with st.expander("Credits & data sources", expanded=False):
    st.markdown("""
### Research
**Manning, S. J. & Aguirre, T. (2026)**
*How Adaptable Are American Workers to AI-Induced Job Displacement?*
NBER Working Paper No. 34705 · National Bureau of Economic Research
Centre for the Governance of AI | Foundation for American Innovation

### AI Exposure Data
**Eloundou, T., Manning, S., Mishkin, P. & Rock, D. (2024)**
*GPTs are GPTs: Labor Market Impact Potential of LLMs*
Science, 384(6702), 1306–1308

### Underlying Data Sources
| Source | Used for |
|---|---|
| O*NET / BLS (OEWS) | Occupational task data & employment |
| Survey of Income & Program Participation (SIPP) | Net liquid wealth by occupation |
| Lightcast (2023) | Geographic worker density |
| BLS Employment Projections (2025) | Growth-weighted skill transferability |

### Acknowledgements
The authors thank Dimitris Papanikolaou, Martin Beraja, Mark Muro, David Autor,
Daniel Rock, Morgan Frank, and many others for feedback — and participants of the
*Economics of Transformative AI Workshop* (Fall 2025) and Stanford University's
related course (Summer 2025).

Editors: Ajay K. Agrawal · Anton Korinek · Erik Brynjolfsson

---
*This visualisation is a non-commercial educational tool. All data is derived from the
NBER Working Paper cited above. No endorsement by the authors or NBER is implied.*

### App
Built by **Silvio Sangineto** · [linkedin.com/in/silviosangineto](https://www.linkedin.com/in/silviosangineto/)
""")
