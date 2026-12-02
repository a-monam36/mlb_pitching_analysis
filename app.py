import os
import streamlit as st
import pandas as pd
import numpy as np
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------
# Page Configuration & Custom Theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="Toronto Blue Jays | 2025 Postseason Pitching Analytics",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #F8F9FB;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 4px 14px rgba(19, 74, 142, 0.08);
        border-top: 4px solid #134A8E;
        text-align: center;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #556987;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 2.0rem;
        font-weight: 800;
        color: #134A8E;
        margin: 6px 0;
    }
    .metric-subtext {
        font-size: 0.82rem;
        color: #8896AB;
    }
    .card-accent-red { border-top: 4px solid #E8291C; }
    .card-accent-cyan { border-top: 4px solid #53ACDC; }
    .card-accent-navy { border-top: 4px solid #1D2D5C; }

    .header-banner {
        background: linear-gradient(135deg, #134A8E 0%, #1D2D5C 100%);
        color: white;
        padding: 24px 30px;
        border-radius: 14px;
        margin-bottom: 24px;
        box-shadow: 0 6px 20px rgba(19, 74, 142, 0.25);
    }
    .header-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0;
        color: #FFFFFF;
    }
    .header-subtitle {
        font-size: 1.0rem;
        color: #E0E7FF;
        margin-top: 6px;
    }
    .header-badge {
        display: inline-block;
        background-color: #E8291C;
        color: white;
        font-size: 0.75rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 20px;
        text-transform: uppercase;
        letter-spacing: 0.8px;
        margin-bottom: 8px;
    }
    .insight-box {
        background-color: #EFF6FF;
        border-left: 5px solid #134A8E;
        padding: 16px 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        font-size: 0.95rem;
        color: #1E293B;
    }
    .recommendation-box {
        background-color: #FEF2F2;
        border-left: 5px solid #E8291C;
        padding: 16px 20px;
        border-radius: 0 10px 10px 0;
        margin: 15px 0;
        font-size: 0.95rem;
        color: #991B1B;
    }
</style>
""", unsafe_allow_html=True)

MIN_PITCHES = 100

# ---------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_preprocess_data():
    csv_file = 'Data_MLB_2025_StatcastPostseason_PitchByPitch_20251102a.csv'
    if not os.path.exists(csv_file):
        st.error(f"Dataset file '{csv_file}' was not found in the root directory.")
        st.stop()

    df = pd.read_csv(csv_file)

    # 1. Determine pitching team (Home pitches Top, Away pitches Bot)
    df['pitching_team'] = df['home_team'].where(df['inning_topbot'].eq('Top'), df['away_team'])

    # 2. Filter for Toronto Blue Jays (TOR) 2025 Postseason & drop all-null columns
    tor_df = df[(df['pitching_team'] == 'TOR') & (df['game_year'] == 2025)].copy()
    empty_cols = tor_df.columns[tor_df.isna().all()]
    tor_df = tor_df.drop(columns=empty_cols)
    tor_df = tor_df.dropna(subset=['pitcher', 'player_name', 'pitch_type']).copy()

    # 3. Count & Game State Definitions
    tor_df['count'] = tor_df['balls'].astype(str) + '-' + tor_df['strikes'].astype(str)
    tor_df['is_runner_on'] = (
        tor_df['on_1b'].notna() | tor_df['on_2b'].notna() | tor_df['on_3b'].notna()
    )
    tor_df['runner_state'] = np.where(tor_df['is_runner_on'], 'Runners On', 'Bases Empty')
    tor_df['runners_outs'] = (
        tor_df['is_runner_on'].astype(str) + '-' + tor_df['outs_when_up'].fillna(0).astype(int).astype(str)
    )

    # 4. Swing and Whiff Definitions (Matches Q3 Notebook)
    whiff_descriptions = ['swinging_strike', 'swinging_strike_blocked', 'missed_bunt']
    swing_descriptions = whiff_descriptions + [
        'foul', 'foul_tip', 'foul_bunt', 'bunt_foul_tip', 'hit_into_play'
    ]
    tor_df['is_swing'] = tor_df['description'].isin(swing_descriptions)
    tor_df['is_whiff'] = tor_df['description'].isin(whiff_descriptions)

    # 5. Previous Pitch within Same At-Bat (Matches A5 Transition Matrix)
    tor_df = tor_df.sort_values(['game_pk', 'at_bat_number', 'pitch_number']).reset_index(drop=True)
    tor_df['prev_pitch_type'] = tor_df.groupby(['game_pk', 'at_bat_number'])['pitch_type'].shift(1)

    return tor_df


def pearson_test_with_ci(x, y):
    """Return Pearson r, t-stat, p-value, and 95% Fisher-z confidence interval."""
    n = len(x)
    r, p_val = stats.pearsonr(x, y)
    if n > 2 and abs(r) < 1:
        t_stat = r * np.sqrt((n - 2) / (1 - r ** 2))
    else:
        t_stat = np.nan
    if n > 3 and abs(r) < 1:
        z = np.arctanh(r)
        se = 1 / np.sqrt(n - 3)
        ci_low, ci_high = np.tanh([z - 1.96 * se, z + 1.96 * se])
    else:
        ci_low, ci_high = np.nan, np.nan
    return r, t_stat, p_val, ci_low, ci_high


tor_raw = load_and_preprocess_data()
all_pitchers = sorted(list(tor_raw['player_name'].dropna().unique()))
tor = tor_raw.copy()

# ---------------------------------------------------------
# Header Banner
# ---------------------------------------------------------
st.markdown("""
<div class="header-banner">
    <span class="header-badge">MATH 1130 | Group A</span>
    <h1 class="header-title">Toronto Blue Jays 2025 Postseason Pitching Analytics</h1>
    <p class="header-subtitle">How predictable were Blue Jays pitchers in the 2025 postseason, and did being predictable hurt their results?</p>
</div>
""", unsafe_allow_html=True)

if len(tor) == 0:
    st.warning("No pitches match the current filter combination.")
    st.stop()

# ---------------------------------------------------------
# Executive KPI Cards
# ---------------------------------------------------------
total_pitches = len(tor)
total_swings = int(tor['is_swing'].sum())
total_whiffs = int(tor['is_whiff'].sum())
whiff_rate = (total_whiffs / total_swings * 100) if total_swings > 0 else 0.0

balls_in_play = tor[tor['description'].eq('hit_into_play')]
measured_bip = int(balls_in_play['launch_speed'].count())
avg_ev = balls_in_play['launch_speed'].mean() if measured_bip > 0 else 0.0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Pitches Analyzed</div>
        <div class="metric-value">{total_pitches:,}</div>
        <div class="metric-subtext">{tor['player_name'].nunique()} Blue Jays Pitchers</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card card-accent-red">
        <div class="metric-label">Whiff Rate</div>
        <div class="metric-value">{whiff_rate:.1f}%</div>
        <div class="metric-subtext">{total_whiffs:,} Misses / {total_swings:,} Swings</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card card-accent-cyan">
        <div class="metric-label">Avg Exit Velocity</div>
        <div class="metric-value">{avg_ev:.1f} <span style="font-size:1.1rem;font-weight:600;">mph</span></div>
        <div class="metric-subtext">{measured_bip:,} Measured Balls in Play</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown(f"""
    <div class="metric-card card-accent-navy">
        <div class="metric-label">Avg Release Speed</div>
        <div class="metric-value">{tor['release_speed'].mean():.1f} <span style="font-size:1.1rem;font-weight:600;">mph</span></div>
        <div class="metric-subtext">Max: {tor['release_speed'].max():.1f} mph</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------
# 5 Focused Tabs
# ---------------------------------------------------------
tab_overview, tab_pred, tab_outcomes, tab_traits, tab_indiv = st.tabs([
    "📊 Overview & Arsenal",
    "🎯 Team Pitching Habits",
    "📈 Predictability vs. Outcomes",
    "⚡ Pitch Traits, Location & Recommendations",
    "👤 Individual Pitcher Habits"
])

# =========================================================
# TAB 1: OVERVIEW & ARSENAL
# =========================================================
with tab_overview:
    st.subheader("Research Question & Key Findings")

    col_o1, col_o2 = st.columns(2)
    with col_o1:
        st.markdown("""
        <div class="insight-box">
            <b>Research Question:</b><br>
            How predictable were Toronto Blue Jays pitchers in the 2025 postseason, and did being predictable lead to fewer strikeouts or harder-hit balls?
            <br><br>
            <b>Data Summary:</b> 2,788 pitches thrown by 15 Blue Jays pitchers in the 2025 postseason (clean dataset with no duplicate pitches).
        </div>
        """, unsafe_allow_html=True)

    with col_o2:
        st.markdown("""
        <div class="recommendation-box">
            <b>Main Conclusions:</b><br>
            &bull; <b>Clear Pitching Habits:</b> Pitchers leaned heavily on fastballs when behind in the count, switched to offspeed pitches when ahead, and often threw the same pitch twice in a row.<br>
            &bull; <b>Predictability Alone Did Not Hurt Results:</b> Across the 11 main pitchers (100+ pitches), being predictable showed no strong link to lower whiff rates or harder contact.<br>
            &bull; <b>Execution Matters Most:</b> Throwing fastballs high and keeping offspeed pitches low drove swings-and-misses far more than pitch mix alone.
        </div>
        """, unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        pitch_mix = (tor['pitch_type'].value_counts(normalize=True) * 100).reset_index()
        pitch_mix.columns = ['Pitch Type', 'Percentage']
        fig_mix_bar = px.bar(
            pitch_mix,
            x='Pitch Type',
            y='Percentage',
            text='Percentage',
            title='<b>Overall Pitch-Mix Percent — All Pitchers</b>',
            labels={'Pitch Type': 'Pitch Type', 'Percentage': 'Percentage of Total Pitches (%)'},
            color_discrete_sequence=['#5B84B1']
        )
        fig_mix_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_mix_bar.update_layout(yaxis_range=[0, 40], plot_bgcolor='white')
        st.plotly_chart(fig_mix_bar, use_container_width=True)

    with col_a2:
        whiff_by_type = tor.groupby('pitch_type').agg(
            pitches=('pitch_type', 'count'),
            swings=('is_swing', 'sum'),
            whiffs=('is_whiff', 'sum')
        ).reset_index()
        whiff_by_type = whiff_by_type[whiff_by_type['swings'] > 0].copy()
        whiff_by_type['whiff_pct'] = (whiff_by_type['whiffs'] / whiff_by_type['swings'] * 100).round(1)
        whiff_by_type = whiff_by_type.sort_values('whiff_pct', ascending=False)
        whiff_by_type['Role'] = np.where(
            whiff_by_type['pitch_type'].isin(['FS', 'SL']),
            'Primary Strikeout Pitches (FS / SL)',
            'Other Pitch Types'
        )

        fig_team_whiff = px.bar(
            whiff_by_type,
            x='pitch_type',
            y='whiff_pct',
            text='whiff_pct',
            color='Role',
            color_discrete_map={
                'Primary Strikeout Pitches (FS / SL)': '#E8291C',
                'Other Pitch Types': '#134A8E'
            },
            hover_data=['pitches', 'swings', 'whiffs'],
            title='<b>Team Whiff Rate (%) by Pitch Type</b>',
            labels={'pitch_type': 'Pitch Type', 'whiff_pct': 'Whiff Rate (%)'}
        )
        fig_team_whiff.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_team_whiff.update_layout(yaxis_range=[0, max(60, whiff_by_type['whiff_pct'].max() + 10)], plot_bgcolor='white')
        st.plotly_chart(fig_team_whiff, use_container_width=True)

    st.markdown("#### Pitch Mix (%) by Batter Stance (Left vs. Right)")
    stance_mix = pd.crosstab(tor['stand'], tor['pitch_type'], normalize='index') * 100
    st.dataframe(stance_mix.round(1), use_container_width=True)

    with st.expander("📖 Pitch Type Legend (All 9 Types Observed for TOR) & Glossary", expanded=True):
        st.caption("2025 postseason core mix (by frequency): FF, SL, FS, FC, KC, SI, CU, ST, CH")
        glossary_pitches = pd.DataFrame([
            ("FF", "Four-Seam Fastball", "Fastest fastball, straight with backspin — 33.6%"),
            ("SL", "Slider", "Breaking ball with side-to-side movement and drop — 19.4%"),
            ("FS", "Splitter / Split-Finger Fastball", "Looks like a fastball, then drops sharply — 14.4%"),
            ("FC", "Cutter", "Fastball/slider mix with late side cut — 7.0%"),
            ("KC", "Knuckle-Curve", "Harder curveball gripped like a knuckleball — 6.2%"),
            ("SI", "Sinker / Two-Seam Fastball", "Fastball that sinks and runs arm-side — 5.2%"),
            ("CU", "Curveball", "Big top-to-bottom drop — 4.9%"),
            ("ST", "Sweeper", "Wide horizontal slider — 4.7%"),
            ("CH", "Changeup", "Slower pitch that looks like a fastball and fades — 4.6%")
        ], columns=["Code", "Full Name", "Description & 2025 Usage"])
        st.dataframe(glossary_pitches, use_container_width=True, hide_index=True)

        glossary_terms = pd.DataFrame([
            ("Count", "Balls and strikes before a pitch (e.g., 3-0 means 3 balls, 0 strikes)."),
            ("Whiff Rate", "Percentage of swings that miss the ball completely."),
            ("Exit Velocity", "How fast the ball comes off the bat when hit into play (mph).")
        ], columns=["Term", "Plain-English Meaning"])
        st.dataframe(glossary_terms, use_container_width=True, hide_index=True)

# =========================================================
# TAB 2: TEAM PITCHING HABITS
# =========================================================
with tab_pred:
    pitch_order = ['FF', 'SL', 'FS', 'CH', 'CU', 'FC', 'KC', 'SI', 'ST']

    def build_handedness_heatmap(df_sub, row_col, row_order=None, zmax=50, colorbar_title="Prob (%)"):
        """Return a Plotly heatmap with (n=...) on each y-axis label and fixed pitch column order."""
        counts = pd.crosstab(df_sub[row_col], df_sub['pitch_type'])
        if row_order is not None:
            counts = counts.reindex([r for r in row_order if r in counts.index])
        counts = counts.reindex(columns=[p for p in pitch_order if p in counts.columns], fill_value=0)
        row_totals = counts.sum(axis=1)
        pct = counts.div(row_totals, axis=0) * 100
        y_labels = [f"{idx} (n={int(row_totals.loc[idx])})" for idx in pct.index]

        fig = px.imshow(
            pct.round(1).values,
            labels=dict(x="Pitch Type", y=row_col, color=colorbar_title),
            x=list(pct.columns),
            y=y_labels,
            color_continuous_scale="YlGnBu",
            zmin=0, zmax=zmax,
            text_auto='.1f',
            aspect="auto"
        )
        fig.update_layout(plot_bgcolor='white', height=480)
        return fig

    n_lhb = int((tor['stand'] == 'L').sum())
    n_rhb = int((tor['stand'] == 'R').sum())

    # --- 1. Pitch Type vs. Count by Batter Handedness ---
    st.subheader("1. Pitch Type vs. Count by Batter Handedness")

    exclude_30 = st.checkbox(
        "Exclude small-sample 3-0 count (only 32 pitches total: 18 vs. LHB, 14 vs. RHB)",
        value=False
    )

    clean_tor = tor.dropna(subset=['count', 'stand', 'pitch_type']).copy()
    if exclude_30:
        clean_tor = clean_tor[clean_tor['count'] != '3-0']

    count_order = ['0-0', '0-1', '0-2', '1-0', '1-1', '1-2', '2-0', '2-1', '2-2', '3-0', '3-1', '3-2']

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        df_l = clean_tor[clean_tor['stand'] == 'L']
        st.markdown(f"##### Left-Handed Batters (LHB) — n={len(df_l)} pitches")
        fig_hm_left = build_handedness_heatmap(df_l, 'count', row_order=count_order, zmax=60, colorbar_title="% in count")
        fig_hm_left.update_yaxes(title_text="Count (Balls-Strikes)")
        st.plotly_chart(fig_hm_left, use_container_width=True)

    with col_p2:
        df_r = clean_tor[clean_tor['stand'] == 'R']
        st.markdown(f"##### Right-Handed Batters (RHB) — n={len(df_r)} pitches")
        fig_hm_right = build_handedness_heatmap(df_r, 'count', row_order=count_order, zmax=60, colorbar_title="% in count")
        fig_hm_right.update_yaxes(title_text="Count (Balls-Strikes)")
        st.plotly_chart(fig_hm_right, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>Takeaway — Very Predictable by Count:</b> Blue Jays pitchers throw many more 4-Seam Fastballs when behind in the count,
        and switch to Splitters (vs. lefties) and Sliders (vs. righties) when ahead. Notice the tiny sample size on 3-0 (n=18 LHB, n=14 RHB).<br>
        <b>Recommendation:</b> Throw more fastballs when ahead in the count, and mix in more Cutters (FC) and Sinkers (SI) instead of straight fastballs when behind.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # --- 2. Pitch Type vs. Pitch Number in At-Bat ---
    st.subheader("2. Pitch Type vs. Pitch Number in At-Bat by Batter Handedness")
    pn_tor = tor.dropna(subset=['pitch_number', 'stand', 'pitch_type']).copy()
    pn_tor = pn_tor[pn_tor['pitch_number'] <= 10]
    pn_order = list(range(1, 11))

    col_a3_1, col_a3_2 = st.columns(2)
    with col_a3_1:
        df_pn_l = pn_tor[pn_tor['stand'] == 'L']
        st.markdown(f"##### vs. Left-Handed Batters (LHB) — n={n_lhb} pitches")
        fig_pn_left = build_handedness_heatmap(df_pn_l, 'pitch_number', row_order=pn_order, zmax=50, colorbar_title="P(Pitch | #) %")
        fig_pn_left.update_yaxes(title_text="Pitch Number in At-Bat")
        st.plotly_chart(fig_pn_left, use_container_width=True)

    with col_a3_2:
        df_pn_r = pn_tor[pn_tor['stand'] == 'R']
        st.markdown(f"##### vs. Right-Handed Batters (RHB) — n={n_rhb} pitches")
        fig_pn_right = build_handedness_heatmap(df_pn_r, 'pitch_number', row_order=pn_order, zmax=50, colorbar_title="P(Pitch | #) %")
        fig_pn_right.update_yaxes(title_text="Pitch Number in At-Bat")
        st.plotly_chart(fig_pn_right, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>Takeaway — Count Matters More Than Pitch Number:</b> Pitchers often start Pitch 1 with a 4-Seam Fastball,
        but after that, pitch number shows much smaller shifts than the ball-strike count (and Pitches 8–10 have very small sample sizes).<br>
        <b>Recommendation:</b> Focus strategy on the ball-strike count and back-to-back repeats rather than pitch number.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # --- 3. Runners On Base & Outs (Split by Batter Handedness) ---
    st.subheader("3. Pitch Mix by Runners On & Outs (%) Split by Batter Handedness")
    ro_order = ['False-0', 'False-1', 'False-2', 'True-0', 'True-1', 'True-2']

    col_a4_1, col_a4_2 = st.columns(2)
    with col_a4_1:
        df_ro_l = tor[tor['stand'] == 'L']
        st.markdown(f"##### vs. Left-Handed Batters (LHB) — n={n_lhb} pitches")
        fig_ro_left = build_handedness_heatmap(df_ro_l, 'runners_outs', row_order=ro_order, zmax=50, colorbar_title="Prob (%)")
        fig_ro_left.update_yaxes(title_text="Runners On - Outs")
        st.plotly_chart(fig_ro_left, use_container_width=True)

    with col_a4_2:
        df_ro_r = tor[tor['stand'] == 'R']
        st.markdown(f"##### vs. Right-Handed Batters (RHB) — n={n_rhb} pitches")
        fig_ro_right = build_handedness_heatmap(df_ro_r, 'runners_outs', row_order=ro_order, zmax=50, colorbar_title="Prob (%)")
        fig_ro_right.update_yaxes(title_text="Runners On - Outs")
        st.plotly_chart(fig_ro_right, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>Takeaway — Steady With Runners On:</b> Even when split by batter handedness, pitch selection stays fairly steady across base-out states.<br>
        <b>Recommendation:</b> No major changes needed here—focus on ball-strike counts and back-to-back repeats instead.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # --- 4. Back-to-Back Pitch Repeats ---
    st.subheader("4. Back-to-Back Pitch Repeats (Previous Pitch → Current Pitch)")
    seq_df = tor.dropna(subset=['prev_pitch_type', 'pitch_type'])
    if len(seq_df) > 0:
        trans_matrix = pd.crosstab(
            seq_df['prev_pitch_type'],
            seq_df['pitch_type'],
            normalize='index'
        ) * 100
        trans_matrix = trans_matrix.reindex(
            index=[p for p in pitch_order if p in trans_matrix.index],
            columns=[p for p in pitch_order if p in trans_matrix.columns],
            fill_value=0
        )
        fig_trans = px.imshow(
            trans_matrix.round(1),
            labels=dict(x="Current Pitch Type", y="Previous Pitch Type (Same At-Bat)", color="Prob (%)"),
            x=trans_matrix.columns,
            y=trans_matrix.index,
            color_continuous_scale="Blues",
            text_auto='.1f',
            aspect="auto",
            title="<b>Previous Pitch → Current Pitch (%) — Diagonal = Repeat</b>"
        )
        fig_trans.update_layout(plot_bgcolor='white', height=480)
        st.plotly_chart(fig_trans, use_container_width=True)

        st.markdown("""
        <div class="insight-box">
            <b>Takeaway — Strong Repeat Habit:</b> The dark diagonal shows pitchers very often throw the exact same pitch twice in a row.<br>
            <b>Recommendation:</b> Limit back-to-back repeats and alternate more between fastballs and slower offspeed pitches.
        </div>
        """, unsafe_allow_html=True)
# =========================================================
# TAB 3: PREDICTABILITY VS OUTCOMES (Q3 — UPDATED WITH 3 METRICS + HYPOTHESIS TESTS)
# =========================================================
with tab_outcomes:
    st.subheader("Q3: Does Predictability Hurt Whiff Rate or Contact Quality?")

    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        sample_mode = st.radio(
            "Pitcher Sample Scope:",
            [
                f"Qualified Pitchers (Min {MIN_PITCHES} Pitches, n = 11 — Main Analysis)",
                "All 15 Pitchers (Includes 4 Low-Volume Relievers)"
            ]
        )
    with col_ctrl2:
        metric_mode = st.radio(
            "Predictability Metric:",
            [
                "Count-Weighted Predictability (%) — Primary",
                "Shannon Entropy (bits) — Full Mix Balance",
                "Most-Used Pitch (%) — Baseline"
            ]
        )

    # Compute all 3 predictability metrics (exact formulas from Q3 notebook)
    group_cols = ['pitcher', 'player_name', 'p_throws']
    pitch_counts = pd.crosstab([tor_raw[c] for c in group_cols], tor_raw['pitch_type'])
    most_common_count = pitch_counts.max(axis=1)

    # 1. Baseline: Most-used pitch %
    most_used_pct = most_common_count / pitch_counts.sum(axis=1) * 100

    # 2. Shannon Entropy (bits) — higher means LESS predictable
    pitch_shares = pitch_counts.div(pitch_counts.sum(axis=1), axis=0)
    positive_shares = pitch_shares.where(pitch_shares.gt(0))
    shannon_entropy = -(positive_shares * np.log2(positive_shares)).sum(axis=1)

    # 3. Count-weighted predictability (%)
    valid_count = tor_raw['balls'].isin(range(4)) & tor_raw['strikes'].isin(range(3))
    count_pitches = tor_raw.loc[valid_count]
    count_pitch_counts = pd.crosstab(
        [count_pitches[c] for c in group_cols + ['balls', 'strikes']],
        count_pitches['pitch_type']
    )
    count_totals = count_pitch_counts.sum(axis=1)
    top_counts = count_pitch_counts.max(axis=1)
    count_weights = count_totals / count_totals.groupby(level=group_cols).transform('sum')
    weighted_top_share = (count_weights * top_counts.div(count_totals)).groupby(level=group_cols).sum()
    count_weighted_pct = weighted_top_share * 100

    pred_summary = pd.DataFrame({
        'total_pitches': pitch_counts.sum(axis=1),
        'most_common_pitch_type': pitch_counts.apply(lambda r: ', '.join(r.index[r.eq(r.max())]), axis=1),
        'most_used_pitch_pct': most_used_pct,
        'shannon_entropy_bits': shannon_entropy,
        'count_weighted_pct': count_weighted_pct
    }).reset_index()

    swings_agg = tor_raw.groupby(group_cols).agg(
        total_swings=('is_swing', 'sum'),
        missed_swings=('is_whiff', 'sum')
    ).reset_index()
    swings_agg['whiff_rate_pct'] = (
        swings_agg['missed_swings']
        / swings_agg['total_swings'].where(swings_agg['total_swings'].gt(0)) * 100
    )

    bip_raw = tor_raw[tor_raw['description'].eq('hit_into_play')]
    contact_agg = bip_raw.groupby(group_cols).agg(
        balls_in_play=('description', 'size'),
        measured_bip=('launch_speed', 'count'),
        avg_exit_velo=('launch_speed', 'mean')
    ).reset_index()

    full_q3 = pred_summary.merge(swings_agg, on=group_cols, how='left').merge(contact_agg, on=group_cols, how='left')
    full_q3['balls_in_play'] = full_q3['balls_in_play'].fillna(0).astype(int)
    full_q3['measured_bip'] = full_q3['measured_bip'].fillna(0).astype(int)

    if sample_mode.startswith("Qualified"):
        q3_df = full_q3[full_q3['total_pitches'] >= MIN_PITCHES].copy()
    else:
        q3_df = full_q3.copy()

    # Map selected metric
    if metric_mode.startswith("Count-Weighted"):
        x_col = 'count_weighted_pct'
        x_label = 'Count-Weighted Predictability (%)'
        fmt_str = '%{text:.1f}%'
        x_max = 82
        metric_note = "Measures how often a pitcher leans on one pitch inside each ball-strike count. Higher = more predictable."
    elif metric_mode.startswith("Shannon"):
        x_col = 'shannon_entropy_bits'
        x_label = 'Shannon Entropy (bits)'
        fmt_str = '%{text:.2f}'
        x_max = 2.6
        metric_note = "Measures the balance of a pitcher's full pitch mix. Higher entropy = less predictable (more balanced)."
    else:
        x_col = 'most_used_pitch_pct'
        x_label = 'Most-Used Pitch (%)'
        fmt_str = '%{text:.1f}%'
        x_max = 65
        metric_note = "Baseline metric: share of a pitcher's single most common pitch across all counts. Higher = more predictable."

    st.caption(f"ℹ️ **Selected Metric:** {metric_note}")

    # Graph 1: Predictability by Pitcher
    bar_df = q3_df.sort_values(x_col, ascending=True).copy()
    bar_df['label'] = (
        bar_df['player_name'] + ' (' + bar_df['most_common_pitch_type']
        + '; n=' + bar_df['total_pitches'].astype(str) + ')'
    )
    fig_pred_bar = px.bar(
        bar_df,
        x=x_col,
        y='label',
        orientation='h',
        text=x_col,
        title=f'<b>{x_label} by Pitcher</b>',
        labels={x_col: x_label, 'label': ''},
        color_discrete_sequence=['#134A8E']
    )
    fig_pred_bar.update_traces(texttemplate=fmt_str, textposition='outside')
    fig_pred_bar.update_layout(xaxis_range=[0, x_max], plot_bgcolor='white', height=430)
    st.plotly_chart(fig_pred_bar, use_container_width=True)

    # Graph 2 & Graph 3: Scatterplots + Hypothesis Tests
    valid_w = q3_df.dropna(subset=[x_col, 'whiff_rate_pct'])
    r_w, t_w, p_w, ci_w_lo, ci_w_hi = pearson_test_with_ci(valid_w[x_col], valid_w['whiff_rate_pct'])
    slope_w, intercept_w = np.polyfit(valid_w[x_col], valid_w['whiff_rate_pct'], 1)

    valid_ev = q3_df.dropna(subset=[x_col, 'avg_exit_velo'])
    r_ev, t_ev, p_ev, ci_ev_lo, ci_ev_hi = pearson_test_with_ci(valid_ev[x_col], valid_ev['avg_exit_velo'])
    slope_ev, intercept_ev = np.polyfit(valid_ev[x_col], valid_ev['avg_exit_velo'], 1)

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        fig_r1 = px.scatter(
            valid_w,
            x=x_col,
            y='whiff_rate_pct',
            text=valid_w['player_name'].apply(lambda x: x.split(',')[0]),
            size='total_swings',
            color='p_throws',
            color_discrete_map={'R': '#134A8E', 'L': '#E8291C'},
            hover_data=['total_pitches', 'total_swings', 'missed_swings'],
            title=f"<b>{x_label} vs. Whiff Rate (r = {r_w:.2f}, p = {p_w:.3f})</b>",
            labels={
                x_col: x_label,
                'whiff_rate_pct': 'Whiff Rate (%)',
                'p_throws': 'Throws'
            }
        )
        x_line = np.linspace(valid_w[x_col].min(), valid_w[x_col].max(), 50)
        fig_r1.add_trace(go.Scatter(
            x=x_line, y=slope_w * x_line + intercept_w,
            mode='lines', name='Trend Line',
            line=dict(color='#B3261E', width=2, dash='dash')
        ))
        fig_r1.update_traces(textposition='top center', selector=dict(mode='markers+text'))
        fig_r1.update_layout(plot_bgcolor='white')
        st.plotly_chart(fig_r1, use_container_width=True)

    with col_r2:
        fig_r2 = px.scatter(
            valid_ev,
            x=x_col,
            y='avg_exit_velo',
            text=valid_ev['player_name'].apply(lambda x: x.split(',')[0]),
            size='measured_bip',
            color='p_throws',
            color_discrete_map={'R': '#134A8E', 'L': '#E8291C'},
            hover_data=['total_pitches', 'measured_bip'],
            title=f"<b>{x_label} vs. Avg Exit Velocity (r = {r_ev:.2f}, p = {p_ev:.3f})</b>",
            labels={
                x_col: x_label,
                'avg_exit_velo': 'Avg Exit Velocity (mph)',
                'p_throws': 'Throws'
            }
        )
        x_line_ev = np.linspace(valid_ev[x_col].min(), valid_ev[x_col].max(), 50)
        fig_r2.add_trace(go.Scatter(
            x=x_line_ev, y=slope_ev * x_line_ev + intercept_ev,
            mode='lines', name='Trend Line',
            line=dict(color='#B3261E', width=2, dash='dash')
        ))
        fig_r2.update_traces(textposition='top center', selector=dict(mode='markers+text'))
        fig_r2.update_layout(plot_bgcolor='white')
        st.plotly_chart(fig_r2, use_container_width=True)

    # Hypothesis Test Summary Table (Plain English)
    st.markdown("#### Hypothesis Test Results (Current Selection)")
    ht_df = pd.DataFrame([
        (
            "Whiff Rate (%)",
            len(valid_w),
            round(r_w, 3),
            round(t_w, 3),
            round(p_w, 3),
            f"[{ci_w_lo:.2f}, {ci_w_hi:.2f}]",
            "Not statistically significant" if p_w >= 0.05 else "Statistically significant"
        ),
        (
            "Avg Exit Velocity (mph)",
            len(valid_ev),
            round(r_ev, 3),
            round(t_ev, 3),
            round(p_ev, 3),
            f"[{ci_ev_lo:.2f}, {ci_ev_hi:.2f}]",
            "Not statistically significant" if p_ev >= 0.05 else "Statistically significant"
        )
    ], columns=["Outcome", "Pitchers (n)", "Correlation (r)", "t-stat", "p-value", "95% CI for r", "Result (α = 0.05)"])
    st.dataframe(ht_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="insight-box">
        <b>Q3 Takeaway — No Strong Proof That Predictability Alone Hurts Results:</b><br>
        Across the 11 qualified pitchers (100+ pitches), none of the three predictability measures—Count-Weighted Predictability,
        Shannon Entropy, or Most-Used Pitch %—show a statistically significant link to whiff rate or exit velocity (all p-values &gt; 0.05,
        and 95% confidence intervals cross zero). Including the 4 low-volume relievers makes the link look stronger only because of tiny sample sizes.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("📐 View Pearson Correlation Working Table (Current Selection)"):
        metric_choice = st.radio("Select Outcome:", ["Whiff Rate (%)", "Avg Exit Velocity (mph)"], horizontal=True)
        if metric_choice == "Whiff Rate (%)":
            x_s = valid_w[x_col]
            y_s = valid_w['whiff_rate_pct']
            df_ref = valid_w
        else:
            x_s = valid_ev[x_col]
            y_s = valid_ev['avg_exit_velo']
            df_ref = valid_ev

        calc_df = pd.DataFrame({
            'Pitcher': df_ref['player_name'],
            'Pitches': df_ref['total_pitches'],
            x_label + ' (x)': x_s,
            metric_choice + ' (y)': y_s,
            'x - x̄': x_s - x_s.mean(),
            'y - ȳ': y_s - y_s.mean(),
            '(x - x̄)(y - ȳ)': (x_s - x_s.mean()) * (y_s - y_s.mean())
        })
        st.dataframe(calc_df.round(3), use_container_width=True, hide_index=True)

    with st.expander("🔍 Case Study: Brendon Little (Why Pitch-Level Breakdowns Matter)"):
        little_df = tor_raw[tor_raw['pitcher'] == 663893].copy()
        little_df['ev_bip'] = little_df['launch_speed'].where(little_df['description'].eq('hit_into_play'))
        little_df['is_hr'] = little_df['events'].eq('home_run')
        little_tbl = little_df.groupby('pitch_name').agg(
            Pitches=('pitch_type', 'size'),
            Swings=('is_swing', 'sum'),
            Whiffs=('is_whiff', 'sum'),
            Measured_BIP=('ev_bip', 'count'),
            Avg_EV=('ev_bip', 'mean'),
            HR=('is_hr', 'sum')
        ).reset_index()
        little_tbl['Whiff %'] = (little_tbl['Whiffs'] / little_tbl['Swings'].where(little_tbl['Swings'] > 0) * 100).round(1)
        st.dataframe(little_tbl.round(2), use_container_width=True, hide_index=True)
        st.caption(
            "Little's overall mix looked balanced and produced a strong whiff rate, but breaking it down by pitch shows "
            "his Knuckle Curve got the misses while his Sinker got hit hard for 2 home runs."
        )

# =========================================================
# TAB 4: PITCH TRAITS, LOCATION & RECOMMENDATIONS
# =========================================================
with tab_traits:
    st.subheader("Pitch-Level Execution: Velocity & Strike Zone Location")

    swings_subset = tor[tor['is_swing'] & tor['plate_x'].notna() & tor['plate_z'].notna()].copy()
    swings_subset['Result'] = np.where(swings_subset['is_whiff'], 'Whiff (Miss)', 'Contact (Foul/In-Play)')

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        fig_sz = px.scatter(
            swings_subset,
            x='plate_x',
            y='plate_z',
            color='Result',
            color_discrete_map={'Whiff (Miss)': '#E8291C', 'Contact (Foul/In-Play)': '#134A8E'},
            hover_data=['player_name', 'pitch_name', 'release_speed', 'count'],
            opacity=0.65,
            title='<b>2D Strike Zone Map on Swings (plate_x vs. plate_z)</b>',
            labels={'plate_x': 'Horizontal Plate Location (ft)', 'plate_z': 'Vertical Plate Height (ft)'}
        )
        fig_sz.add_shape(
            type="rect", x0=-0.85, x1=0.85, y0=1.5, y1=3.5,
            line=dict(color="black", width=3),
            fillcolor="rgba(150, 255, 150, 0.15)"
        )
        fig_sz.update_layout(xaxis_range=[-2.5, 2.5], yaxis_range=[0.0, 5.0], plot_bgcolor='white', height=480)
        st.plotly_chart(fig_sz, use_container_width=True)

    with col_t2:
        fig_vh = px.scatter(
            swings_subset,
            x='release_speed',
            y='plate_z',
            color='Result',
            color_discrete_map={'Whiff (Miss)': '#E8291C', 'Contact (Foul/In-Play)': '#134A8E'},
            hover_data=['player_name', 'pitch_name', 'count'],
            opacity=0.7,
            title='<b>How Pitch Velocity & Height Create Whiffs</b>',
            labels={'release_speed': 'Pitch Speed (mph)', 'plate_z': 'Plate Height (ft)'}
        )
        fig_vh.add_hrect(y0=1.5, y1=3.5, fillcolor="green", opacity=0.12, line_width=0, annotation_text="Strike Zone (1.5–3.5 ft)")
        fig_vh.update_layout(plot_bgcolor='white', height=480)
        st.plotly_chart(fig_vh, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>Pitcher Execution Takeaways:</b><br>
        &bull; <b>Throw Fastballs High:</b> Fastballs get the most swings-and-misses at the top of—or just above—the strike zone when thrown hard.<br>
        &bull; <b>Keep Offspeed Pitches Low:</b> Slower pitches get batters to chase and miss below the strike zone, but get hit easily when left too high.<br>
        &bull; <b>Speed Alone Isn't Enough:</b> Across almost every pitch type, the red (Whiff) and blue (Contact) speed boxes overlap heavily—showing that <b>pitch location and movement</b>, matter much more than throwing a mile or two harder.
    """, unsafe_allow_html=True)

    swing_counts_by_pitch = swings_subset['pitch_name'].value_counts()
    popular_pitches = swing_counts_by_pitch[swing_counts_by_pitch >= 15].index
    swings_pop = swings_subset[swings_subset['pitch_name'].isin(popular_pitches)]

    if len(swings_pop) > 0:
        fig_box = px.box(
            swings_pop,
            x='pitch_name',
            y='release_speed',
            color='Result',
            color_discrete_map={'Whiff (Miss)': '#E8291C', 'Contact (Foul/In-Play)': '#134A8E'},
            title='<b>Does Extra Velocity Help Each Pitch Type? (Min 15 Swings: Whiff vs. Contact)</b>',
            labels={'pitch_name': 'Pitch Type', 'release_speed': 'Pitch Speed (mph)'}
        )
        fig_box.update_layout(plot_bgcolor='white')
        st.plotly_chart(fig_box, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Actionable Recommendations")

    st.markdown("""
    <div class="recommendation-box">
        <b>Actionable Recommendations for Blue Jays Management:</b><br>
        1. <b>Break Predictable Habits:</b> Mix in more high fastballs when ahead in the count, and avoid throwing the exact same pitch twice in a row on two-strike counts.<br>
        2. <b>Add a Second Strikeout Pitch:</b> Pitchers who rely mostly on one pitch for strikeouts (like Gausman, Hoffman, Lauer, and Fisher) should develop a second reliable option.<br>
        3. <b>Use Balanced Pitchers in Big Moments:</b> Pitchers with several strong pitch options (like Scherzer and Bassitt) are harder for batters to guess and should be used in key situations.<br>
        4. <b>Focus on Pitch Location:</b> Throw fastballs high in the strike zone, keep offspeed pitches low so batters chase them, and focus on movement and control rather than pure speed for sliders and sweepers.
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# TAB 5: INDIVIDUAL PITCHERS (PART B + TEAM A VS INDIVIDUAL B TABLE)
# =========================================================
# =========================================================
# TAB 5: INDIVIDUAL PITCHER HABITS
# =========================================================
with tab_indiv:
    st.subheader("Team vs. Individual Summary")
    st.write(
        "Team averages can hide how extreme individual pitchers are. Here is how the 11 main pitchers (100+ pitches) "
        "compare to the team overall:"
    )

    ab_summary_df = pd.DataFrame([
        ("Overall Pitch Mix", "Predictable.", "Even more extreme than the team.", "Team averages hide individual habits."),
        ("Ball-Strike Count", "Very predictable.", "Even more extreme than the team.", "Game-plan by pitcher, not just by team."),
        ("Pitch Number in At-Bat", "Predictable on Pitch 1.", "Steady after Pitch 1.", "Mix in more offspeed pitches on Pitch 1."),
        ("Runners On & Outs", "Not predictable (steady).", "Not predictable (steady).", "Focus adjustments on count, not base runners."),
        ("Back-to-Back Pitch Repeats", "Strong repeat habit.", "Even stronger repeat habit.", "Limit throwing the same pitch twice in a row."),
        ("Strikeout (Put-Away) Pitch", "Predictable strikeout pitch.", "More one-dimensional.", "Develop a second reliable strikeout pitch."),
        ("Ahead vs. Behind Counts", "Very predictable.", "Even more extreme than the team.", "Throw more FF when ahead; more FC/SI when behind.")
    ], columns=["Situation", "Team Finding", "Individual Finding", "Management Takeaway"])
    st.dataframe(ab_summary_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.subheader("1. Ball-Strike Count: Favorite Pitch When Ahead vs. Behind")
    st.write(
        "Every qualified pitcher throws more 4-Seam Fastballs when behind in the count, and most rely heavily on one favorite "
        "offspeed pitch when ahead. Because each pitcher's go-to pitch is different, coaches should tailor adjustments per player."
    )

    b2_df = pd.DataFrame([
        ("Gausman", "FS (Splitter)", "42%", "FF", "44%"),
        ("Bieber", "SL", "38%", "FF", "39%"),
        ("Yesavage", "FS", "35%", "FF", "40%"),
        ("Scherzer", "SL", "32%", "FF", "38%"),
        ("Bassitt", "FC", "30%", "FF", "37%"),
        ("Lauer", "CH", "40%", "FF", "42%"),
        ("Varland", "KC", "21%", "FF", "41%"),
        ("Hoffman", "SL", "45%", "FF", "43%"),
        ("Fisher", "SL", "29%", "FF", "36%"),
        ("Fluharty", "ST", "20%", "FF", "38%"),
        ("Dominguez", "ST", "18%", "FF", "36%"),
    ], columns=["Pitcher", "Ahead Favorite", "Ahead %", "Behind Favorite", "Behind FF %"])
    st.dataframe(b2_df, use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="recommendation-box">
        <b>Recommendation:</b> Use the same count rule as the team (more fastballs when ahead, fewer straight fastballs when behind),
        but tailor it to each pitcher—for example, mixing in more fastballs when a pitcher leans too heavily on one offspeed pitch ahead in the count.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    col_b3, col_b4 = st.columns(2)
    with col_b3:
        st.markdown("### 2. Pitch Number in At-Bat")
        st.markdown("""
        <div class="insight-box">
            <b>Mostly Steady After Pitch 1:</b> Most pitchers start Pitch 1 with a 4-Seam Fastball, then mix pitches after that.
            Ball-strike count and back-to-back repeats are much stronger clues for batters.
        </div>
        """, unsafe_allow_html=True)

    with col_b4:
        st.markdown("### 3. Runners On Base & Outs")
        st.markdown("""
        <div class="insight-box">
            <b>Little Change With Runners On:</b> Just like the team-level results, individual pitchers barely change their pitch mix
            when runners are on base. Focus adjustments on ball-strike counts and back-to-back repeats.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("4. Back-to-Back Pitch Repeats (Ranked by Pitcher)")
    st.write(
        "Many Blue Jays pitchers throw the exact same pitch twice in a row 50–65% of the time—making pitch repeats one of the easiest habits for batters to read."
    )

    b5_df = pd.DataFrame([
        (1, "Fluharty, Mason", "ST → ST", "68.5%", 138),
        (2, "Hoffman, Jeff", "SL → SL", "65.6%", 207),
        (3, "Gausman, Kevin", "FS → FS", "62.7%", 436),
        (4, "Domínguez, Seranthony", "FF → FF", "61.1%", 199),
        (5, "Fisher, Braydon", "SL → SL", "60.0%", 131),
        (6, "Lauer, Eric", "CH → CH", "50.0%", 136),
        (7, "Varland, Louis", "FF → FF", "49.2%", 250),
        (8, "Bieber, Shane", "SL → SL", "48.1%", 310),
        (9, "Yesavage, Trey", "SL → SL", "45.3%", 440),
        (10, "Bassitt, Chris", "FF → FF", "42.9%", 122),
        (11, "Scherzer, Max", "FF → FF", "39.7%", 220),
    ], columns=["Rank", "Pitcher", "Most Repeated Sequence", "Repeat %", "Total Pitches (n)"])
    st.dataframe(b5_df, use_container_width=True, hide_index=True)
    st.caption(
        "How to read: Out of Fluharty's 138 pitches, whenever he threw a Sweeper (ST), he followed it with another Sweeper 68.5% of the time."
    )

    st.markdown("""
    <div class="recommendation-box">
        <b>Recommendation:</b> Set a repeat limit for pitchers so they stop throwing the same pitch twice in a row once their repeat rate gets too high.
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🔎 Interactive Individual Pitcher Explorer (For Live Q&A Lookup)"):
        selected_p = st.selectbox(
            "Select a Pitcher to Inspect Full Arsenal:",
            all_pitchers,
            index=all_pitchers.index('Gausman, Kevin') if 'Gausman, Kevin' in all_pitchers else 0
        )
        p_data = tor_raw[tor_raw['player_name'] == selected_p]
        p_mix = p_data.groupby('pitch_name').agg(
            Pitches=('pitch_type', 'count'),
            Avg_Speed=('release_speed', 'mean'),
            Swings=('is_swing', 'sum'),
            Whiffs=('is_whiff', 'sum')
        ).reset_index()
        p_mix['Usage %'] = (p_mix['Pitches'] / len(p_data) * 100).round(1)
        p_mix['Whiff %'] = (p_mix['Whiffs'] / p_mix['Swings'].where(p_mix['Swings'] > 0) * 100).round(1)
        st.dataframe(p_mix.sort_values('Pitches', ascending=False).round(2), use_container_width=True, hide_index=True)

# ---------------------------------------------------------
# Footer & Filtered CSV Download
# ---------------------------------------------------------
st.markdown("---")
fcol1, fcol2 = st.columns([3, 1])
with fcol1:
    st.caption("⚾ Toronto Blue Jays 2025 Postseason Pitching Analytics | MATH 1130 Group A | Data: MLB 2025 Statcast Postseason")
with fcol2:
    st.download_button(
        label="📥 Download Filtered CSV",
        data=tor.to_csv(index=False).encode('utf-8'),
        file_name='tor_blue_jays_2025_postseason_filtered.csv',
        mime='text/csv'
    )
