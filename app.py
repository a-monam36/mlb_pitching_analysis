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
    "🎯 Team Predictability & Sequencing (Part A)",
    "📈 Predictability vs. Outcomes (Q3)",
    "⚡ Pitch Traits, Location & Recommendations",
    "👤 Individual Pitchers (Part B)"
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
# TAB 2: TEAM PREDICTABILITY & SEQUENCING (PART A)
# =========================================================
with tab_pred:
    # --- A2: Count & Stance ---
    st.subheader("A2: Pitch Selection (%) by Count & Batter Stance — All Pitchers")

    exclude_30 = st.checkbox(
        "Exclude small-sample 3-0 count (only 32 pitches total: 18 vs. LHB, 14 vs. RHB)",
        value=True
    )

    clean_tor = tor.dropna(subset=['count', 'stand', 'pitch_type']).copy()
    if exclude_30:
        clean_tor = clean_tor[clean_tor['count'] != '3-0']

    prob_crosstab = pd.crosstab(
        [clean_tor['count'], clean_tor['stand']],
        clean_tor['pitch_type'],
        normalize='index'
    ) * 100

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("##### vs. Left-Handed Batters (LHB)")
        if 'L' in prob_crosstab.index.get_level_values('stand'):
            df_left = prob_crosstab.xs('L', level='stand')
            fig_hm_left = px.imshow(
                df_left.round(1),
                labels=dict(x="Pitch Type", y="Count (Balls-Strikes)", color="Prob (%)"),
                x=df_left.columns,
                y=df_left.index,
                color_continuous_scale="YlGnBu",
                zmin=0, zmax=60,
                text_auto='.1f',
                aspect="auto",
                title="<b>P(Pitch | Count, LHB) %</b>"
            )
            fig_hm_left.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_hm_left, use_container_width=True)

    with col_p2:
        st.markdown("##### vs. Right-Handed Batters (RHB)")
        if 'R' in prob_crosstab.index.get_level_values('stand'):
            df_right = prob_crosstab.xs('R', level='stand')
            fig_hm_right = px.imshow(
                df_right.round(1),
                labels=dict(x="Pitch Type", y="Count (Balls-Strikes)", color="Prob (%)"),
                x=df_right.columns,
                y=df_right.index,
                color_continuous_scale="YlGnBu",
                zmin=0, zmax=60,
                text_auto='.1f',
                aspect="auto",
                title="<b>P(Pitch | Count, RHB) %</b>"
            )
            st.plotly_chart(fig_hm_right, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>A2 Takeaway — Highly Predictable by Count:</b> Blue Jays pitchers throw noticeably more 4-Seam Fastballs when behind in the count
        and lean heavily on Splitters (vs. lefties) and Sliders (vs. righties) when ahead. The 3-0 count is excluded from the summary because its sample is too small.<br>
        <b>Recommendation:</b> Mix in more fastballs when ahead in the count, and use more Cutters (FC) and Sinkers (SI) instead of straight fastballs when behind.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # --- A3: Pitch Number & Stance ---
    st.subheader("A3: Pitch Selection by Pitch Number & Stance (%) — All Pitchers")
    pn_tor = tor.dropna(subset=['pitch_number', 'stand', 'pitch_type']).copy()
    pn_tor = pn_tor[pn_tor['pitch_number'] <= 10]
    pn_crosstab = pd.crosstab(
        [pn_tor['pitch_number'], pn_tor['stand']],
        pn_tor['pitch_type'],
        normalize='index'
    ) * 100

    col_a3_1, col_a3_2 = st.columns(2)
    with col_a3_1:
        st.markdown("##### vs. Left-Handed Batters (LHB)")
        if 'L' in pn_crosstab.index.get_level_values('stand'):
            df_pn_left = pn_crosstab.xs('L', level='stand')
            fig_pn_left = px.imshow(
                df_pn_left.round(1),
                labels=dict(x="Pitch Type", y="Pitch Number in At-Bat", color="Prob (%)"),
                x=df_pn_left.columns,
                y=df_pn_left.index.astype(str),
                color_continuous_scale="YlGnBu",
                zmin=0, zmax=50,
                text_auto='.1f',
                aspect="auto",
                title="<b>P(Pitch | Pitch Number, LHB) %</b>"
            )
            fig_pn_left.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_pn_left, use_container_width=True)

    with col_a3_2:
        st.markdown("##### vs. Right-Handed Batters (RHB)")
        if 'R' in pn_crosstab.index.get_level_values('stand'):
            df_pn_right = pn_crosstab.xs('R', level='stand')
            fig_pn_right = px.imshow(
                df_pn_right.round(1),
                labels=dict(x="Pitch Type", y="Pitch Number in At-Bat", color="Prob (%)"),
                x=df_pn_right.columns,
                y=df_pn_right.index.astype(str),
                color_continuous_scale="YlGnBu",
                zmin=0, zmax=50,
                text_auto='.1f',
                aspect="auto",
                title="<b>P(Pitch | Pitch Number, RHB) %</b>"
            )
            st.plotly_chart(fig_pn_right, use_container_width=True)

    st.markdown("""
    <div class="insight-box">
        <b>A3 Takeaway — Count Matters More Than Pitch Number:</b> Pitchers often start an at-bat with a 4-Seam Fastball, but after Pitch 1,
        pitch number shows much smaller shifts than the ball-strike count.<br>
        <b>Recommendation:</b> Focus strategy on Count (A2) and Repeat Habits (A5) rather than pitch number.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # --- A4 & A5 Side by Side ---
    col_a4, col_a5 = st.columns(2)

    with col_a4:
        st.subheader("A4: Runners On & Outs — All Pitchers")
        ro_order = ['False-0', 'False-1', 'False-2', 'True-0', 'True-1', 'True-2']
        ro_matrix = pd.crosstab(tor['runners_outs'], tor['pitch_type'], normalize='index') * 100
                ro_matrix = ro_matrix.reindex([s for s in ro_order if s in ro_matrix.index])
