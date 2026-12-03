from pathlib import Path
import os
import requests

import pandas as pd
import pydeck as pdk
import streamlit as st
from dotenv import load_dotenv

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="SafeStay Seattle",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

WINE = "#702B43"
DARK_WINE = "#512033"
CREAM = "#F7F3EB"
PAPER = "#FFFDFA"
SAND = "#E8DED1"
INK = "#332F2C"
MUTED = "#81766E"
GOLD = "#B68B55"


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

@st.cache_data
def load_csv(filename):
    path = RESULTS_DIR / filename

    if not path.exists():
        return pd.DataFrame()

    return pd.read_csv(path)


@st.cache_data
def load_text(filename):
    path = RESULTS_DIR / filename

    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8")


@st.cache_data
def load_hotel_metadata():
    path = BASE_DIR / "cache" / "task4" / "seattle_rates.json"

    if not path.exists():
        return {}

    import json
    return json.loads(path.read_text(encoding="utf-8"))


MONTH_NAMES = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December",
]

def month_files(month):
    month_number = MONTH_NAMES.index(month) + 1

    return (
        f"t8_attractions_{month_number}.csv",
        f"t8_neighbourhoods_{month_number}.csv",
        f"t2_outlook_{month.lower()}.csv",
        f"t8_summary_{month_number}.md",
    )


def format_money(value):
    if pd.isna(value):
        return "—"

    return f"${float(value):,.0f}"


def display_source_note():
    st.markdown(
        """
        <div class="source-note">
            <strong>Data context</strong>
            Historical incident statistics describe reported activity
            in earlier years. They are not predictions of risk,
            neighborhood safety ratings, or guarantees of personal safety.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------
# VISUAL DESIGN
# ---------------------------------------------------------

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');

    :root {{
        --wine: {WINE};
        --dark-wine: {DARK_WINE};
        --cream: {CREAM};
        --paper: {PAPER};
        --sand: {SAND};
        --ink: {INK};
        --muted: {MUTED};
        --gold: {GOLD};
    }}

    .stApp {{
        background: var(--cream);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }}

    .block-container {{
        max-width: 1240px;
        padding-top: 1.5rem;
        padding-bottom: 4rem;
    }}

    h1, h2, h3 {{
        font-family: 'Playfair Display', serif !important;
        color: var(--wine) !important;
        letter-spacing: -0.4px;
    }}

    h1 {{
        font-size: 2.65rem !important;
        line-height: 1.15 !important;
    }}

    h2 {{
        font-size: 1.85rem !important;
    }}

    p, label, li, div {{
        font-family: 'DM Sans', sans-serif;
    }}

    /* Keep all interactive controls consistent */
    button, input, textarea, select,
    [data-baseweb],
    [data-testid="stSelectbox"],
    [data-testid="stMultiSelect"],
    [data-testid="stSlider"],
    [data-testid="stRadio"],
    [data-testid="stCheckbox"],
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {{
        font-family: 'DM Sans', sans-serif !important;
    }}

    /* Use DM Sans inside Streamlit's data grid */
    [data-testid="stDataFrame"] {{
        --gdg-font-family: 'DM Sans', sans-serif;
    }}

    /* Keep metric labels in the body font */
    [data-testid="stMetricLabel"] {{
        font-family: 'DM Sans', sans-serif !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    [data-testid="stToolbar"] {{
        right: 1rem;
    }}

    [data-testid="stSidebar"] {{
        display: none;
    }}

    .brand-row {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.2rem 0 1.1rem 0;
        border-bottom: 1px solid #DED4C8;
        margin-bottom: 1.3rem;
    }}

    .brand {{
        font-family: 'Playfair Display', serif;
        color: var(--wine);
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.6px;
    }}

    .brand-mark {{
        color: var(--gold);
        padding-right: 0.35rem;
    }}

    .brand-caption {{
        color: var(--muted);
        font-size: 0.68rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-top: 0.1rem;
    }}

    .eyebrow {{
        color: var(--gold);
        text-transform: uppercase;
        letter-spacing: 2.2px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-bottom: 0.55rem;
    }}

    .hero {{
        background: linear-gradient(115deg, #512033 0%, #702B43 58%, #895065 100%);
        border-radius: 22px;
        padding: 3.3rem 3.5rem;
        min-height: 310px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        margin: 0.7rem 0 2rem 0;
        box-shadow: 0 14px 34px rgba(64, 29, 43, 0.12);
    }}

    .hero .eyebrow {{
        color: #D9B88D;
    }}

    .hero h1 {{
        color: #FFF9F0 !important;
        font-size: 3.35rem !important;
        max-width: 720px;
        margin: 0 0 0.8rem 0;
    }}

    .hero p {{
        color: #F0E5E0;
        font-size: 1.02rem;
        line-height: 1.8;
        max-width: 660px;
        margin: 0;
    }}

    .section-kicker {{
        color: var(--gold);
        text-transform: uppercase;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 0.35rem;
    }}

    .feature-card {{
        background: var(--paper);
        border: 1px solid #E9E0D6;
        border-radius: 16px;
        padding: 1.45rem 1.45rem 1.55rem 1.45rem;
        min-height: 190px;
        box-shadow: 0 5px 18px rgba(59, 43, 34, 0.035);
    }}

    .feature-icon {{
        color: var(--gold);
        font-size: 1.5rem;
        margin-bottom: 0.65rem;
    }}

    .feature-title {{
        color: var(--wine);
        font-family: 'Playfair Display', serif;
        font-size: 1.25rem;
        font-weight: 600;
        margin-bottom: 0.45rem;
    }}

    .feature-copy {{
        color: var(--muted);
        font-size: 0.9rem;
        line-height: 1.65;
    }}

    .stat-card {{
        background: var(--paper);
        border: 1px solid #E9E0D6;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
    }}

    .stat-label {{
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 1.1px;
        font-size: 0.68rem;
        font-weight: 700;
    }}

    .stat-value {{
        color: var(--wine);
        font-family: 'Playfair Display', serif;
        font-size: 1.8rem;
        font-weight: 600;
        margin-top: 0.3rem;
    }}

    .stat-caption {{
        color: var(--muted);
        font-size: 0.78rem;
        margin-top: 0.15rem;
    }}

    .source-note {{
        background: #F0E8DE;
        border-left: 3px solid var(--gold);
        color: #6E6259;
        border-radius: 0 9px 9px 0;
        padding: 0.85rem 1rem;
        font-size: 0.8rem;
        line-height: 1.6;
        margin-top: 1rem;
    }}

    .legend-item {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        margin-right: 1.4rem;
        color: var(--muted);
        font-size: 0.82rem;
    }}

    .legend-dot {{
        height: 10px;
        width: 10px;
        border-radius: 50%;
        display: inline-block;
    }}

    .footer {{
        border-top: 1px solid #DED4C8;
        padding-top: 1.1rem;
        margin-top: 3rem;
        color: var(--muted);
        font-size: 0.75rem;
        line-height: 1.6;
    }}

    div[data-testid="stMetric"] {{
        background: var(--paper);
        border: 1px solid #E9E0D6;
        border-radius: 13px;
        padding: 1rem 1.1rem;
    }}

    div[data-testid="stMetricLabel"] {{
        color: var(--muted);
    }}

    div[data-testid="stMetricValue"] {{
        color: var(--wine);
        font-family: 'Playfair Display', serif;
    }}

    .stButton button {{
        background: var(--wine);
        color: white;
        border: 1px solid var(--wine);
        border-radius: 9px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }}

    .stButton button:hover {{
        background: var(--dark-wine);
        color: white;
        border-color: var(--dark-wine);
    }}

    [data-testid="stDataFrame"] {{
        border: 1px solid #E9E0D6;
        border-radius: 10px;
        overflow: hidden;
    }}

    div[data-testid="stRadio"] > div {{
        gap: 0.35rem;
    }}

    div[data-testid="stRadio"] label {{
        background: transparent;
        border-radius: 8px;
        padding: 0.35rem 0.8rem;
    }}

    div[data-testid="stRadio"] label:hover {{
        background: #EDE3D8;
    }}

    hr {{
        border-color: #DED4C8;
    }}

    @media (max-width: 700px) {{
        .hero {{
            padding: 2rem 1.5rem;
            min-height: auto;
        }}

        .hero h1 {{
            font-size: 2.35rem !important;
        }}

        h1 {{
            font-size: 2.1rem !important;
        }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# TOP NAVIGATION
# ---------------------------------------------------------

header_left, header_right = st.columns([2, 3])

with header_left:
    st.markdown(
        """
        <div class="brand-row">
            <div>
                <div class="brand"><span class="brand-mark">✦</span>SafeStay</div>
                <div class="brand-caption">A thoughtful Seattle travel guide</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:
    page = st.radio(
        "Navigation",
        ["Home", "Travel Assistant", "Explore Map", "Travel Insights"],
        horizontal=True,
        label_visibility="collapsed",
        key="main_navigation",
    )

st.write("")


# ---------------------------------------------------------
# HOME PAGE
# ---------------------------------------------------------

if page == "Home":

    st.markdown(
        """
        <section class="hero">
            <div class="eyebrow">Explore with a little more insight</div>
            <h1>Seattle, thoughtfully explored.</h1>
            <p>
                A more considered way to plan your visit. Discover places,
                compare hotel options, and explore neighborhood context
                through data-informed travel insights.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-kicker">A better starting point</div>',
                unsafe_allow_html=True)
    st.markdown("## Make the most of your Seattle visit")

    col1, col2, col3 = st.columns(3)

    cards = [
        (
            "✧",
            "Plan with the assistant",
            "Describe your trip in plain English and build a plan around "
            "your dates, group size, budget, and interests.",
        ),
        (
            "⌖",
            "Explore the map",
            "See hotel options and recommended attractions across Seattle, "
            "with neighborhood context in one place.",
        ),
        (
            "◷",
            "Compare travel insights",
            "Explore historical monthly patterns and compare the "
            "trade-offs behind different times to visit.",
        ),
    ]

    for column, card in zip([col1, col2, col3], cards):
        with column:
            st.markdown(
                f"""
                <div class="feature-card">
                    <div class="feature-icon">{card[0]}</div>
                    <div class="feature-title">{card[1]}</div>
                    <div class="feature-copy">{card[2]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.write("")

    hotels = load_csv("t4_hotels.csv")
    best_months = load_csv("t6_best_months.csv")

    st.markdown('<div class="section-kicker">The city at a glance</div>',
                unsafe_allow_html=True)
    st.markdown("## Your planning snapshot")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric("Hotels with collected rates", len(hotels))

    with metric2:
        st.metric("Months compared", len(best_months))

    with metric3:
        st.metric("City", "Seattle, WA")

    if not best_months.empty:
        best = best_months.iloc[0]

        st.markdown(
            f"""
            <div class="source-note">
                <strong>A good time to visit:</strong>
                <strong>{best['month_name']}</strong> currently ranks
                highest in this comparison of typical temperatures and
                historical reported incident levels.
            </div>
            """,
            unsafe_allow_html=True,
        )

    display_source_note()


# ---------------------------------------------------------
# EXPLORE MAP PAGE
# ---------------------------------------------------------

elif page == "Explore Map":

    st.markdown('<div class="section-kicker">Discover the city</div>',
                unsafe_allow_html=True)
    st.title("Explore Seattle")
    st.write(
        "Browse the available hotel rates and Task 8 attraction "
        "recommendations together on one map."
    )

    filter_col1, filter_col2 = st.columns([1, 1])

    with filter_col1:
        selected_month = st.selectbox(
            "Attraction and neighborhood month",
            MONTH_NAMES,
            help="Choose any month to view its Task 8 attraction and neighborhood rankings.",
        )

    hotels = load_csv("t4_hotels.csv")

    if hotels.empty:
        st.error("The Task 4 hotel results file could not be found.")
        st.stop()

    hotels["nightly_price"] = pd.to_numeric(
        hotels["nightly_price"], errors="coerce"
    )
    hotels["latitude"] = pd.to_numeric(
        hotels["latitude"], errors="coerce"
    )
    hotels["longitude"] = pd.to_numeric(
        hotels["longitude"], errors="coerce"
    )

    hotels = hotels.dropna(
        subset=["nightly_price", "latitude", "longitude"]
    ).copy()

    max_available = float(hotels["nightly_price"].max())
    min_available = float(hotels["nightly_price"].min())

    with filter_col2:
        budget = st.slider(
            "Maximum hotel price per night",
            min_value=0,
            max_value=max(100, int(max_available)),
            value=min(200, max(100, int(max_available))),
            step=10,
            format="$%d",
        )

    attraction_file, neighborhood_file, outlook_file, summary_file = (
        month_files(selected_month)
    )

    attractions = load_csv(attraction_file)
    neighborhoods = load_csv(neighborhood_file)

    if attractions.empty or neighborhoods.empty:
        st.warning("The selected month's Task 8 results are unavailable.")
        st.stop()

    attractions["latitude"] = pd.to_numeric(
        attractions["latitude"], errors="coerce"
    )
    attractions["longitude"] = pd.to_numeric(
        attractions["longitude"], errors="coerce"
    )

    attractions = attractions.dropna(
        subset=["latitude", "longitude"]
    ).copy()

    budget_hotels = hotels[
        hotels["nightly_price"] <= budget
    ].copy()

    st.write("")

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Hotels within budget", len(budget_hotels))
    metric2.metric("Ranked attractions", len(attractions))
    metric3.metric("Neighborhoods ranked", len(neighborhoods))

    st.markdown("### Map of hotels and attractions")

    st.markdown(
        """
        <span class="legend-item">
            <span class="legend-dot" style="background:#702B43;"></span>
            Hotels within budget
        </span>
        <span class="legend-item">
            <span class="legend-dot" style="background:#B68B55;"></span>
            Recommended attractions
        </span>
        """,
        unsafe_allow_html=True,
    )

    hotel_layer = pdk.Layer(
        "ScatterplotLayer",
        data=budget_hotels,
        get_position="[longitude, latitude]",
        get_fill_color=[112, 43, 67, 210],
        get_line_color=[255, 253, 250, 220],
        get_radius=95,
        radius_min_pixels=5,
        radius_max_pixels=13,
        pickable=True,
        auto_highlight=True,
    )

    attraction_layer = pdk.Layer(
        "ScatterplotLayer",
        data=attractions,
        get_position="[longitude, latitude]",
        get_fill_color=[182, 139, 85, 230],
        get_line_color=[255, 253, 250, 230],
        get_radius=125,
        radius_min_pixels=6,
        radius_max_pixels=15,
        pickable=True,
        auto_highlight=True,
    )

    map_view = pdk.ViewState(
        latitude=47.6062,
        longitude=-122.3321,
        zoom=11,
        pitch=0,
    )

    st.pydeck_chart(
        pdk.Deck(
            layers=[hotel_layer, attraction_layer],
            initial_view_state=map_view,
            map_style="light",
            tooltip={
                "html": (
                    "<b>{hotel_name}</b>"
                    "<b>{name}</b>"
                    "<br/>Neighborhood: {neighborhood}"
                    "<br/>Nightly price: ${nightly_price}"
                    "<br/>Category: {category}"
                ),
                "style": {
                    "backgroundColor": "#FFFDFA",
                    "color": "#332F2C",
                },
            },
        ),
        use_container_width=True,
    )

    st.caption(
        "Map tiles and geographic display: © OpenStreetMap contributors. "
        "Hotel markers show collected Task 4 rates within the selected budget."
    )

    st.divider()

    st.divider()

    st.markdown("### Top 10 recommended attractions")
    st.caption(
        "Ranked using the selected month's historical incident context "
        "and nearby hotel availability."
    )

    attraction_columns = [
        "rank",
        "name",
        "category",
        "neighborhood",
        "avg_monthly_incidents",
        "nearby_hotel_count",
        "cheapest_nearby_price",
    ]

    available_columns = [
        col for col in attraction_columns if col in attractions.columns
    ]

    attraction_table = attractions[available_columns].copy()

    if "cheapest_nearby_price" in attraction_table.columns:
        attraction_table["cheapest_nearby_price"] = (
            attraction_table["cheapest_nearby_price"].apply(format_money)
        )

    if "avg_monthly_incidents" in attraction_table.columns:
        attraction_table["avg_monthly_incidents"] = (
            pd.to_numeric(
                attraction_table["avg_monthly_incidents"],
                errors="coerce",
            ).round(1)
        )

    attraction_table = attraction_table.rename(columns={
        "rank": "Rank",
        "name": "Attraction",
        "category": "Type",
        "neighborhood": "Neighborhood",
        "avg_monthly_incidents": "Avg. monthly incidents",
        "nearby_hotel_count": "Nearby hotels",
        "cheapest_nearby_price": "Lowest nearby hotel",
    })

    st.dataframe(
        attraction_table,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Top 5 neighborhoods")
    st.caption(
        "A neighborhood-level view of attraction availability, "
        "historical incident context, and hotel prices."
    )

    neighborhood_columns = [
        "rank",
        "normalized_neighborhood",
        "attraction_count",
        "avg_monthly_incidents",
        "hotels_within_budget",
        "median_nightly_price",
    ]

    available_columns = [
        col for col in neighborhood_columns
        if col in neighborhoods.columns
    ]

    neighborhood_table = neighborhoods[available_columns].copy()

    if "median_nightly_price" in neighborhood_table.columns:
        neighborhood_table["median_nightly_price"] = (
            neighborhood_table["median_nightly_price"].apply(format_money)
        )

    if "avg_monthly_incidents" in neighborhood_table.columns:
        neighborhood_table["avg_monthly_incidents"] = (
            pd.to_numeric(
                neighborhood_table["avg_monthly_incidents"],
                errors="coerce",
            ).round(1)
        )

    neighborhood_table = neighborhood_table.rename(columns={
        "rank": "Rank",
        "normalized_neighborhood": "Neighborhood",
        "attraction_count": "Attractions",
        "avg_monthly_incidents": "Avg. monthly incidents",
        "hotels_within_budget": "Hotels within budget",
        "median_nightly_price": "Median nightly price",
    })

    st.dataframe(
        neighborhood_table,
        use_container_width=True,
        hide_index=True,
    )

    summary = load_text(summary_file)

    if summary:
        with st.expander(f"Task 8 analysis summary — {selected_month}"):
            st.markdown(summary)

    metadata = load_hotel_metadata()

    st.markdown("### Hotel price source and freshness")

    retrieved = metadata.get("retrieved_at", "Not recorded")
    check_in = metadata.get("check_in", "Not recorded")
    check_out = metadata.get("check_out", "Not recorded")
    source_name = (
        hotels["source"].dropna().iloc[0]
        if "source" in hotels.columns and hotels["source"].notna().any()
        else "Source not recorded"
    )

    st.caption(
        f"Rate collection: {check_in} to {check_out} · "
        f"Retrieved: {retrieved} · Source: {source_name} · "
        "These are collected rates, not guaranteed live quotes."
    )

    if "cache_age_hours" in hotels.columns:
        ages = pd.to_numeric(hotels["cache_age_hours"], errors="coerce")
        if ages.notna().any():
            st.caption(
                f"Recorded cache age in hotel results: "
                f"{ages.min():.2f}–{ages.max():.2f} hours."
            )

    if "rate_retrieved_at" in hotels.columns:
        st.caption(
            "Individual hotel retrieval timestamps are included in "
            "the source hotel results."
        )

    display_source_note()


# ---------------------------------------------------------
# TRAVEL INSIGHTS PAGE
# ---------------------------------------------------------

elif page == "Travel Insights":

    st.markdown('<div class="section-kicker">Understand the patterns</div>',
                unsafe_allow_html=True)
    st.title("Travel insights")
    st.write(
        "Compare the project's monthly ranking, neighborhood patterns, "
        "and historical context."
    )

    best_months = load_csv("t6_best_months.csv")

    if best_months.empty:
        st.warning("Task 6 monthly results could not be found.")
    else:
        st.markdown("### Monthly recommendations")

        st.caption(
            "Task 6 ranks months by combining closeness to 70°F with "
            "lower average monthly reported incident totals."
        )

        display_columns = [
            "recommendation_rank",
            "month_name",
            "average_temperature_f",
            "average_monthly_incidents",
            "combined_rank_score",
        ]

        display_columns = [
            col for col in display_columns if col in best_months.columns
        ]

        st.dataframe(
            best_months[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Compare a month")

        month_choice = st.selectbox(
            "Choose a month for neighborhood context",
            MONTH_NAMES,
        )

        attraction_file, neighborhood_file, outlook_file, summary_file = (
            month_files(month_choice)
        )

        outlook = load_csv(outlook_file)
        neighborhoods = load_csv(neighborhood_file)
        summary = load_text(summary_file)

        if not outlook.empty:
            st.markdown(f"#### Neighborhood outlook — {month_choice}")

            top_neighborhoods = outlook.sort_values(
                "selected_month_average", ascending=False
            ).head(10)

            show_columns = [
                "neighborhood",
                "selected_month_average",
                "city_share_percent",
                "seasonal_ratio",
            ]

            show_columns = [
                col for col in show_columns if col in top_neighborhoods.columns
            ]

            st.dataframe(
                top_neighborhoods[show_columns],
                use_container_width=True,
                hide_index=True,
            )

        if not neighborhoods.empty:
            st.markdown(f"#### Top ranked neighborhoods — {month_choice}")

            st.dataframe(
                neighborhoods,
                use_container_width=True,
                hide_index=True,
            )

        if summary:
            with st.expander(f"Task 8 summary — {month_choice}"):
                st.markdown(summary)

    display_source_note()


# ---------------------------------------------------------
# TRAVEL ASSISTANT
# ---------------------------------------------------------

elif page == "Travel Assistant":

    st.markdown(
        '<div class="section-kicker">PERSONALIZED TRIP PLANNING</div>',
        unsafe_allow_html=True,
    )
    st.title("Your Seattle travel assistant")
    st.write(
        "Ask anything about Seattle hotels, attractions, neighborhoods, "
        "travel planning, and historical incident trends."
    )

    # Load compact project data across all 12 months.
    neighborhood_data = []
    attraction_data = []

    for month_name in MONTH_NAMES:
        attraction_file, neighborhood_file, _, _ = month_files(month_name)

        month_neighborhoods = load_csv(neighborhood_file)
        if not month_neighborhoods.empty:
            cols = [
                c for c in [
                    "rank", "normalized_neighborhood", "attraction_count",
                    "hotels_within_budget", "median_nightly_price",
                    "avg_monthly_incidents"
                ] if c in month_neighborhoods.columns
            ]
            month_neighborhoods = month_neighborhoods[cols].copy()
            month_neighborhoods["month"] = month_name
            if "rank" in month_neighborhoods.columns:
                month_neighborhoods = month_neighborhoods.sort_values("rank").head(5)
            neighborhood_data.append(month_neighborhoods)

        month_attractions = load_csv(attraction_file)
        if not month_attractions.empty:
            cols = [
                c for c in [
                    "rank", "name", "category", "normalized_neighborhood",
                    "avg_monthly_incidents", "nearby_hotel_count",
                    "cheapest_nearby_hotel", "cheapest_nearby_price"
                ] if c in month_attractions.columns
            ]
            month_attractions = month_attractions[cols].copy()
            month_attractions["month"] = month_name
            if "rank" in month_attractions.columns:
                month_attractions = month_attractions.sort_values("rank").head(5)
            attraction_data.append(month_attractions)

    neighborhoods = (
        pd.concat(neighborhood_data, ignore_index=True)
        if neighborhood_data else pd.DataFrame()
    )
    attractions = (
        pd.concat(attraction_data, ignore_index=True)
        if attraction_data else pd.DataFrame()
    )

    hotels = load_csv("t4_hotels.csv")

    if not hotels.empty:
        hotel_columns = [
            c for c in [
                "hotel_name", "neighborhood", "nightly_price",
                "cheapest_provider", "providers_count", "within_budget"
            ] if c in hotels.columns
        ]
        hotels = hotels[hotel_columns].copy()
        if "nightly_price" in hotels.columns:
            hotels["nightly_price"] = pd.to_numeric(
                hotels["nightly_price"], errors="coerce"
            )
            hotels = (
                hotels.dropna(subset=["nightly_price"])
                .sort_values("nightly_price")
                .head(30)
            )

    data_context = (
        "HOTEL DATA (up to 30 lowest-priced hotels):\\n"
        + (hotels.to_csv(index=False) if not hotels.empty else "Unavailable")
        + "\\nTOP 5 NEIGHBORHOODS PER MONTH:\\n"
        + (
            neighborhoods.to_csv(index=False)
            if not neighborhoods.empty else "Unavailable"
        )
        + "\\nTOP 5 ATTRACTIONS PER MONTH:\\n"
        + (
            attractions.to_csv(index=False)
            if not attractions.empty else "Unavailable"
        )
    )

    system_prompt = (
        "You are the SafeStay Seattle travel assistant. "
        "Help visitors plan trips and understand Seattle hotels, attractions, "
        "neighborhoods, and historical incident information. "
        "Use the supplied project data for factual claims. "
        "The data covers multiple months, so compare months when relevant. "
        "Never invent prices, statistics, rankings, or attraction details. "
        "If information is unavailable, say so. "
        "Do not describe neighborhoods as completely safe or dangerous. "
        "Historical incident data is context, not a prediction of personal "
        "safety. Be friendly, practical, and concise. "
        "You may also answer general Seattle travel questions, but distinguish "
        "general knowledge from facts supplied by the project data. "
        "Do not claim to book hotels or make reservations."
    )

    if "safe_stay_chat" not in st.session_state:
        st.session_state.safe_stay_chat = []

    # Place the question box at the TOP of the page.
    with st.form("safe_stay_chat_form", clear_on_submit=True):
        user_question = st.text_input(
            "What would you like to know?",
            placeholder=(
                "Ask about hotels, attractions, neighborhoods, "
                "prices, or the best time to visit..."
            ),
        )
        submitted = st.form_submit_button("Send message")

    if submitted and user_question.strip():

        st.session_state.safe_stay_chat.append({
            "role": "user",
            "content": user_question.strip(),
        })

        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            answer = "The Groq API key is not configured. Please check the .env file."
        else:
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": "Use this project data as your reference:\n\n"
                    + data_context,
                },
            ]
            messages.extend(st.session_state.safe_stay_chat[-8:])

            try:
                with st.spinner("Preparing your answer..."):
                    response = requests.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": "openai/gpt-oss-120b",
                            "temperature": 0.3,
                            "messages": messages,
                        },
                        timeout=60,
                    )
                    response.raise_for_status()
                    answer = response.json()["choices"][0]["message"]["content"]
                    # Remove malformed Markdown emphasis from Groq responses.
                    answer = answer.replace("**", "").replace("*", "")
                    answer = answer.replace("__", "")
                    answer = answer.strip()

            except Exception as error:
                answer = (
                    "I couldn't connect to the travel assistant. "
                    f"Please try again. Details: {error}"
                )

        st.session_state.safe_stay_chat.append({
            "role": "assistant",
            "content": answer,
        })

        st.rerun()

    # Display the conversation underneath the question box.
    if st.session_state.safe_stay_chat:
        st.markdown("### Conversation")

        for message in st.session_state.safe_stay_chat:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    st.text(message["content"])
                else:
                    st.markdown(message["content"])

        if st.button("Clear conversation", key="clear_safe_stay_chat"):
            st.session_state.safe_stay_chat = []
            st.rerun()


# FOOTER
# ---------------------------------------------------------

st.markdown(
    """
    <div class="footer">
        <strong>SafeStay Seattle</strong><br/>
        A data-informed travel planning project. Historical reported
        incident data is contextual information only and should not
        be interpreted as a safety prediction or guarantee.
    </div>
    """,
    unsafe_allow_html=True,
)
