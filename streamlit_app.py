"""The Umpire State Building — MIS 545 final project showcase.

Predicting the probability of six next-pitch outcomes in MLB using Statcast
data (2023–2025) and XGBoost. All figures come from the team's notebook and
project report.
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ASSETS = Path(__file__).parent / "assets"
NAVY = "#0C234B"
RED = "#AB0520"
OUTCOME_COLORS = {
    "Ball": "#0C234B",
    "Called strike": "#378DBD",
    "Swing and miss": "#AB0520",
    "Foul ball": "#EF8F00",
    "In play – no hit": "#70B865",
    "In play – hit": "#1E5288",
}
OUTCOMES = list(OUTCOME_COLORS)

st.set_page_config(
    page_title="The Umpire State Building",
    page_icon="⚾",
    layout="wide",
)

st.markdown(
    f"""
    <style>
      .bottom-line {{
        border-left: 5px solid {RED};
        background: rgba(55, 141, 189, 0.10);
        padding: 0.9rem 1.1rem;
        border-radius: 4px;
        margin: 0.5rem 0 1.25rem 0;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def image(name: str, caption: str) -> None:
    path = ASSETS / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)


# --------------------------------------------------------------------------
# Data from the notebook / report
# --------------------------------------------------------------------------

TARGET_DIST = pd.DataFrame(
    {
        "Outcome": ["Ball", "Foul ball", "Called strike", "In play – no hit",
                    "Swing and miss", "In play – hit"],
        "Pitches": [760744, 409256, 349714, 252521, 238010, 120800],
        "Share (%)": [35.698, 19.204, 16.410, 11.850, 11.169, 5.669],
    }
)

# Outcome probabilities (%) by ball-strike count — 2023 training season.
# Order: Ball, Called strike, Swing and miss, Foul ball, In play–no hit, In play–hit
COUNT_TABLE = {
    (0, 0): (183033, [38.24, 30.63, 7.83, 12.38, 7.21, 3.71]),
    (0, 1): (92846, [40.13, 10.91, 12.72, 19.02, 11.77, 5.45]),
    (0, 2): (48606, [44.83, 3.58, 13.55, 20.37, 11.98, 5.69]),
    (1, 0): (70114, [33.96, 23.28, 10.31, 16.83, 10.21, 5.40]),
    (1, 1): (72383, [34.66, 10.95, 13.43, 21.28, 13.17, 6.50]),
    (1, 2): (69377, [38.36, 3.87, 14.29, 22.77, 14.19, 6.53]),
    (2, 0): (23725, [31.02, 26.21, 8.86, 17.19, 11.14, 5.58]),
    (2, 1): (37356, [29.53, 12.76, 12.68, 23.14, 14.70, 7.19]),
    (2, 2): (59293, [30.96, 4.78, 13.93, 26.42, 16.14, 7.77]),
    (3, 0): (7318, [34.01, 56.29, 1.41, 4.33, 2.53, 1.43]),
    (3, 1): (15541, [28.41, 17.88, 9.25, 22.57, 14.46, 7.43]),
    (3, 2): (36099, [23.21, 6.49, 12.63, 29.67, 18.76, 9.23]),
}

V1_VALIDATION = pd.DataFrame(
    {
        "Model (2024 validation)": ["Historical frequency", "Count-conditional",
                                    "Multinomial logistic regression",
                                    "Random Forest", "XGBoost V1"],
        "Accuracy (%)": [35.46, 36.08, 36.25, 36.27, 36.35],
        "Macro F1": [0.0873, 0.1191, 0.1373, 0.1368, 0.1476],
        "Log loss": [1.6429, 1.5832, 1.5697, 1.5702, 1.5662],
    }
)

VERSIONS = pd.DataFrame(
    {
        "Version / split": ["V1: by season", "V2: random by game",
                            "V3: chronological"],
        "Train pitches": [713723, 1806706, 1808021],
        "Test pitches": [706839, 320387, 319072],
        "Accuracy (%)": [36.6219, 36.7927, 36.5899],
        "Macro F1": [0.147125, 0.153479, 0.152706],
        "Log loss": [1.563954, 1.558898, 1.560895],
    }
)

MATCHED = pd.DataFrame(
    {
        "Metric": ["Accuracy", "Macro F1", "Log loss"],
        "V1": ["36.5162%", "0.146736", "1.563693"],
        "V3": ["36.5899%", "0.152706", "1.560895"],
        "Change": ["+0.0737 pp", "+0.005970", "0.1789% lower"],
    }
)

FEATURE_GROUPS = pd.DataFrame(
    {
        "Predictor group": ["Game context", "Previous pitch",
                            "Historical pitcher", "Historical batter"],
        "Count": [11, 9, 5, 6],
        "Examples": [
            "Count, inning, outs, bases, score, pitcher workload, prior pitches in PA",
            "Type, outcome, speed, location, movement, spin, availability",
            "Prior pitch count, ball, called-strike, swing-miss and hit-allowed rates",
            "Prior pitch count, swing, contact, in-play and hit rates",
        ],
        "Share of total gain (%)": [58.37, 14.74, 9.42, 17.48],
    }
)

GAIN = pd.DataFrame(
    [
        ("ball_strike_count", 31.6299), ("prior_physical_pitches_in_pa", 20.1031),
        ("batter_swing_rate", 5.3572), ("batter_contact_rate", 4.9503),
        ("previous_pitch_description", 2.9355), ("batter_in_play_rate", 2.7848),
        ("pitcher_swing_miss_rate", 2.7171), ("has_previous_pitch", 2.1855),
        ("pitcher_ball_rate", 1.9531), ("pitcher_pitches_so_far", 1.9338),
        ("pitcher_called_strike_rate", 1.8481), ("batter_prior_pitches", 1.8269),
        ("previous_release_speed", 1.6769), ("pitcher_prior_pitches", 1.5290),
        ("previous_spin_rate", 1.5156), ("previous_plate_z", 1.4869),
        ("previous_pfx_z", 1.4665), ("previous_plate_x", 1.3889),
        ("pitcher_hit_allowed_rate", 1.3702), ("batter_hit_given_in_play_rate", 1.3263),
        ("batter_hit_rate", 1.2325), ("previous_pfx_x", 1.2229),
        ("score_differential", 1.1460), ("previous_pitch_type", 0.8561),
        ("handedness_matchup", 0.6725), ("outs_when_up", 0.6667),
        ("inning", 0.6612), ("runner_on_3b", 0.5530), ("runner_on_1b", 0.4517),
        ("runner_on_2b", 0.3934), ("inning_topbot", 0.1582),
    ],
    columns=["Predictor", "Share of total gain (%)"],
)

HIT_SHAP = pd.DataFrame(
    [
        ("prior_physical_pitches_in_pa", 0.128555), ("batter_in_play_rate", 0.053282),
        ("pitcher_pitches_so_far", 0.048451), ("ball_strike_count", 0.044411),
        ("pitcher_swing_miss_rate", 0.043450), ("outs_when_up", 0.032998),
        ("previous_spin_rate", 0.027800), ("batter_swing_rate", 0.027223),
        ("batter_prior_pitches", 0.020751), ("runner_on_1b", 0.020387),
        ("previous_release_speed", 0.019061), ("pitcher_hit_allowed_rate", 0.018233),
        ("pitcher_prior_pitches", 0.017288), ("score_differential", 0.014662),
        ("batter_hit_rate", 0.014038),
    ],
    columns=["Predictor", "Mean |SHAP|"],
)


def hbar(df: pd.DataFrame, x: str, y: str, color: str, fmt: str) -> go.Figure:
    fig = px.bar(df.sort_values(x), x=x, y=y, orientation="h", text=x)
    fig.update_traces(marker_color=color, texttemplate=fmt, textposition="outside",
                      cliponaxis=False)
    fig.update_layout(height=max(320, 28 * len(df)), margin=dict(l=10, r=40, t=10, b=10),
                      yaxis_title=None)
    return fig


# --------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------


def page_overview() -> None:
    st.title("⚾ The Umpire State Building")
    st.caption("MIS 545 · Machine Learning Final Project · "
               "Carlos Delgado · Nicholas Guerra · Adian Duarte · Sadie Kloeppel")

    st.markdown(
        '<div class="bottom-line"><b>Bottom line:</b> Our six-class next-pitch model '
        "improves on historical benchmarks, but predicting exact outcomes remains "
        "difficult. This app presents <b>XGBoost V1</b>: trained on 2023, validated on "
        "2024 and tested on the full, independent 2025 season.</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Eligible pitches", "2,127,093")
    c2.metric("MLB games", "7,275")
    c3.metric("V1 2025 test accuracy", "36.62%")
    c4.metric("V1 2025 test log loss", "1.5640", "-1.03% vs count baseline",
              delta_color="inverse")

    st.subheader("Objective")
    st.write(
        "Predict the probability of six mutually exclusive outcomes **before the next "
        "pitch is thrown**, using only information available at that moment: game "
        "context, the previous pitch in the plate appearance, and each player's "
        "history up to (but not including) the current date."
    )

    cols = st.columns(6)
    for col, name in zip(cols, OUTCOMES):
        col.markdown(
            f"<div style='background:{OUTCOME_COLORS[name]};color:white;padding:0.7rem;"
            f"border-radius:6px;text-align:center;font-weight:600'>{name}</div>",
            unsafe_allow_html=True,
        )
    st.caption("The six probabilities sum to 100%. From them we also derive "
               "ball-in-play probability and hit probability given a ball in play.")

    st.subheader("Data source")
    st.write(
        "MLB Statcast (Baseball Savant) via PyBaseball, 2023–2025 regular seasons: "
        "**2,145,111 raw records across 7,289 games**. We removed automatic calls, "
        "hit-by-pitches, pitchouts, catcher interference and 14 suspended games."
    )


def page_data() -> None:
    st.title("Data & features")

    left, right = st.columns([1, 1])
    with left:
        st.subheader("Target distribution (2023–2025)")
        fig = px.bar(TARGET_DIST, x="Outcome", y="Share (%)", text="Share (%)",
                     color="Outcome", color_discrete_map=OUTCOME_COLORS)
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside",
                          cliponaxis=False)
        fig.update_layout(showlegend=False, height=380, margin=dict(t=10, b=10),
                          xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Classes are imbalanced: a ball is ~6× more common than a hit.")
    with right:
        st.subheader("Predictor groups")
        st.dataframe(FEATURE_GROUPS.drop(columns="Share of total gain (%)"),
                     hide_index=True, use_container_width=True)
        st.write(
            "Median imputation, missing-value indicators and one-hot encoding turn the "
            "31 predictors into **91 model inputs** (logistic regression also uses scaling)."
        )

    st.subheader("Leakage prevention")
    st.markdown(
        "- Every predictor is **available before the pitch**; current-pitch measurements "
        "and outcomes are excluded.\n"
        "- Previous-pitch physical features are **lagged within each plate appearance**.\n"
        "- Player histories use **only earlier dates**, never the current day or the future.\n"
        "- Suspended-and-resumed games were dropped so chronology stays clean."
    )

    st.subheader("Exploratory analysis")
    a, b = st.columns(2)
    with a:
        image("eda_outcomes_by_count.png", "Outcome probabilities by count (2023)")
    with b:
        image("eda_hit_probability.png", "Probability of a successful hit on the next pitch")


def page_explorer() -> None:
    st.title("Count explorer")
    st.write(
        "The ball-strike count is the single strongest predictor (31.6% of XGBoost's "
        "total gain). Pick a count to see the historical outcome probabilities from the "
        "**2023 training season**. This is the *count-conditional benchmark* the model "
        "had to beat."
    )

    c1, c2 = st.columns(2)
    balls = c1.select_slider("Balls", options=[0, 1, 2, 3], value=0)
    strikes = c2.select_slider("Strikes", options=[0, 1, 2], value=0)

    n, probs = COUNT_TABLE[(balls, strikes)]
    df = pd.DataFrame({"Outcome": OUTCOMES, "Probability (%)": probs})

    in_play = probs[4] + probs[5]
    hit_given_in_play = probs[5] / in_play * 100 if in_play else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Count", f"{balls}-{strikes}")
    m2.metric("Pitches observed", f"{n:,}")
    m3.metric("Ball in play", f"{in_play:.1f}%")
    m4.metric("Hit | in play", f"{hit_given_in_play:.1f}%")

    fig = px.bar(df, x="Outcome", y="Probability (%)", text="Probability (%)",
                 color="Outcome", color_discrete_map=OUTCOME_COLORS)
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False)
    fig.update_layout(showlegend=False, height=420, yaxis_range=[0, 62],
                      margin=dict(t=10, b=10), xaxis_title=None)
    st.plotly_chart(fig, use_container_width=True)

    most = df.loc[df["Probability (%)"].idxmax()]
    st.info(f"Most likely outcome at {balls}-{strikes}: **{most['Outcome']}** "
            f"({most['Probability (%)']:.1f}%). Even the most likely outcome usually "
            "happens less than half the time, which is why we show probabilities "
            "rather than a single predicted outcome.")

    with st.expander("Full table: all 12 counts"):
        rows = [
            {"Count": f"{b}-{s}", "Pitches": n_, **dict(zip(OUTCOMES, p))}
            for (b, s), (n_, p) in COUNT_TABLE.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def page_models() -> None:
    st.title("Models & results")

    st.subheader("V1: original development")
    st.write(
        "Chronological split: **2023 train** (713,723) · **2024 validation** (706,531) · "
        "**2025 independent test** (706,839). Log loss is the primary metric; accuracy and "
        "macro F1 are secondary. XGBoost used depth 6, learning rate 0.08 and early stopping "
        "at 172 rounds."
    )
    st.dataframe(
        V1_VALIDATION.style.highlight_min("Log loss", color="#d7e3f4")
        .highlight_max(["Accuracy (%)", "Macro F1"], color="#d7e3f4")
        .format({"Accuracy (%)": "{:.2f}", "Macro F1": "{:.4f}", "Log loss": "{:.4f}"}),
        hide_index=True, use_container_width=True,
    )
    st.success("**2025 independent test (V1):** 36.62% accuracy · 0.1471 macro F1 · "
               "1.5640 log loss. That is 4.69% lower log loss than the unconditional "
               "baseline and 1.03% lower than the count baseline.")

    a, b = st.columns(2)
    with a:
        image("model_comparison.png", "Model performance comparison")
    with b:
        image("xgb_learning_curve.png", "XGBoost validation learning curve")

    st.subheader("Why V1")
    st.markdown(
        "- **Clean, forward-looking evaluation:** trained only on 2023, tuned on 2024, and "
        "scored once on the entire 2025 season, so no test game informs training.\n"
        "- **Beats every benchmark and alternative** on the 2024 validation set by log loss, "
        "accuracy and macro F1.\n"
        "- **Stable across seasons:** 2025 test results match 2024 validation closely.\n"
        "- **Fully diagnosed:** the confusion matrix, calibration, gain and SHAP results in "
        "this app all come from V1."
    )

    st.subheader("Class-level diagnostics (V1)")
    a, b = st.columns(2)
    with a:
        image("confusion_matrix_2025.png", "V1: 2025 test confusion matrix")
    with b:
        image("class_performance.png", "Class-level predictive performance")

    with st.expander("Supplementary experiments: would more training data help? (V2 & V3)"):
        st.write(
            "Same 31 predictors and fixed XGBoost configuration, about 2.5× V1's training "
            "data. **V2** randomly assigned 6,184 training and 1,091 test games (seed 42). "
            "**V3** trained through July 5, 2025 and tested July 6 – Sept 28. Each uses a "
            "different test set, so these are not fresh independent tests of V1."
        )
        st.dataframe(
            VERSIONS.style.format({
                "Train pitches": "{:,}", "Test pitches": "{:,}",
                "Accuracy (%)": "{:.4f}", "Macro F1": "{:.6f}", "Log loss": "{:.6f}",
            }),
            hide_index=True, use_container_width=True,
        )
        st.markdown("**Matched late-2025 test (319,072 pitches)**")
        st.dataframe(MATCHED, hide_index=True, use_container_width=True)
        st.write("V3 improved every matched metric only marginally, so more data has "
                 "diminishing returns. That supports keeping V1 and looking for better "
                 "pre-pitch predictors instead.")


def page_explain() -> None:
    st.title("Explainability")
    st.caption("All diagnostics on this page are for XGBoost V1. Importance is not causal.")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Total gain by predictor")
        top_n = st.slider("Predictors shown", 5, 31, 15)
        st.plotly_chart(hbar(GAIN.head(top_n), "Share of total gain (%)", "Predictor",
                             NAVY, "%{x:.2f}%"), use_container_width=True)
    with right:
        st.subheader("By predictor group")
        fig = px.pie(FEATURE_GROUPS, names="Predictor group",
                     values="Share of total gain (%)", hole=0.5,
                     color_discrete_sequence=[NAVY, "#378DBD", RED, "#EF8F00"])
        fig.update_layout(height=360, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.write("Ball-strike count (31.6%) and prior pitches in the plate appearance "
                 "(20.1%) together explain **51.7%** of total gain.")

    st.subheader("What drives successful hits? (TreeSHAP, 2,000 validation pitches)")
    st.plotly_chart(hbar(HIT_SHAP, "Mean |SHAP|", "Predictor", RED, "%{x:.3f}"),
                    use_container_width=True)

    st.subheader("Calibration")
    st.write(
        "Across 194,568 test pitches, predicted hit probability averaged **6.831%** vs. "
        "**6.828%** observed (calibration error 0.089 pp). But the model almost never "
        "picks *hit* as the single most likely outcome (3 of 40,072 actual hits), and it "
        "overestimates unusually high hit probabilities."
    )
    a, b = st.columns(2)
    with a:
        image("hit_calibration.png", "Successful-hit probability calibration")
    with b:
        image("hit_calibration_by_season.png", "Hit calibration by season")

    with st.expander("More SHAP charts"):
        image("shap_overall.png", "Overall SHAP feature importance")
        image("shap_individual_pitch.png", "Individual pitch: successful-hit explanation")


def page_limits() -> None:
    st.title("Limitations & next steps")
    st.markdown(
        "**What the model can and can't do**\n"
        "- Accuracy tops out around **36–37%**; the next pitch is inherently noisy.\n"
        "- The model is well-calibrated on average, so it's useful for **probabilities**, "
        "not for calling a single outcome.\n"
        "- More training data gave only marginal gains. Richer pre-pitch predictors are "
        "the likely next lever.\n"
        "- V1 rarely names *hit* as the most likely outcome (3 of 40,072 actual hits) and "
        "overestimates unusually high hit probabilities.\n\n"
        "**Next steps**\n"
        "- Verify saved V1 model predictions and package V1 for live inference.\n"
        "- Build a historical replay interface with six probabilities, derived hit / "
        "in-play probabilities and an explanation panel."
    )


PAGES = {
    "Overview": page_overview,
    "Data & features": page_data,
    "Count explorer": page_explorer,
    "Models & results": page_models,
    "Explainability": page_explain,
    "Limitations & next steps": page_limits,
}

with st.sidebar:
    st.markdown("## ⚾ Umpire State Building")
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("MIS 545 · University of Arizona\n\nData: MLB Statcast via PyBaseball, "
               "2023–2025 regular seasons.")

PAGES[choice]()
