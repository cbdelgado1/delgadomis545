# ⚾ The Umpire State Building

MIS 545 final project: predicting the probability of six next-pitch outcomes in MLB
(ball, called strike, swing and miss, foul, in play without a hit, in play with a hit)
from Statcast data (2023–2025) with **XGBoost V1**.

The Streamlit app presents the project's data, model results, explainability and an
interactive ball-strike count explorer.

**Team:** Carlos Delgado · Nicholas Guerra · Adian Duarte · Sadie Kloeppel

### Run it on your own machine

Prerequisite: install `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`).

```
uv sync
uv run streamlit run streamlit_app.py
```
