import math
import numpy as np
import pandas as pd
import streamlit as st

from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.3",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.3")

st.caption(
    "Poisson + Dixon-Coles + kalibracja + backtest"
)

st.warning(
    "Model eksperymentalny. Dodatnie EV i ROI "
    "nie gwarantują rzeczywistej przewagi."
)

# ==========================================
# DANE
# ==========================================

files = st.file_uploader(
    "Wgraj pliki CSV Football-Data",
    type="csv",
    accept_multiple_files=True
)

if not files:
    st.stop()

frames = []

for file in files:

    try:
        data = pd.read_csv(file)

        required = [
            "Date",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG"
        ]

        missing = [
            col for col in required
            if col not in data.columns
        ]

        if missing:
            st.error(f"Brak kolumn: {missing}")
            st.stop()

        data["Date"] = pd.to_datetime(
            data["Date"],
            dayfirst=True,
            errors="coerce"
        )

        for col in ["FTHG", "FTAG"]:
            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

        data = data.dropna(subset=required)

        data = data[
            (data["FTHG"] >= 0) &
            (data["FTAG"] >= 0)
        ]

        if "Div" not in data.columns:
            data["Div"] = "Liga"

        frames.append(data)

    except Exception as error:
        st.error(str(error))
        st.stop()

df = pd.concat(
    frames,
    ignore_index=True
)

df = df.drop_duplicates(
    subset=["Div", "Date", "HomeTeam", "AwayTeam"]
)

df = df.sort_values("Date").reset_index(drop=True)

league = st.selectbox(
    "Wybierz ligę",
    sorted(df["Div"].unique())
)

df = df[df["Div"] == league].copy()

if len(df) < 100:
    st.error("Potrzeba minimum 100 meczów.")
    st.stop()

st.success(f"Wczytano {len(df)} spotkań")


# ==========================================
# POISSON
# ==========================================

def poisson(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


# ==========================================
# DIXON-COLES
# ==========================================

def dc_tau(x, y, lh, la, rho):

    if x == 0 and y == 0:
        return 1 - lh * la * rho

    if x == 0 and y == 1:
        return 1 + lh * rho

    if x == 1 and y == 0:
        return 1 + la * rho

    if x == 1 and y == 1:
        return 1 - rho

    return 1


def score_matrix(lh, la, rho=0):

    matrix = np.zeros((16, 16))

    for i in range(16):
        for j in range(16):

            probability = (
                poisson(i, lh)
                * poisson(j, la)
            )

            correction = dc_tau(
     
