import math
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.2",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.2")
st.caption(
    "Backtest, ROI według rynku, kalibracja i analiza EV"
)

st.warning(
    "Model eksperymentalny. Wyniki historyczne "
    "nie gwarantują przyszłej rentowności."
)

files = st.file_uploader(
    "Wgraj pliki CSV Football-Data",
    type="csv",
    accept_multiple_files=True
)

if not files:
    st.stop()

frames = []

for f in files:
    try:
        x = pd.read_csv(f)

        needed = {
            "Date", "HomeTeam", "AwayTeam",
            "FTHG", "FTAG"
        }

        if not needed.issubset(x.columns):
            st.error(
                f"{f.name}: brak kolumn "
                f"{sorted(needed - set(x.columns))}"
            )
            st.stop()

        x["Date"] = pd.to_datetime(
            x["Date"],
            dayfirst=True,
            errors="coerce"
        )

        for c in ["FTHG", "FTAG"]:
            x[c] = pd.to_numeric(
                x[c],
                errors="coerce"
            )

        x = x.dropna(
            subset=[
                "Date", "HomeTeam", "AwayTeam",
                "FTHG", "FTAG"
            ]
        )

        x = x[
            (x["FTHG"] >= 0) &
            (x["FTAG"] >= 0)
        ]

        x["Dataset"] = f.name
        frames.append(x)

    except Exception as e:
        st.error(f"Błąd pliku {f.name}: {e}")
        st.stop()

df = pd.concat(
    frames,
    ignore_index=True
)

df = df.sort_values("Date").reset_index(drop=True)

if "Div" not in df.columns:
    df["Div"] = "Liga"

leagues = sorted(
    df["Div"].dropna().unique()
)

league = st.selectbox(
    "Wybierz ligę",
    leagues
)

df = df[df["Div"] == league].copy()

if len(df) < 70:
    st.error(
        "Potrzeba minimum 70 spotkań."
    )
    st.stop()

st.success(
    f"Wczytano {len(df)} spotkań ligi {league}"
)


# =====================================
# MODEL POISSONA
# =====================================

def poisson(k, lam):
    return (
        math.exp(-lam)
        * lam ** k
        / math.factorial(k)
    )


def forecast(hist, home, away):

    h = hist[
        hist["HomeTeam"] == home
    ]

    a = hist[
        hist["AwayTeam"] == away
    ]

    if len(h) < 4 or len(a) < 4:
        return None

    hg = hist["FTHG"].mean()
    ag = hist["FTAG"].mean()

    if min(hg, ag) <= 0:
        return None

    lh = max(
        0.08,
        min(
            5.0,
            float(
                h["FTHG"].mean()
                * a["FTAG"].mean()
                / hg
            )
        )
    )

    la = max(
        0.08,
        min(
            5.0,
            float(
                a["FTAG"].mean()
                * h["FTAG"].mean()
                / ag
            )
        )
    )

    matrix = [
        [
            poisson(i, lh)
            * poisson(j, la)
            for j in range(16)
        ]
        for i in range(16)
    ]

    total = sum(
        map(sum, matrix)
    )

    p = {}

    p["1"] = sum(
        matrix[i][j]
        for i in range(16)
        for j in range(i)
    ) / total

    p["X"] = sum(
        matrix[i][i]
        for i in range(16)
    ) / total

    p["2"] = sum(
        matrix[i][j]
        for i in range(16)
        for j in range(i + 1, 16)
    ) / total

    p["Over 2.5"] = sum(
        matrix[i][j]
        for i in range(16)
        for j in range(16)
        if i + j >= 3
    ) / total

    p["Under 2.5"] = (
        1 - p["Over 2.5"]
    )

    p["BTTS TAK"] = sum(
        matrix[i][j]
        for i in range(1, 16)
        for j in range
