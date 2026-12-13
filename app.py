import math
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.6",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.6")

st.caption(
    "Poisson | Dixon-Coles | Kalibracja | "
    "Value Bets | Backtesting"
)

st.warning(
    "Model eksperymentalny. Wyniki historyczne "
    "nie gwarantują przyszłych zysków."
)

# =====================================
# 1. WCZYTYWANIE DANYCH
# =====================================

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
            c for c in required
            if c not in data.columns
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

        if "Div" not in data.columns:
            data["Div"] = "Liga"

        data = data.dropna(
            subset=required + ["Div"]
        )

        data = data[
            (data["FTHG"] >= 0) &
            (data["FTAG"] >= 0)
        ]

        frames.append(data)

    except Exception as error:
        st.error(str(error))
        st.stop()

df = pd.concat(
    frames,
    ignore_index=True
)

df = df.drop_duplicates(
    subset=[
        "Div",
        "Date",
        "HomeTeam",
        "AwayTeam"
    ]
)

df = df.sort_values(
    "Date"
).reset_index(drop=True)

league = st.selectbox(
    "Wybierz ligę",
    sorted(df["Div"].unique())
)

df = df[df["Div"] == league].copy()

df["Sezon"] = np.where(
    df["Date"].dt.month >= 7,
    df["Date"].dt.year,
    df["Date"].dt.year - 1
).astype(int)

seasons = sorted(df["Sezon"].unique())

if len(seasons) < 3:
    st.error("Potrzeba minimum 3 sezonów.")
    st.stop()

test_season = st.selectbox(
    "Sezon testowy",
    seasons[2:],
    index=len(seasons) - 3,
    format_func=lambda x: f"{x}/{x+1}"
)

cal_season = max(
    s for s in seasons
    if s < test_season
)

train = df[df["Sezon"] < cal_season]
cal = df[df["Sezon"] == cal_season]
test = df[df["Sezon"] == test_season]

if min(len(train), len(cal), len(test)) < 60:
    st.error("Za mało danych do testu.")
    st.stop()

st.success(
    f"Historia: {len(train)} | "
    f"Kalibracja: {len(cal)} | "
    f"Test: {len(test)}"
)

# =====================================
# 2. PARAMETRY MODELU
# =====================================

PRIOR = 12
MAX_GOALS = 15
RHO = -0.08

source = st.selectbox(
    "Źródło kursów",
    [
        "Średnie Avg",
        "Bet365"
    ]
)

if source == "Średnie Avg":

    odds_cols = {
        "1": "AvgH",
        "X": "AvgD",
        "2": "AvgA"
    }

else:

    odds_cols = {
        "1": "B365H",
        "X": "B365D",
        "2": "B365A"
    }

# =====================================
# 3. WYGŁADZANIE STATYSTYK
# =====================================

def smooth(values, league_mean):

    n = len(values)

    return (
        values.sum() + PRIOR * league_mean
    ) / (n + PRIOR)


# =====================================
# 4. SIŁA ATAKU I OBRONY
# =====================================

def expected_goals(history, home, away):

    home_games = history[
        history["HomeTeam"] == home
    ]

    away_games = history[
        history["AwayTeam"] == away
    ]

    if min(
        len(home_games),
        len(away_games)
    ) < 3:
        return None

    league_home = history["FTHG"].mean()
    league_away = history["FTAG"].mean()

    if min(league_home, league_away) <= 0:
        return None

    # ATAK GOSPODARZY

    home_attack = (
        smooth(
            home_games["FTHG"],
            league_home
        ) / league_home
    )

    # OBRONA GOSPODARZY

    home_defence = (
        smooth(
            home_games["FTAG"],
            league_away
        ) / league_away
    )

    # ATAK GOŚCI

    away_attack = (
        smooth(
            away_games["FTAG"],
            league_away
        ) / league_away
    )

    # OBRONA GOŚCI

    away_defence = (
        smooth(
            away_games["FTHG"],
            league_home
        ) / league_home
    )

    # OCZEKIWANE BRAMKI

    lambda_home = (
        league_home
        * home_attack
        * away_defence
    )

    lambda_away = (
        league_away
        * away_attack
        * home_defence
    )

    return (
        float(np.clip(lambda_home, 0.1, 5)),
        float(np.clip(lambda_away, 0.1, 5))
    )


# =====================================
# 5. ROZKŁAD POISSONA
# =====================================

def poisson(k, lam):

    return (
        math.exp(-lam)
        * lam ** k
        / math.factorial(k)
    )


# =====================================
# 6. DIXON-COLES
# =====================================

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


# =====================================
# 7. MACIERZ WYNIKÓW
# =====================================

def predict(history, home, away, rho=0):

    goals = expected_goals(
        history,
        home,
        away
    )

    if goals is None:
        return None

    lh, la = goals

    matrix = np.zeros(
        (MAX_GOALS + 1, MAX_GOALS + 1)
    )

    for i in range(MAX_GOALS + 1):

        for j in range(MAX_GOALS + 1):

            probability = (
                poisson(i, lh)
                * poisson(j, la)
            )

            correction = dc_tau(
                i, j, lh, la, rho
            )

            if correction <= 0:
                return None

            matrix[i, j] = (
                probability * correction
            )

    matrix /= matrix.sum()

    i, j = np.indices(matrix.shape)

    p1 = matrix[i > j].sum()
    px = matrix[i == j].sum()
    p2 = matrix[i < j].sum()

    return np.array([
        p1,
        px,
        p2
    ])


# =====================================
# 8. GENEROWANIE PROGNOZ
# =====================================

def generate(season):

    rows = []

    for day in sorted(season["Date"].unique()):

        history = df[df["Date"] < day]

        matches = season[
            season["Date"] == day
        ]

        for _, match in matches.iterrows():

            raw = predict(
                history,
                match["HomeTeam"],
                match["AwayTeam"],
                0
            )

            dc = predict(
                history,
                match["HomeTeam"],
                match["AwayTeam"],
                RHO
            )

            if raw is None or dc is None:
                continue

            try:

                odds = np.array([
                    float(match[odds_cols[k]])
                    for k in ["1", "X", "2"]
                ])

            except (
                KeyError,
                ValueError,
                TypeError
            ):
                continue

            if (
                not np.all(np.isfinite(odds))
                or np.any(odds <= 1)
            ):
                continue

            implied = 1 / odds

            fair = (
                implied / implied.sum()
            )

            if match["FTHG"] > match["FTAG"]:
                outcome = 0

            elif match["FTHG"] == match["FTAG"]:
                outcome = 1

            else:
                outcome = 2

            rows.append({
                "Data": pd.Timestamp(day),
                "Mecz": (
                    f"{match['HomeTeam']} - "
                    f"{match['AwayTeam']}"
                ),
                "Poisson": raw,
                "Dixon": dc,
                "Fair": fair,
                "Odds": odds,
                "Y": outcome
            })

    return rows


# =====================================
# 9. METRYKI
# =====================================

def get_matrix(rows, key):

    return np.stack([
        row[key] for row in rows
    ])


def brier(p, y):

    actual = np.eye(3)[y]

    return np.mean(
        np.sum(
            (p - actual) ** 2,
            axis=1
        )
    )


def logloss(p, y):

    selected = p[
        np.arange(len(y)),
        y
    ]

    return -np.mean(
        np.log(
            np.clip(selected, 1e-9, 1)
        )
    )


# =====================================
# 10. URUCHOMIENIE TESTU
# =====================================

if st.button(
    "🚀 Uruchom PATRYK MODEL 1.6",
    type="primary"
):

    with st.spinner("Obliczanie prognoz..."):

        calrows = generate(cal)
        testrows = generate(test)

    if (
        len(calrows) < 80
        or len(testrows) < 30
    ):

        st.error(
            "Za mało prognoz do kalibracji lub testu."
        )

        st.stop()

    ycal = np.array([
        row["Y"] for row in calrows
    ])

    ytest = np.array([
        row["Y"] for row in testrows
    ])

    raw_cal = get_matrix(
        calrows,
        "Poisson"
    )

    raw_test = get_matrix(
        testrows,
        "Poisson"
    )

    dc_test = get_matrix(
        testrows,
        "Dixon"
    )

    market = get_matrix(
        testrows,
        "Fair"
    )

    # =====================================
    # 11. KALIBRACJA
    # =====================================

    if len(np.unique(ycal)) < 3:
        st.error(
            "W próbie kalibracyjnej brakuje "
            "jednego z wyników 1X2."
        )
        st.stop()

    calibrator = LogisticRegression(
        C=0.2,
        max_iter=2000
    )

    calibrator.fit(
        np.log(
            np.clip(raw_cal, 1e-5, 1)
        ),
        ycal
    )

    predicted = calibrator.predict_proba(
        np.log(
            np.clip(raw_test, 1e-5, 1)
        )
    )

    calibrated = np.zeros_like(raw_test)

    for index, label in enumerate(
        calibrator.classes_
    ):
        calibrated[:, int(label)] = (
            predicted[:, index]
        )

    # =====================================
    # 12. PORÓWNANIE MODELI
    # =====================================

    models = {
        "Poisson": raw_test,
        "Dixon-Coles": dc_test,
        "Poisson kalibrowany": calibrated,
        "Bukmacher bez marży": market
    }

    results = []

    for name, probabilities in models.items():

        results.append({
            "Model": name,
            "Mecze": len(ytest),
            "Brier 1X2": round(
                brier(probabilities, ytest),
                4
            ),
            "Log Loss": round(
                logloss(probabilities, ytest),
                4
            )
        })

    st.header("📊 Porównanie modeli")

    st.dataframe(
        pd.DataFrame(results),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # 13. BRIER OSOBNO DLA 1X2
    # =====================================

    st.header("🎯 Analiza 1X2")

    details = []

    for k, label in enumerate(
        ["1", "X", "2"]
    ):

        truth = (
            ytest == k
        ).astype(float)

        details.append({
            "Rynek": label,

            "Poisson": round(
                np.mean(
                    (raw_test[:, k] - truth) ** 2
                ),
                4
            ),

            "Dixon-Coles": round(
                np.mean(
                    (dc_test[:, k] - truth) ** 2
                ),
                4
            ),

            "Kalibrowany": round(
                np.mean(
                    (calibrated[:, k] - truth) ** 2
                ),
                4
            ),

            "Bukmacher": round(
                np.mean(
                    (market[:, k] - truth) ** 2
                ),
                4
            ),

            "Prognoza %": round(
                calibrated[:, k].mean() * 100,
                2
            ),

            "Rzeczywistość %": round(
                truth.mean() * 100,
                2
            )
        })

    st.dataframe(
        pd.DataFrame(details),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # 14. VALUE BETS
    # =====================================

    st.header("💰 Historyczny ranking VALUE")

    odds = get_matrix(
        testrows,
        "Odds"
    )

    ev = (
        calibrated * odds - 1
    ) * 100

    bets = []

    for i, row in enumerate(testrows):

        for k, label in enumerate(
            ["1", "X", "2"]
        ):

            if ev[i, k] >= 5:

                won = ytest[i] == k

                profit = (
                    odds[i, k] - 1
                    if won else -1
                )

                bets.append({
                    "Data": (
                        row["Data"]
                        .date()
                        .isoformat()
                    ),

                    "Mecz": row["Mecz"],
                    "Rynek": label,

                    "Kurs": round(
                        odds[i, k],
                        2
                    ),

                    "P model %": round(
                        calibrated[i, k] * 100,
                        2
                    ),

                    "P rynku fair %": round(
                        market[i, k] * 100,
                        2
                    ),

                    "EV %": round(
                        ev[i, k],
                        2
                    ),

                    "Trafiony": int(won),

                    "Zysk": round(
                        profit,
                        2
                    )
                })

    if bets:

        bets_df = pd.DataFrame(
            bets
        ).sort_values(
            "EV %",
            ascending=False
        )

        roi = (
            bets_df["Zysk"].mean()
            * 100
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Liczba zakładów",
            len(bets_df)
        )

        col2.metric(
            "ROI",
            f"{roi:.2f}%"
        )

        st.dataframe(
            bets_df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Pobierz wyniki CSV",
            bets_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "patryk_value_1_6.csv",
            "text/csv"
        )

    else:

        st.info(
            "Brak zakładów z EV >= 5%."
        )

    st.warning(
        "Wyniki dotyczą danych historycznych. "
        "Sezon wcześniej analizowany nie jest "
        "niezależnym testem. "
        "Nie dobieraj parametrów pod jego wynik."
    )
