import math
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.5",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.5")

st.caption(
    "Kalibracja 1X2, analiza błędów "
    "i test na późniejszym sezonie"
)

st.warning(
    "Wersja badawcza. Historyczne ROI "
    "nie gwarantuje przyszłych zysków."
)

# =====================================
# WCZYTYWANIE DANYCH
# =====================================

files = st.file_uploader(
    "Wgraj kilka sezonów CSV Football-Data",
    type="csv",
    accept_multiple_files=True
)

if not files:
    st.stop()

parts = []

for file in files:

    try:
        data = pd.read_csv(file)

        required = {
            "Date",
            "HomeTeam",
            "AwayTeam",
            "FTHG",
            "FTAG"
        }

        if not required.issubset(data.columns):

            missing = sorted(
                required - set(data.columns)
            )

            st.error(
                f"{file.name}: brak kolumn {missing}"
            )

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
            subset=[
                "Date",
                "HomeTeam",
                "AwayTeam",
                "FTHG",
                "FTAG",
                "Div"
            ]
        )

        data = data[
            (data["FTHG"] >= 0) &
            (data["FTAG"] >= 0)
        ]

        parts.append(data)

    except Exception as error:

        st.error(
            f"{file.name}: {error}"
        )

        st.stop()

df = pd.concat(
    parts,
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
    "Liga",
    sorted(df["Div"].unique())
)

df = df[
    df["Div"] == league
].copy()

# Sezon europejski zaczyna się w lipcu.

df["Sezon"] = np.where(
    df["Date"].dt.month >= 7,
    df["Date"].dt.year,
    df["Date"].dt.year - 1
).astype(int)

seasons = sorted(
    df["Sezon"].unique()
)

if len(seasons) < 3:

    st.error(
        "Potrzeba minimum 3 sezonów: "
        "historii, kalibracji i testu."
    )

    st.stop()

test_season = st.selectbox(
    "Sezon testowy",
    seasons[2:],
    index=len(seasons) - 3,
    format_func=lambda year:
        f"{year}/{year + 1}"
)

cal_season = max(
    season
    for season in seasons
    if season < test_season
)

train = df[
    df["Sezon"] < cal_season
]

cal = df[
    df["Sezon"] == cal_season
]

test = df[
    df["Sezon"] == test_season
]

if min(
    len(train),
    len(cal),
    len(test)
) < 60:

    st.error(
        "Za mało spotkań w historii, "
        "kalibracji lub teście."
    )

    st.stop()

st.info(
    f"Historia: {len(train)} meczów | "
    f"Kalibracja: {cal_season}/{cal_season + 1} "
    f"({len(cal)}) | "
    f"Test: {test_season}/{test_season + 1} "
    f"({len(test)})"
)

# =====================================
# KURSY BUKMACHERA
# =====================================

source = st.selectbox(
    "Kursy",
    [
        "Średnie otwarcia Avg",
        "Bet365 otwarcia B365"
    ]
)

if source.startswith("Średnie"):

    cols = {
        "1": "AvgH",
        "X": "AvgD",
        "2": "AvgA"
    }

else:

    cols = {
        "1": "B365H",
        "X": "B365D",
        "2": "B365A"
    }

PRIOR = 12
MAX_GOALS = 15

# =====================================
# MODEL POISSONA
# =====================================

def probs(history, home, away):

    h = history[
        history["HomeTeam"] == home
    ]

    a = history[
        history["AwayTeam"] == away
    ]

    if min(len(h), len(a)) < 3:
        return None

    gh = history["FTHG"].mean()
    ga = history["FTAG"].mean()

    if min(gh, ga) <= 0:
        return None

    def smooth(values, mean):

        return (
            values.sum() + PRIOR * mean
        ) / (len(values) + PRIOR)

    lh = np.clip(
        smooth(h["FTHG"], gh)
        * smooth(a["FTHG"], gh)
        / gh,
        0.1,
        5
    )

    la = np.clip(
        smooth(a["FTAG"], ga)
        * smooth(h["FTAG"], ga)
        / ga,
        0.1,
        5
    )

    ph = np.array([
        math.exp(-lh)
        * lh**i
        / math.factorial(i)
        for i in range(MAX_GOALS + 1)
    ])

    pa = np.array([
        math.exp(-la)
        * la**i
        / math.factorial(i)
        for i in range(MAX_GOALS + 1)
    ])

    matrix = np.outer(ph, pa)

    matrix /= matrix.sum()

    i, j = np.indices(matrix.shape)

    return np.array([
        matrix[i > j].sum(),
        matrix[i == j].sum(),
        matrix[i < j].sum()
    ])


# =====================================
# GENEROWANIE PROGNOZ
# =====================================

def generate(season, history_before):

    rows = []

    for day in sorted(
        season["Date"].unique()
    ):

        history = df[
            df["Date"] < day
        ]

        history = history[
            history["Sezon"] >= history_before
        ]

        matches = season[
            season["Date"] == day
        ]

        for _, match in matches.iterrows():

            prediction = probs(
                history,
                match["HomeTeam"],
                match["AwayTeam"]
            )

            if prediction is None:
                continue

            try:

                odds = np.array([
                    float(match[cols[k]])
                    for k in ["1", "X", "2"]
                ])

            except (
                KeyError,
                TypeError,
                ValueError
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
                "P": prediction,
                "Fair": fair,
                "Odds": odds,
                "Y": outcome
            })

    return rows


# =====================================
# METRYKI
# =====================================

def matrix(rows, key):

    return np.stack([
        row[key]
        for row in rows
    ])


def brier(probabilities, outcomes):

    actual = np.eye(3)[outcomes]

    return np.mean(
        np.sum(
            (probabilities - actual) ** 2,
            axis=1
        )
    )


def logloss(probabilities, outcomes):

    selected = probabilities[
        np.arange(len(outcomes)),
        outcomes
    ]

    return -np.mean(
        np.log(
            np.clip(selected, 1e-9, 1)
        )
    )


# =====================================
# BACKTEST
# =====================================

if st.button(
    "🚀 Uruchom test 1.5",
    type="primary"
):

    with st.spinner(
        "Liczenie prognoz chronologicznych..."
    ):

        calrows = generate(
            cal,
            min(seasons)
        )

        testrows = generate(
            test,
            min(seasons)
        )

    if (
        len(calrows) < 80
        or len(testrows) < 30
    ):

        st.error(
            "Za mało prognoz z kompletnymi kursami. "
            f"Kalibracja: {len(calrows)}, "
            f"test: {len(testrows)}."
        )

        st.stop()

    Xcal = np.log(
        np.clip(
            matrix(calrows, "P"),
            1e-5,
            1
        )
    )

    ycal = np.array([
        row["Y"]
        for row in calrows
    ])

    ytest = np.array([
        row["Y"]
        for row in testrows
    ])

    if len(np.unique(ycal)) < 3:

        st.error(
            "Kalibracja wymaga wszystkich "
            "trzech wyników 1X2."
        )

        st.stop()

    # =====================================
    # KALIBRACJA WIELOKLASOWA
    # =====================================

    calibrator = LogisticRegression(
        C=0.2,
        max_iter=2000
    )

    calibrator.fit(
        Xcal,
        ycal
    )

    raw = matrix(
        testrows,
        "P"
    )

    market = matrix(
        testrows,
        "Fair"
    )

    calibrated = calibrator.predict_proba(
        np.log(
            np.clip(raw, 1e-5, 1)
        )
    )

    corrected = np.zeros_like(raw)

    for index, label in enumerate(
        calibrator.classes_
    ):

        corrected[:, int(label)] = (
            calibrated[:, index]
        )

    # =====================================
    # PORÓWNANIE MODELI
    # =====================================

    metrics = []

    models = [
        ("Poisson", raw),
        ("Poisson kalibrowany", corrected),
        ("Bukmacher bez marży", market)
    ]

    for name, probabilities in models:

        metrics.append({
            "Model": name,
            "Mecze": len(ytest),
            "Brier 1X2": round(
                brier(probabilities, ytest),
                4
            ),
            "Log loss": round(
                logloss(probabilities, ytest),
                4
            )
        })

    st.subheader(
        "📊 Porównanie modeli na sezonie testowym"
    )

    st.dataframe(
        pd.DataFrame(metrics),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # BRIER OSOBNO DLA RYNKÓW
    # =====================================

    st.subheader(
        "🎯 Brier osobno dla 1, X i 2"
    )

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
                    (raw[:, k] - truth) ** 2
                ),
                4
            ),

            "Kalibrowany": round(
                np.mean(
                    (corrected[:, k] - truth) ** 2
                ),
                4
            ),

            "Bukmacher fair": round(
                np.mean(
                    (market[:, k] - truth) ** 2
                ),
                4
            ),

            "Średnia P kalibrowana %": round(
                corrected[:, k].mean() * 100,
                1
            ),

            "Rzeczywista częstość %": round(
                truth.mean() * 100,
                1
            )
        })

    st.dataframe(
        pd.DataFrame(details),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # KALIBRACJA PRAWDOPODOBIEŃSTW
    # =====================================

    st.subheader(
        "📈 Kalibracja: przedziały prawdopodobieństw"
    )

    records = []

    ranges = [
        (0, 0.2),
        (0.2, 0.4),
        (0.4, 0.6),
        (0.6, 0.8),
        (0.8, 1.001)
    ]

    for k, label in enumerate(
        ["1", "X", "2"]
    ):

        for low, high in ranges:

            mask = (
                (corrected[:, k] >= low)
                &
                (corrected[:, k] < high)
            )

            if not mask.any():
                continue

            records.append({
                "Rynek": label,
                "Przedział": (
                    f"{low:.0%}–"
                    f"{min(high, 1):.0%}"
                ),
                "Liczba": int(mask.sum()),

                "Prognoza %": round(
                    corrected[mask, k].mean()
                    * 100,
                    1
                ),

                "Rzeczywistość %": round(
                    (ytest[mask] == k).mean()
                    * 100,
                    1
                )
            })

    st.dataframe(
        pd.DataFrame(records),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # RANKING VALUE BETÓW
    # =====================================

    st.subheader(
        "💰 Ranking EV"
    )

    odds = matrix(
        testrows,
        "Odds"
    )

    ev = (
        corrected * odds - 1
    ) * 100

    bets = []

    for i, row in enumerate(testrows):

        for k, label in enumerate(
            ["1", "X", "2"]
        ):

            if ev[i, k] >= 5:

                won = (
                    ytest[i] == k
                )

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

                    "P kalibrowane %": round(
                        corrected[i, k] * 100,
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

                    "Zysk (j.)": round(
                        profit,
                        2
                    )
                })

    if bets:

        result = pd.DataFrame(
            bets
        ).sort_values(
            "EV %",
            ascending=False
        )

        st.metric(
            "Liczba wskazań EV ≥ 5%",
            len(result)
        )

        roi = (
            result["Zysk (j.)"].mean()
            * 100
        )

        st.metric(
            "Historyczne ROI",
            f"{roi:.2f}%"
        )

        st.dataframe(
            result,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Pobierz ranking CSV",
            result.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "patryk_value_1_5.csv",
            "text/csv"
        )

    else:

        st.info(
            "Brak historycznych wskazań EV ≥ 5%."
        )

    st.warning(
        "To test eksploracyjny. "
        "Jeśli sezon testowy był już analizowany, "
        "nie jest niezależnym potwierdzeniem. "
        "Nie zmieniaj parametrów po obejrzeniu wyników."
    )
