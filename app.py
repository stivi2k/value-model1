import math
import numpy as np
import pandas as pd
import streamlit as st

from sklearn.linear_model import LogisticRegression

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.8",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.8")

st.caption(
    "MODEL HYBRYDOWY | POISSON + RYNEK + AI"
)

st.warning(
    "Model badawczy. Historyczne wyniki "
    "nie gwarantują przyszłych zysków."
)

# =====================================
# 1. DANE
# =====================================

files = st.file_uploader(
    "Wgraj kilka sezonów CSV Football-Data",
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

        if "Div" not in data.columns:
            data["Div"] = "Liga"

        data = data.dropna(
            subset=required + ["Div"]
        )

        data = data[
            (data["FTHG"] >= 0) &
            (data["FTAG"] >= 0) &
            (data["FTHG"] % 1 == 0) &
            (data["FTAG"] % 1 == 0)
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

df = df[
    df["Div"] == league
].copy()

# =====================================
# 2. SEZONY
# =====================================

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
        "Potrzebne minimum 3 sezony danych."
    )
    st.stop()

test_year = st.selectbox(
    "Sezon testowy",
    seasons[2:],
    index=len(seasons) - 3,
    format_func=lambda year:
        f"{year}/{year + 1}"
)

train_year = max(
    year for year in seasons
    if year < test_year
)

training = df[
    df["Sezon"] == train_year
]

testing = df[
    df["Sezon"] == test_year
]

history = df[
    df["Sezon"] < train_year
]

if min(
    len(training),
    len(testing),
    len(history)
) < 60:

    st.error(
        "Za mało danych treningowych "
        "lub testowych."
    )
    st.stop()

st.success(
    f"Historia: {len(history)} | "
    f"Trening: {len(training)} | "
    f"Test: {len(testing)}"
)

# =====================================
# 3. KURSY
# =====================================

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

PRIOR = 12
MAX_GOALS = 15

# =====================================
# 4. MODEL POISSONA
# =====================================

def smooth(values, mean):

    return (
        values.sum() + PRIOR * mean
    ) / (len(values) + PRIOR)


def poisson_model(history, home, away):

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

    avg_home = history["FTHG"].mean()
    avg_away = history["FTAG"].mean()

    if min(avg_home, avg_away) <= 0:
        return None

    home_attack = (
        smooth(
            home_games["FTHG"],
            avg_home
        ) / avg_home
    )

    home_defence = (
        smooth(
            home_games["FTAG"],
            avg_away
        ) / avg_away
    )

    away_attack = (
        smooth(
            away_games["FTAG"],
            avg_away
        ) / avg_away
    )

    away_defence = (
        smooth(
            away_games["FTHG"],
            avg_home
        ) / avg_home
    )

    lh = float(np.clip(
        avg_home * home_attack * away_defence,
        0.1,
        5
    ))

    la = float(np.clip(
        avg_away * away_attack * home_defence,
        0.1,
        5
    ))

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
# 5. USUWANIE MARŻY
# =====================================

def market_probabilities(odds):

    implied = 1 / odds

    return implied / implied.sum()


# =====================================
# 6. GENEROWANIE DANYCH
# =====================================

def generate(season):

    rows = []

    for day in sorted(
        season["Date"].unique()
    ):

        # Tylko mecze rozegrane przed danym dniem.

        past = df[
            df["Date"] < day
        ]

        matches = season[
            season["Date"] == day
        ]

        for _, match in matches.iterrows():

            poisson = poisson_model(
                past,
                match["HomeTeam"],
                match["AwayTeam"]
            )

            if poisson is None:
                continue

            try:

                odds = np.array([
                    float(match[odds_cols[k]])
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

            market = market_probabilities(odds)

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
                "Poisson": poisson,
                "Market": market,
                "Odds": odds,
                "Y": outcome
            })

    return rows


# =====================================
# 7. METRYKI
# =====================================

def get_matrix(rows, key):

    return np.stack([
        row[key] for row in rows
    ])


def brier(probabilities, outcomes):

    actual = np.eye(3)[outcomes]

    return float(
        np.mean(
            np.sum(
                (probabilities - actual) ** 2,
                axis=1
            )
        )
    )


def logloss(probabilities, outcomes):

    selected = probabilities[
        np.arange(len(outcomes)),
        outcomes
    ]

    return float(
        -np.log(
            np.clip(selected, 1e-10, 1)
        ).mean()
    )


# =====================================
# 8. URUCHOMIENIE MODELU
# =====================================

if st.button(
    "🚀 Uruchom PATRYK MODEL 1.8",
    type="primary"
):

    with st.spinner(
        "Trenowanie modelu hybrydowego..."
    ):

        train_rows = generate(training)
        test_rows = generate(testing)

    if (
        len(train_rows) < 80
        or len(test_rows) < 30
    ):

        st.error(
            "Za mało prognoz do trenowania "
            "lub testowania."
        )
        st.stop()

    train_poisson = get_matrix(
        train_rows,
        "Poisson"
    )

    train_market = get_matrix(
        train_rows,
        "Market"
    )

    test_poisson = get_matrix(
        test_rows,
        "Poisson"
    )

    test_market = get_matrix(
        test_rows,
        "Market"
    )

    y_train = np.array([
        row["Y"]
        for row in train_rows
    ])

    y_test = np.array([
        row["Y"]
        for row in test_rows
    ])

    if len(np.unique(y_train)) < 3:
        st.error(
            "Dane treningowe muszą zawierać "
            "wszystkie wyniki 1X2."
        )
        st.stop()

    # =====================================
    # 9. MODEL HYBRYDOWY
    # =====================================

    # Łączymy logarytmy prawdopodobieństw
    # Poissona i rynku.

    X_train = np.hstack([
        np.log(
            np.clip(train_poisson, 1e-5, 1)
        ),
        np.log(
            np.clip(train_market, 1e-5, 1)
        )
    ])

    X_test = np.hstack([
        np.log(
            np.clip(test_poisson, 1e-5, 1)
        ),
        np.log(
            np.clip(test_market, 1e-5, 1)
        )
    ])

    hybrid = LogisticRegression(
        C=0.2,
        max_iter=2000
    )

    hybrid.fit(
        X_train,
        y_train
    )

    predicted = hybrid.predict_proba(
        X_test
    )

    hybrid_probs = np.zeros_like(
        test_poisson
    )

    for index, label in enumerate(
        hybrid.classes_
    ):

        hybrid_probs[:, int(label)] = (
            predicted[:, index]
        )

    # =====================================
    # 10. PORÓWNANIE MODELI
    # =====================================

    models = {
        "Poisson": test_poisson,
        "Bukmacher bez marży": test_market,
        "Model hybrydowy": hybrid_probs
    }

    results = []

    for name, probabilities in models.items():

        results.append({
            "Model": name,
            "Mecze": len(y_test),
            "Brier 1X2": round(
                brier(probabilities, y_test),
                4
            ),
            "Log Loss": round(
                logloss(probabilities, y_test),
                4
            )
        })

    st.header(
        "📊 Porównanie modeli"
    )

    st.dataframe(
        pd.DataFrame(results),
        hide_index=True,
        use_container_width=True
    )

    # =====================================
    # 11. ANALIZA 1X2
    # =====================================

    st.header(
        "🎯 Analiza rynków 1X2"
    )

    details = []

    for k, label in enumerate(
        ["1", "X", "2"]
    ):

        truth = (
            y_test == k
        ).astype(float)

        details.append({
            "Rynek": label,

            "Poisson": round(
                np.mean(
                    (test_poisson[:, k] - truth) ** 2
                ),
                4
            ),

            "Bukmacher": round(
                np.mean(
                    (test_market[:, k] - truth) ** 2
                ),
                4
            ),

            "Hybrydowy": round(
                np.mean(
                    (hybrid_probs[:, k] - truth) ** 2
                ),
                4
            ),

            "Prognoza hybrydowa %": round(
                hybrid_probs[:, k].mean() * 100,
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
    # 12. HISTORYCZNE VALUE BETY
    # =====================================

    st.header(
        "💰 Historyczny ranking VALUE"
    )

    odds = get_matrix(
        test_rows,
        "Odds"
    )

    ev = (
        hybrid_probs * odds - 1
    ) * 100

    bets = []

    for i, row in enumerate(test_rows):

        for k, label in enumerate(
            ["1", "X", "2"]
        ):

            if ev[i, k] >= 5:

                won = (
                    y_test[i] == k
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

                    "P hybrydowe %": round(
                        hybrid_probs[i, k] * 100,
                        2
                    ),

                    "P rynku fair %": round(
                        test_market[i, k] * 100,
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
            "Historyczne ROI",
            f"{roi:.2f}%"
        )

        st.dataframe(
            bets_df,
            hide_index=True,
            use_container_width=True
        )

        st.download_button(
            "Pobierz ranking CSV",
            bets_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "patryk_value_1_8.csv",
            "text/csv"
        )

    else:

        st.info(
            "Brak historycznych zakładów "
            "z EV >= 5%."
        )

    st.warning(
        "Model hybrydowy był trenowany na "
        "wcześniejszym sezonie. "
        "Jeśli sezon testowy był już analizowany, "
        "wynik nie jest niezależnym potwierdzeniem. "
        "Nie dobieraj parametrów pod znane wyniki."
    )
