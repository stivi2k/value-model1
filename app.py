import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.7",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.7")

st.caption(
    "Audyt danych | forma ważona czasem | "
    "Poisson | Dixon-Coles | test chronologiczny"
)

st.warning(
    "Model eksperymentalny. Wyniki historyczne "
    "nie gwarantują przyszłych zysków."
)

# =====================================
# 1. WCZYTYWANIE DANYCH
# =====================================

files = st.file_uploader(
    "Wgraj pliki CSV z kilku sezonów",
    type="csv",
    accept_multiple_files=True
)

if not files:
    st.stop()

parts = []
bad = 0

for file in files:

    try:
        data = pd.read_csv(
            file,
            encoding="utf-8-sig"
        )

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
                f"{file.name}: brakuje {missing}"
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

        before = len(data)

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
            (data["FTAG"] >= 0) &
            (data["FTHG"] % 1 == 0) &
            (data["FTAG"] % 1 == 0)
        ]

        bad += before - len(data)

        parts.append(data)

    except Exception as error:
        st.error(f"{file.name}: {error}")
        st.stop()

df = pd.concat(
    parts,
    ignore_index=True
)

before = len(df)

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

duplicates = before - len(df)

st.info(
    f"Audyt danych: odrzucono {bad} "
    f"niepełnych lub niepoprawnych wierszy "
    f"oraz {duplicates} duplikatów."
)

league = st.selectbox(
    "Liga",
    sorted(df["Div"].unique())
)

df = df[
    df["Div"] == league
].copy()

# =====================================
# 2. WYBÓR SEZONU
# =====================================

df["Sezon"] = np.where(
    df["Date"].dt.month >= 7,
    df["Date"].dt.year,
    df["Date"].dt.year - 1
).astype(int)

seasons = sorted(
    df["Sezon"].unique()
)

if len(seasons) < 2:
    st.error(
        "Wgraj minimum dwa sezony tej samej ligi."
    )
    st.stop()

test_year = st.selectbox(
    "Sezon do diagnostyki",
    seasons[1:],
    index=len(seasons) - 2,
    format_func=lambda year:
        f"{year}/{year + 1}"
)

previous = df[
    df["Sezon"] < test_year
]

test = df[
    df["Sezon"] == test_year
]

if len(previous) < 100 or len(test) < 30:

    st.error(
        "Za mało wcześniejszych spotkań "
        "lub meczów testowych."
    )
    st.stop()

st.caption(
    f"Historia przed sezonem: {len(previous)} meczów | "
    f"Test: {len(test)} meczów"
)

# =====================================
# 3. KURSY BUKMACHERA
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
RHO = -0.08
MAX_GOALS = 15

# =====================================
# 4. ŚREDNIA WAŻONA CZASEM
# =====================================

def weighted_mean(
    values,
    dates,
    now,
    base,
    halflife
):

    if len(values) == 0:
        return float(base)

    if halflife is None:

        weights = np.ones(
            len(values)
        )

    else:

        age = np.maximum(
            0,
            (
                now - pd.to_datetime(dates)
            ).dt.days.to_numpy()
        )

        weights = np.exp(
            -math.log(2)
            * age
            / halflife
        )

    return float(
        (
            np.dot(
                values.to_numpy(dtype=float),
                weights
            )
            + PRIOR * base
        )
        /
        (
            weights.sum() + PRIOR
        )
    )


# =====================================
# 5. MODEL BRAMEK
# =====================================

def prediction(
    history,
    home,
    away,
    day,
    halflife,
    rho
):

    h = history[
        history["HomeTeam"] == home
    ]

    a = history[
        history["AwayTeam"] == away
    ]

    if min(len(h), len(a)) < 3:
        return None

    league_home = history["FTHG"].mean()
    league_away = history["FTAG"].mean()

    if min(
        league_home,
        league_away
    ) <= 0:
        return None

    # Atak gospodarzy

    home_attack = (
        weighted_mean(
            h["FTHG"],
            h["Date"],
            day,
            league_home,
            halflife
        )
        / league_home
    )

    # Obrona gospodarzy

    home_defence = (
        weighted_mean(
            h["FTAG"],
            h["Date"],
            day,
            league_away,
            halflife
        )
        / league_away
    )

    # Atak gości

    away_attack = (
        weighted_mean(
            a["FTAG"],
            a["Date"],
            day,
            league_away,
            halflife
        )
        / league_away
    )

    # Obrona gości

    away_defence = (
        weighted_mean(
            a["FTHG"],
            a["Date"],
            day,
            league_home,
            halflife
        )
        / league_home
    )

    # Oczekiwane gole

    lambda_home = float(
        np.clip(
            league_home
            * home_attack
            * away_defence,
            0.1,
            5
        )
    )

    lambda_away = float(
        np.clip(
            league_away
            * away_attack
            * home_defence,
            0.1,
            5
        )
    )

    # =================================
    # MACIERZ POISSONA
    # =================================

    ph = np.array([
        math.exp(-lambda_home)
        * lambda_home**i
        / math.factorial(i)
        for i in range(MAX_GOALS + 1)
    ])

    pa = np.array([
        math.exp(-lambda_away)
        * lambda_away**i
        / math.factorial(i)
        for i in range(MAX_GOALS + 1)
    ])

    matrix = np.outer(ph, pa)

    # =================================
    # DIXON-COLES
    # =================================

    if rho:

        factors = [
            1 - lambda_home * lambda_away * rho,
            1 + lambda_home * rho,
            1 + lambda_away * rho,
            1 - rho
        ]

        if min(factors) <= 0:
            return None

        matrix[0, 0] *= factors[0]
        matrix[0, 1] *= factors[1]
        matrix[1, 0] *= factors[2]
        matrix[1, 1] *= factors[3]

    matrix /= matrix.sum()

    i, j = np.indices(
        matrix.shape
    )

    return np.array([
        matrix[i > j].sum(),
        matrix[i == j].sum(),
        matrix[i < j].sum()
    ])


# =====================================
# 6. METRYKI
# =====================================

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
# 7. BACKTEST
# =====================================

st.caption(
    "Model ważony: półokres 180 dni. "
    "Model bazowy: bez ważenia czasu."
)

if st.button(
    "🚀 Uruchom diagnostykę 1.7",
    type="primary"
):

    rows = []

    missing_odds = 0
    missing_teams = 0

    with st.spinner(
        "Obliczanie prognoz..."
    ):

        for day in sorted(
            test["Date"].unique()
        ):

            # Wyłącznie wcześniejsze mecze

            history = df[
                df["Date"] < day
            ]

            matches = test[
                test["Date"] == day
            ]

            for _, match in matches.iterrows():

                raw = prediction(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    day,
                    None,
                    0
                )

                weighted = prediction(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    day,
                    180,
                    0
                )

                dc = prediction(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    day,
                    180,
                    RHO
                )

                if any(
                    x is None
                    for x in (raw, weighted, dc)
                ):

                    missing_teams += 1
                    continue

                try:

                    odds = np.array([
                        float(match[cols[k]])
                        for k in ["1", "X", "2"]
                    ])

                except (
                    KeyError,
                    ValueError,
                    TypeError
                ):

                    missing_odds += 1
                    continue

                if (
                    not np.all(np.isfinite(odds))
                    or np.any(odds <= 1)
                ):

                    missing_odds += 1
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

                    "Y": outcome,
                    "Kursy": odds,
                    "Poisson bazowy": raw,
                    "Poisson ważony": weighted,
                    "Dixon-Coles ważony": dc,
                    "Rynek fair": fair
                })

    st.write(
        f"Pomijane mecze: "
        f"brak historii drużyn {missing_teams}; "
        f"brak kompletu kursów {missing_odds}."
    )

    if len(rows) < 20:

        st.error(
            "Za mało prognoz do porównania."
        )

        st.stop()

    outcomes = np.array([
        row["Y"]
        for row in rows
    ])

    # =================================
    # PORÓWNANIE MODELI
    # =================================

    metrics = []

    model_names = [
        "Poisson bazowy",
        "Poisson ważony",
        "Dixon-Coles ważony",
        "Rynek fair"
    ]

    for name in model_names:

        probabilities = np.stack([
            row[name]
            for row in rows
        ])

        metrics.append({
            "Model": name,
            "Mecze": len(rows),

            "Brier 1X2": round(
                brier(
                    probabilities,
                    outcomes
                ),
                4
            ),

            "Log loss": round(
                logloss(
                    probabilities,
                    outcomes
                ),
                4
            )
        })

    st.subheader(
        "📊 Porównanie jakości prognoz"
    )

    st.dataframe(
        pd.DataFrame(metrics),
        hide_index=True,
        use_container_width=True
    )

    # =================================
    # ANALIZA 1X2
    # =================================

    st.subheader(
        "🎯 Brier dla 1, X, 2"
    )

    details = []

    for k, label in enumerate(
        ["1", "X", "2"]
    ):

        record = {
            "Rynek": label,

            "Rzeczywista częstość %": round(
                100 * np.mean(outcomes == k),
                2
            )
        }

        for name in model_names:

            probabilities = np.stack([
                row[name]
                for row in rows
            ])[:, k]

            record[name] = round(
                np.mean(
                    (
                        probabilities -
                        (outcomes == k)
                    ) ** 2
                ),
                4
            )

        details.append(record)

    st.dataframe(
        pd.DataFrame(details),
        hide_index=True,
        use_container_width=True
    )

    # =================================
    # EKSPORT PROGNOZ
    # =================================

    st.subheader(
        "📁 Historia prognoz"
    )

    exported = []

    for row in rows:

        for k, label in enumerate(
            ["1", "X", "2"]
        ):

            exported.append({
                "Data": (
                    row["Data"]
                    .date()
                    .isoformat()
                ),

                "Mecz": row["Mecz"],
                "Rynek": label,

                "Kurs": row["Kursy"][k],

                "P bazowy":
                    row["Poisson bazowy"][k],

                "P ważony":
                    row["Poisson ważony"][k],

                "P Dixon":
                    row["Dixon-Coles ważony"][k],

                "P rynku fair":
                    row["Rynek fair"][k],

                "Wynik": int(
                    row["Y"] == k
                )
            })

    st.download_button(
        "Pobierz prognozy CSV",

        pd.DataFrame(
            exported
        ).to_csv(
            index=False
        ).encode("utf-8-sig"),

        "patryk_model_1_7.csv",
        "text/csv"
    )

    st.warning(
        "Sezon 2025/2026 był już analizowany. "
        "Wyniki są diagnostyczne, a nie niezależnym "
        "potwierdzeniem przewagi."
    )
