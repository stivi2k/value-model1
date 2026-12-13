import math
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.4",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.4")
st.caption(
    "Poisson vs Dixon-Coles vs rynek bez marży | "
    "test na wybranym sezonie"
)
st.warning(
    "Model badawczy. Wyniki historyczne nie gwarantują "
    "dodatniego ROI."
)

files = st.file_uploader(
    "Wgraj kilka sezonów CSV Football-Data tej samej ligi",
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
            "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"
        }

        if not required.issubset(data.columns):
            missing = sorted(required - set(data.columns))
            st.error(f"{file.name}: brak kolumn {missing}")
            st.stop()

        data["Date"] = pd.to_datetime(
            data["Date"], dayfirst=True, errors="coerce"
        )

        for col in ["FTHG", "FTAG"]:
            data[col] = pd.to_numeric(
                data[col], errors="coerce"
            )

        if "Div" not in data.columns:
            data["Div"] = "Liga"

        data = data.dropna(
            subset=[
                "Date", "HomeTeam", "AwayTeam",
                "FTHG", "FTAG", "Div"
            ]
        )

        data = data[
            (data["FTHG"] >= 0) &
            (data["FTAG"] >= 0)
        ]

        parts.append(data)

    except Exception as error:
        st.error(
            f"Nie udało się odczytać {file.name}: {error}"
        )
        st.stop()

if not parts:
    st.stop()

df = pd.concat(parts, ignore_index=True)

df = df.drop_duplicates(
    subset=["Div", "Date", "HomeTeam", "AwayTeam"]
)

df = df.sort_values("Date")

league = st.selectbox(
    "Liga",
    sorted(df["Div"].unique())
)

df = df[df["Div"] == league].copy()

# Sezon europejski zaczyna się w lipcu.
df["Sezon"] = np.where(
    df["Date"].dt.month >= 7,
    df["Date"].dt.year,
    df["Date"].dt.year - 1
).astype(int)

seasons = sorted(df["Sezon"].unique())

if len(seasons) < 2:
    st.error(
        "Potrzebne minimum dwa sezony tej samej ligi."
    )
    st.stop()

holdout = st.selectbox(
    "Sezon kontrolny",
    seasons[1:],
    index=len(seasons) - 2,
    format_func=lambda year: f"{year}/{year + 1}"
)

train = df[df["Sezon"] < holdout].copy()
test = df[df["Sezon"] == holdout].copy()

if len(train) < 100 or len(test) < 30:
    st.error(
        "Za mało meczów przed sezonem kontrolnym "
        "lub w sezonie kontrolnym."
    )
    st.stop()

st.info(
    f"Dane: {len(train)} wcześniejszych meczów, "
    f"{len(test)} meczów kontrolnych. "
    f"Sezon: {holdout}/{holdout + 1}."
)

# ==========================================
# ŹRÓDŁO KURSÓW
# ==========================================

source = st.selectbox(
    "Kursy bukmachera",
    [
        "Średnie otwarcia Avg",
        "Bet365 otwarcia B365"
    ]
)

if source.startswith("Średnie"):

    groups = {
        "1X2": {
            "1": "AvgH",
            "X": "AvgD",
            "2": "AvgA"
        },
        "Gole 2.5": {
            "Over 2.5": "Avg>2.5",
            "Under 2.5": "Avg<2.5"
        }
    }

else:

    groups = {
        "1X2": {
            "1": "B365H",
            "X": "B365D",
            "2": "B365A"
        },
        "Gole 2.5": {
            "Over 2.5": "B365>2.5",
            "Under 2.5": "B365<2.5"
        }
    }

model_choice = st.selectbox(
    "Model do diagnostyki EV",
    ["Poisson", "Dixon-Coles"]
)

min_ev = st.slider(
    "Minimalne EV (%)",
    0, 30, 5, 1
)

max_ev = st.slider(
    "Maksymalne EV (%)",
    20, 300, 100, 10
)

# Parametry ustalone przed testem.
PRIOR = 12
RHO = -0.08
MAX_GOALS = 15


# ==========================================
# ROZKŁAD POISSONA
# ==========================================

def pmf(lam):

    return np.array([
        math.exp(-lam) * lam**k / math.factorial(k)
        for k in range(MAX_GOALS + 1)
    ])


# ==========================================
# MODEL MATEMATYCZNY
# ==========================================

def model_probs(history, home, away, rho):

    home_games = history[
        history["HomeTeam"] == home
    ]

    away_games = history[
        history["AwayTeam"] == away
    ]

    if min(len(home_games), len(away_games)) < 3:
        return None

    league_home = history["FTHG"].mean()
    league_away = history["FTAG"].mean()

    if min(league_home, league_away) <= 0:
        return None

    def smooth(values, mean):

        return (
            values.sum() + PRIOR * mean
        ) / (len(values) + PRIOR)

    attack_home = (
        smooth(home_games["FTHG"], league_home)
        / league_home
    )

    defence_home = (
        smooth(home_games["FTAG"], league_away)
        / league_away
    )

    attack_away = (
        smooth(away_games["FTAG"], league_away)
        / league_away
    )

    defence_away = (
        smooth(away_games["FTHG"], league_home)
        / league_home
    )

    lh = float(np.clip(
        league_home * attack_home * defence_away,
        0.1, 5
    ))

    la = float(np.clip(
        league_away * attack_away * defence_home,
        0.1, 5
    ))

    matrix = np.outer(
        pmf(lh),
        pmf(la)
    )

    # Korekta Dixon-Coles
    if rho != 0:

        factors = [
            1 - lh * la * rho,
            1 + lh * rho,
            1 + la * rho,
            1 - rho
        ]

        if min(factors) <= 0:
            return None

        matrix[0, 0] *= factors[0]
        matrix[0, 1] *= factors[1]
        matrix[1, 0] *= factors[2]
        matrix[1, 1] *= factors[3]

    matrix /= matrix.sum()

    i, j = np.indices(matrix.shape)

    return {
        "1": float(matrix[i > j].sum()),
        "X": float(matrix[i == j].sum()),
        "2": float(matrix[i < j].sum()),
        "Over 2.5": float(
            matrix[i + j >= 3].sum()
        ),
        "Under 2.5": float(
            matrix[i + j < 3].sum()
        )
    }


# ==========================================
# USUWANIE MARŻY BUKMACHERA
# ==========================================

def fair_market(row, mapping):

    try:
        odds = {
            market: float(row[column])
            for market, column in mapping.items()
        }

    except (ValueError, TypeError, KeyError):
        return None

    if any(
        not math.isfinite(value) or value <= 1
        for value in odds.values()
    ):
        return None

    implied = {
        market: 1 / value
        for market, value in odds.items()
    }

    overround = sum(implied.values())

    fair = {
        market: probability / overround
        for market, probability in implied.items()
    }

    return odds, fair, overround


# ==========================================
# BACKTEST
# ==========================================

if st.button(
    "🚀 Porównaj modele na sezonie kontrolnym",
    type="primary"
):

    rows = []

    with st.spinner(
        "Liczenie prognoz i kursów fair..."
    ):

        for day in sorted(test["Date"].unique()):

            # Wyłącznie wcześniejsze dni.
            history = df[
                (df["Date"] < day) &
                (df["Sezon"] <= holdout)
            ]

            matches = test[
                test["Date"] == day
            ]

            for _, match in matches.iterrows():

                poisson_prediction = model_probs(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    0
                )

                dc_prediction = model_probs(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    RHO
                )

                if (
                    poisson_prediction is None
                    or dc_prediction is None
                ):
                    continue

                home_goals = int(match["FTHG"])
                away_goals = int(match["FTAG"])

                outcomes = {
                    "1": home_goals > away_goals,
                    "X": home_goals == away_goals,
                    "2": home_goals < away_goals,
                    "Over 2.5": (
                        home_goals + away_goals >= 3
                    ),
                    "Under 2.5": (
                        home_goals + away_goals < 3
                    )
                }

                for group, mapping in groups.items():

                    market_data = fair_market(
                        match,
                        mapping
                    )

                    if market_data is None:
                        continue

                    odds, fair, margin = market_data

                    for market in mapping:

                        rows.append({
                            "Data": pd.Timestamp(
                                day
                            ).date().isoformat(),

                            "Mecz": (
                                f"{match['HomeTeam']} - "
                                f"{match['AwayTeam']}"
                            ),

                            "Grupa": group,
                            "Rynek": market,
                            "Kurs": odds[market],

                            "Marża %": (
                                margin - 1
                            ) * 100,

                            "Poisson":
                                poisson_prediction[market],

                            "Dixon-Coles":
                                dc_prediction[market],

                            "Rynek fair":
                                fair[market],

                            "Wynik":
                                int(outcomes[market])
                        })

    if not rows:
        st.error(
            "Brak kompletnych kursów "
            "lub danych do testu."
        )
        st.stop()

    results = pd.DataFrame(rows)

    # ======================================
    # BRIER SCORE
    # ======================================

    st.subheader(
        "🎯 Brier Score: niżej = lepiej"
    )

    def brier(frame, column):

        return float(
            np.mean(
                (
                    frame[column] -
                    frame["Wynik"]
                ) ** 2
            )
        )

    metrics = []

    for group in ["1X2", "Gole 2.5"]:

        frame = results[
            results["Grupa"] == group
        ]

        metrics.append({
            "Rynek": group,

            "Mecze": frame[
                ["Data", "Mecz"]
            ].drop_duplicates().shape[0],

            "Poisson": round(
                brier(frame, "Poisson"),
                4
            ),

            "Dixon-Coles": round(
                brier(frame, "Dixon-Coles"),
                4
            ),

            "Bukmacher bez marży": round(
                brier(frame, "Rynek fair"),
                4
            )
        })

    st.dataframe(
        pd.DataFrame(metrics),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Brier dla 1X2 jest średnią błędów "
        "zdarzeń 1, X i 2. Porównujemy te same mecze."
    )

    # ======================================
    # EXPECTED VALUE
    # ======================================

    results["P wybrane"] = (
        results[model_choice]
    )

    results["EV %"] = (
        results["P wybrane"] *
        results["Kurs"] - 1
    ) * 100

    results["Zysk (j.)"] = np.where(
        results["Wynik"] == 1,
        results["Kurs"] - 1,
        -1
    )

    st.subheader(
        "💰 Diagnostyka potencjalnych value betów"
    )

    picks = results[
        (results["EV %"] >= min_ev) &
        (results["EV %"] <= max_ev)
    ].copy()

    if picks.empty:

        st.info(
            "Brak wskazań spełniających progi EV."
        )

    else:

        summary = (
            picks.groupby("Rynek")
            .agg(
                Zakłady=("Wynik", "size"),
                Trafione=("Wynik", "sum"),
                Zysk_j=("Zysk (j.)", "sum"),
                Średnie_EV=("EV %", "mean")
            )
            .reset_index()
        )

        summary["ROI %"] = (
            100 *
            summary["Zysk_j"] /
            summary["Zakłady"]
        ).round(2)

        summary["Skuteczność %"] = (
            100 *
            summary["Trafione"] /
            summary["Zakłady"]
        ).round(2)

        st.dataframe(
            summary.round(2),
            hide_index=True,
            use_container_width=True
        )

        st.subheader("Ranking EV")

        st.dataframe(
            picks.sort_values(
                "EV %",
                ascending=False
            )[
                [
                    "Data",
                    "Mecz",
                    "Rynek",
                    "Kurs",
                    "P wybrane",
                    "Rynek fair",
                    "EV %",
                    "Wynik",
                    "Zysk (j.)"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

    # ======================================
    # EKSPORT
    # ======================================

    st.download_button(
        "Pobierz pełny test CSV",
        results.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "patryk_value_model_1_4_test.csv",
        "text/csv"
    )

    st.warning(
        "Sezon kontrolny służy do jednorazowej oceny. "
        "Zmiana parametrów po obejrzeniu jego wyników "
        "unieważnia niezależność testu. "
        "Dixon-Coles wykorzystuje stałe rho=-0.08. "
        "Marża jest usuwana metodą proporcjonalną."
    )
