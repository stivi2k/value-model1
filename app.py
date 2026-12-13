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
                i, j, lh, la, rho
            )

            matrix[i, j] = (
                probability * max(correction, 0)
            )

    matrix /= matrix.sum()

    return matrix


# ==========================================
# WYGŁADZANIE STATYSTYK
# ==========================================

def smooth_mean(values, league_mean, strength=8):

    n = len(values)

    if n == 0:
        return league_mean

    return (
        values.sum() + strength * league_mean
    ) / (n + strength)


# ==========================================
# MODEL DRUŻYN
# ==========================================

def expected_goals(history, home, away):

    home_games = history[
        history["HomeTeam"] == home
    ]

    away_games = history[
        history["AwayTeam"] == away
    ]

    if min(len(home_games), len(away_games)) < 3:
        return None

    avg_home = history["FTHG"].mean()
    avg_away = history["FTAG"].mean()

    if min(avg_home, avg_away) <= 0:
        return None

    home_attack = smooth_mean(
        home_games["FTHG"],
        avg_home
    ) / avg_home

    home_defence = smooth_mean(
        home_games["FTAG"],
        avg_away
    ) / avg_away

    away_attack = smooth_mean(
        away_games["FTAG"],
        avg_away
    ) / avg_away

    away_defence = smooth_mean(
        away_games["FTHG"],
        avg_home
    ) / avg_home

    lh = avg_home * home_attack * away_defence
    la = avg_away * away_attack * home_defence

    return (
        np.clip(lh, 0.1, 5),
        np.clip(la, 0.1, 5)
    )


# ==========================================
# ESTYMACJA RHO
# ==========================================

def estimate_rho(history):

    # Prosta estymacja korekty na wcześniejszych
    # wynikach. Nie wykorzystuje przyszłych meczów.

    sample = history.tail(150)

    if len(sample) < 50:
        return 0.0

    avg_h = sample["FTHG"].mean()
    avg_a = sample["FTAG"].mean()

    if min(avg_h, avg_a) <= 0:
        return 0.0

    def loss(rho):

        total = 0.0

        for _, match in sample.iterrows():

            x = int(match["FTHG"])
            y = int(match["FTAG"])

            correction = dc_tau(
                x, y, avg_h, avg_a, rho
            )

            if correction <= 0:
                return 1e10

            total -= math.log(correction)

        return total

    result = minimize_scalar(
        loss,
        bounds=(-0.15, 0.15),
        method="bounded"
    )

    return float(result.x)


# ==========================================
# PRAWDOPODOBIEŃSTWA
# ==========================================

def predict(history, home, away, rho):

    goals = expected_goals(
        history, home, away
    )

    if goals is None:
        return None

    lh, la = goals

    matrix = score_matrix(lh, la, rho)

    p1 = np.tril(matrix, -1).sum()
    px = np.trace(matrix)
    p2 = np.triu(matrix, 1).sum()

    over = sum(
        matrix[i, j]
        for i in range(16)
        for j in range(16)
        if i + j >= 3
    )

    btts = matrix[1:, 1:].sum()

    return {
        "1": float(p1),
        "X": float(px),
        "2": float(p2),
        "Over 2.5": float(over),
        "Under 2.5": float(1 - over),
        "BTTS TAK": float(btts),
        "BTTS NIE": float(1 - btts)
    }


# ==========================================
# KURSY
# ==========================================

source = st.selectbox(
    "Źródło kursów",
    ["Średnie Avg", "Bet365"]
)

if source == "Średnie Avg":

    odds_columns = {
        "1": "AvgH",
        "X": "AvgD",
        "2": "AvgA",
        "Over 2.5": "Avg>2.5",
        "Under 2.5": "Avg<2.5"
    }

else:

    odds_columns = {
        "1": "B365H",
        "X": "B365D",
        "2": "B365A",
        "Over 2.5": "B365>2.5",
        "Under 2.5": "B365<2.5"
    }


# ==========================================
# PARAMETRY TESTU
# ==========================================

min_history = st.slider(
    "Minimalna liczba wcześniejszych meczów",
    60, 250, 100, 10
)

min_ev = st.slider(
    "Minimalne EV (%)",
    0, 30, 5
)

max_ev = st.slider(
    "Maksymalne EV (%)",
    10, 300, 100, 10
)


# ==========================================
# KALIBRACJA
# ==========================================

def fit_calibrator(probabilities, outcomes):

    probabilities = np.asarray(probabilities)
    outcomes = np.asarray(outcomes)

    if len(probabilities) < 30:
        return None

    if len(np.unique(outcomes)) < 2:
        return None

    clipped = np.clip(
        probabilities, 0.001, 0.999
    )

    logits = np.log(
        clipped / (1 - clipped)
    ).reshape(-1, 1)

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=1000
    )

    calibrator.fit(logits, outcomes)

    return calibrator


def calibrate(model, probability):

    if model is None:
        return probability

    p = np.clip(
        probability, 0.001, 0.999
    )

    logit = np.log(p / (1 - p))

    return float(
        model.predict_proba([[logit]])[0, 1]
    )


# ==========================================
# BACKTEST
# ==========================================

if st.button(
    "🚀 Uruchom model 1.3",
    type="primary"
):

    rows = []

    dates = sorted(df["Date"].unique())

    with st.spinner("Obliczanie prognoz..."):

        for day in dates:

            history = df[df["Date"] < day]

            if len(history) < min_history:
                continue

            rho = estimate_rho(history)

            matches = df[df["Date"] == day]

            for _, match in matches.iterrows():

                prediction = predict(
                    history,
                    match["HomeTeam"],
                    match["AwayTeam"],
                    rho
                )

                if prediction is None:
                    continue

                hg = int(match["FTHG"])
                ag = int(match["FTAG"])

                outcomes = {
                    "1": hg > ag,
                    "X": hg == ag,
                    "2": hg < ag,
                    "Over 2.5": hg + ag >= 3,
                    "Under 2.5": hg + ag < 3
                }

                for market, column in odds_columns.items():

                    if column not in df.columns:
                        continue

                    try:
                        odds = float(match[column])
                    except (ValueError, TypeError):
                        continue

                    if not math.isfinite(odds) or odds <= 1:
                        continue

                    rows.append({
                        "Data": pd.Timestamp(day),
                        "Mecz": (
                            f"{match['HomeTeam']} - "
                            f"{match['AwayTeam']}"
                        ),
                        "Rynek": market,
                        "Kurs": odds,
                        "P surowe": prediction[market],
                        "Wygrana": int(outcomes[market])
                    })

    if not rows:
        st.error("Brak danych do testu.")
        st.stop()

    results = pd.DataFrame(rows)

    # ======================================
    # PODZIAŁ CHRONOLOGICZNY
    # ======================================

    unique_dates = sorted(
        results["Data"].unique()
    )

    if len(unique_dates) < 10:
        st.error("Za mało dat do podziału próby.")
        st.stop()

    split_date = unique_dates[
        int(len(unique_dates) * 0.7)
    ]

    development = results[
        results["Data"] < split_date
    ].copy()

    control = results[
        results["Data"] >= split_date
    ].copy()

    st.write(
        "Próba rozwojowa:",
        len(development),
        "prognoz"
    )

    st.write(
        "Próba kontrolna:",
        len(control),
        "prognoz"
    )

    # ======================================
    # UCZENIE KALIBRATORÓW
    # ======================================

    calibrators = {}

    for market in odds_columns:

        subset = development[
            development["Rynek"] == market
        ]

        calibrators[market] = fit_calibrator(
            subset["P surowe"].values,
            subset["Wygrana"].values
        )

    # Kalibracja wykonywana wyłącznie
    # na podstawie próby rozwojowej.

    control["P kalibrowane"] = control.apply(
        lambda row: calibrate(
            calibrators[row["Rynek"]],
            row["P surowe"]
        ),
        axis=1
    )

    # Normalizacja 1X2, żeby suma wynosiła 100%.
    # Identyfikator meczu: data + drużyny.

    control["ID"] = (
        control["Data"].astype(str)
        + "|"
        + control["Mecz"]
    )

    for _, group in control.groupby("ID"):

        mask = group["Rynek"].isin(["1", "X", "2"])

        selected = group[mask]

        if len(selected) == 3:

            total = selected["P kalibrowane"].sum()

            if total > 0:

                control.loc[
                    selected.index,
                    "P kalibrowane"
                ] /= total

        # Over i Under są zdarzeniami przeciwnymi.
        # Używamy skalibrowanego Over.

        over = group[
            group["Rynek"] == "Over 2.5"
        ]

        under = group[
            group["Rynek"] == "Under 2.5"
        ]

        if len(over) == 1 and len(under) == 1:

            p_over = float(
                control.loc[
                    over.index[0],
                    "P kalibrowane"
                ]
            )

            control.loc[
                under.index[0],
                "P kalibrowane"
            ] = 1 - p_over

    # ======================================
    # EXPECTED VALUE
    # ======================================

    control["EV %"] = (
        control["P kalibrowane"]
        * control["Kurs"]
        - 1
    ) * 100

    control["Zysk"] = np.where(
        control["Wygrana"] == 1,
        control["Kurs"] - 1,
        -1
    )

    picks = control[
        (control["EV %"] >= min_ev)
        &
        (control["EV %"] <= max_ev)
    ].copy()

    # ======================================
    # WYNIKI
    # ======================================

    st.header("📊 Wyniki próby kontrolnej")

    if len(picks) > 0:

        roi = (
            picks["Zysk"].sum()
            / len(picks)
            * 100
        )

        hit_rate = (
            picks["Wygrana"].mean()
            * 100
        )

        a, b, c = st.columns(3)

        a.metric("Zakłady", len(picks))
        b.metric("ROI", f"{roi:.2f}%")
        c.metric(
            "Skuteczność",
            f"{hit_rate:.2f}%"
        )

        market_results = (
            picks.groupby("Rynek")
            .agg(
                Zakłady=("Zysk", "size"),
                Zysk=("Zysk", "sum"),
                Skuteczność=("Wygrana", "mean")
            )
            .reset_index()
        )

        market_results["ROI %"] = (
            market_results["Zysk"]
            / market_results["Zakłady"]
            * 100
        )

        st.subheader("ROI według rynku")

        st.dataframe(
            market_results.round(2),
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
                    "P surowe",
                    "P kalibrowane",
                    "EV %",
                    "Wygrana",
                    "Zysk"
                ]
            ],
            hide_index=True,
            use_container_width=True
        )

    else:
        st.info(
            "Brak zakładów spełniających warunki."
        )

    # ======================================
    # BRIER SCORE
    # ======================================

    st.header("🎯 Jakość prawdopodobieństw")

    brier_rows = []

    for market in odds_columns:

        subset = control[
            control["Rynek"] == market
        ]

        if len(subset) < 5:
            continue

        actual = subset["Wygrana"]

        raw = subset["P surowe"]

        calibrated = subset["P kalibrowane"]

        # Przybliżone prawdopodobieństwo z kursu.
        # Zawiera marżę, więc nie jest fair.

        market_prob = np.clip(
            1 / subset["Kurs"],
            0,
            1
        )

        brier_rows.append({
            "Rynek": market,
            "Liczba": len(subset),
            "Brier surowy": brier_score_loss(
                actual, raw
            ),
            "Brier kalibrowany": brier_score_loss(
                actual, calibrated
            ),
            "Brier kurs": brier_score_loss(
                actual, market_prob
            )
        })

    st.dataframe(
        pd.DataFrame(brier_rows).round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Niższy Brier Score oznacza lepszą jakość "
        "prognoz. Prawdopodobieństwo z kursu "
        "zawiera marżę bukmachera."
    )

    st.download_button(
        "Pobierz wyniki CSV",
        control.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "patryk_model_1_3.csv",
        "text/csv"
    )

    st.warning(
        "Kalibracja została dopasowana na próbie "
        "rozwojowej. Wyniki kontrolne służą do oceny. "
        "Zmiana parametrów po obejrzeniu wyników "
        "kontrolnych może prowadzić do przeoptymalizowania."
    )
