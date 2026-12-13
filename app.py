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
        for j in range(1, 16)
    ) / total

    p["BTTS NIE"] = (
        1 - p["BTTS TAK"]
    )

    return p, lh, la


# =====================================
# ANALIZA MECZU
# =====================================

st.header("⚽ Analiza meczu")

teams = sorted(
    set(df["HomeTeam"])
    & set(df["AwayTeam"])
)

col1, col2 = st.columns(2)

home = col1.selectbox(
    "Gospodarze",
    teams
)

away = col2.selectbox(
    "Goście",
    teams,
    index=min(1, len(teams) - 1)
)

if home != away:

    prediction = forecast(
        df, home, away
    )

    if prediction:

        probabilities, lh, la = prediction

        st.write(
            f"Oczekiwane gole: "
            f"**{lh:.2f} : {la:.2f}**"
        )

        results = []

        for market, prob in probabilities.items():

            results.append({
                "Rynek": market,
                "Prawdopodobieństwo %":
                    round(prob * 100, 2),
                "Kurs fair":
                    round(1 / prob, 2)
            })

        st.dataframe(
            pd.DataFrame(results),
            hide_index=True,
            use_container_width=True
        )

    else:
        st.warning(
            "Za mało danych dla wybranych drużyn."
        )


# =====================================
# BACKTEST
# =====================================

st.divider()

st.header("📊 Backtest i diagnostyka")

source = st.selectbox(
    "Źródło kursów",
    [
        "Średnie otwarcia Avg",
        "Bet365 otwarcia B365"
    ]
)

if source.startswith("Średnie"):

    mapping = {
        "1": "AvgH",
        "X": "AvgD",
        "2": "AvgA",
        "Over 2.5": "Avg>2.5",
        "Under 2.5": "Avg<2.5"
    }

else:

    mapping = {
        "1": "B365H",
        "X": "B365D",
        "2": "B365A",
        "Over 2.5": "B365>2.5",
        "Under 2.5": "B365<2.5"
    }

min_train = st.slider(
    "Minimalna liczba wcześniejszych spotkań",
    60, 250, 100, 10
)

threshold = st.slider(
    "Minimalne EV (%)",
    0, 30, 5
)

cap = st.slider(
    "Maksymalne EV (%)",
    10, 500, 100, 10
)

if st.button(
    "Uruchom test",
    type="primary"
):

    if not any(
        c in df.columns
        for c in mapping.values()
    ):
        st.error(
            "Brak kolumn kursowych."
        )
        st.stop()

    rows = []

    with st.spinner("Obliczam backtest..."):

        for day in sorted(
            df["Date"].unique()
        ):

            past = df[
                df["Date"] < day
            ]

            if len(past) < min_train:
                continue

            matches = df[
                df["Date"] == day
            ]

            for _, r in matches.iterrows():

                prediction = forecast(
                    past,
                    r["HomeTeam"],
                    r["AwayTeam"]
                )

                if prediction is None:
                    continue

                probabilities = prediction[0]

                gh = int(r["FTHG"])
                ga = int(r["FTAG"])

                outcomes = {
                    "1": gh > ga,
                    "X": gh == ga,
                    "2": gh < ga,
                    "Over 2.5": gh + ga >= 3,
                    "Under 2.5": gh + ga < 3
                }

                for market, column in mapping.items():

                    if column not in df.columns:
                        continue

                    if pd.isna(r[column]):
                        continue

                    try:
                        odds = float(r[column])
                    except (TypeError, ValueError):
                        continue

                    if (
                        not math.isfinite(odds)
                        or odds <= 1
                    ):
                        continue

                    prob = probabilities[market]

                    ev = (
                        prob * odds - 1
                    ) * 100

                    won = outcomes[market]

                    profit = (
                        odds - 1
                        if won else -1
                    )

                    rows.append({
                        "Data": pd.Timestamp(day),
                        "Mecz":
                            f"{r['HomeTeam']} - "
                            f"{r['AwayTeam']}",
                        "Rynek": market,
                        "Kurs": odds,
                        "P model": prob,
                        "EV %": ev,
                        "Wygrana": int(won),
                        "Zysk": profit
                    })

    if not rows:
        st.warning(
            "Brak prognoz z kursami."
        )
        st.stop()

    all_predictions = pd.DataFrame(rows)

    # Podział chronologiczny 70/30

    unique_dates = sorted(
        all_predictions["Data"].unique()
    )

    if len(unique_dates) < 10:
        st.warning(
            "Za mało dat do podziału próby."
        )
        st.stop()

    split_date = unique_dates[
        int(len(unique_dates) * 0.7)
    ]

    all_predictions["Próba"] = (
        all_predictions["Data"].apply(
            lambda d:
            "Rozwojowa (70%)"
            if d < split_date
            else "Kontrolna (30%)"
        )
    )

    # Przedziały EV

    all_predictions["EV przedział"] = pd.cut(
        all_predictions["EV %"],
        bins=[
            -float("inf"),
            5, 10, 20, 50,
            float("inf")
        ],
        labels=[
            "<5%",
            "5-10%",
            "10-20%",
            "20-50%",
            ">50%"
        ],
        right=False
    )

    picks = all_predictions[
        (
            all_predictions["EV %"]
            >= threshold
        )
        &
        (
            all_predictions["EV %"]
            <= cap
        )
    ].copy()

    if picks.empty:
        st.info(
            "Brak zakładów spełniających warunki."
        )
        st.stop()

    # Podsumowanie

    def summary(group):

        return pd.Series({
            "Zakłady": len(group),
            "ROI %": round(
                100 * group["Zysk"].mean(),
                2
            ),
            "Skuteczność %": round(
                100 * group["Wygrana"].mean(),
                2
            ),
            "Zysk (j.)": round(
                group["Zysk"].sum(),
                2
            ),
            "Średnie EV %": round(
                group["EV %"].mean(),
                2
            )
        })

    st.subheader("📈 Wyniki strategii")

    result = (
        picks.groupby("Próba")
        .apply(
            summary,
            include_groups=False
        )
        .reset_index()
    )

    st.dataframe(
        result,
        hide_index=True,
        use_container_width=True
    )

    # ROI według rynku

    st.subheader("ROI według rynku")

    market_roi = (
        picks.groupby(
            ["Próba", "Rynek"]
        )
        .apply(
            summary,
            include_groups=False
        )
        .reset_index()
    )

    st.dataframe(
        market_roi,
        hide_index=True,
        use_container_width=True
    )

    # ROI według EV

    st.subheader("ROI według przedziałów EV")

    ev_roi = (
        picks.groupby(
            ["Próba", "EV przedział"],
            observed=True
        )
        .apply(
            summary,
            include_groups=False
        )
        .reset_index()
    )

    st.dataframe(
        ev_roi,
        hide_index=True,
        use_container_width=True
    )

    # Kalibracja

    st.subheader(
        "🎯 Kalibracja prawdopodobieństw"
    )

    all_predictions["Przedział P"] = pd.cut(
        all_predictions["P model"],
        bins=[
            0, .1, .2, .3, .4, .5,
            .6, .7, .8, .9, 1
        ],
        include_lowest=True
    )

    calibration = (
        all_predictions.groupby(
            ["Próba", "Przedział P"],
            observed=True
        )
        .agg(
            Liczba=("Wygrana", "size"),
            Prognoza=("P model", "mean"),
            Rzeczywistość=("Wygrana", "mean")
        )
        .reset_index()
    )

    calibration["Prognoza %"] = (
        calibration["Prognoza"] * 100
    ).round(1)

    calibration["Rzeczywistość %"] = (
        calibration["Rzeczywistość"] * 100
    ).round(1)

    st.dataframe(
        calibration[
            [
                "Próba",
                "Przedział P",
                "Liczba",
                "Prognoza %",
                "Rzeczywistość %"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    # Podejrzane wyceny

    st.subheader(
        "⚠️ Najbardziej podejrzane wyceny"
    )

    st.dataframe(
        all_predictions.nlargest(
            15,
            "EV %"
        )[
            [
                "Data",
                "Mecz",
                "Rynek",
                "Kurs",
                "P model",
                "EV %",
                "Wygrana"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    # Eksport

    st.download_button(
        "Pobierz wszystkie prognozy CSV",
        all_predictions.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "patryk_backtest_1_2.csv",
        "text/csv"
    )

    st.warning(
        "Podział 70/30 jest chronologiczny. "
        "Zmiana parametrów po obejrzeniu wyników "
        "próby kontrolnej unieważnia jej niezależność. "
        "Jeden sezon nie wystarcza do solidnej walidacji."
    )
