import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.9",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.9")

st.caption(
    "DIAGNOSTYKA VALUE BETÓW | "
    "KALIBRACJA | ROI | ANALIZA RYNKÓW"
)

st.warning(
    "To narzędzie diagnostyczne. "
    "Dodatni historyczny ROI nie potwierdza "
    "rzeczywistej przewagi nad bukmacherem."
)

# =====================================
# 1. WCZYTYWANIE EKSPORTU
# =====================================

file = st.file_uploader(
    "Wgraj eksport CSV z PATRYK MODEL 1.8",
    type="csv"
)

if file is None:
    st.info(
        "Wgraj plik CSV pobrany z rankingu "
        "VALUE BETÓW w wersji 1.8."
    )
    st.stop()

try:
    df = pd.read_csv(file, encoding="utf-8-sig")

except Exception as error:
    st.error(f"Błąd odczytu CSV: {error}")
    st.stop()

required = [
    "Data",
    "Mecz",
    "Rynek",
    "Kurs",
    "P hybrydowe %",
    "P rynku fair %",
    "EV %",
    "Trafiony",
    "Zysk"
]

missing = [
    column for column in required
    if column not in df.columns
]

if missing:
    st.error(f"Brak wymaganych kolumn: {missing}")
    st.stop()

# =====================================
# 2. KONTROLA DANYCH
# =====================================

df["Data"] = pd.to_datetime(
    df["Data"],
    errors="coerce"
)

numeric_columns = [
    "Kurs",
    "P hybrydowe %",
    "P rynku fair %",
    "EV %",
    "Trafiony",
    "Zysk"
]

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

before = len(df)

df = df.dropna(
    subset=required
).copy()

df = df[
    (df["Kurs"] > 1)
    &
    (df["P hybrydowe %"].between(0, 100))
    &
    (df["P rynku fair %"].between(0, 100))
    &
    (df["Trafiony"].isin([0, 1]))
]

df = df.drop_duplicates(
    subset=["Data", "Mecz", "Rynek"]
)

removed = before - len(df)

if df.empty:
    st.error("Brak poprawnych danych do analizy.")
    st.stop()

# Sprawdzamy zgodność EV z kursem i modelem.

df["EV przeliczone %"] = (
    df["P hybrydowe %"] / 100
    * df["Kurs"]
    - 1
) * 100

df["Zysk przeliczony"] = np.where(
    df["Trafiony"] == 1,
    df["Kurs"] - 1,
    -1
)

ev_errors = (
    abs(df["EV przeliczone %"] - df["EV %"]) > 0.15
).sum()

profit_errors = (
    abs(df["Zysk przeliczony"] - df["Zysk"]) > 0.02
).sum()

st.success(
    f"Wczytano {len(df)} wskazań."
)

st.write(
    f"Odrzucone wiersze: {removed}"
)

if ev_errors or profit_errors:

    st.warning(
        f"Niezgodności EV: {ev_errors}. "
        f"Niezgodności zysku: {profit_errors}."
    )

# Do dalszych obliczeń używamy wartości
# przeliczonych z kursów i prawdopodobieństw.

df["EV %"] = df["EV przeliczone %"]
df["Zysk"] = df["Zysk przeliczony"]

# =====================================
# 3. PODSTAWOWE STATYSTYKI
# =====================================

st.header("📊 Wyniki ogólne")

bets = len(df)

wins = int(df["Trafiony"].sum())

profit = df["Zysk"].sum()

roi = profit / bets * 100

hit_rate = wins / bets * 100

average_ev = df["EV %"].mean()

average_odds = df["Kurs"].mean()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Liczba zakładów",
    bets
)

col2.metric(
    "Historyczne ROI",
    f"{roi:.2f}%"
)

col3.metric(
    "Skuteczność",
    f"{hit_rate:.2f}%"
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Średnie EV",
    f"{average_ev:.2f}%"
)

col5.metric(
    "Zysk w jednostkach",
    f"{profit:.2f}"
)

col6.metric(
    "Średni kurs",
    f"{average_odds:.2f}"
)

# =====================================
# 4. ROI WEDŁUG RYNKU
# =====================================

st.header("⚽ Analiza rynków 1X2")

market_results = (
    df.groupby("Rynek")
    .agg(
        Zakłady=("Trafiony", "size"),
        Trafione=("Trafiony", "sum"),
        Zysk=("Zysk", "sum"),
        Średnie_EV=("EV %", "mean"),
        Średni_kurs=("Kurs", "mean"),
        P_model=("P hybrydowe %", "mean"),
        P_rynek=("P rynku fair %", "mean")
    )
    .reset_index()
)

market_results["ROI %"] = (
    market_results["Zysk"]
    / market_results["Zakłady"]
    * 100
)

market_results["Skuteczność %"] = (
    market_results["Trafione"]
    / market_results["Zakłady"]
    * 100
)

market_results["Różnica EV-ROI"] = (
    market_results["Średnie_EV"]
    - market_results["ROI %"]
)

market_results["Różnica P (p.p.)"] = (
    market_results["P_model"]
    - market_results["P_rynek"]
)

st.dataframe(
    market_results.round(2),
    hide_index=True,
    use_container_width=True
)

st.caption(
    "Różnica P pokazuje, o ile punktów procentowych "
    "model odbiega od wyceny rynku bez marży."
)

# =====================================
# 5. KALIBRACJA PRAWDOPODOBIEŃSTW
# =====================================

st.header("🎯 Kalibracja prawdopodobieństw")

st.write(
    "Porównujemy średnie prawdopodobieństwo "
    "modelu z rzeczywistą częstością trafień."
)

calibration = []

for market in ["1", "X", "2"]:

    subset = df[
        df["Rynek"] == market
    ]

    if subset.empty:
        continue

    predicted = subset["P hybrydowe %"].mean()

    actual = subset["Trafiony"].mean() * 100

    calibration.append({
        "Rynek": market,
        "Zakłady": len(subset),
        "Prognoza modelu %": predicted,
        "Rzeczywistość %": actual,
        "Błąd (p.p.)": predicted - actual
    })

calibration_df = pd.DataFrame(calibration)

st.dataframe(
    calibration_df.round(2),
    hide_index=True,
    use_container_width=True
)

st.caption(
    "Uwaga: analizujemy tylko zakłady wybrane "
    "przez model, nie wszystkie mecze. "
    "To diagnostyka wybranych wskazań, "
    "a nie pełna kalibracja modelu."
)

# =====================================
# 6. ANALIZA PRZEDZIAŁÓW EV
# =====================================

st.header("💰 Analiza według EV")

ev_bins = [
    -np.inf,
    5,
    10,
    15,
    20,
    30,
    np.inf
]

ev_labels = [
    "<5%",
    "5-10%",
    "10-15%",
    "15-20%",
    "20-30%",
    ">30%"
]

df["Przedział EV"] = pd.cut(
    df["EV %"],
    bins=ev_bins,
    labels=ev_labels,
    right=False
)

ev_results = (
    df.groupby(
        "Przedział EV",
        observed=True
    )
    .agg(
        Zakłady=("Trafiony", "size"),
        Trafione=("Trafiony", "sum"),
        Zysk=("Zysk", "sum"),
        Średnie_EV=("EV %", "mean")
    )
    .reset_index()
)

ev_results["ROI %"] = (
    ev_results["Zysk"]
    / ev_results["Zakłady"]
    * 100
)

ev_results["Skuteczność %"] = (
    ev_results["Trafione"]
    / ev_results["Zakłady"]
    * 100
)

st.dataframe(
    ev_results.round(2),
    hide_index=True,
    use_container_width=True
)

# =====================================
# 7. ANALIZA WEDŁUG KURSÓW
# =====================================

st.header("📈 Analiza według wysokości kursu")

odds_bins = [
    1,
    2,
    3,
    4,
    5,
    7,
    10,
    np.inf
]

odds_labels = [
    "1.00-1.99",
    "2.00-2.99",
    "3.00-3.99",
    "4.00-4.99",
    "5.00-6.99",
    "7.00-9.99",
    "10.00+"
]

df["Przedział kursu"] = pd.cut(
    df["Kurs"],
    bins=odds_bins,
    labels=odds_labels,
    right=False
)

odds_results = (
    df.groupby(
        "Przedział kursu",
        observed=True
    )
    .agg(
        Zakłady=("Trafiony", "size"),
        Trafione=("Trafiony", "sum"),
        Zysk=("Zysk", "sum"),
        Średnie_EV=("EV %", "mean")
    )
    .reset_index()
)

odds_results["ROI %"] = (
    odds_results["Zysk"]
    / odds_results["Zakłady"]
    * 100
)

odds_results["Skuteczność %"] = (
    odds_results["Trafione"]
    / odds_results["Zakłady"]
    * 100
)

st.dataframe(
    odds_results.round(2),
    hide_index=True,
    use_container_width=True
)

# =====================================
# 8. ANALIZA BŁĘDÓW MODELU
# =====================================

st.header("🔍 Największe rozbieżności")

df["Różnica P (p.p.)"] = (
    df["P hybrydowe %"]
    - df["P rynku fair %"]
)

st.write(
    "Poniżej widzisz wskazania, w których "
    "model najbardziej odbiegał od rynku."
)

biggest_differences = df.sort_values(
    "Różnica P (p.p.)",
    ascending=False
).head(20)

st.dataframe(
    biggest_differences[
        [
            "Data",
            "Mecz",
            "Rynek",
            "Kurs",
            "P hybrydowe %",
            "P rynku fair %",
            "Różnica P (p.p.)",
            "EV %",
            "Trafiony"
        ]
    ].round(2),
    hide_index=True,
    use_container_width=True
)

# =====================================
# 9. DIAGNOSTYKA MODELU
# =====================================

st.header("🧠 Diagnostyka automatyczna")

for _, row in calibration_df.iterrows():

    market = row["Rynek"]
    error = row["Błąd (p.p.)"]
    count = row["Zakłady"]

    if count < 30:

        st.info(
            f"Rynek {market}: tylko {count} wskazań. "
            "Próba jest zbyt mała do mocnych wniosków."
        )

    elif error > 5:

        st.warning(
            f"Rynek {market}: średnie prawdopodobieństwo "
            f"modelu było wyższe od częstości trafień "
            f"o {error:.2f} p.p."
        )

    elif error < -5:

        st.info(
            f"Rynek {market}: średnie prawdopodobieństwo "
            f"modelu było niższe od częstości trafień "
            f"o {abs(error):.2f} p.p."
        )

    else:

        st.success(
            f"Rynek {market}: średnia różnica wynosi "
            f"{error:.2f} p.p."
        )

st.caption(
    "Automatyczne komunikaty opisują wyłącznie "
    "dane historyczne. Nie dowodzą przewagi."
)

# =====================================
# 10. EKSPORT WYNIKÓW
# =====================================

st.header("📁 Eksport analiz")

st.download_button(
    "Pobierz analizę rynków CSV",
    market_results.to_csv(
        index=False
    ).encode("utf-8-sig"),
    "patryk_1_9_rynki.csv",
    "text/csv"
)

st.download_button(
    "Pobierz kalibrację CSV",
    calibration_df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    "patryk_1_9_kalibracja.csv",
    "text/csv"
)

st.download_button(
    "Pobierz pełną diagnostykę CSV",
    df.to_csv(
        index=False
    ).encode("utf-8-sig"),
    "patryk_1_9_diagnostyka.csv",
    "text/csv"
)

st.divider()

st.warning(
    "Analiza dotyczy tylko wskazań obecnych "
    "w eksporcie. Nie pozwala ocenić wszystkich "
    "prognoz ani udowodnić skuteczności modelu. "
    "Do tego potrzebujemy pełnego zbioru "
    "prognoz dla każdego meczu, również "
    "tych bez dodatniego EV."
)
