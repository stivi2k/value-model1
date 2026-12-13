import math
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="PATRYK VALUE MODEL 1.1",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ PATRYK VALUE MODEL 1.1")
st.caption("Model Poissona i chronologiczny backtest 1X2 / Over-Under 2.5")

f = st.file_uploader("Wgraj CSV Football-Data", type="csv")

if f is None:
    st.stop()

df = pd.read_csv(f)

required = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

if any(c not in df for c in required):
    st.error("CSV wymaga kolumn: " + ", ".join(required))
    st.stop()

df["Date"] = pd.to_datetime(
    df.Date, dayfirst=True, errors="coerce"
)

for c in ["FTHG", "FTAG"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df.dropna(subset=required)
df = df.sort_values("Date").reset_index(drop=True)

if len(df) < 60:
    st.error("Potrzeba przynajmniej 60 rozegranych meczów.")
    st.stop()

st.success(f"Wczytano {len(df)} spotkań")


def pois(k, l):
    return math.exp(-l) * l**k / math.factorial(k)


def model(hist, home, away):

    h = hist[hist.HomeTeam == home]
    a = hist[hist.AwayTeam == away]

    if min(len(h), len(a)) < 3:
        return None

    hg = hist.FTHG.mean()
    ag = hist.FTAG.mean()

    if min(hg, ag) <= 0:
        return None

    lh = max(
        0.05,
        min(6.0, h.FTHG.mean() * a.FTAG.mean() / hg)
    )

    la = max(
        0.05,
        min(6.0, a.FTAG.mean() * h.FTAG.mean() / ag)
    )

    m = [
        [pois(i, lh) * pois(j, la) for j in range(16)]
        for i in range(16)
    ]

    z = sum(map(sum, m))

    p = {
        "1": sum(
            m[i][j]
            for i in range(16)
            for j in range(i)
        ) / z,

        "X": sum(m[i][i] for i in range(16)) / z,

        "2": sum(
            m[i][j]
            for i in range(16)
            for j in range(i + 1, 16)
        ) / z,

        "Over 2.5": sum(
            m[i][j]
            for i in range(16)
            for j in range(16)
            if i + j >= 3
        ) / z,

        "BTTS TAK": sum(
            m[i][j]
            for i in range(1, 16)
            for j in range(1, 16)
        ) / z
    }

    p["Under 2.5"] = 1 - p["Over 2.5"]
    p["BTTS NIE"] = 1 - p["BTTS TAK"]

    return p, lh, la


st.header("Analiza drużyn")

teams = sorted(set(df.HomeTeam) & set(df.AwayTeam))

c1, c2 = st.columns(2)

home = c1.selectbox("Gospodarze", teams)

away = c2.selectbox(
    "Goście",
    teams,
    index=min(1, len(teams) - 1)
)

if home != away:

    pred = model(df, home, away)

    if pred:

        p, lh, la = pred

        st.write(
            f"Oczekiwane gole: {lh:.2f} : {la:.2f}"
        )

        rows = []

        for market, pr in p.items():

            odd = st.number_input(
                "Kurs: " + market,
                min_value=0.0,
                max_value=1000.0,
                value=0.0,
                step=0.05,
                key=market
            )

            rows.append({
                "Rynek": market,
                "Model %": round(pr * 100, 2),
                "Kurs fair": round(1 / pr, 2),
                "Kurs bukmachera": odd if odd > 1 else None,
                "EV %": (
                    round((pr * odd - 1) * 100, 2)
                    if odd > 1 else None
                )
            })

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True
        )

    else:
        st.warning("Za mało danych dla wybranych drużyn.")


st.divider()

st.header("Backtest chronologiczny")

st.caption(
    "Prognoza meczu wykorzystuje wyłącznie wyniki "
    "z dni wcześniejszych."
)

sources = {
    "Średnie kursy otwarcia": {
        "1": "AvgH",
        "X": "AvgD",
        "2": "AvgA",
        "Over 2.5": "Avg>2.5",
        "Under 2.5": "Avg<2.5"
    },

    "Bet365 otwarcie": {
        "1": "B365H",
        "X": "B365D",
        "2": "B365A",
        "Over 2.5": "B365>2.5",
        "Under 2.5": "B365<2.5"
    }
}

source = st.selectbox(
    "Źródło kursów",
    list(sources)
)

min_train = st.slider(
    "Minimalna liczba wcześniejszych spotkań",
    40, 200, 100, 10
)

threshold = st.slider(
    "Minimalne EV (%)",
    0, 30, 5
)

if st.button("Uruchom backtest", type="primary"):

    mapping = sources[source]

    if not any(c in df for c in mapping.values()):

        st.error(
            "Brak kolumn z kursami dla tego źródła."
        )

    else:

        picks = []
        dates = sorted(df.Date.unique())

        with st.spinner("Liczenie..."):

            for day in dates:

                past = df[df.Date < day]

                if len(past) < min_train:
                    continue

                for _, r in df[df.Date == day].iterrows():

                    pred = model(
                        past,
                        r.HomeTeam,
                        r.AwayTeam
                    )

                    if pred is None:
                        continue

                    p = pred[0]

                    gh = int(r.FTHG)
                    ga = int(r.FTAG)

                    won = {
                        "1": gh > ga,
                        "X": gh == ga,
                        "2": gh < ga,
                        "Over 2.5": gh + ga >= 3,
                        "Under 2.5": gh + ga < 3
                    }

                    for market, col in mapping.items():

                        if col not in df or pd.isna(r[col]):
                            continue

                        try:
                            odd = float(r[col])
                        except (ValueError, TypeError):
                            continue

                        if not math.isfinite(odd) or odd <= 1:
                            continue

                        ev = 100 * (p[market] * odd - 1)

                        if ev >= threshold:

                            picks.append({
                                "Data": str(
                                    pd.Timestamp(day).date()
                                ),
                                "Mecz": (
                                    f"{r.HomeTeam} - {r.AwayTeam}"
                                ),
                                "Rynek": market,
                                "Kurs": odd,
                                "EV %": round(ev, 2),
                                "Wygrana": won[market],
                                "Zysk": round(
                                    odd - 1 if won[market] else -1,
                                    3
                                )
                            })

        if picks:

            out = pd.DataFrame(picks)

            a, b, c = st.columns(3)

            a.metric("Zakłady", len(out))

            b.metric(
                "ROI",
                f"{100 * out.Zysk.sum() / len(out):.2f}%"
            )

            c.metric(
                "Skuteczność",
                f"{100 * out.Wygrana.mean():.1f}%"
            )

            st.dataframe(
                out,
                hide_index=True,
                use_container_width=True
            )

            st.download_button(
                "Pobierz backtest CSV",
                out.to_csv(index=False).encode("utf-8-sig"),
                "backtest.csv",
                "text/csv"
            )

        else:
            st.info(
                "Brak zakładów spełniających warunki."
            )

st.warning(
    "To eksperymentalny model, nie gwarancja zysku. "
    "Zmiana progu EV po obejrzeniu wyników może "
    "zawyżać ocenę skuteczności. "
    "Nie ma jeszcze automatycznych aktualizacji "
    "ani backtestu BTTS."
)
