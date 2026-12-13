import math
import pandas as pd
import streamlit as st

st.set_page_config(page_title='PATRYK VALUE MODEL 1.0', page_icon='⚽', layout='wide')
st.title('⚽ PATRYK VALUE MODEL 1.0')
st.caption('Prototyp analityczny | Poisson | 1X2, BTTS, Over/Under 2.5')
st.warning('To model eksperymentalny, nie zweryfikowany system zarabiania. Kursy wpisujesz ręcznie; dane nie aktualizują się automatycznie.')

upload = st.file_uploader('Wgraj historyczny plik CSV z Football-Data', type=['csv'])
if upload is None:
    st.info('Pobierz CSV z wynikami ligi i wgraj go tutaj. Plik musi zawierać HomeTeam, AwayTeam, FTHG, FTAG.')
    st.stop()
try:
    df = pd.read_csv(upload)
    needed = {'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG'}
    if not needed.issubset(df.columns):
        st.error('Brak wymaganych kolumn: ' + ', '.join(sorted(needed - set(df.columns))))
        st.stop()
    df = df.dropna(subset=list(needed)).copy()
    df['FTHG'] = pd.to_numeric(df['FTHG'], errors='coerce')
    df['FTAG'] = pd.to_numeric(df['FTAG'], errors='coerce')
    df = df.dropna(subset=['FTHG', 'FTAG'])
    df = df[(df.FTHG >= 0) & (df.FTAG >= 0)]
    if len(df) < 30:
        st.error('Potrzeba minimum 30 zakończonych meczów.')
        st.stop()
    teams = sorted(set(df.HomeTeam) & set(df.AwayTeam))
    if len(teams) < 2:
        st.error('Za mało drużyn z meczami domowymi i wyjazdowymi.')
        st.stop()
    home_avg, away_avg = df.FTHG.mean(), df.FTAG.mean()
    if min(home_avg, away_avg) <= 0:
        st.error('Nieprawidłowe średnie bramek.')
        st.stop()
except Exception as e:
    st.error(f'Nie udało się odczytać CSV: {e}')
    st.stop()

st.success(f'Wczytano {len(df)} zakończonych meczów i {len(teams)} drużyn.')
c1, c2 = st.columns(2)
with c1:
    home = st.selectbox('Gospodarze', teams)
with c2:
    away = st.selectbox('Goście', teams, index=min(1, len(teams)-1))
if home == away:
    st.warning('Wybierz dwie różne drużyny.')
    st.stop()
h = df[df.HomeTeam == home]
a = df[df.AwayTeam == away]
if min(len(h), len(a)) < 5:
    st.warning('Mała próba danych dla wybranych drużyn: wyniki mogą być niestabilne.')

# Liga jest punktem odniesienia dla siły ataku i obrony.
lambda_h = (h.FTHG.mean() / home_avg) * (a.FTAG.mean() / home_avg) * home_avg
lambda_a = (a.FTAG.mean() / away_avg) * (h.FTAG.mean() / away_avg) * away_avg
lambda_h = max(0.05, min(float(lambda_h), 6.0))
lambda_a = max(0.05, min(float(lambda_a), 6.0))
# Sumujemy rozkład 0..20; pomijalny ogon normalizujemy.
def pois(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)
mat = [[pois(i, lambda_h) * pois(j, lambda_a) for j in range(21)] for i in range(21)]
total = sum(sum(row) for row in mat)
mat = [[p / total for p in row] for row in mat]
prob = {
    '1': sum(mat[i][j] for i in range(21) for j in range(21) if i > j),
    'X': sum(mat[i][i] for i in range(21)),
    '2': sum(mat[i][j] for i in range(21) for j in range(21) if i < j),
    'BTTS TAK': sum(mat[i][j] for i in range(1,21) for j in range(1,21)),
    'Over 2.5': sum(mat[i][j] for i in range(21) for j in range(21) if i+j >= 3),
}
prob['BTTS NIE'] = 1-prob['BTTS TAK']
prob['Under 2.5'] = 1-prob['Over 2.5']

st.subheader('Prognoza modelu')
m1,m2 = st.columns(2)
m1.metric('Oczekiwane gole gospodarzy', f'{lambda_h:.2f}')
m2.metric('Oczekiwane gole gości', f'{lambda_a:.2f}')
st.caption('Model wykorzystuje średnie gole u siebie i na wyjeździe z całego przesłanego pliku, bez korekty Dixon-Coles i bez xG.')
st.subheader('Porównaj z kursami bukmachera')
st.write('Wpisz kursy dziesiętne tylko dla interesujących Cię rynków. Puste pole oznacza brak porównania.')
rows=[]
for key,p in prob.items():
    odds_txt = st.text_input(f'{key} | model: {p*100:.1f}% | fair: {1/p:.2f}', value='', key='odd_'+key, placeholder='np. 2.10')
    odds = None
    if odds_txt.strip():
        try:
            odds = float(odds_txt.replace(',', '.'))
            if not math.isfinite(odds) or odds <= 1:
                st.warning(f'{key}: kurs musi być większy niż 1.')
                odds = None
        except ValueError:
            st.warning(f'{key}: wpisz poprawny kurs.')
    rows.append({'Rynek':key, 'Prawdopodobieństwo %':round(p*100,2), 'Kurs fair':round(1/p,2), 'Kurs bukmachera':odds, 'EV %':round((p*odds-1)*100,2) if odds else None})
result = pd.DataFrame(rows)
st.dataframe(result, use_container_width=True, hide_index=True)
valid = result.dropna(subset=['EV %'])
positive = valid[valid['EV %'] > 0].sort_values('EV %', ascending=False)
if len(positive):
    st.success('Potencjalne dodatnie EV według modelu: ' + ', '.join(positive['Rynek'].tolist()))
elif len(valid):
    st.info('Dla wpisanych kursów model nie wskazuje dodatniego EV.')
st.download_button('Pobierz analizę CSV', result.to_csv(index=False).encode('utf-8-sig'), file_name='patryk_value_analiza.csv', mime='text/csv')
st.caption('Uwaga: EV dodatnie nie dowodzi przewagi. Do rzetelnej oceny potrzebny jest backtest chronologiczny i kalibracja.')
