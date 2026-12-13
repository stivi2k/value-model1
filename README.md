# PATRYK VALUE MODEL 1.0

Pierwszy prototyp aplikacji Streamlit do analizy 1X2, BTTS i Over/Under 2.5.

## Uruchomienie w Streamlit Community Cloud
1. Utwórz repozytorium na GitHub.
2. Wgraj `app.py` i `requirements.txt` do głównego katalogu repozytorium.
3. W Streamlit Community Cloud wybierz **Create app** i wskaż repozytorium oraz plik `app.py`.
4. Po uruchomieniu wgraj plik CSV z wynikami ligi (kolumny HomeTeam, AwayTeam, FTHG, FTAG).
5. Wybierz drużyny i opcjonalnie wpisz kursy bukmachera.

## Ograniczenia
Nie ma automatycznego pobierania danych ani kursów. Model jest uproszczonym Poissonem, opartym na średnich golach. Nie ma jeszcze Dixon-Coles, xG, backtestu, automatycznych aktualizacji ani korekty na świeżość danych. Wyników nie należy traktować jako gwarancji value.
