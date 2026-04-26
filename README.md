# Lab 7 - Monitorowanie modelu (Evidently AI)
Link do repozytorium: https://github.com/NicolasGraeb/ntpd_lab7.git
W tym cwiczeniu pokazalem, jak monitoruje model po wdrozeniu i jak wykrywam dryf danych oraz spadek jakosci predykcji.

## Co zrobilem

### Zadanie 1 - Zbieranie danych z produkcji i przygotowanie modelu

W pierwszym kroku przygotowalem dwa zbiory, zeby zasymulowac realny scenariusz monitorowania modelu po wdrozeniu:

- `df_train` jako dane historyczne (referencyjne), ktore reprezentuja okres trenowania/walidacji,
- `df_prod` jako dane produkcyjne (nowsze probki), na ktorych chce sprawdzic stabilnosc modelu.

Nastepnie wytrenowalem model `RandomForestClassifier` na danych historycznych i wygenerowalem predykcje:

- dla danych referencyjnych (`df_train["prediction"]`),
- dla danych produkcyjnych (`df_prod["prediction"]`).

Dzieki temu mialem komplet informacji do monitoringu:

- cechy (`feature_0` ... `feature_4`),
- etykiete rzeczywista (`target`),
- etykiete przewidziana przez model (`prediction`).

Na koniec zrobilem szybki przeglad danych (shape i typy kolumn), zeby upewnic sie, ze struktura obu zbiorow jest poprawna i gotowa do dalszej analizy.

### Zadanie 2 - Wykrywanie data drift z Evidently AI

W drugim zadaniu sprawdzilem, czy rozklad danych produkcyjnych odbiega od rozkladu danych historycznych. Do tego uzywam:

- `Report(metrics=[DataDriftPreset()])`,
- `reference_data=df_train`,
- `current_data=df_prod`.

Dodatkowo skonfigurowalem `ColumnMapping`, aby jawnie przekazac Evidently:

- ktora kolumna jest targetem,
- ktora kolumna jest predykcja,
- ktore kolumny sa cechami numerycznymi.

Wynik analizy zapisalem do `data_drift_report.html`. W raporcie sprawdzam m.in.:

- czy drift zostal wykryty globalnie,
- ile cech wykazuje drift,
- ktore konkretne cechy zmienily rozklad najbardziej.

Interpretacja: jesli drift dotyczy wielu cech i jest silny, traktuje to jako sygnal, ze dane wejsciowe w produkcji zmienily sie na tyle, ze model moze zaczac gorzej dzialac.

Podglad raportu driftu:

![Data Drift - screenshot](screeny/data_drift.png)

### Zadanie 3 - Analiza jakosci predykcji po wdrozeniu

W trzecim zadaniu porownalem jakosc modelu na danych referencyjnych i produkcyjnych przy pomocy:

- `Report(metrics=[ClassificationPreset()])`.

Wynik zapisalem do `model_quality_report.html`. Na tym etapie oceniam metryki klasyfikacji, np.:

- accuracy,
- precision,
- recall,
- inne metryki dostepne w raporcie.

Najwazniejsza czesc to porownanie metryk miedzy zbiorem historycznym i produkcyjnym. Jesli widze wyrazny spadek, zakladam ryzyko concept drift (zmiana zaleznosci miedzy cechami a targetem), nawet jesli sam rozklad cech nie zawsze zmienil sie dramatycznie.

Podglad raportu jakosci modelu:

![Model Quality - screenshot](screeny/model_quality.png)

Na podstawie raportu formuluje decyzje:

- niewielkie roznice -> model nadal dziala stabilnie, kontynuuje monitoring,
- duze pogorszenie -> planuje retraining, przeglad cech i zebranie nowszych danych.

#### Odpowiedzi na pytania z Zadania 3

1. **Analiza jakosci predykcji (Evidently)**  
   Przeprowadzilem analize jakosci predykcji dla klasyfikacji (accuracy, precision, recall, f1) przy pomocy `ClassificationPreset` i zapisalem wynik do `model_quality_report.html`.

2. **Porownanie zbioru referencyjnego i produkcyjnego**  
   Dla mojego uruchomienia otrzymalem:
   - reference/historyczne: `accuracy=1.000`, `precision=1.000`, `recall=1.000`, `f1=1.000`,
   - production: `accuracy=0.757`, `precision=0.752`, `recall=0.767`, `f1=0.759`.

3. **Ocena, czy jakosc spadla znaczaco**  
   Tak, jakosc spadla znaczaco. Spadek metryk jest wyrazny (okolo 24 p.p. w accuracy), co wskazuje, ze model na danych produkcyjnych dziala gorzej niz na danych referencyjnych.

4. **Wnioski i sugerowane dzialania**  
   Na tej podstawie wnioskuje, ze mogl pojawic sie concept drift i/lub problem przeuczenia do danych historycznych. Proponowane dzialania:
   - retraining modelu na nowszych, bardziej reprezentatywnych danych,
   - regularny monitoring driftu i metryk jakosci,
   - przeglad cech i procesu walidacji, aby ograniczyc overfitting.

Jesli po kolejnych pomiarach roznice beda niewielkie, uznam, ze model nadal radzi sobie dobrze i wystarczy dalszy monitoring.

## Pliki

- `main.py` - wersja skryptowa rozwiazania.
- `lab7_evidently.ipynb` - wersja notebookowa do Jupytera.
- `data_drift_report.html` - raport dryfu danych (plik generowany automatycznie po uruchomieniu kodu).
- `model_quality_report.html` - raport jakosci modelu (plik generowany automatycznie po uruchomieniu kodu).

## Jak uruchamiam projekt (uv)

Korzystam z `uv` i lokalnego virtual env `.venv`.

```powershell
uv venv
.\.venv\Scripts\activate
uv pip install pandas scikit-learn evidently
```

Uruchomienie skryptu:

```powershell
.\.venv\Scripts\python.exe main.py
```

Notebook uruchamiam w Jupyterze po aktywacji `.venv`.

Po uruchomieniu skryptu/notebooka automatycznie tworze raporty HTML:

- `data_drift_report.html`
- `model_quality_report.html`

## Interpretacja wynikow

- Jesli raport dryfu pokazuje istotne roznice rozkladow cech, traktuje to jako sygnal ryzyka.
- Jesli metryki klasyfikacji (np. accuracy, precision, recall) sa gorsze na danych produkcyjnych, zakladam mozliwy concept drift.
- Przy duzym spadku jakosci planuje:
  - retraining modelu,
  - zebranie nowszych danych,
  - aktualizacje pipeline monitoringu.
