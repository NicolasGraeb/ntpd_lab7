import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

# Importy biblioteki Evidently AI
from evidently.legacy.pipeline.column_mapping import ColumnMapping
from evidently.legacy.report import Report
from evidently.legacy.metric_preset import DataDriftPreset, ClassificationPreset

# ==========================================
# ZADANIE 1: Zbieranie danych i przygotowanie
# ==========================================
print("--- ZADANIE 1: Przygotowanie danych ---")

# Zdefiniowanie listy cech (features), aby uniknąć konfliktów w df
features = [f"feature_{i}" for i in range(5)]

# 1. Generujemy zbiór treningowy (referencyjny)
X_train, y_train = make_classification(n_samples=700, n_features=5, random_state=42)
df_train = pd.DataFrame(X_train, columns=features)
df_train["target"] = y_train

# 2. Generujemy zbiór "produkcyjny" (current)
X_prod, y_prod = make_classification(n_samples=300, n_features=5, random_state=999)
df_prod = pd.DataFrame(X_prod, columns=features)
df_prod["target"] = y_prod

# 3. Trenowanie modelu i predykcje
model = RandomForestClassifier(random_state=42)

# Model trenujemy TYLKO na cechach (features)
model.fit(df_train[features], df_train["target"])

# Zapisanie predykcji
df_train["prediction"] = model.predict(df_train[features])
df_prod["prediction"] = model.predict(df_prod[features])

print("[OK] Dane i model zostaly przygotowane!\n")

# 4. Wstępna analiza danych (liczba rekordów, typy zmiennych)
print("Podstawowa analiza zbiorów:")
print(f"- df_train: {df_train.shape[0]} rekordów, {df_train.shape[1]} kolumn")
print(f"- df_prod: {df_prod.shape[0]} rekordów, {df_prod.shape[1]} kolumn")
print("- Typy danych (df_train):")
print(df_train.dtypes)
print()

# ==========================================
# KONFIGURACJA MAPOWANIA KOLUMN (DOBRA PRAKTYKA)
# ==========================================
# Tłumaczymy Evidently wprost, jak ma interpretować nasze dane
column_mapping = ColumnMapping()
column_mapping.target = "target"
column_mapping.prediction = "prediction"
column_mapping.numerical_features = features

# ==========================================
# ZADANIE 2: Wykrywanie driftu danych
# ==========================================
print("--- ZADANIE 2: Data Drift ---")

# Raport z wykorzystaniem zdefiniowanego mapowania kolumn
data_drift_report = Report(metrics=[DataDriftPreset()])
data_drift_report.run(
    reference_data=df_train,
    current_data=df_prod,
    column_mapping=column_mapping
)

data_drift_report.save_html("data_drift_report.html")
print("[OK] Wygenerowano plik: data_drift_report.html\n")


# ==========================================
# ZADANIE 3: Analiza jakości predykcji
# ==========================================
print("--- ZADANIE 3: Model Quality ---")

quality_report = Report(metrics=[ClassificationPreset()])
quality_report.run(
    reference_data=df_train,
    current_data=df_prod,
    column_mapping=column_mapping
)

quality_report.save_html("model_quality_report.html")
print("[OK] Wygenerowano plik: model_quality_report.html\n")

print("Gotowe! Możesz otworzyć pliki HTML w przeglądarce.")