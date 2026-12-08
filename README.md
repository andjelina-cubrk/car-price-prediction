# Predikcija cene polovnih automobila

Ovaj projekat razvija regresioni model mašinskog učenja za procenu tržišne cene polovnih automobila na osnovu njihovih karakteristika.

## Struktura projekta
- `data/` - Sadrži `cars.csv` skup podataka.
- `notebooks/01_eda.ipynb` - Jupyter sveska sa eksplorativnom analizom podataka (EDA), inženjeringom karakteristika i početnim testiranjem modela.
- `src/` - Modularni Python kod:
  - `data_cleaning.py` - Čišćenje i preimenovanje kolona.
  - `feature_engineering.py` - Dodavanje novih karakteristika (starost, km/god).
  - `data_preprocessing.py` - Definicija pipeline-a za transformaciju (Scaler, OneHot).
  - `model_training.py` - Logika za treniranje i čuvanje modela.
  - `model_evaluation.py` - Funkcije za računanje metrika (MAE, RMSE, R2).
  - `model_comparison.py` - Glavni pokretački skript koji trenira i poredi 4 modela.
- `models/` - Sačuvan najbolji model (`car_price_model.joblib`).
- `predict.py` - Skripta za interaktivnu procenu cene novog automobila.
- `requirements.txt` - Potrebne biblioteke.

## Modeli i metodologija
- Urađen je inženjering karakteristika: izračunata je starost automobila (`car_age`) i prosečna kilometraža po godini (`mileage_per_year`).
- Testirana su 4 modela: **Linear Regression, Decision Tree, Random Forest i Gradient Boosting**.
- Za pretprocesiranje korišćen je `ColumnTransformer` koji numeričke kolone skalira (`StandardScaler`) i popunjava nedostajuće vrednosti medijanom, dok kategorijske kolone kodira pomoću `OneHotEncoder` i popunjava modusom.
- Najbolji rezultati (najniži MAE) postignuti su modelom **Random Forest** (ili Gradient Boosting, zavisi od pokretanja), te je on sačuvan kao finalni model.

## Kako pokrenuti

### 1. Instalacija
```bash
pip install -r requirements.txt