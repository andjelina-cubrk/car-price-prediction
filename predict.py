import joblib
import pandas as pd
import os

def predict():
    model_path = 'models/car_price_model.joblib'
    if not os.path.exists(model_path):
        print("Model nije pronađen! Pokreni 'python -m src.model_comparison' prvo.")
        return

    model = joblib.load(model_path)
    print("Model učitan. Unesite podatke o automobilu:\n")

    try:
        make = input("Marka (npr. volkswagen): ")
        model_name = input("Model (npr. golf): ")
        year = int(input("Godina (npr. 2014): "))
        condition = input("Stanje (npr. with mileage): ")
        mileage = int(input("Kilometraža (npr. 180000): "))
        fuel = input("Gorivo (npr. diesel): ")
        volume = int(input("Zapremina (npr. 1600): "))
        color = input("Boja (npr. black): ")
        transmission = input("Menjač (npr. mechanics): ")
        drive = input("Pogon (npr. front-wheel drive): ")
        segment = input("Segment (npr. C): ")

        # Kreiramo DataFrame sa jednim redom (kao što model očekuje)
        input_df = pd.DataFrame([{
            'make': make, 'model': model_name, 'year': year,
            'condition': condition, 'mileage': mileage, 'fuel_type': fuel,
            'volume': volume, 'color': color, 'transmission': transmission,
            'drive_unit': drive, 'segment': segment
        }])

        # Feature engineering za novi unos (moramo ručno dodati jer model očekuje te kolone)
        input_df['car_age'] = 2024 - input_df['year']
        input_df['mileage_per_year'] = input_df['mileage'] / (input_df['car_age'] + 1)

        # Predikcija
        price = model.predict(input_df)[0]
        print(f"\n--> Procenjena cena: ${price:,.2f}")

    except ValueError:
        print("Greška: Godina, kilometraža i zapremina moraju biti brojevi!")

if __name__ == "__main__":
    predict()