def add_features(df):
    """Dodaje nove karakteristike."""
    df = df.copy()
    trenutna_godina = 2024
    df['car_age'] = trenutna_godina - df['year']
    df['mileage_per_year'] = df['mileage'] / (df['car_age'] + 1)
    return df