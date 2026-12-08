import pandas as pd

def clean_data(df):
    """Čisti podatke: preimenuje kolone i uklanja ekstremne cene."""
    df = df.copy()
    # Preimenovanje
    df = df.rename(columns={
        'mileage(kilometers)': 'mileage',
        'volume(cm3)': 'volume'
    })
    # Uklanjanje nerealnih cena (outliers)
    df = df[(df['priceUSD'] > 500) & (df['priceUSD'] < 200000)].copy()
    return df