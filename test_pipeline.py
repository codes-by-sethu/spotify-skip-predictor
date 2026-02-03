# Save as test_pipeline.py
import pandas as pd
from data import load_real_spotify_data, create_skip_labels
from models import train_models

def test_real_data():
    df = load_real_spotify_data('data.csv')
    assert len(df) > 10000  # Your real dataset
    assert 'danceability' in df.columns

def test_pipeline():
    raw = load_real_spotify_data('data.csv')
    labeled = create_skip_labels(raw)
    results = train_models(labeled)
    assert 'XGBoost' in results
    assert results['XGBoost'] > 0.5

if __name__ == "__main__":
    test_real_data()
    test_pipeline()
    print("✅ All tests PASS")
