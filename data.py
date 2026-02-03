# Save as data.py
import pandas as pd
import numpy as np

def load_real_spotify_data(csv_path='data.csv'):
    """Load your 160K Spotify dataset"""
    df = pd.read_csv(csv_path)
    # Use real Spotify audio features
    cols = ['danceability', 'energy', 'loudness', 'speechiness', 'acousticness', 
            'instrumentalness', 'liveness', 'valence', 'tempo', 'duration_ms', 'popularity']
    available = [c for c in cols if c in df.columns]
    return df[available].dropna()

def create_skip_labels(df):
    """Realistic skip proxy from Spotify data"""
    df = df.copy()
    df['skip'] = ((df['duration_ms'] < 200000) & (df['popularity'] < 40)).astype(int)
    df['session_pos'] = np.random.randint(1, 50, len(df))
    return df
