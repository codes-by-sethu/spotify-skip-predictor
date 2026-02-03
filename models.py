# Save as models.py
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression

def train_models(df):
    """Train on real Spotify data"""
    features = [col for col in df.columns if col not in ['skip', 'session_pos']]
    X = df[features + ['session_pos']]
    y = df['skip']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "XGBoost": XGBClassifier(n_estimators=100, random_state=42),
        "Logistic": LogisticRegression(random_state=42, max_iter=200)
    }
    
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        probs = model.predict_proba(X_test)[:,1]
        results[name] = roc_auc_score(y_test, probs)
    
    return results
