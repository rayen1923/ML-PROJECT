"""Turn a Spotify track link into features, then run the 5 saved models."""
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests

DIR = Path(__file__).parent / "models"
prep = joblib.load(DIR / "preprocessing.joblib")
popular_model = joblib.load(DIR / "popularity_classifier.joblib")
genre_model = joblib.load(DIR / "genre_classifier.joblib")
score_model = joblib.load(DIR / "popularity_regressor.joblib")
clustering = joblib.load(DIR / "kmeans.joblib")
reco = joblib.load(DIR / "recommender.joblib")

API = "https://api.reccobeats.com/v1"
MOODS = ["Energetic and happy", "Calm instrumental", "Mellow acoustic",
         "Live and energetic", "Spoken word", "Intense and dark"]


def track_id(link: str) -> str:
    m = re.search(r"(?:track[/:])([A-Za-z0-9]{22})", link)
    if not m:
        raise ValueError("Paste a track link like https://open.spotify.com/track/...")
    return m.group(1)


def _first(url: str, sid: str) -> dict:
    r = requests.get(url, params={"ids": sid}, timeout=15)
    r.raise_for_status()
    items = r.json().get("content", [])
    if not items:
        raise ValueError("This song is not in the dataset or in ReccoBeats.")
    return items[0]


def get_features(sid: str):
    """Return (features, information, dataset row or None)."""
    row = reco["ids"].get(sid)
    if row is not None:
        t = reco["tracks"].loc[row]
        info = {"title": t.track_name, "artists": t.artists, "source": "Kaggle dataset",
                "real_popularity": int(t.popularity), "real_genres": t.genres,
                "used_in_training": row in reco["train_rows"]}
        return {f: float(t[f]) for f in prep["features"]}, info, row
    audio = _first(f"{API}/audio-features", sid)
    meta = _first(f"{API}/track", sid)
    values = {**audio, "duration_ms": meta.get("durationMs")}
    missing = [f for f in prep["features"] if values.get(f) is None]
    if missing:
        raise ValueError(f"Missing features from ReccoBeats: {', '.join(missing)}")
    info = {"title": meta.get("trackTitle", "Unknown title"),
            "artists": ", ".join(a.get("name", "") for a in meta.get("artists", [])),
            "source": "ReccoBeats (third party)"}
    return {f: float(values[f]) for f in prep["features"]}, info, None


def predict_track(features: dict) -> dict:
    """Models 1-4: popular or not, genre group, popularity score, mood."""
    X = pd.DataFrame([features])[prep["features"]].astype(float)
    proba = float(popular_model.predict_proba(X)[0, 1])
    genre = genre_model.predict_proba(X)[0]
    top = np.argsort(-genre)[:3]
    return {"popular": proba >= 0.5, "popular_probability": proba,
            "popularity_score": float(np.clip(score_model.predict(X)[0], 0, 100)),
            "genres": [(prep["genre_groups"][i], float(genre[i])) for i in top],
            "mood": MOODS[int(clustering.predict(X[prep["audio"]])[0])]}


def recommend(features: dict, row=None, k: int = 10) -> list:
    """Model 5. A song outside the dataset has no genre, so only audio is compared."""
    matrix = reco["matrix"]
    if row is not None:
        sim = matrix @ matrix[row]
        sim[row] = -np.inf
    else:
        n = len(prep["audio"])
        part = matrix[:, :n] / (np.linalg.norm(matrix[:, :n], axis=1, keepdims=True) + 1e-9)
        v = reco["scaler"].transform(pd.DataFrame([features])[prep["audio"]])[0]
        sim = part @ (v / (np.linalg.norm(v) + 1e-9))
    top = np.argsort(-sim)[:k]
    out = reco["tracks"].iloc[top]
    return [{"id": t.track_id, "title": t.track_name, "artists": t.artists, "similarity": float(s)}
            for t, s in zip(out.itertuples(), sim[top])]


def analyse(link: str) -> dict:
    sid = track_id(link)
    features, info, row = get_features(sid)
    return {"id": sid, "info": info, "features": features,
            "prediction": predict_track(features), "similar": recommend(features, row)}
