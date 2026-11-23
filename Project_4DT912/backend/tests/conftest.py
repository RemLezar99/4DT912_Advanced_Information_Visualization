
"""Shared fixtures for the Spotify Music Galaxy API tests.

Synthetic data is stored in a temporary directory.
The tests never modify the real Spotify datasets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient


# Allow imports from backend/app when running from project root.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_ROOT))

from app import main  # noqa: E402


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """Create temporary notebook-style Parquet and JSON outputs."""

    features = [
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "duration_ms",
    ]

    # --------------------------------------------------
    # Synthetic tracks
    # --------------------------------------------------

    tracks = pd.DataFrame([
        {
            "track_id": "a",
            "track_name": "Aurora",
            "artists": "Artist One",
            "album_name": "Album A",
            "popularity": 60,
            "explicit": False,
            "danceability": 0.20,
            "energy": 0.10,
            "loudness": -18.0,
            "speechiness": 0.05,
            "acousticness": 0.95,
            "instrumentalness": 0.40,
            "liveness": 0.10,
            "valence": 0.20,
            "tempo": 70.0,
            "duration_ms": 180000,
        },
        {
            "track_id": "b",
            "track_name": "Beautiful Day",
            "artists": "Artist Two",
            "album_name": "Album B",
            "popularity": 80,
            "explicit": False,
            "danceability": 0.70,
            "energy": 0.80,
            "loudness": -6.0,
            "speechiness": 0.08,
            "acousticness": 0.12,
            "instrumentalness": 0.0,
            "liveness": 0.12,
            "valence": 0.80,
            "tempo": 120.0,
            "duration_ms": 220000,
        },
        {
            "track_id": "c",
            "track_name": "Bright Lights",
            "artists": "Artist Two",
            "album_name": "Album C",
            "popularity": 95,
            "explicit": True,
            "danceability": 0.72,
            "energy": 0.82,
            "loudness": -5.8,
            "speechiness": 0.09,
            "acousticness": 0.10,
            "instrumentalness": 0.0,
            "liveness": 0.12,
            "valence": 0.83,
            "tempo": 123.0,
            "duration_ms": 224000,
        },
        {
            "track_id": "d",
            "track_name": "Calm Ocean",
            "artists": "Artist Three",
            "album_name": "Album D",
            "popularity": 15,
            "explicit": False,
            "danceability": 0.30,
            "energy": 0.15,
            "loudness": -17.0,
            "speechiness": 0.04,
            "acousticness": 0.90,
            "instrumentalness": 0.45,
            "liveness": 0.10,
            "valence": 0.24,
            "tempo": 74.0,
            "duration_ms": 184000,
        },
    ])

    # --------------------------------------------------
    # Multi-genre membership
    # --------------------------------------------------

    genres = pd.DataFrame([
        {"track_id": "a", "track_genre": "acoustic"},
        {"track_id": "b", "track_genre": "dance"},
        {"track_id": "b", "track_genre": "pop"},
        {"track_id": "c", "track_genre": "dance"},
        {"track_id": "d", "track_genre": "acoustic"},
    ])

    # --------------------------------------------------
    # Standardized numerical features
    # --------------------------------------------------

    mean = tracks[features].mean()

    scale = (
        tracks[features]
        .std(ddof=0)
        .replace(0, 1)
    )

    scaled = (
        (tracks[features] - mean) / scale
    ).add_prefix("z_")

    scaled.insert(0, "track_id", tracks["track_id"])

    # --------------------------------------------------
    # Synthetic UMAP coordinates
    # --------------------------------------------------

    projection = pd.DataFrame({
        "track_id": ["a", "b", "c", "d"],
        "x": [0.0, 1.0, 1.1, 0.2],
        "y": [0.0, 2.0, 2.1, 0.1],
    })

    # --------------------------------------------------
    # Genre aggregates
    # --------------------------------------------------

    genre_tracks = genres.merge(
        tracks,
        on="track_id",
        validate="many_to_one",
    )

    genre_summary = (
        genre_tracks.groupby("track_genre")
        .agg(
            n_tracks=("track_id", "nunique"),
            energy_mean=("energy", "mean"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Export temporary analytical products
    # --------------------------------------------------

    processed = tmp_path / "data" / "processed"
    analytics = tmp_path / "data" / "analytics"

    processed.mkdir(parents=True)
    analytics.mkdir(parents=True)

    tracks.to_parquet(
        processed / "tracks.parquet",
        index=False,
    )

    genres.to_parquet(
        processed / "track_genres.parquet",
        index=False,
    )

    scaled.to_parquet(
        analytics / "features_scaled.parquet",
        index=False,
    )

    projection.to_parquet(
        analytics / "umap_2d.parquet",
        index=False,
    )

    genre_summary.to_parquet(
        analytics / "genre_summary.parquet",
        index=False,
    )

    # Store preprocessing metadata.
    scaler_info = {
        "feature_order": features,
        "mean": mean.to_dict(),
        "scale": scale.to_dict(),
    }

    (analytics / "feature_scaler.json").write_text(
        json.dumps(scaler_info),
        encoding="utf-8",
    )

    (analytics / "umap_metadata.json").write_text(
        json.dumps({
            "n_neighbors": 50,
            "min_dist": 0.15,
        }),
        encoding="utf-8",
    )

    return tmp_path / "data"


@pytest.fixture
def client(
    data_root: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Start FastAPI using temporary analytical datasets."""

    # Override the application data directory.
    monkeypatch.setattr(main, "DATA_ROOT", data_root)

    # Trigger FastAPI startup and shutdown.
    with TestClient(main.app) as test_client:
        yield test_client
