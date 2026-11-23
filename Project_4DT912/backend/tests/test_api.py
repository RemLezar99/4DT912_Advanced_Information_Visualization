
"""Integration tests for the Spotify Music Galaxy API."""

import pytest


# ---------------------------------------------------------
# System and metadata
# ---------------------------------------------------------

def test_health_and_metadata(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "tracks_loaded": 4,
        "genres_loaded": 3,
    }

    response = client.get("/meta")

    assert response.status_code == 200

    metadata = response.json()

    assert metadata["total_tracks"] == 4
    assert metadata["total_genres"] == 3
    assert len(metadata["audio_features"]) == 10
    assert metadata["projection"]["type"] == "UMAP"
    assert metadata["projection"]["dimensions"] == 2


# ---------------------------------------------------------
# Track search
# ---------------------------------------------------------

def test_search_by_title_and_artist(client):
    response = client.get(
        "/tracks/search",
        params={"q": "bright"},
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert [track["track_id"] for track in results] == ["c"]

    # Case-insensitive artist search.
    response = client.get(
        "/tracks/search",
        params={"q": "ARTIST TWO"},
    )

    assert response.status_code == 200

    results = response.json()["results"]

    assert [track["track_id"] for track in results] == [
        "c", "b"
    ]


def test_search_validation(client):
    assert client.get(
        "/tracks/search"
    ).status_code == 422

    assert client.get(
        "/tracks/search",
        params={"q": "   "},
    ).status_code == 422

    assert client.get(
        "/tracks/search",
        params={"q": "a", "limit": 0},
    ).status_code == 422


# ---------------------------------------------------------
# Individual track retrieval
# ---------------------------------------------------------

def test_track_details_and_missing_track(client):
    response = client.get("/tracks/b")

    assert response.status_code == 200

    track = response.json()

    assert track["track_name"] == "Beautiful Day"
    assert track["genres"] == ["dance", "pop"]

    assert track["features"]["energy"] == pytest.approx(
        0.80
    )

    assert track["projection"] == {
        "x": 1.0,
        "y": 2.0,
    }

    response = client.get("/tracks/not-a-track")

    assert response.status_code == 404


# ---------------------------------------------------------
# Nearest neighbors
# ---------------------------------------------------------

def test_neighbors_use_original_features_and_exclude_self(
    client,
):
    response = client.get(
        "/tracks/b/neighbors",
        params={"k": 2},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["reference_track"] == "b"
    assert data["count"] == 2

    neighbors = data["neighbors"]

    # b and c were constructed to be very similar.
    assert neighbors[0]["track_id"] == "c"

    # The reference track should not recommend itself.
    assert all(
        track["track_id"] != "b"
        for track in neighbors
    )

    assert neighbors[0]["distance"] >= 0


def test_weighted_neighbors_and_genre_filter(client):
    payload = {
        "k": 3,
        "weights": {
            "energy": 3.0,
        },
        "genres": ["acoustic"],
        "genre_mode": "any",
    }

    response = client.post(
        "/tracks/b/neighbors",
        json=payload,
    )

    assert response.status_code == 200

    neighbors = response.json()["neighbors"]

    assert {
        track["track_id"]
        for track in neighbors
    } == {"a", "d"}

    # Only b belongs to both dance and pop.
    # The reference track itself must be excluded.
    response = client.post(
        "/tracks/b/neighbors",
        json={
            "genres": ["dance", "pop"],
            "genre_mode": "all",
        },
    )

    assert response.status_code == 200
    assert response.json()["neighbors"] == []


def test_neighbors_validate_input(client):
    url = "/tracks/b/neighbors"

    assert client.get(
        url, params={"k": 0}
    ).status_code == 422

    assert client.get(
        "/tracks/missing/neighbors"
    ).status_code == 404

    assert client.post(
        url,
        json={"weights": {"unknown": 1.0}},
    ).status_code == 422

    assert client.post(
        url,
        json={"genres": ["unknown"]},
    ).status_code == 422

    assert client.post(
        url,
        json={"weights": {"energy": -1}},
    ).status_code == 422

    features = client.get(
        "/meta"
    ).json()["audio_features"]

    # All-zero weights should be rejected.
    assert client.post(
        url,
        json={
            "weights": {
                feature: 0
                for feature in features
            }
        },
    ).status_code == 422


# ---------------------------------------------------------
# Preference-based discovery
# ---------------------------------------------------------

def test_discovery_genre_any_and_all(client):
    payload = {
        "genres": ["dance", "pop"],
        "genre_mode": "all",
        "targets": {
            "energy": 0.80,
        },
        "limit": 10,
    }

    response = client.post(
        "/discovery",
        json=payload,
    )

    assert response.status_code == 200
    assert response.json()["total_matches"] == 1

    assert (
        response.json()["results"][0]["track_id"] == "b"
    )

    # OR matching should include both dance tracks.
    payload["genre_mode"] = "any"

    response = client.post(
        "/discovery",
        json=payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_matches"] == 2
    assert data["results"][0]["track_id"] == "b"

    assert {
        track["track_id"]
        for track in data["results"]
    } == {"b", "c"}


def test_discovery_numeric_ranges_and_popularity_fallback(
    client,
):
    response = client.post(
        "/discovery",
        json={
            "ranges": {
                "energy": {
                    "min": 0.70,
                }
            },
            "limit": 10,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_matches"] == 2

    # Without audio targets, rank by popularity.
    assert [
        track["track_id"]
        for track in data["results"]
    ] == ["c", "b"]

    assert "popularity" in data["ranking"]


def test_discovery_input_validation(client):
    invalid_requests = [
        {"genres": ["not-real"]},
        {"targets": {"unknown": 0.5}},
        {
            "ranges": {
                "energy": {
                    "min": 0.9,
                    "max": 0.2,
                }
            }
        },
        {
            "targets": {"energy": 0.4},
            "weights": {"energy": 0},
        },
        {"weights": {"energy": 2.0}},
        {"genre_mode": "neither"},
    ]

    for payload in invalid_requests:
        response = client.post(
            "/discovery",
            json=payload,
        )

        assert response.status_code == 422, (
            payload,
            response.text,
        )


# ---------------------------------------------------------
# Projection retrieval
# ---------------------------------------------------------

def test_projection_sampling_focus_and_colors(client):
    params = {
        "limit": 2,
        "color_by": "energy",
        "focus_id": "a",
    }

    response = client.get(
        "/projection",
        params=params,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_tracks"] == 4
    assert data["returned_tracks"] == 2

    # The focused track must always be included.
    assert "a" in {
        point["track_id"]
        for point in data["points"]
    }

    assert all(
        isinstance(
            point["color_value"],
            (int, float),
        )
        for point in data["points"]
    )

    # Sampling should be reproducible.
    repeat = client.get(
        "/projection",
        params=params,
    )

    assert repeat.json() == data


def test_projection_validation(client):
    assert client.get(
        "/projection",
        params={"color_by": "genre"},
    ).status_code == 422

    assert client.get(
        "/projection",
        params={"focus_id": "missing"},
    ).status_code == 404

    assert client.get(
        "/projection",
        params={"limit": 0},
    ).status_code == 422


# ---------------------------------------------------------
# Genre summary and feature comparison
# ---------------------------------------------------------

def test_genre_summary_and_comparison(client):
    response = client.get("/genres")

    assert response.status_code == 200

    assert response.json()["genres"] == [
        "acoustic",
        "dance",
        "pop",
    ]

    response = client.get("/genres/summary")

    assert response.status_code == 200
    assert len(response.json()["genres"]) == 3

    response = client.get(
        "/compare",
        params={
            "track_a": "a",
            "track_b": "b",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["standardized_feature_distance"] > 0

    assert data["projection_distance"] == pytest.approx(
        5 ** 0.5
    )

    assert data["feature_differences"][
        "energy"
    ] == pytest.approx(0.70)

    assert client.get(
        "/compare",
        params={
            "track_a": "a",
            "track_b": "missing",
        },
    ).status_code == 404
