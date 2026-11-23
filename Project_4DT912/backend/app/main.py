
"""FastAPI application for Spotify Music Galaxy."""

from __future__ import annotations

from contextlib import asynccontextmanager
from math import dist, isfinite
from pathlib import Path
from typing import Annotated, Literal

from fastapi import (
    Depends,
    FastAPI,
    HTTPException,
    Query,
    Request,
)
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict, model_validator

from .data import MusicStore


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load analytical datasets once when the API starts."""
    print("Loading Spotify Music Galaxy datasets...")

    app.state.store = MusicStore.from_directory(DATA_ROOT)

    print(
        f"Loaded {app.state.store.n:,} tracks "
        f"and {len(app.state.store.genre_names)} genres."
    )

    yield


app = FastAPI(
    title="Spotify Music Galaxy API",
    description=(
        "Visual analytics API for exploring Spotify tracks, "
        "musical similarity, genre relationships, "
        "and audio-feature preferences."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------
# CORS
# ---------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ---------------------------------------------------------
# Dependencies and validation helpers
# ---------------------------------------------------------

def get_store(request: Request) -> MusicStore:
    """Return the in-memory analytical store."""
    return request.app.state.store


StoreDep = Annotated[MusicStore, Depends(get_store)]


def require_track(store: MusicStore, track_id: str) -> int:
    """Resolve a track ID or return HTTP 404."""
    index = store.id_to_pos.get(track_id)

    if index is None:
        raise HTTPException(
            status_code=404,
            detail=f"Track not found: {track_id}",
        )

    return index


def validate_features(
    store: MusicStore,
    names: set[str],
) -> None:
    """Reject unknown or unsupported audio-feature names."""
    unknown = names - set(store.features)

    if unknown:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unknown audio features",
                "features": sorted(unknown),
                "available": store.features,
            },
        )


def validate_genres(
    store: MusicStore,
    genres: list[str],
) -> None:
    unknown = set(genres) - set(store.genre_names)

    if unknown:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unknown genres",
                "genres": sorted(unknown),
            },
        )


# ---------------------------------------------------------
# Request models
# ---------------------------------------------------------

class FeatureRange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )
    max: float | None = Field(
        default=None,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_range(self):
        if (
            self.min is not None
            and self.max is not None
            and self.min > self.max
        ):
            raise ValueError(
                "Range minimum cannot exceed maximum"
            )

        return self


class NeighborRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    k: int = Field(default=10, ge=1, le=100)

    weights: dict[str, float] = Field(
        default_factory=dict
    )

    genres: list[str] = Field(
        default_factory=list
    )

    genre_mode: Literal["any", "all"] = "any"

    @model_validator(mode="after")
    def validate_weights(self):
        if any(
            not isfinite(value) or value < 0
            for value in self.weights.values()
        ):
            raise ValueError(
                "Feature weights must be finite "
                "and non-negative"
            )

        return self


class DiscoveryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    genres: list[str] = Field(
        default_factory=list
    )

    genre_mode: Literal["any", "all"] = "any"

    targets: dict[str, float] = Field(
        default_factory=dict
    )

    ranges: dict[str, FeatureRange] = Field(
        default_factory=dict
    )

    weights: dict[str, float] = Field(
        default_factory=dict
    )

    limit: int = Field(default=20, ge=1, le=100)

    @model_validator(mode="after")
    def validate_values(self):
        if any(
            not isfinite(value)
            for value in self.targets.values()
        ):
            raise ValueError(
                "Preference targets must be finite"
            )

        if any(
            not isfinite(value) or value < 0
            for value in self.weights.values()
        ):
            raise ValueError(
                "Feature weights must be finite "
                "and non-negative"
            )

        if self.targets and self.weights:
            effective = [
                self.weights.get(feature, 1.0)
                for feature in self.targets
            ]

            if not any(weight > 0 for weight in effective):
                raise ValueError(
                    "At least one targeted feature "
                    "must have positive weight"
                )

        return self


# ---------------------------------------------------------
# Health and metadata
# ---------------------------------------------------------

@app.get("/health", tags=["System"])
def health(store: StoreDep):
    """Basic application health check."""
    return {
        "status": "ok",
        "tracks_loaded": store.n,
        "genres_loaded": len(store.genre_names),
    }


@app.get("/meta", tags=["System"])
def metadata(store: StoreDep):
    """Return dataset and projection metadata."""
    return {
        "total_tracks": store.n,
        "total_genres": len(store.genre_names),
        "audio_features": store.features,
        "genres": store.genre_names,
        "projection": {
            "type": "UMAP",
            "dimensions": 2,
            "configuration": store.umap_info,
        },
    }


# ---------------------------------------------------------
# Track search and retrieval
# ---------------------------------------------------------

@app.get("/tracks/search", tags=["Tracks"])
def search_tracks(
    store: StoreDep,
    q: str = Query(
        ...,
        min_length=1,
        description="Track title or artist",
    ),
    limit: int = Query(default=20, ge=1, le=100),
):
    """Search the local dataset by track title or artist."""
    if not q.strip():
        raise HTTPException(
            status_code=422,
            detail="Search query cannot be empty",
        )

    results = store.search(q, limit)

    return {
        "query": q,
        "count": len(results),
        "results": results,
    }


@app.get("/tracks/{track_id}", tags=["Tracks"])
def get_track(
    track_id: str,
    store: StoreDep,
):
    """Retrieve metadata, features, and projection coordinates."""
    index = require_track(store, track_id)

    return store.track(index)


# ---------------------------------------------------------
# Musical similarity
# ---------------------------------------------------------

@app.get(
    "/tracks/{track_id}/neighbors",
    tags=["Similarity"],
)
def get_neighbors(
    track_id: str,
    store: StoreDep,
    k: int = Query(default=10, ge=1, le=100),
):
    """Find nearest neighbors using standardized audio features."""
    require_track(store, track_id)

    results = store.neighbors(
        track_id=track_id,
        k=k,
    )

    return {
        "reference_track": track_id,
        "count": len(results),
        "metric": "Euclidean distance (standardized features)",
        "neighbors": results,
    }


@app.post(
    "/tracks/{track_id}/neighbors",
    tags=["Similarity"],
)
def get_weighted_neighbors(
    track_id: str,
    body: NeighborRequest,
    store: StoreDep,
):
    """Find neighbors using custom feature weights and genre filters."""
    require_track(store, track_id)

    validate_features(
        store,
        set(body.weights),
    )

    validate_genres(store, body.genres)

    effective_weights = [
        body.weights.get(feature, 1.0)
        for feature in store.features
    ]

    if not any(weight > 0 for weight in effective_weights):
        raise HTTPException(
            status_code=422,
            detail="At least one feature weight must be positive",
        )

    results = store.neighbors(
        track_id=track_id,
        k=body.k,
        weights=body.weights,
        genres=body.genres,
        genre_mode=body.genre_mode,
    )

    return {
        "reference_track": track_id,
        "count": len(results),
        "weights": body.weights,
        "genres": body.genres,
        "genre_mode": body.genre_mode,
        "neighbors": results,
    }


# ---------------------------------------------------------
# Preference-based music discovery
# ---------------------------------------------------------

@app.post("/discovery", tags=["Discovery"])
def discover_tracks(
    body: DiscoveryRequest,
    store: StoreDep,
):
    """Find tracks matching genre and audio-feature preferences."""
    validate_genres(store, body.genres)

    validate_features(
        store,
        (
            set(body.targets)
            | set(body.ranges)
            | set(body.weights)
        ),
    )

    if body.weights and not body.targets:
        raise HTTPException(
            status_code=422,
            detail=(
                "Feature weights require at least "
                "one target audio feature"
            ),
        )

    results = store.discover(
        genres=body.genres,
        genre_mode=body.genre_mode,
        targets=body.targets,
        ranges={
            feature: (bounds.min, bounds.max)
            for feature, bounds in body.ranges.items()
        },
        weights=body.weights,
        limit=body.limit,
    )

    return {
        "preferences": body.model_dump(),
        **results,
    }


# ---------------------------------------------------------
# Projection visualization
# ---------------------------------------------------------

@app.get("/projection", tags=["Projection"])
def get_projection(
    store: StoreDep,
    limit: int = Query(
        default=15000,
        ge=1,
        le=100000,
    ),
    color_by: str | None = Query(default="energy"),
    focus_id: str | None = Query(default=None),
):
    """Retrieve UMAP coordinates for the Music Galaxy."""
    if focus_id is not None:
        require_track(store, focus_id)

    if (
        color_by is not None
        and color_by not in (
            set(store.features) | {"popularity"}
        )
    ):
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Unsupported color attribute",
                "available": store.features + ["popularity"],
            },
        )

    return store.projection(
        limit=limit,
        color_by=color_by,
        focus_id=focus_id,
    )


# ---------------------------------------------------------
# Genre analysis
# ---------------------------------------------------------

@app.get("/genres", tags=["Genres"])
def list_genres(store: StoreDep):
    """List available music genres."""
    return {
        "count": len(store.genre_names),
        "genres": store.genre_names,
    }


@app.get("/genres/summary", tags=["Genres"])
def genre_summary(store: StoreDep):
    """Retrieve precomputed genre-level statistics."""
    return {
        "count": len(store.genre_names),
        "genres": store.summary(),
    }


# ---------------------------------------------------------
# Feature comparison
# ---------------------------------------------------------

@app.get("/compare", tags=["Comparison"])
def compare_tracks(
    store: StoreDep,
    track_a: str = Query(...),
    track_b: str = Query(...),
):
    """Compare the original audio features of two tracks."""
    index_a = require_track(store, track_a)
    index_b = require_track(store, track_b)

    first = store.track(index_a)
    second = store.track(index_b)

    differences = {
        feature: (
            second["features"][feature]
            - first["features"][feature]
        )
        for feature in store.features
    }

    # Similarity is computed in the standardized original space.
    feature_distance = dist(
        store.x_scaled[index_a],
        store.x_scaled[index_b],
    )

    # Display-space distance can differ due to projection loss.
    projection_distance = dist(
        store.coords[index_a],
        store.coords[index_b],
    )

    return {
        "track_a": first,
        "track_b": second,
        "feature_differences": differences,
        "standardized_feature_distance": feature_distance,
        "projection_distance": projection_distance,
    }
