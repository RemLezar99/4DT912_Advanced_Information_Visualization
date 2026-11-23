
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def finite_number(value: Any) -> int | float | None:
    """Convert pandas/NumPy numeric scalar to a JSON-compatible number."""
    if pd.isna(value):
        return None
    value = value.item() if isinstance(value, np.generic) else value
    if isinstance(value, (float, int)) and not np.isfinite(value):
        return None
    return value


def optional_text(value: Any) -> str | None:
    return None if pd.isna(value) else str(value)


class MusicStore:
    def __init__(
        self,
        tracks: pd.DataFrame,
        track_genres: pd.DataFrame,
        features_scaled: pd.DataFrame,
        umap_2d: pd.DataFrame,
        genre_summary: pd.DataFrame,
        scaler_info: dict[str, Any],
        umap_info: dict[str, Any] | None = None,
    ) -> None:
        self.features: list[str] = scaler_info["feature_order"]
        self.mean = {
            feature: float(scaler_info["mean"][feature])
            for feature in self.features
        }
        self.scale = {
            feature: float(scaler_info["scale"][feature])
            for feature in self.features
        }

        if any(
            value <= 0 or not np.isfinite(value)
            for value in self.scale.values()
        ):
            raise ValueError("Feature scaler contains invalid scale values")

        self.umap_info = umap_info or {}

        # Sort tracks to establish a consistent internal ordering.
        self.tracks = (
            tracks.sort_values("track_id")
            .reset_index(drop=True)
            .copy()
        )

        self.track_genres = track_genres.copy()
        self.genre_summary = (
            genre_summary.sort_values("track_genre")
            .reset_index(drop=True)
            .copy()
        )

        ids = self.tracks["track_id"]

        if ids.isna().any() or not ids.is_unique or ids.empty:
            raise ValueError(
                "tracks.parquet requires non-null, unique track IDs"
            )

        if not set(self.features).issubset(self.tracks.columns):
            raise ValueError(
                "tracks.parquet is missing audio feature columns"
            )

        if self.tracks[self.features].isna().any().any():
            raise ValueError("Missing numeric audio feature values")

        id_list = ids.tolist()

        self.id_to_pos: dict[str, int] = {
            track_id: i
            for i, track_id in enumerate(id_list)
        }

        self.track_ids = np.asarray(id_list, dtype=object)
        self.n = len(self.track_ids)

        self.columns = [
            f"z_{feature}"
            for feature in self.features
        ]

        # Align numerical features and embedding coordinates by track ID.
        self.x_scaled = self._align(
            features_scaled,
            self.columns,
            "features_scaled",
        )

        self.coords = self._align(
            umap_2d,
            ["x", "y"],
            "umap_2d",
        )

        if (
            not np.isfinite(self.x_scaled).all()
            or not np.isfinite(self.coords).all()
        ):
            raise ValueError(
                "Feature or embedding products contain non-finite values"
            )

        # Validate genre memberships.
        if self.track_genres[
            ["track_id", "track_genre"]
        ].isna().any().any():
            raise ValueError(
                "Genre memberships contain null values"
            )

        if self.track_genres.duplicated(
            ["track_id", "track_genre"]
        ).any():
            raise ValueError(
                "Duplicate track-genre relationships found"
            )

        if not self.track_genres["track_id"].isin(ids).all():
            raise ValueError(
                "Genre memberships reference unknown tracks"
            )

        memberships = (
            self.track_genres.groupby("track_id")["track_genre"]
            .agg(list)
            .to_dict()
        )

        if len(memberships) != self.n:
            raise ValueError(
                "Every track must have at least one genre"
            )

        self.genres_by_track = [
            sorted(memberships[track_id])
            for track_id in id_list
        ]

        self.genre_names = sorted(
            self.track_genres["track_genre"]
            .unique()
            .tolist()
        )

        # Precompute genre masks for efficient filtering.
        self.genre_masks: dict[str, np.ndarray] = {}

        for genre in self.genre_names:
            belonging_ids = self.track_genres.loc[
                self.track_genres["track_genre"].eq(genre),
                "track_id",
            ]

            positions = np.fromiter(
                (
                    self.id_to_pos[track_id]
                    for track_id in belonging_ids
                ),
                dtype=np.int64,
            )

            mask = np.zeros(self.n, dtype=bool)
            mask[positions] = True

            self.genre_masks[genre] = mask

        # Prepare case-insensitive search fields.
        self.title_search = (
            self.tracks.get(
                "track_name",
                pd.Series([""] * self.n),
            )
            .fillna("")
            .astype(str)
            .str.casefold()
        )

        self.artist_search = (
            self.tracks.get(
                "artists",
                pd.Series([""] * self.n),
            )
            .fillna("")
            .astype(str)
            .str.casefold()
        )

        if "popularity" in self.tracks.columns:
            self.popularity = (
                self.tracks["popularity"]
                .fillna(0)
                .to_numpy(dtype=np.float64)
            )
        else:
            self.popularity = np.zeros(
                self.n,
                dtype=np.float64,
            )

    def _align(
        self,
        frame: pd.DataFrame,
        columns: list[str],
        label: str,
    ) -> np.ndarray:
        """Align an analytical dataset with the sorted track IDs."""
        if (
            "track_id" not in frame.columns
            or not frame["track_id"].is_unique
        ):
            raise ValueError(
                f"{label}: track_id must be present and unique"
            )

        if set(frame["track_id"]) != set(self.track_ids):
            raise ValueError(
                f"{label}: track IDs do not match tracks.parquet"
            )

        if not set(columns).issubset(frame.columns):
            raise ValueError(
                f"{label}: missing columns "
                f"{set(columns) - set(frame.columns)}"
            )

        return (
            frame.set_index("track_id")
            .loc[self.track_ids, columns]
            .to_numpy(dtype=np.float32)
        )

    @classmethod
    def from_directory(cls, data_root: Path) -> MusicStore:
        """Load notebook exports relative to <project>/data."""
        processed = data_root / "processed"
        analytics = data_root / "analytics"

        paths = {
            "tracks": processed / "tracks.parquet",
            "track_genres": processed / "track_genres.parquet",
            "features_scaled": analytics / "features_scaled.parquet",
            "umap_2d": analytics / "umap_2d.parquet",
            "genre_summary": analytics / "genre_summary.parquet",
            "scaler_info": analytics / "feature_scaler.json",
        }

        missing = [
            str(path)
            for path in paths.values()
            if not path.is_file()
        ]

        if missing:
            raise FileNotFoundError(
                "Missing notebook export(s):\n  "
                + "\n  ".join(missing)
                + "\nRun notebooks 01 and 02 first."
            )

        with paths["scaler_info"].open(
            encoding="utf-8"
        ) as handle:
            scaler_info = json.load(handle)

        umap_path = analytics / "umap_metadata.json"

        umap_info = (
            json.loads(umap_path.read_text(encoding="utf-8"))
            if umap_path.exists()
            else None
        )

        return cls(
            tracks=pd.read_parquet(paths["tracks"]),
            track_genres=pd.read_parquet(paths["track_genres"]),
            features_scaled=pd.read_parquet(
                paths["features_scaled"]
            ),
            umap_2d=pd.read_parquet(paths["umap_2d"]),
            genre_summary=pd.read_parquet(
                paths["genre_summary"]
            ),
            scaler_info=scaler_info,
            umap_info=umap_info,
        )

    def track(self, index: int) -> dict[str, Any]:
        """Return track information and its projected coordinates."""
        row = self.tracks.iloc[index]

        result = {
            "track_id": str(row["track_id"]),
            "track_name": optional_text(
                row.get("track_name")
            ),
            "artists": optional_text(row.get("artists")),
            "album_name": optional_text(
                row.get("album_name")
            ),
            "genres": self.genres_by_track[index],
            "popularity": finite_number(
                row.get("popularity")
            ),
            "explicit": (
                bool(row["explicit"])
                if (
                    "explicit" in self.tracks.columns
                    and pd.notna(row["explicit"])
                )
                else None
            ),
            "features": {
                key: float(row[key])
                for key in self.features
            },
            "projection": {
                "x": float(self.coords[index, 0]),
                "y": float(self.coords[index, 1]),
            },
        }

        return result

    def search(
        self,
        query: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """Search tracks by song title or artist."""
        term = query.strip().casefold()

        matches = np.flatnonzero(
            self.title_search.str.contains(
                term, regex=False
            ).to_numpy()
            |
            self.artist_search.str.contains(
                term, regex=False
            ).to_numpy()
        )

        ordered = sorted(
            matches,
            key=lambda i: (
                not (self.title_search.iat[i] == term),
                not self.title_search.iat[i].startswith(term),
                -self.popularity[i],
                str(self.track_ids[i]),
            ),
        )

        return [
            self.track(i)
            for i in ordered[:limit]
        ]

    def _genre_selection(
        self,
        genres: list[str],
        mode: str,
    ) -> np.ndarray:
        """Create a mask for any/all genre matching."""
        if not genres:
            return np.ones(self.n, dtype=bool)

        unknown = set(genres) - set(self.genre_names)

        if unknown:
            raise ValueError(
                f"Unknown genre(s): "
                f"{', '.join(sorted(unknown))}"
            )

        if mode == "all":
            return np.logical_and.reduce(
                [self.genre_masks[g] for g in genres]
            )

        return np.logical_or.reduce(
            [self.genre_masks[g] for g in genres]
        )

    def neighbors(
        self,
        track_id: str,
        k: int,
        weights: dict[str, float] | None = None,
        genres: list[str] | None = None,
        genre_mode: str = "any",
    ) -> list[dict[str, Any]]:
        """Find nearest neighbors in the standardized feature space."""
        index = self.id_to_pos[track_id]

        if self.n <= 1:
            return []

        # All features contribute equally by default.
        # Setting a weight to zero excludes that feature.
        weight_vec = np.ones(
            len(self.features),
            dtype=np.float32,
        )

        for feature, weight in (weights or {}).items():
            weight_vec[
                self.features.index(feature)
            ] = float(weight)

        diffs = self.x_scaled - self.x_scaled[index]

        squared = np.sum(
            diffs * diffs * weight_vec,
            axis=1,
        )

        # Exclude the reference track itself.
        squared[index] = np.inf

        if genres:
            allowed = self._genre_selection(
                genres, genre_mode
            )
            squared[~allowed] = np.inf

        available = int(np.isfinite(squared).sum())

        if available == 0:
            return []

        k = min(k, available)

        chosen = np.argpartition(
            squared, k - 1
        )[:k]

        chosen = sorted(
            chosen,
            key=lambda pos: (
                float(squared[pos]),
                str(self.track_ids[pos]),
            ),
        )

        return [
            {
                **self.track(i),
                "distance": float(np.sqrt(squared[i])),
            }
            for i in chosen
        ]

    def discover(
        self,
        genres: list[str],
        genre_mode: str,
        targets: dict[str, float],
        ranges: dict[
            str, tuple[float | None, float | None]
        ],
        weights: dict[str, float],
        limit: int,
    ) -> dict[str, Any]:
        """Discover tracks using genre and audio-feature preferences."""
        eligible = self._genre_selection(
            genres, genre_mode
        )

        # Apply hard numeric range filters.
        for feature, (minimum, maximum) in ranges.items():
            vals = self.tracks[feature].to_numpy(
                dtype=np.float64
            )

            if minimum is not None:
                eligible &= vals >= minimum

            if maximum is not None:
                eligible &= vals <= maximum

        positions = np.flatnonzero(eligible)

        if targets:
            active = list(targets)

            feature_indices = np.asarray([
                self.features.index(f)
                for f in active
            ])

            # Transform raw preference values into standardized space.
            desired_z = np.asarray(
                [
                    (targets[f] - self.mean[f])
                    / self.scale[f]
                    for f in active
                ],
                dtype=np.float32,
            )

            weights_vec = np.asarray(
                [
                    weights.get(f, 1.0)
                    for f in active
                ],
                dtype=np.float32,
            )

            diffs = (
                self.x_scaled[positions][:, feature_indices]
                - desired_z
            )

            squared = np.sum(
                diffs * diffs * weights_vec,
                axis=1,
            )

            ordered = sorted(
                range(len(positions)),
                key=lambda j: (
                    float(squared[j]),
                    str(self.track_ids[positions[j]]),
                ),
            )

            result = [
                {
                    **self.track(int(positions[j])),
                    "distance": float(
                        np.sqrt(squared[j])
                    ),
                }
                for j in ordered[:limit]
            ]

            ranking = (
                "weighted standardized distance to "
                "preference targets (lower is better)"
            )

        else:
            # With no audio targets, default to popularity ranking.
            order = sorted(
                positions,
                key=lambda i: (
                    -self.popularity[i],
                    str(self.track_ids[i]),
                ),
            )

            result = [
                self.track(int(i))
                for i in order[:limit]
            ]

            ranking = (
                "popularity descending "
                "(no audio targets supplied)"
            )

        return {
            "total_matches": int(len(positions)),
            "ranking": ranking,
            "results": result,
        }

    def projection(
        self,
        limit: int,
        color_by: str | None,
        focus_id: str | None,
    ) -> dict[str, Any]:
        """Return projection points for the frontend."""
        if limit >= self.n:
            indices = np.arange(self.n)

        else:
            # Deterministic sampling for a stable visual overview.
            indices = np.random.default_rng(42).choice(
                self.n,
                size=limit,
                replace=False,
            )

            if focus_id is not None:
                pos = self.id_to_pos[focus_id]

                if pos not in indices:
                    indices[-1] = pos

            indices.sort()

        colors = (
            self.tracks[color_by].to_numpy()
            if color_by
            else None
        )

        titles = (
            self.tracks["track_name"]
            if "track_name" in self.tracks
            else pd.Series([None] * self.n)
        )

        artists = (
            self.tracks["artists"]
            if "artists" in self.tracks
            else pd.Series([None] * self.n)
        )

        return {
            "total_tracks": self.n,
            "returned_tracks": len(indices),
            "color_by": color_by,
            "points": [
                {
                    "track_id": str(self.track_ids[i]),
                    "x": float(self.coords[i, 0]),
                    "y": float(self.coords[i, 1]),
                    "track_name": optional_text(
                        titles.iat[i]
                    ),
                    "artists": optional_text(
                        artists.iat[i]
                    ),
                    "color_value": (
                        finite_number(colors[i])
                        if colors is not None
                        else None
                    ),
                }
                for i in indices
            ],
        }

    def summary(self) -> list[dict[str, Any]]:
        """Return genre-level aggregated statistics."""
        records = []

        for record in self.genre_summary.to_dict(
            orient="records"
        ):
            records.append({
                k: (
                    finite_number(v)
                    if isinstance(
                        v, (float, int, np.number)
                    )
                    else v
                )
                for k, v in record.items()
            })

        return records
