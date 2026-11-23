
import { useCallback, useEffect, useRef, useState } from "react";

import { api } from "./api";
import MusicGalaxy from "./components/MusicGalaxy";

import { AUDIO_FEATURES } from "./types";

import type {
  AudioFeature,
  MetadataResponse,
  ProjectionPoint,
  Track,
  TrackNeighbor,
} from "./types";

import "./App.css";

// ---------------------------------------------------------
// Configuration
// ---------------------------------------------------------

const PROJECTION_LIMIT = 15000;
const NEIGHBOR_COUNT = 10;

type ColorFeature = AudioFeature | "popularity";

// ---------------------------------------------------------
// Helpers
// ---------------------------------------------------------

function formatFeature(
  feature: AudioFeature,
  value: number
): string {
  if (feature === "duration_ms") {
    const seconds = Math.floor(value / 1000);
    const minutes = Math.floor(seconds / 60);

    return `${minutes}:${String(seconds % 60).padStart(2, "0")}`;
  }

  if (feature === "tempo") {
    return `${value.toFixed(1)} BPM`;
  }

  if (feature === "loudness") {
    return `${value.toFixed(1)} dB`;
  }

  return value.toFixed(3);
}

function formatName(name: string): string {
  return name
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected error occurred.";
}

// ---------------------------------------------------------
// Main application
// ---------------------------------------------------------

function App() {
  // Dataset metadata
  const [metadata, setMetadata] =
    useState<MetadataResponse | null>(null);

  // Projection state
  const [points, setPoints] = useState<ProjectionPoint[]>([]);
  const [totalTracks, setTotalTracks] = useState(0);

  const [colorBy, setColorBy] =
    useState<ColorFeature>("energy");

  const [projectionLoading, setProjectionLoading] =
    useState(true);

  const [projectionError, setProjectionError] =
    useState<string | null>(null);

  // Search state
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] =
    useState<Track[]>([]);

  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] =
    useState<string | null>(null);

  // Selected track and neighbors
  const [selectedTrack, setSelectedTrack] =
    useState<Track | null>(null);

  const [neighbors, setNeighbors] =
    useState<TrackNeighbor[]>([]);

  const [selectionLoading, setSelectionLoading] =
    useState(false);

  const [selectionError, setSelectionError] =
    useState<string | null>(null);

  // Region selection
  const [regionTrackIds, setRegionTrackIds] =
    useState<string[]>([]);

  // Cancel outdated track requests
  const selectionController =
    useRef<AbortController | null>(null);

  // -------------------------------------------------------
  // Load dataset metadata
  // -------------------------------------------------------

  useEffect(() => {
    const controller = new AbortController();

    api.metadata(controller.signal)
      .then(setMetadata)
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          console.error("Metadata loading failed:", error);
        }
      });

    return () => controller.abort();
  }, []);

  // -------------------------------------------------------
  // Load the UMAP projection
  // -------------------------------------------------------

  useEffect(() => {
    const controller = new AbortController();

    setProjectionLoading(true);
    setProjectionError(null);

    api.getProjection({
      limit: PROJECTION_LIMIT,
      colorBy,
      signal: controller.signal,
    })
      .then((response) => {
        if (controller.signal.aborted) return;

        setPoints(response.points);
        setTotalTracks(response.total_tracks);
      })
      .catch((error: unknown) => {
        if (!controller.signal.aborted) {
          setProjectionError(errorMessage(error));
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setProjectionLoading(false);
        }
      });

    return () => controller.abort();
  }, [colorBy]);

  // -------------------------------------------------------
  // Search tracks with debounce
  // -------------------------------------------------------

  useEffect(() => {
    const query = searchQuery.trim();

    setSearchError(null);

    if (query.length < 2) {
      setSearchResults([]);
      setSearchLoading(false);
      return;
    }

    const controller = new AbortController();

    setSearchLoading(true);
    setSearchResults([]);

    const timeout = window.setTimeout(() => {
      api.searchTracks(query, 15, controller.signal)
        .then((response) => {
          if (!controller.signal.aborted) {
            setSearchResults(response.results);
          }
        })
        .catch((error: unknown) => {
          if (!controller.signal.aborted) {
            setSearchError(errorMessage(error));
          }
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setSearchLoading(false);
          }
        });
    }, 300);

    return () => {
      window.clearTimeout(timeout);
      controller.abort();
    };
  }, [searchQuery]);

  // -------------------------------------------------------
  // Select a track and retrieve its neighbors
  // -------------------------------------------------------

  const handleTrackSelect = useCallback(async (
    trackId: string
  ) => {
    // Cancel any earlier selection request.
    selectionController.current?.abort();

    const controller = new AbortController();
    selectionController.current = controller;

    setSelectionLoading(true);
    setSelectionError(null);

    // Avoid showing neighbors from a previously selected track.
    setSelectedTrack(null);
    setNeighbors([]);

    try {
      const [track, neighborResponse] = await Promise.all([
        api.getTrack(trackId, controller.signal),
        api.getNeighbors(
          trackId,
          NEIGHBOR_COUNT,
          controller.signal
        ),
      ]);

      if (controller.signal.aborted) return;

      setSelectedTrack(track);
      setNeighbors(neighborResponse.neighbors);

    } catch (error) {
      if (!controller.signal.aborted) {
        setSelectionError(errorMessage(error));
      }
    } finally {
      if (!controller.signal.aborted) {
        setSelectionLoading(false);
      }
    }
  }, []);

  // Abort active selection when unmounting.
  useEffect(() => {
    return () => selectionController.current?.abort();
  }, []);

  // -------------------------------------------------------
  // Clear selected track
  // -------------------------------------------------------

  const clearSelectedTrack = () => {
    selectionController.current?.abort();

    setSelectedTrack(null);
    setNeighbors([]);
    setSelectionLoading(false);
    setSelectionError(null);
  };

  // -------------------------------------------------------
  // Render
  // -------------------------------------------------------

  return (
    <div className="app-shell">

      {/* Application header */}

      <header className="app-header">
        <div className="app-brand">
          <span className="brand-symbol">✦</span>

          <div>
            <h1>Music Galaxy</h1>
            <p>Explore musical similarities</p>
          </div>
        </div>

        <div className="header-stats">
          <span>
            {(
              metadata?.total_tracks ??
              totalTracks
            ).toLocaleString()} tracks
          </span>

          {metadata && (
            <span>
              {metadata.total_genres} genres
            </span>
          )}

          <span className="header-projection">
            UMAP · 2D
          </span>
        </div>
      </header>

      {/* Main workspace */}

      <div className="app-workspace">

        {/* ----------------------------------------------- */}
        {/* Left sidebar */}
        {/* ----------------------------------------------- */}

        <aside className="explorer-sidebar">

          <div className="sidebar-heading">
            <h2>Explore music</h2>
            <p>
              Search for a familiar track and explore
              its musical neighborhood.
            </p>
          </div>

          {/* Song search */}

          <section className="sidebar-section">
            <h3>Song search</h3>

            <input
              className="search-input"
              type="search"
              placeholder="Search songs or artists..."
              value={searchQuery}
              onChange={(event) =>
                setSearchQuery(event.target.value)
              }
              aria-label="Search songs or artists"
            />

            {searchLoading && (
              <p className="muted-text">
                Searching...
              </p>
            )}

            {searchError && (
              <p className="error-text">
                {searchError}
              </p>
            )}

            {searchQuery.trim().length >= 2 &&
              !searchLoading &&
              !searchError &&
              searchResults.length === 0 && (
                <p className="muted-text">
                  No matching tracks found.
                </p>
              )}

            <div className="search-results">
              {searchResults.map((track) => (
                <button
                  className="track-result"
                  key={track.track_id}
                  type="button"
                  onClick={() =>
                    void handleTrackSelect(track.track_id)
                  }
                >
                  <span className="track-result-title">
                    {track.track_name || "Unknown track"}
                  </span>

                  <span className="track-result-artist">
                    {track.artists || "Unknown artist"}
                  </span>
                </button>
              ))}
            </div>
          </section>

          {/* Projection controls */}

          <section className="sidebar-section">
            <h3>Projection settings</h3>

            <label
              className="control-label"
              htmlFor="projection-color"
            >
              Color tracks by
            </label>

            <select
              id="projection-color"
              className="control-select"
              value={colorBy}
              onChange={(event) =>
                setColorBy(
                  event.target.value as ColorFeature
                )
              }
            >
              {AUDIO_FEATURES.map((feature) => (
                <option key={feature} value={feature}>
                  {formatName(feature)}
                </option>
              ))}

              <option value="popularity">
                Popularity
              </option>
            </select>

            <p className="muted-text">
              Colors represent the selected original
              audio feature. Track positions remain
              unchanged.
            </p>
          </section>

          {/* Preference discovery placeholder */}

          <section className="sidebar-section">
            <h3>Preference discovery</h3>

            <p className="muted-text">
              Discover songs through audio characteristics
              and genre preferences.
            </p>

            <div className="feature-placeholder">
              Coming in the next implementation stage.
            </div>
          </section>

        </aside>

        {/* ----------------------------------------------- */}
        {/* Main visualization */}
        {/* ----------------------------------------------- */}

        <main className="galaxy-workspace">

          <div className="galaxy-toolbar">
            <div>
              <h2>Musical feature space</h2>
              <p>
                Each point represents one track in the
                two-dimensional UMAP projection.
              </p>
            </div>

            <div className="galaxy-status">
              {projectionLoading
                ? "Updating projection..."
                : `${points.length.toLocaleString()} visible tracks`}
            </div>
          </div>

          {projectionError && (
            <div className="error-banner">
              {projectionError}
            </div>
          )}

          <div className="galaxy-container">
            <MusicGalaxy
              points={points}
              totalTracks={totalTracks}
              colorBy={colorBy}
              selectedTrack={selectedTrack}
              neighbors={neighbors}
              onTrackSelect={(id) =>
                void handleTrackSelect(id)
              }
              onRegionSelect={setRegionTrackIds}
              loading={
                projectionLoading && points.length === 0
              }
            />
          </div>

          {/* Region selection information */}

          {regionTrackIds.length > 0 && (
            <div className="region-summary">
              <strong>
                {regionTrackIds.length.toLocaleString()}
                {" "}tracks selected
              </strong>

              <span>
                Selected from the displayed projection.
                Group analysis will be added later.
              </span>

              <button
                type="button"
                onClick={() => setRegionTrackIds([])}
              >
                Clear selection summary
              </button>
            </div>
          )}

        </main>

        {/* ----------------------------------------------- */}
        {/* Right contextual panel */}
        {/* ----------------------------------------------- */}

        <aside className="details-sidebar">

          <div className="sidebar-heading">
            <h2>Track analysis</h2>
            <p>
              Inspect selected tracks and their nearest
              musical neighbors.
            </p>
          </div>

          {selectionLoading && (
            <div className="details-empty">
              Loading track information...
            </div>
          )}

          {selectionError && (
            <div className="error-banner">
              {selectionError}
            </div>
          )}

          {!selectedTrack && !selectionLoading && (
            <div className="details-empty">
              Select a song from search results or click
              a point in the galaxy to begin exploring.
            </div>
          )}

          {selectedTrack && (
            <>
              {/* Selected track */}

              <section className="sidebar-section">
                <div className="section-heading-row">
                  <h3>Selected track</h3>

                  <button
                    className="text-button"
                    type="button"
                    onClick={clearSelectedTrack}
                  >
                    Clear
                  </button>
                </div>

                <div className="selected-track">
                  <h4>
                    {selectedTrack.track_name ||
                      "Unknown track"}
                  </h4>

                  <p>
                    {selectedTrack.artists ||
                      "Unknown artist"}
                  </p>

                  <div className="genre-tags">
                    {selectedTrack.genres.map((genre) => (
                      <span
                        className="genre-tag"
                        key={genre}
                      >
                        {genre}
                      </span>
                    ))}
                  </div>
                </div>
              </section>

              {/* Audio features */}

              <section className="sidebar-section">
                <h3>Audio features</h3>

                <div className="audio-feature-list">
                  {AUDIO_FEATURES.map((feature) => (
                    <div
                      className="audio-feature-row"
                      key={feature}
                    >
                      <span>{formatName(feature)}</span>

                      <strong>
                        {formatFeature(
                          feature,
                          selectedTrack.features[feature]
                        )}
                      </strong>
                    </div>
                  ))}
                </div>
              </section>

              {/* Nearest neighbors */}

              <section className="sidebar-section">
                <h3>Nearest neighbors</h3>

                <p className="muted-text">
                  Calculated using the original
                  standardized audio features.
                </p>

                <div className="neighbor-list">
                  {neighbors.map((neighbor, index) => (
                    <button
                      className="neighbor-item"
                      type="button"
                      key={neighbor.track_id}
                      onClick={() =>
                        void handleTrackSelect(
                          neighbor.track_id
                        )
                      }
                    >
                      <span className="neighbor-rank">
                        {index + 1}
                      </span>

                      <span className="neighbor-info">
                        <strong>
                          {neighbor.track_name ||
                            "Unknown track"}
                        </strong>

                        <small>
                          {neighbor.artists ||
                            "Unknown artist"}
                        </small>
                      </span>

                      <span className="neighbor-distance">
                        {neighbor.distance.toFixed(2)}
                      </span>
                    </button>
                  ))}
                </div>
              </section>
            </>
          )}

        </aside>

      </div>
    </div>
  );
}

export default App;

