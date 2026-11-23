
/**
 * Shared types for the Spotify Music Galaxy frontend.
 *
 * These types describe the FastAPI request and response
 * formats used by the application.
 */

// ---------------------------------------------------------
// Audio features
// ---------------------------------------------------------

export const AUDIO_FEATURES = [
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
] as const;

export type AudioFeature =
  (typeof AUDIO_FEATURES)[number];

export type AudioFeatures = Record<AudioFeature, number>;

export type GenreMode = "any" | "all";


// ---------------------------------------------------------
// Track data
// ---------------------------------------------------------

export interface Coordinates2D {
  x: number;
  y: number;
}

export interface Track {
  track_id: string;
  track_name: string | null;
  artists: string | null;
  album_name: string | null;
  genres: string[];
  popularity: number | null;
  explicit: boolean | null;
  features: AudioFeatures;
  projection: Coordinates2D;
}

export interface TrackNeighbor extends Track {
  distance: number;
}


// ---------------------------------------------------------
// Search
// ---------------------------------------------------------

export interface SearchResponse {
  query: string;
  count: number;
  results: Track[];
}


// ---------------------------------------------------------
// Nearest-neighbor search
// ---------------------------------------------------------

export interface NeighborRequest {
  k?: number;
  weights?: Partial<Record<AudioFeature, number>>;
  genres?: string[];
  genre_mode?: GenreMode;
}

export interface NeighborResponse {
  reference_track: string;
  count: number;
  neighbors: TrackNeighbor[];
  metric?: string;
  weights?: Partial<Record<AudioFeature, number>>;
  genres?: string[];
  genre_mode?: GenreMode;
}


// ---------------------------------------------------------
// Preference-based discovery
// ---------------------------------------------------------

export interface FeatureRange {
  min?: number | null;
  max?: number | null;
}

export interface DiscoveryRequest {
  genres?: string[];
  genre_mode?: GenreMode;

  targets?: Partial<Record<AudioFeature, number>>;

  ranges?: Partial<Record<AudioFeature, FeatureRange>>;

  weights?: Partial<Record<AudioFeature, number>>;

  limit?: number;
}

export interface DiscoveryResponse {
  preferences: DiscoveryRequest;
  total_matches: number;
  ranking: string;
  results: Array<Track | TrackNeighbor>;
}


// ---------------------------------------------------------
// Projection
// ---------------------------------------------------------

export interface ProjectionPoint extends Coordinates2D {
  track_id: string;
  track_name: string | null;
  artists: string | null;
  color_value: number | null;
}

export interface ProjectionResponse {
  total_tracks: number;
  returned_tracks: number;
  color_by: string | null;
  points: ProjectionPoint[];
}


// ---------------------------------------------------------
// Genre data
// ---------------------------------------------------------

export interface GenresResponse {
  count: number;
  genres: string[];
}

export interface GenreSummary {
  track_genre: string;
  n_tracks: number;

  [key: string]: string | number | null;
}

export interface GenreSummaryResponse {
  count: number;
  genres: GenreSummary[];
}


// ---------------------------------------------------------
// Track comparison
// ---------------------------------------------------------

export interface ComparisonResponse {
  track_a: Track;
  track_b: Track;

  feature_differences: AudioFeatures;

  standardized_feature_distance: number;
  projection_distance: number;
}


// ---------------------------------------------------------
// Application metadata
// ---------------------------------------------------------

export interface MetadataResponse {
  total_tracks: number;
  total_genres: number;

  audio_features: AudioFeature[];
  genres: string[];

  projection: {
    type: string;
    dimensions: number;
    configuration: Record<string, unknown>;
  };
}

export interface HealthResponse {
  status: string;
  tracks_loaded: number;
  genres_loaded: number;
}
