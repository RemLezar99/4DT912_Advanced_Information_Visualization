
/**
 * API client for Spotify Music Galaxy.
 *
 * Centralizes communication with the FastAPI backend.
 * All requests are typed using the interfaces in types.ts.
 */

import type {
  AudioFeature,
  ComparisonResponse,
  DiscoveryRequest,
  DiscoveryResponse,
  GenreSummaryResponse,
  GenresResponse,
  HealthResponse,
  MetadataResponse,
  NeighborRequest,
  NeighborResponse,
  ProjectionResponse,
  SearchResponse,
  Track,
} from "./types";


// ---------------------------------------------------------
// Configuration
// ---------------------------------------------------------

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

type QueryValue = string | number | boolean | null | undefined;

interface RequestOptions {
  method?: "GET" | "POST";
  query?: Record<string, QueryValue>;
  body?: unknown;
  signal?: AbortSignal;
}


// ---------------------------------------------------------
// Error handling
// ---------------------------------------------------------

export class ApiError extends Error {
  public readonly status: number;
  public readonly details?: unknown;

  constructor(
    status: number,
    message: string,
    details?: unknown
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

/**
 * Format errors returned by FastAPI.
 */
function formatApiError(
  payload: unknown,
  status: number
): string {
  if (
    payload === null ||
    typeof payload !== "object" ||
    !("detail" in payload)
  ) {
    return `API request failed (${status})`;
  }

  const detail = payload.detail;

  if (typeof detail === "string") {
    return detail;
  }

  if (Array.isArray(detail)) {
    return detail
      .map((error: {
        loc?: Array<string | number>;
        msg?: string;
      }) => {
        const location = error.loc?.join(".") ?? "";
        return `${location}: ${error.msg ?? "Invalid value"}`;
      })
      .join("; ");
  }

  if (
    detail !== null &&
    typeof detail === "object" &&
    "message" in detail &&
    typeof detail.message === "string"
  ) {
    return detail.message;
  }

  return `API request failed (${status})`;
}


// ---------------------------------------------------------
// Generic HTTP request
// ---------------------------------------------------------

async function request<T>(
  path: string,
  options: RequestOptions = {}
): Promise<T> {
  const {
    method = "GET",
    query,
    body,
    signal,
  } = options;

  const url = new URL(`${API_BASE_URL}${path}`);

  // Append query parameters.
  if (query) {
    Object.entries(query).forEach(([key, value]) => {
      if (value !== undefined && value !== null) {
        url.searchParams.set(key, String(value));
      }
    });
  }

  const headers: HeadersInit = {
    Accept: "application/json",
  };

  if (body !== undefined) {
    headers["Content-Type"] = "application/json";
  }

  let response: Response;

  try {
    response = await fetch(url.toString(), {
      method,
      headers,
      body: body !== undefined
        ? JSON.stringify(body)
        : undefined,
      signal,
    });
  } catch (error) {
    // Preserve cancellation behavior for React components.
    if (signal?.aborted) {
      throw error;
    }

    throw new Error(
      `Unable to connect to the backend at ${API_BASE_URL}. ` +
      "Make sure the FastAPI server is running.",
      { cause: error }
    );
  }

  const data: unknown = await response
    .json()
    .catch(() => null);

  if (!response.ok) {
    throw new ApiError(
      response.status,
      formatApiError(data, response.status),
      data
    );
  }

  return data as T;
}


// ---------------------------------------------------------
// Projection query options
// ---------------------------------------------------------

export interface ProjectionOptions {
  limit?: number;
  colorBy?: AudioFeature | "popularity";
  focusId?: string;
  signal?: AbortSignal;
}


// ---------------------------------------------------------
// API methods
// ---------------------------------------------------------

export const api = {

  // -------------------------------------------------------
  // System
  // -------------------------------------------------------

  health(signal?: AbortSignal): Promise<HealthResponse> {
    return request<HealthResponse>("/health", { signal });
  },

  metadata(signal?: AbortSignal): Promise<MetadataResponse> {
    return request<MetadataResponse>("/meta", { signal });
  },


  // -------------------------------------------------------
  // Track search
  // -------------------------------------------------------

  searchTracks(
    query: string,
    limit = 20,
    signal?: AbortSignal
  ): Promise<SearchResponse> {
    return request<SearchResponse>("/tracks/search", {
      query: {
        q: query,
        limit,
      },
      signal,
    });
  },


  // -------------------------------------------------------
  // Individual track
  // -------------------------------------------------------

  getTrack(
    trackId: string,
    signal?: AbortSignal
  ): Promise<Track> {
    return request<Track>(
      `/tracks/${encodeURIComponent(trackId)}`,
      { signal }
    );
  },


  // -------------------------------------------------------
  // Nearest neighbors
  // -------------------------------------------------------

  getNeighbors(
    trackId: string,
    k = 10,
    signal?: AbortSignal
  ): Promise<NeighborResponse> {
    return request<NeighborResponse>(
      `/tracks/${encodeURIComponent(trackId)}/neighbors`,
      {
        query: { k },
        signal,
      }
    );
  },

  getWeightedNeighbors(
    trackId: string,
    preferences: NeighborRequest,
    signal?: AbortSignal
  ): Promise<NeighborResponse> {
    return request<NeighborResponse>(
      `/tracks/${encodeURIComponent(trackId)}/neighbors`,
      {
        method: "POST",
        body: preferences,
        signal,
      }
    );
  },


  // -------------------------------------------------------
  // Preference-based discovery
  // -------------------------------------------------------

  discoverTracks(
    preferences: DiscoveryRequest,
    signal?: AbortSignal
  ): Promise<DiscoveryResponse> {
    return request<DiscoveryResponse>("/discovery", {
      method: "POST",
      body: preferences,
      signal,
    });
  },


  // -------------------------------------------------------
  // Dimensionality reduction / projection
  // -------------------------------------------------------

  getProjection({
    limit = 15000,
    colorBy = "energy",
    focusId,
    signal,
  }: ProjectionOptions = {}): Promise<ProjectionResponse> {
    return request<ProjectionResponse>("/projection", {
      query: {
        limit,
        color_by: colorBy,
        focus_id: focusId,
      },
      signal,
    });
  },


  // -------------------------------------------------------
  // Genre analysis
  // -------------------------------------------------------

  getGenres(
    signal?: AbortSignal
  ): Promise<GenresResponse> {
    return request<GenresResponse>("/genres", { signal });
  },

  getGenreSummary(
    signal?: AbortSignal
  ): Promise<GenreSummaryResponse> {
    return request<GenreSummaryResponse>(
      "/genres/summary",
      { signal }
    );
  },


  // -------------------------------------------------------
  // Track comparison
  // -------------------------------------------------------

  compareTracks(
    trackA: string,
    trackB: string,
    signal?: AbortSignal
  ): Promise<ComparisonResponse> {
    return request<ComparisonResponse>("/compare", {
      query: {
        track_a: trackA,
        track_b: trackB,
      },
      signal,
    });
  },
};
