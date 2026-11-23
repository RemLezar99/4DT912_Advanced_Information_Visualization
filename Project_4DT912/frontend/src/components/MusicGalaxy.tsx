
import { useMemo, useState } from "react";
import Plot from "react-plotly.js";

import type {
  ProjectionPoint,
  Track,
  TrackNeighbor,
} from "../types";

// ---------------------------------------------------------
// Types
// ---------------------------------------------------------

type DragTool = "pan" | "zoom" | "select" | "lasso";

type HighlightedTrack = Track | TrackNeighbor;

interface MusicGalaxyProps {
  points: ProjectionPoint[];
  totalTracks?: number;
  colorBy?: string | null;

  selectedTrack?: Track | null;
  neighbors?: TrackNeighbor[];
  discoveryResults?: HighlightedTrack[];

  onTrackSelect: (trackId: string) => void;
  onRegionSelect?: (trackIds: string[]) => void;

  loading?: boolean;
  projectionId?: string;
}

interface ViewRange {
  x: [number, number];
  y: [number, number];
}

const EMPTY_NEIGHBORS: TrackNeighbor[] = [];
const EMPTY_RESULTS: HighlightedTrack[] = [];

const DRAG_TOOLS: Array<{
  id: DragTool;
  label: string;
}> = [
  { id: "pan", label: "Pan" },
  { id: "zoom", label: "Zoom" },
  { id: "select", label: "Box select" },
  { id: "lasso", label: "Lasso" },
];

// ---------------------------------------------------------
// Helpers
// ---------------------------------------------------------

function trackLabel(
  name: string | null,
  artist: string | null
): string {
  return `${name || "Unknown track"} — ${artist || "Unknown artist"}`;
}

function pointId(point: {
  customdata?: unknown;
}): string | null {
  const value = point.customdata;

  if (typeof value === "string") {
    return value;
  }

  if (Array.isArray(value) && typeof value[0] === "string") {
    return value[0];
  }

  return null;
}

// ---------------------------------------------------------
// Component
// ---------------------------------------------------------

export default function MusicGalaxy({
  points,
  totalTracks,
  colorBy = "energy",
  selectedTrack = null,
  neighbors = EMPTY_NEIGHBORS,
  discoveryResults = EMPTY_RESULTS,
  onTrackSelect,
  onRegionSelect,
  loading = false,
  projectionId = "umap-2d",
}: MusicGalaxyProps) {

  const [dragTool, setDragTool] = useState<DragTool>("pan");
  const [viewRange, setViewRange] =
    useState<ViewRange | null>(null);

  const [viewRevision, setViewRevision] = useState(0);
  const [brushRevision, setBrushRevision] = useState(0);

  // -------------------------------------------------------
  // Calculate projection bounds for focusing
  // -------------------------------------------------------

  const bounds = useMemo(() => {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;

    for (const point of points) {
      minX = Math.min(minX, point.x);
      maxX = Math.max(maxX, point.x);
      minY = Math.min(minY, point.y);
      maxY = Math.max(maxY, point.y);
    }

    return { minX, maxX, minY, maxY };
  }, [points]);

  // -------------------------------------------------------
  // Base projection
  // -------------------------------------------------------

  const baseTrace = useMemo(() => {
    const hasColors =
      colorBy !== null &&
      points.some((point) => point.color_value !== null);

    const hasHighlights =
      neighbors.length > 0 ||
      discoveryResults.length > 0 ||
      selectedTrack !== null;

    return {
      type: "scattergl" as const,
      mode: "markers" as const,
      name: "Spotify tracks",

      x: points.map((point) => point.x),
      y: points.map((point) => point.y),

      customdata: points.map((point) => point.track_id),

      text: points.map((point) =>
        trackLabel(point.track_name, point.artists)
      ),

      hovertemplate: "%{text}<extra></extra>",

      marker: {
        size: 3,
        opacity: hasHighlights ? 0.22 : 0.65,

        color: hasColors
          ? points.map((point) => point.color_value ?? 0)
          : "#6b7fa5",

        colorscale: "Viridis",
        showscale: hasColors,

        colorbar: {
          title: { text: colorBy ?? "" },
          thickness: 12,
          len: 0.65,
          tickfont: { color: "#a6b5ce" },
          titlefont: { color: "#dce5f5" },
        },
      },

      showlegend: false,
    };
  }, [
    points,
    colorBy,
    neighbors.length,
    discoveryResults.length,
    selectedTrack,
  ]);

  // -------------------------------------------------------
  // Highlighted tracks
  // -------------------------------------------------------

  const highlightTraces = useMemo(() => {
    const traces = [];

    const makeTrace = (
      tracks: HighlightedTrack[],
      name: string,
      color: string,
      size: number
    ) => ({
      type: "scattergl" as const,
      mode: "markers" as const,
      name,

      x: tracks.map((track) => track.projection.x),
      y: tracks.map((track) => track.projection.y),

      customdata: tracks.map((track) => track.track_id),

      text: tracks.map((track) =>
        trackLabel(track.track_name, track.artists)
      ),

      hovertemplate: "%{text}<extra></extra>",

      marker: {
        size,
        color,
        opacity: 0.95,
        line: {
          color: "#ffffff",
          width: 0.6,
        },
      },

      showlegend: false,
    });

    if (discoveryResults.length > 0) {
      traces.push(
        makeTrace(
          discoveryResults,
          "Preference matches",
          "#f2a65a",
          6
        )
      );
    }

    if (neighbors.length > 0) {
      traces.push(
        makeTrace(
          neighbors,
          "Nearest neighbors",
          "#39d6c0",
          8
        )
      );
    }

    if (selectedTrack) {
      traces.push({
        type: "scattergl" as const,
        mode: "markers" as const,
        name: "Selected track",

        x: [selectedTrack.projection.x],
        y: [selectedTrack.projection.y],

        customdata: [selectedTrack.track_id],

        text: [
          trackLabel(
            selectedTrack.track_name,
            selectedTrack.artists
          ),
        ],

        hovertemplate: "%{text}<extra></extra>",

        marker: {
          size: 14,
          color: "#ffffff",
          opacity: 1,
          symbol: "circle" as const,
          line: {
            color: "#f5c76a",
            width: 3,
          },
        },

        showlegend: false,
      });
    }

    return traces;
  }, [selectedTrack, neighbors, discoveryResults]);

  const traces = useMemo(
    () => [baseTrace, ...highlightTraces],
    [baseTrace, highlightTraces]
  );

  // -------------------------------------------------------
  // Camera controls
  // -------------------------------------------------------

  const focusSelectedTrack = () => {
    if (!selectedTrack || points.length === 0) {
      return;
    }

    const { x, y } = selectedTrack.projection;

    const width = Math.max(
      (bounds.maxX - bounds.minX) * 0.12,
      0.5
    );

    const height = Math.max(
      (bounds.maxY - bounds.minY) * 0.12,
      0.5
    );

    setViewRange({
      x: [x - width, x + width],
      y: [y - height, y + height],
    });

    setViewRevision((previous) => previous + 1);
  };

  const resetView = () => {
    setViewRange(null);
    setViewRevision((previous) => previous + 1);
  };

  const clearBrush = () => {
    onRegionSelect?.([]);
    setBrushRevision((previous) => previous + 1);
  };

  // -------------------------------------------------------
  // Plot layout
  // -------------------------------------------------------

  const layout = useMemo(
    () => ({
      autosize: true,

      paper_bgcolor: "#080e1a",
      plot_bgcolor: "#080e1a",

      font: {
        color: "#dce5f5",
        family: "Inter, Arial, sans-serif",
      },

      margin: {
        l: 52,
        r: 35,
        t: 22,
        b: 48,
      },

      dragmode: dragTool,
      hovermode: "closest" as const,

      // Preserve zoom when highlights change.
      uirevision: `${projectionId}-${viewRevision}`,

      selectionrevision: brushRevision,

      showlegend: false,

      xaxis: {
        title: { text: "UMAP 1" },
        showgrid: false,
        zeroline: false,
        showline: true,
        linecolor: "#344258",
        tickfont: { color: "#8191a9" },

        ...(viewRange
          ? { range: viewRange.x }
          : { autorange: true }),
      },

      yaxis: {
        title: { text: "UMAP 2" },
        showgrid: false,
        zeroline: false,
        showline: true,
        linecolor: "#344258",
        tickfont: { color: "#8191a9" },

        // Preserve equal spatial scaling on both axes.
        scaleanchor: "x",
        scaleratio: 1,

        ...(viewRange
          ? { range: viewRange.y }
          : { autorange: true }),
      },
    }),
    [
      dragTool,
      projectionId,
      viewRevision,
      brushRevision,
      viewRange,
    ]
  );

  // -------------------------------------------------------
  // Render
  // -------------------------------------------------------

  return (
    <section
      aria-label="Music Galaxy projection"
      style={{
        display: "flex",
        flexDirection: "column",
        height: "100%",
        minHeight: 420,
        minWidth: 0,
        overflow: "hidden",
        borderRadius: 12,
        background: "#080e1a",
        color: "#dce5f5",
      }}
    >
      {/* Toolbar */}

      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 12,
          padding: "12px 16px",
          flexWrap: "wrap",
          borderBottom: "1px solid #243047",
        }}
      >
        <div>
          <strong>Music Galaxy</strong>

          <div
            style={{
              fontSize: 12,
              color: "#90a0b8",
              marginTop: 3,
            }}
          >
            {points.length.toLocaleString()} displayed
            {totalTracks !== undefined &&
              ` / ${totalTracks.toLocaleString()} tracks`}
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: 6,
            flexWrap: "wrap",
          }}
        >
          {DRAG_TOOLS.map((tool) => (
            <button
              key={tool.id}
              type="button"
              aria-pressed={dragTool === tool.id}
              onClick={() => setDragTool(tool.id)}
              style={{
                padding: "7px 10px",
                borderRadius: 6,
                border: "1px solid #344258",
                color: "#e2e8f5",
                background:
                  dragTool === tool.id
                    ? "#285281"
                    : "#172235",
                cursor: "pointer",
              }}
            >
              {tool.label}
            </button>
          ))}

          <button
            type="button"
            disabled={!selectedTrack}
            onClick={focusSelectedTrack}
            style={{
              padding: "7px 10px",
              cursor: selectedTrack
                ? "pointer"
                : "not-allowed",
            }}
          >
            Focus track
          </button>

          <button
            type="button"
            onClick={resetView}
            style={{ padding: "7px 10px", cursor: "pointer" }}
          >
            Reset view
          </button>

          <button
            type="button"
            onClick={clearBrush}
            style={{ padding: "7px 10px", cursor: "pointer" }}
          >
            Clear brush
          </button>
        </div>
      </div>

      {/* Projection */}

      <div
        style={{
          flex: 1,
          minHeight: 0,
          position: "relative",
        }}
      >
        {loading ? (
          <div style={{ padding: 24 }}>
            Loading Music Galaxy...
          </div>
        ) : points.length === 0 ? (
          <div style={{ padding: 24 }}>
            No projection data available.
          </div>
        ) : (
          <Plot
            data={traces}
            layout={layout}
            useResizeHandler
            style={{
              width: "100%",
              height: "100%",
            }}
            config={{
              responsive: true,
              displaylogo: false,
              scrollZoom: true,
              displayModeBar: true,
            }}

            // Select a track by clicking its star.
            onClick={(event) => {
              const selected = event.points[0];

              if (!selected) return;

              const id = pointId(selected);

              if (id) {
                onTrackSelect(id);
              }
            }}

            // Select a group using a box or lasso.
            
                onSelected={(event) => {
                if (!onRegionSelect || !event) {
                    return;
                }

                const ids: string[] = [];

                for (const point of event.points) {
                    const id = pointId(point);

                    if (id !== null) {
                    ids.push(id);
                    }
                }

                // Remove duplicates while preserving string typing.
                onRegionSelect([...new Set<string>(ids)]);
                }}


            onDeselect={() => {
              onRegionSelect?.([]);
            }}
          />
        )}
      </div>

      {/* Legend */}

      <div
        style={{
          display: "flex",
          gap: 18,
          flexWrap: "wrap",
          padding: "10px 16px",
          fontSize: 12,
          color: "#aab8ce",
          borderTop: "1px solid #243047",
        }}
      >
        {selectedTrack && (
          <span>● Selected track</span>
        )}

        {neighbors.length > 0 && (
          <span style={{ color: "#39d6c0" }}>
            ● Nearest neighbors ({neighbors.length})
          </span>
        )}

        {discoveryResults.length > 0 && (
          <span style={{ color: "#f2a65a" }}>
            ● Preference matches ({discoveryResults.length})
          </span>
        )}

        {!selectedTrack &&
          neighbors.length === 0 &&
          discoveryResults.length === 0 && (
            <span>
              Click a star to inspect a track.
              Use box or lasso selection to explore groups.
            </span>
          )}
      </div>
    </section>
  );
}
