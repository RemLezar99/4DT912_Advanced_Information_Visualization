import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Plot from "react-plotly.js";

import type { ProjectionPoint, Track, TrackNeighbor } from "../types";

type DragTool = "pan" | "zoom" | "select" | "lasso";
type Highlight = Track | TrackNeighbor;
type AxisRange = [number, number];
type Camera = { x: AxisRange; y: AxisRange };

interface MusicGalaxyProps {
  points: ProjectionPoint[];
  totalTracks?: number;
  colorBy?: string | null;
  selectedTrack?: Track | null;
  neighbors?: TrackNeighbor[];
  discoveryResults?: Highlight[];
  onTrackSelect: (trackId: string) => void;
  onRegionSelect?: (trackIds: string[]) => void;
  loading?: boolean;
  projectionId?: string;
}

const EMPTY_NEIGHBORS: TrackNeighbor[] = [];
const EMPTY_RESULTS: Highlight[] = [];

const COLOR_SCALE: Array<[number, string]> = [
  [0, "#385dff"],
  [0.22, "#19baff"],
  [0.44, "#29e5c0"],
  [0.68, "#ffd05a"],
  [0.84, "#ff854d"],
  [1, "#ff4ca8"],
];

function pointId(point: { customdata?: unknown }): string | null {
  const value = point.customdata;
  if (typeof value === "string") return value;
  if (Array.isArray(value) && typeof value[0] === "string") {
    return value[0];
  }
  return null;
}

function label(name: string | null, artist: string | null): string {
  return `${name || "Unknown track"} · ${artist || "Unknown artist"}`;
}

function readRange(
  changes: Record<string, unknown>,
  axis: "xaxis" | "yaxis"
): AxisRange | null {
  const full = changes[`${axis}.range`];
  if (
    Array.isArray(full) &&
    full.length === 2 &&
    typeof full[0] === "number" &&
    typeof full[1] === "number"
  ) {
    return [full[0], full[1]];
  }

  const low = changes[`${axis}.range[0]`];
  const high = changes[`${axis}.range[1]`];
  return typeof low === "number" && typeof high === "number"
    ? [low, high]
    : null;
}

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
  const [tool, setTool] = useState<DragTool>("pan");
  const [followSelection, setFollowSelection] = useState(true);
  const [camera, setCamera] = useState<Camera | null>(null);
  const [cameraRevision, setCameraRevision] = useState(0);
  const [selectionRevision, setSelectionRevision] = useState(0);

  const cameraRef = useRef<Camera | null>(null);
  const lastFocusedId = useRef<string | null>(null);

  const bounds = useMemo(() => {
    if (!points.length) return null;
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
    const spanX = Math.max(maxX - minX, 0.1);
    const spanY = Math.max(maxY - minY, 0.1);
    return { minX, maxX, minY, maxY, spanX, spanY };
  }, [points]);

  const moveCamera = useCallback((next: Camera | null) => {
    cameraRef.current = next;
    setCamera(next);
    setCameraRevision((previous) => previous + 1);
  }, []);

  // Selecting a different track pans the camera without repeatedly magnifying.
  // The first selection starts at a neighborhood scale; subsequent selections
  // retain the current field of view, including any manual zoom changes.
  useEffect(() => {
    const id = selectedTrack?.track_id ?? null;
    if (!id) {
      lastFocusedId.current = null;
      return;
    }
    if (!followSelection || !bounds || lastFocusedId.current === id) return;

    lastFocusedId.current = id;
    const existing = cameraRef.current;
    const spanX = existing
      ? existing.x[1] - existing.x[0]
      : bounds.spanX * 0.24;
    const spanY = existing
      ? existing.y[1] - existing.y[0]
      : bounds.spanY * 0.24;
    const x = selectedTrack!.projection.x;
    const y = selectedTrack!.projection.y;
    moveCamera({
      x: [x - spanX / 2, x + spanX / 2],
      y: [y - spanY / 2, y + spanY / 2],
    });
  }, [selectedTrack, followSelection, bounds, moveCamera]);

  const focusSelected = () => {
    if (!selectedTrack || !bounds) return;
    const existing = cameraRef.current;
    const spanX = existing ? existing.x[1] - existing.x[0] : bounds.spanX * 0.24;
    const spanY = existing ? existing.y[1] - existing.y[0] : bounds.spanY * 0.24;
    const { x, y } = selectedTrack.projection;
    moveCamera({
      x: [x - spanX / 2, x + spanX / 2],
      y: [y - spanY / 2, y + spanY / 2],
    });
  };

  const zoom = (factor: number) => {
    if (!bounds) return;
    const current = cameraRef.current ?? {
      x: [bounds.minX - bounds.spanX * 0.04, bounds.maxX + bounds.spanX * 0.04] as AxisRange,
      y: [bounds.minY - bounds.spanY * 0.04, bounds.maxY + bounds.spanY * 0.04] as AxisRange,
    };
    const midX = (current.x[0] + current.x[1]) / 2;
    const midY = (current.y[0] + current.y[1]) / 2;
    const halfX = Math.max((current.x[1] - current.x[0]) * factor / 2, bounds.spanX * 0.002);
    const halfY = Math.max((current.y[1] - current.y[0]) * factor / 2, bounds.spanY * 0.002);
    moveCamera({
      x: [midX - halfX, midX + halfX],
      y: [midY - halfY, midY + halfY],
    });
  };

  const traces = useMemo(() => {
    const highlighted = !!selectedTrack || neighbors.length > 0 || discoveryResults.length > 0;
    const colorValues = points.map((point) => point.color_value);
    const hasColor = colorBy !== null && colorValues.some((value) => value !== null);

    const background = {
      type: "scattergl" as const,
      mode: "markers" as const,
      name: "All tracks",
      x: points.map((point) => point.x),
      y: points.map((point) => point.y),
      customdata: points.map((point) => point.track_id),
      text: points.map((point) => label(point.track_name, point.artists)),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size: 4.6,
        opacity: highlighted ? 0.16 : 0.86,
        color: hasColor ? colorValues.map((value) => value ?? 0) : "#758bff",
        colorscale: COLOR_SCALE,
        showscale: hasColor,
        colorbar: {
          title: { text: colorBy ?? "" },
          thickness: 10,
          len: 0.60,
          outlinewidth: 0,
          tickfont: { color: "#9fb1cc", size: 10 },
          titlefont: { color: "#d6e3f6", size: 11 },
        },
      },
      showlegend: false,
    };

    const highlight = (tracks: Highlight[], color: string, size: number, name: string) => ({
      type: "scattergl" as const,
      mode: "markers" as const,
      name,
      x: tracks.map((track) => track.projection.x),
      y: tracks.map((track) => track.projection.y),
      customdata: tracks.map((track) => track.track_id),
      text: tracks.map((track) => label(track.track_name, track.artists)),
      hovertemplate: "%{text}<extra></extra>",
      marker: {
        size,
        color,
        opacity: 1,
        line: { color: "#f5f8ff", width: 1.6 },
      },
      showlegend: false,
    });

    return [
      background,
      ...(discoveryResults.length
        ? [highlight(discoveryResults, "#ffba52", 8.5, "Discovery matches")]
        : []),
      ...(neighbors.length
        ? [highlight(neighbors, "#34f3d0", 10, "Nearest neighbors")]
        : []),
      ...(selectedTrack
        ? [highlight([selectedTrack], "#b69aff", 16, "Selected track")]
        : []),
    ];
  }, [points, colorBy, selectedTrack, neighbors, discoveryResults]);

  const layout = useMemo(() => ({
    autosize: true,
    paper_bgcolor: "#0a1326",
    plot_bgcolor: "#050b18",
    font: { family: 'Inter, "Segoe UI", Arial, sans-serif', color: "#d6e3f6", size: 11 },
    margin: { l: 46, r: 42, t: 14, b: 43 },
    hovermode: "closest" as const,
    dragmode: tool,
    uirevision: `${projectionId}-${cameraRevision}`,
    selectionrevision: selectionRevision,
    showlegend: false,
    xaxis: {
      title: { text: "UMAP 1", font: { size: 11, color: "#91a5c2" } },
      zeroline: false,
      showgrid: true,
      gridcolor: "#1c2d49",
      gridwidth: 1,
      showline: false,
      tickfont: { color: "#879bb8", size: 10 },
      ...(camera ? { range: camera.x } : { autorange: true }),
    },
    yaxis: {
      title: { text: "UMAP 2", font: { size: 11, color: "#91a5c2" } },
      zeroline: false,
      showgrid: true,
      gridcolor: "#1c2d49",
      gridwidth: 1,
      showline: false,
      tickfont: { color: "#879bb8", size: 10 },
      scaleanchor: "x",
      scaleratio: 1,
      constraintoward: "middle" as const,
      ...(camera ? { range: camera.y } : { autorange: true }),
    },
  }), [tool, projectionId, cameraRevision, selectionRevision, camera]);

  return (
    <section className="galaxy-plot-card" aria-label="Music Galaxy projection">
      <div className="galaxy-plot-header">
        <div className="galaxy-plot-heading">
          <strong>Galaxy explorer</strong>
          <span>
            {points.length.toLocaleString()} displayed
            {totalTracks !== undefined ? ` / ${totalTracks.toLocaleString()} total` : ""}
          </span>
        </div>

        <div className="galaxy-plot-controls">
          <label className="galaxy-follow-toggle">
            <input
              type="checkbox"
              checked={followSelection}
              onChange={(event) => {
                lastFocusedId.current = null;
                setFollowSelection(event.target.checked);
              }}
            />
            Follow selection
          </label>
          <div className="galaxy-control-group" aria-label="Plot interaction mode">
            {(["pan", "zoom", "select", "lasso"] as DragTool[]).map((mode) => (
              <button
                key={mode}
                type="button"
                className={`galaxy-control ${tool === mode ? "galaxy-control--active" : ""}`}
                aria-pressed={tool === mode}
                onClick={() => setTool(mode)}
              >
                {mode === "select" ? "Box" : mode.charAt(0).toUpperCase() + mode.slice(1)}
              </button>
            ))}
          </div>
          <div className="galaxy-control-group" aria-label="Camera controls">
            <button className="galaxy-control" type="button" onClick={() => zoom(1 / 1.5)} aria-label="Zoom in">+</button>
            <button className="galaxy-control" type="button" onClick={() => zoom(1.5)} aria-label="Zoom out">−</button>
            <button className="galaxy-control" type="button" onClick={focusSelected} disabled={!selectedTrack}>Focus</button>
            <button className="galaxy-control" type="button" onClick={() => moveCamera(null)}>Overview</button>
          </div>
        </div>
      </div>

      <div className="galaxy-plot-surface">
        {loading && points.length === 0 ? (
          <div className="galaxy-plot-message">Loading the galaxy…</div>
        ) : points.length === 0 ? (
          <div className="galaxy-plot-message">No projection points available.</div>
        ) : (
          <Plot
            data={traces}
            layout={layout}
            useResizeHandler
            style={{ width: "100%", height: "100%" }}
            config={{ responsive: true, displaylogo: false, displayModeBar: false, scrollZoom: true, doubleClick: false }}
            onClick={(event) => {
              const selected = event.points[0];
              if (!selected) return;
              const id = pointId(selected);
              if (id) onTrackSelect(id);
            }}
            onSelected={(event) => {
              if (!onRegionSelect || !event) return;
              const ids: string[] = [];
              for (const point of event.points) {
                const id = pointId(point);
                if (id) ids.push(id);
              }
              onRegionSelect([...new Set<string>(ids)]);
            }}
            onDeselect={() => onRegionSelect?.([])}
            onRelayout={(event) => {
              const changes = event as Record<string, unknown>;
              if (changes["xaxis.autorange"] === true || changes["yaxis.autorange"] === true) {
                cameraRef.current = null;
                setCamera(null);
                return;
              }
              const x = readRange(changes, "xaxis");
              const y = readRange(changes, "yaxis");
              if (!x && !y) return;
              const previous = cameraRef.current;
              if (x && y) {
                cameraRef.current = { x, y };
                setCamera({ x, y });
              } else if (previous) {
                const next = { x: x ?? previous.x, y: y ?? previous.y };
                cameraRef.current = next;
                setCamera(next);
              }
            }}
          />
        )}
      </div>

      <div className="galaxy-plot-footer">
        <div className="galaxy-plot-legend">
          <span><i className="galaxy-legend-dot galaxy-legend-dot--base" />All tracks</span>
          {selectedTrack && <span><i className="galaxy-legend-dot galaxy-legend-dot--selected" />Selected</span>}
          {neighbors.length > 0 && <span><i className="galaxy-legend-dot galaxy-legend-dot--neighbors" />Neighbors</span>}
          {discoveryResults.length > 0 && <span><i className="galaxy-legend-dot galaxy-legend-dot--discovery" />Discovery</span>}
        </div>
        <span className="galaxy-plot-hint">Scroll to zoom · Drag to {tool === "select" ? "select" : tool === "lasso" ? "lasso" : tool}</span>
      </div>
    </section>
  );
}