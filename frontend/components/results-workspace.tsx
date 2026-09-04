"use client";

import Link from "next/link";
import { PointerEvent, ReactNode, WheelEvent as ReactWheelEvent, useEffect, useMemo, useRef, useState } from "react";

import { apiJson, apiUrl, JobStatus, Peak, RecordResult, ResultsPayload } from "../lib/api";

type TrackBundle = {
  length: number;
  noPrf: Float32Array;
  minus1: Float32Array;
  plus1: Float32Array;
};

type ClassProbabilityValues = {
  noPrf: number | null;
  minus1: number | null;
  plus1: number | null;
  anyPrf: number | null;
};

type ProbabilityTrackState = "loading" | "ready" | "unavailable";

type SequencePayload = {
  accession_id: string;
  sequence: string;
  length: number;
};

type SixFrameRecord = {
  frames: Record<
    string,
    {
      aa: string;
      stops: number[];
      orfs: SixFrameOrf[];
    }
  >;
};

type SixFrameOrf = {
  start: number;
  end: number;
  strand: string;
  frame: number;
  aa: string;
  coding_start?: number;
  coding_end?: number;
  stop_start?: number | null;
  stop_end?: number | null;
};

type SixFramePayload = SixFrameRecord | {
  records: Record<
    string,
    SixFrameRecord
  >;
};

type AnnotationFeature = {
  seqid: string;
  type: string;
  start: number;
  end: number;
  contextStart?: number;
  contextEnd?: number;
  displayStart?: number;
  displayEnd?: number;
  strand: "+" | "-" | ".";
  label: string;
  product: string;
  groupKey: string;
  isRibosomalSlippage: boolean;
  continuesLeft: boolean;
  continuesRight: boolean;
};

type ProductContext = {
  start0: number;
  end0: number;
  label: string;
  source: "annotation" | "orf-search";
};

type ProductContextOption = {
  key: string;
  label: string;
  feature: AnnotationFeature;
};

type VisibleAnnotationFeature = AnnotationFeature & {
  x: number;
  width: number;
  row: "+" | "-";
  frame: 0 | 1 | 2;
  lane: number;
  segments?: VisibleFeatureSegment[];
  clippedStart: boolean;
  clippedEnd: boolean;
  trackLabel?: string;
  trackLabelX?: number;
  trackLabelY?: number;
};

type VisibleFeatureSegment = {
  start: number;
  end: number;
  x: number;
  width: number;
  lane: number;
};

type TrackTooltipState = {
  x: number;
  y: number;
  pos: number;
  lines: string[];
  identity: string;
};

type TooltipContent = {
  identity: string;
  lines: string[];
  kind: "empty" | "feature" | "product" | "six-frame";
  title?: string;
  shift?: -1 | 1;
};

type FeatureSelection = {
  feature: AnnotationFeature;
  position: number;
};

type TrackBlockSelection = {
  kind: "product" | "six-frame";
  title: string;
  lines: string[];
};

type ViewWindow = {
  start: number;
  end: number;
};

type ShiftProduct = {
  shift: -1 | 1;
  upstream: string;
  downstream: string;
  fusion: string;
  stopMessage: string;
  upstreamMeta: string;
  downstreamStart0: number;
  downstreamEnd0: number;
  hitStop: boolean;
};

type ProductSet = {
  ready: boolean;
  message: string;
  strand: "+" | "-";
  orfStart0: number;
  noShiftEnd0: number;
  displayOrfStart0: number;
  displayNoShiftEnd0: number;
  slip0: number;
  noShiftAa: string;
  contextLabel: string;
  contextSource: ProductContext["source"] | null;
  byShift: Record<-1 | 1, ShiftProduct>;
};

type ProductSpan = {
  start0: number;
  end0: number;
};

type CodonCell = {
  key: string;
  coordLabel: string;
  genomicStart1: number;
  genomicEnd1: number;
  relativeLabel: string;
  dna: string;
  rna: string;
  aa: string;
  isSite: boolean;
  isTranslationStart: boolean;
  isStop: boolean;
};

type CodonFrameRow = {
  key: string;
  label: string;
  detail: string;
  shift?: -1 | 1;
  selected: boolean;
  siteCodonComplete: boolean;
  startLabel: string;
  endLabel: string;
  cells: CodonCell[];
};

const FRAME_ORDER = ["+1", "+2", "+3", "-1", "-2", "-3"];
const FRAME_ORF_CLASS: Record<string, string> = {
  "+1": "orf-frame-p1",
  "+2": "orf-frame-p2",
  "+3": "orf-frame-p3",
  "-1": "orf-frame-m1",
  "-2": "orf-frame-m2",
  "-3": "orf-frame-m3",
};
const SVG_WIDTH = 1000;
const SVG_HEIGHT = 834;
const REGION_LEFT = 12;
const REGION_RIGHT_PADDING = 16;
const TRACK_LEFT = 112;
const TRACK_RIGHT = 984;
const TRACK_WIDTH = TRACK_RIGHT - TRACK_LEFT;
const FEATURE_REGION_Y = 18;
const FEATURE_REGION_HEIGHT = 172;
const FEATURE_HIT_TOP = 35;
const FEATURE_HIT_BOTTOM = FEATURE_REGION_Y + FEATURE_REGION_HEIGHT;
const FEATURE_PEAK_TOP = 22;
const FEATURE_PEAK_BOTTOM = FEATURE_HIT_BOTTOM;
const FEATURE_PLUS_AXIS_Y = 72;
const FEATURE_MINUS_AXIS_Y = 164;
const FEATURE_PLUS_GLYPH_Y = 62;
const FEATURE_MINUS_GLYPH_Y = 162;
const FEATURE_LANE_GAP_Y = 18;
const PRODUCTS_REGION_Y = 202;
const PRODUCTS_REGION_HEIGHT = 122;
const PRODUCTS_BADGE_Y = PRODUCTS_REGION_Y + 8;
const PRODUCTS_BADGE_TEXT_Y = PRODUCTS_BADGE_Y + 17;
const PRODUCT_SLIP_TOP = PRODUCTS_REGION_Y + 6;
const PRODUCT_SLIP_BOTTOM = PRODUCTS_REGION_Y + 123;
const PRODUCT_ROW_HEIGHT = 18;
const PRODUCT_ROW_NO_AXIS_Y = PRODUCTS_REGION_Y + 45;
const PRODUCT_ROW_MINUS_AXIS_Y = PRODUCT_ROW_NO_AXIS_Y + 27;
const PRODUCT_ROW_PLUS_AXIS_Y = PRODUCT_ROW_MINUS_AXIS_Y + 27;
const PRODUCT_ROW_NO_Y = PRODUCT_ROW_NO_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PRODUCT_ROW_MINUS_Y = PRODUCT_ROW_MINUS_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PRODUCT_ROW_PLUS_Y = PRODUCT_ROW_PLUS_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PROBABILITY_REGION_Y = 338;
const PROBABILITY_REGION_HEIGHT = 146;
const PROBABILITY_BADGE_Y = PROBABILITY_REGION_Y + 8;
const PROBABILITY_BADGE_TEXT_Y = PROBABILITY_BADGE_Y + 17;
const PROBABILITY_PLOT_TOP = PROBABILITY_REGION_Y + 43;
const PROBABILITY_LANE_HEIGHT = 37;
const PROBABILITY_LANE_GAP = 9;
const PROBABILITY_MINUS_BASELINE = PROBABILITY_PLOT_TOP + PROBABILITY_LANE_HEIGHT;
const PROBABILITY_PLUS_TOP = PROBABILITY_MINUS_BASELINE + PROBABILITY_LANE_GAP;
const PROBABILITY_PLUS_BASELINE = PROBABILITY_PLUS_TOP + PROBABILITY_LANE_HEIGHT;
const FRAMES_REGION_Y = 498;
const FRAMES_REGION_HEIGHT = 250;
const FRAME_BADGE_Y = FRAMES_REGION_Y + 8;
const FRAME_BADGE_TEXT_Y = FRAME_BADGE_Y + 17;
const FRAME_LEGEND_Y = FRAMES_REGION_Y + 11;
const FRAME_FIRST_ROW_Y = FRAMES_REGION_Y + 48;
const FRAME_ROW_GAP = 36;
const MINIMAP_REGION_Y = 772;
const MINIMAP_REGION_HEIGHT = 42;
const MINIMAP_AXIS_Y = MINIMAP_REGION_Y + 21;
const MINIMAP_HANDLE_Y = MINIMAP_REGION_Y + 11;
const MINIMAP_HANDLE_HEIGHT = 20;
const TOOLTIP_MIN_WIDTH = 220;
const TOOLTIP_PADDING_X = 8;
const TOOLTIP_PADDING_Y = 10;
const TOOLTIP_LINE_HEIGHT = 20;
const TOOLTIP_CHAR_WIDTH = 7.2;
const ROW_LABEL_X = (REGION_LEFT + TRACK_LEFT) / 2;
const FEATURE_LABEL_GAP = 14;
const FEATURE_LABEL_CHAR_WIDTH = 5.8;
const FEATURE_LABEL_PADDING = 10;
const POSITION_STEP_NT = 3;
const AUTO_PRODUCT_CONTEXT_KEY = "auto";
const CODON_ZOOM_MAX_NT = 180;
const MIN_ZOOM_WINDOW_NT = 60;
const MIN_SIX_FRAME_ORF_NT = 75;

const CODON_TABLE: Record<string, string> = {
  TTT: "F", TTC: "F", TTA: "L", TTG: "L", TCT: "S", TCC: "S", TCA: "S", TCG: "S",
  TAT: "Y", TAC: "Y", TAA: "*", TAG: "*", TGT: "C", TGC: "C", TGA: "*", TGG: "W",
  CTT: "L", CTC: "L", CTA: "L", CTG: "L", CCT: "P", CCC: "P", CCA: "P", CCG: "P",
  CAT: "H", CAC: "H", CAA: "Q", CAG: "Q", CGT: "R", CGC: "R", CGA: "R", CGG: "R",
  ATT: "I", ATC: "I", ATA: "I", ATG: "M", ACT: "T", ACC: "T", ACA: "T", ACG: "T",
  AAT: "N", AAC: "N", AAA: "K", AAG: "K", AGT: "S", AGC: "S", AGA: "R", AGG: "R",
  GTT: "V", GTC: "V", GTA: "V", GTG: "V", GCT: "A", GCC: "A", GCA: "A", GCG: "A",
  GAT: "D", GAC: "D", GAA: "E", GAG: "E", GGT: "G", GGC: "G", GGA: "G", GGG: "G"
};

export function ResultsWorkspace({ jobId }: { jobId: string }) {
  const [status, setStatus] = useState<JobStatus | null>(null);
  const [results, setResults] = useState<ResultsPayload | null>(null);
  const [selectedRecordIndex, setSelectedRecordIndex] = useState(0);
  const [selectedPeakIndex, setSelectedPeakIndex] = useState(0);
  const [selectedPosition, setSelectedPosition] = useState(1);
  const [selectedShift, setSelectedShift] = useState<-1 | 1>(-1);
  const [selectedProductContextKey, setSelectedProductContextKey] = useState(AUTO_PRODUCT_CONTEXT_KEY);
  const [selectedFeature, setSelectedFeature] = useState<FeatureSelection | null>(null);
  const [selectedBlock, setSelectedBlock] = useState<TrackBlockSelection | null>(null);
  const [viewRecordIndex, setViewRecordIndex] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let pollCount = 0;
    let timeout: number | undefined;

    const poll = async () => {
      try {
        const next = await apiJson<JobStatus>(`/api/jobs/${jobId}`);
        if (cancelled) return;
        setStatus(next);
        setError(next.error_message);
        if (next.status === "done") {
          const payload = await apiJson<ResultsPayload>(`/api/jobs/${jobId}/results`);
          if (!cancelled) setResults(payload);
          return;
        }
        if (next.status === "failed" || next.status === "expired") return;
        pollCount += 1;
        timeout = window.setTimeout(poll, pollCount < 30 ? 2000 : 5000);
      } catch (caught) {
        if (!cancelled) setError(caught instanceof Error ? caught.message : "Could not load job status.");
      }
    };
    poll();
    return () => {
      cancelled = true;
      if (timeout) window.clearTimeout(timeout);
    };
  }, [jobId]);

  const activeRecord = results?.records[selectedRecordIndex] ?? null;
  const activePeak = activeRecord?.top_peaks[selectedPeakIndex] ?? activeRecord?.top_peaks[0] ?? null;
  const viewRecord = viewRecordIndex === null ? null : results?.records[viewRecordIndex] ?? null;

  useEffect(() => {
    if (!activePeak) return;
    setSelectedPosition(activePeak.pos);
    setSelectedShift(activePeak.type === 1 ? 1 : -1);
    setSelectedProductContextKey(AUTO_PRODUCT_CONTEXT_KEY);
    setSelectedFeature(null);
    setSelectedBlock(null);
  }, [activePeak?.pos, activePeak?.type]);

  const updateSelectedPosition = (position: number) => {
    setSelectedPosition(position);
  };

  return (
    <main className="workspace">
      <header className="topbar">
        <Link href="/" className="secondary-button">New Job</Link>
        <div>
          <h1>PRForm Results</h1>
          <p>{status ? `${status.stage} (${status.status})` : "Loading job"}</p>
        </div>
        <div className="progress-shell">
          <div style={{ width: `${status?.progress ?? 0}%` }} />
        </div>
      </header>

      {error ? <div className="alert">{error}</div> : null}

      {results ? (
        <div className="results-layout">
          <SummaryPanel
            records={results.records}
            showWinningStrand={Boolean(results.options.both_strands)}
            selectedIndex={selectedRecordIndex}
            onSelect={(index) => {
              setSelectedRecordIndex(index);
              setSelectedPeakIndex(0);
              setSelectedFeature(null);
              setSelectedBlock(null);
            }}
            onView={setViewRecordIndex}
          />
          {activeRecord && activePeak ? (
            <section className="analysis-pane">
              <TrackPanel
                record={activeRecord}
                showWinningStrand={Boolean(results.options.both_strands)}
                peak={activePeak}
                position={selectedPosition}
                shift={selectedShift}
                productContextKey={selectedProductContextKey}
                onPositionChange={updateSelectedPosition}
                onPeakChange={setSelectedPeakIndex}
                onShiftChange={setSelectedShift}
                onProductContextChange={setSelectedProductContextKey}
                onSelectedFeatureChange={setSelectedFeature}
                onSelectedBlockChange={setSelectedBlock}
              />
              <FrameshiftPanel
                record={activeRecord}
                peak={activePeak}
                position={selectedPosition}
                shift={selectedShift}
                productContextKey={selectedProductContextKey}
                selectedFeature={selectedFeature}
                selectedBlock={selectedBlock}
                onPositionChange={updateSelectedPosition}
                onShiftChange={setSelectedShift}
                onSelectedFeatureChange={setSelectedFeature}
                onSelectedBlockChange={setSelectedBlock}
              />
              <DownloadPanel downloads={results.downloads} />
            </section>
          ) : null}
        </div>
      ) : (
        <section className="waiting-panel">
          <h2>Waiting for results</h2>
          <p>The worker will move through validation, PRForm inference, annotation, and packaging.</p>
        </section>
      )}
      {viewRecord ? (
        <RecordDetailsModal
          record={viewRecord}
          showWinningStrand={Boolean(results?.options.both_strands)}
          onClose={() => setViewRecordIndex(null)}
        />
      ) : null}
    </main>
  );
}

function SummaryPanel({
  records,
  showWinningStrand,
  selectedIndex,
  onSelect,
  onView
}: {
  records: RecordResult[];
  showWinningStrand: boolean;
  selectedIndex: number;
  onSelect: (index: number) => void;
  onView: (index: number) => void;
}) {
  return (
    <aside className="summary-pane">
      <h2>Records</h2>
      <div className="record-list">
        {records.map((record, index) => {
          const validPeaks = record.top_peaks.filter(isValidPeak);
          const top = validPeaks[0];
          const noPrfCall = validPeaks.length > 0 && !validPeaks.some(isPrfCall);
          return (
            <article key={record.accession_id} className={index === selectedIndex ? "record-card selected-record-card" : "record-card"}>
              <div className="record-card-main">
                <div>
                  <div className="record-label">Accession</div>
                  <div className="record-accession">{record.accession_id}</div>
                </div>
                <div className="record-length">
                  <div className="record-label">Length</div>
                  <strong>{record.length.toLocaleString()} nt</strong>
                </div>
              </div>

              <div className="record-metrics">
                <div className="record-metric probability-metric">
                  <span className="record-label">Highest P(any PRF)</span>
                  <span className="probability-value">{formatPercent(record.sequence_prob)}</span>
                  <span className="probability-raw">{formatProb(record.sequence_prob)}</span>
                </div>
                <div className="record-metric">
                  <span className="record-label">
                    {noPrfCall ? "Prediction Result" : top?.type === 0 ? "Top Ranked Candidate" : "Top Predicted Site"}
                  </span>
                  {noPrfCall ? (
                    <>
                      <strong>No PRF predicted</strong>
                      <span>{validPeaks.length} ranked {validPeaks.length === 1 ? "position" : "positions"} classified type 0</span>
                    </>
                  ) : top ? (
                    <>
                      <strong>pos {top.pos.toLocaleString()}</strong>
                      <span>{peakPredictionSummary(top)}</span>
                    </>
                  ) : (
                    <strong>None</strong>
                  )}
                  {showWinningStrand ? <span>winning strand {record.strand ?? "+"}</span> : null}
                </div>
              </div>

              <div className="record-actions">
                <button type="button" onClick={() => onSelect(index)}>Inspect</button>
                <button type="button" onClick={() => onView(index)}>View</button>
              </div>
            </article>
          );
        })}
      </div>
    </aside>
  );
}

function TrackPanel({
  record,
  showWinningStrand,
  peak,
  position,
  shift,
  productContextKey,
  onPositionChange,
  onPeakChange,
  onShiftChange,
  onProductContextChange,
  onSelectedFeatureChange,
  onSelectedBlockChange
}: {
  record: RecordResult;
  showWinningStrand: boolean;
  peak: Peak;
  position: number;
  shift: -1 | 1;
  productContextKey: string;
  onPositionChange: (position: number) => void;
  onPeakChange: (index: number) => void;
  onShiftChange: (shift: -1 | 1) => void;
  onProductContextChange: (key: string) => void;
  onSelectedFeatureChange: (selection: FeatureSelection | null) => void;
  onSelectedBlockChange: (selection: TrackBlockSelection | null) => void;
}) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const markerDragRef = useRef(false);
  const markerDragPointRef = useRef<{ x: number; y: number } | null>(null);
  const markerAutoPanRef = useRef<number | null>(null);
  const markerPositionRef = useRef(position);
  const viewRef = useRef<ViewWindow>({ start: 1, end: record.length });
  const [svgWidth, setSvgWidth] = useState(SVG_WIDTH);
  const [sixFrame, setSixFrame] = useState<SixFramePayload | null>(null);
  const [features, setFeatures] = useState<AnnotationFeature[]>([]);
  const [sequence, setSequence] = useState("");
  const [sequenceState, setSequenceState] = useState<"loading" | "ready" | "unavailable">("loading");
  const [probabilityTracks, setProbabilityTracks] = useState<TrackBundle | null>(null);
  const [probabilityTrackState, setProbabilityTrackState] = useState<ProbabilityTrackState>("loading");
  const [annotationMessage, setAnnotationMessage] = useState<string | null>(null);
  const [featureMessage, setFeatureMessage] = useState<string | null>(null);
  const [view, setView] = useState<ViewWindow>({ start: 1, end: record.length });
  const [drag, setDrag] = useState<
    null
    | { mode: "marker" }
    | { mode: "pan"; x: number; view: ViewWindow }
    | { mode: "minimap"; viewWidth: number }
  >(null);
  const [tooltip, setTooltip] = useState<TrackTooltipState | null>(null);

  useEffect(() => {
    let cancelled = false;
    setFeatures([]);
    setFeatureMessage(null);
    fetch(apiUrl(record.annotations.annotation_url))
      .then(async (response) => {
        if (!response.ok) throw new Error("Genome annotations are unavailable for this job.");
        return response.text();
      })
      .then((text) => {
        if (cancelled) return;
        const parsed = parseGffFeatures(text);
        const recordFeatures = featuresForRecord(parsed, record.accession_id);
        setFeatures(parsed);
        if (recordFeatures.length === 0) {
          setFeatureMessage("No annotated features were found in the annotation file.");
        } else if (!recordFeatures.some((feature) => featureRow(feature) !== null)) {
          setFeatureMessage("No stranded coding features are available for the + / - annotation rows.");
        }
      })
      .catch(() => {
        if (!cancelled) setFeatureMessage("Genome annotations are unavailable for this job.");
      });
    return () => {
      cancelled = true;
    };
  }, [record.annotations.annotation_url]);

  useEffect(() => {
    let cancelled = false;
    setSixFrame(null);
    setAnnotationMessage(null);
    apiJson<SixFramePayload>(record.annotations.six_frame_url)
      .then((payload) => {
        if (!cancelled) setSixFrame(payload);
      })
      .catch(() => {
        if (!cancelled) setAnnotationMessage("Six-frame translation is unavailable for this job.");
      });
    return () => {
      cancelled = true;
    };
  }, [record.annotations.six_frame_url]);

  useEffect(() => {
    let cancelled = false;
    setSequence("");
    setSequenceState("loading");
    apiJson<SequencePayload>(record.sequence_url)
      .then((payload) => {
        if (cancelled) return;
        setSequence(payload.sequence);
        setSequenceState(payload.sequence ? "ready" : "unavailable");
      })
      .catch(() => {
        if (!cancelled) {
          setSequence("");
          setSequenceState("unavailable");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [record.sequence_url]);

  useEffect(() => {
    let cancelled = false;
    setProbabilityTracks(null);
    setProbabilityTrackState("loading");
    fetchProbabilityTracks(record.tracks_url, record.length)
      .then((tracks) => {
        if (cancelled) return;
        setProbabilityTracks(tracks);
        setProbabilityTrackState("ready");
      })
      .catch(() => {
        if (!cancelled) setProbabilityTrackState("unavailable");
      });
    return () => {
      cancelled = true;
    };
  }, [record.tracks_url, record.length]);

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;
    const updateWidth = () => setSvgWidth(Math.max(SVG_WIDTH, Math.round(svg.clientWidth || SVG_WIDTH)));
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(svg);
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const resetView = { start: 1, end: record.length };
    markerDragRef.current = false;
    markerDragPointRef.current = null;
    stopMarkerAutoPan();
    viewRef.current = resetView;
    setView(resetView);
    setDrag(null);
    setTooltip(null);
    onSelectedFeatureChange(null);
    onSelectedBlockChange(null);
  }, [record.accession_id, record.length]);

  useEffect(() => {
    return () => {
      if (markerAutoPanRef.current !== null) {
        window.cancelAnimationFrame(markerAutoPanRef.current);
        markerAutoPanRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    markerPositionRef.current = position;
  }, [position]);

  useEffect(() => {
    viewRef.current = view;
  }, [view]);

  useEffect(() => {
    if (markerDragRef.current) return;
    setView((current) => {
      const nextView = position >= current.start && position <= current.end
        ? current
        : centerViewOnPosition(position, current, record.length);
      viewRef.current = nextView;
      return nextView;
    });
    setTooltip(null);
  }, [position, record.length]);

  const trackRight = svgWidth - 16;
  const trackWidth = trackRight - TRACK_LEFT;

  useEffect(() => {
    const svg = svgRef.current;
    if (!svg) return;

    const handleWheel = (event: globalThis.WheelEvent) => {
      const point = svgPoint(event, svg, svgWidth);
      if (!point.inViewBox || !isTrackWheelArea(point.x, point.y, trackRight)) return;

      event.preventDefault();
      setView((current) => {
        if (event.shiftKey && !event.ctrlKey && !event.metaKey) {
          const ntPerPx = (current.end - current.start) / Math.max(1, trackWidth);
          const panPixels = event.deltaX || event.deltaY;
          const deltaNt = Math.round(panPixels * ntPerPx);
          return clampView({ start: current.start + deltaNt, end: current.end + deltaNt }, record.length);
        }
        const currentWidth = current.end - current.start + 1;
        const nextWidth = clamp(Math.round(currentWidth * (event.deltaY > 0 ? 1.25 : 0.8)), MIN_ZOOM_WINDOW_NT, record.length);
        const focus = xToPosition(point.x, current, trackRight);
        const focusRatio = clamp((point.x - TRACK_LEFT) / trackWidth, 0, 1);
        const nextStart = Math.round(focus - nextWidth * focusRatio);
        return clampView({ start: nextStart, end: nextStart + nextWidth - 1 }, record.length);
      });
    };

    svg.addEventListener("wheel", handleWheel, { passive: false });
    return () => svg.removeEventListener("wheel", handleWheel);
  }, [record.length, svgWidth, trackRight, trackWidth]);

  const markerInView = position >= view.start && position <= view.end;
  const markerX = markerInView ? positionToX(position, view, trackRight) : TRACK_LEFT;
  const minimapHandleX = TRACK_LEFT + ((view.start - 1) / Math.max(1, record.length - 1)) * trackWidth;
  const minimapHandleWidth = Math.max(10, ((view.end - view.start + 1) / record.length) * trackWidth);
  const activeSixFrame = sixFrame ? getSixFrameRecord(sixFrame, record.accession_id) : null;
  const qualifyingOrfCount = activeSixFrame
    ? Object.values(activeSixFrame.frames).reduce((count, frame) => count + frame.orfs.length, 0)
    : null;
  const validPeaks = record.top_peaks.filter(isValidPeak);
  const noPrfCall = validPeaks.length > 0 && !validPeaks.some(isPrfCall);
  const selectedPeakClassProbabilities = classProbabilityValuesAtPosition(probabilityTracks, peak.pos);
  const visibleSixFrame = useMemo(
    () => buildVisibleSixFrame(activeSixFrame, view, trackRight),
    [activeSixFrame, view, trackRight]
  );
  const visibleFeatures = useMemo(
    () => buildVisibleFeatures(features, record.accession_id, view, trackRight),
    [features, record.accession_id, view, trackRight]
  );
  const productContextOptions = useMemo(
    () => productContextOptionsAtPosition(features, record.accession_id, position, record.strand ?? "+"),
    [features, record.accession_id, position, record.strand]
  );
  const productRows = useMemo(
    () => computeFrameshiftProducts(
      sequence,
      position,
      1000,
      features,
      record.accession_id,
      productContextKey,
      record.strand ?? "+"
    ),
    [sequence, position, features, record.accession_id, productContextKey, record.strand]
  );
  const codonZoomActive = view.end - view.start + 1 <= CODON_ZOOM_MAX_NT;
  const inlineCodonRows = useMemo(
    () => codonZoomActive && sequenceState === "ready"
      ? buildCodonFrameRows(sequence, productRows, shift, position, record.strand ?? "+", view)
      : [],
    [codonZoomActive, sequenceState, sequence, productRows, shift, position, record.strand, view]
  );
  const showInlineCodons = inlineCodonRows.length > 0;

  function stopMarkerAutoPan() {
    if (markerAutoPanRef.current !== null) {
      window.cancelAnimationFrame(markerAutoPanRef.current);
      markerAutoPanRef.current = null;
    }
  }

  function startMarkerAutoPan() {
    if (markerAutoPanRef.current !== null) return;

    const tick = () => {
      markerAutoPanRef.current = null;
      const point = markerDragPointRef.current;
      if (!markerDragRef.current || !point || !isMarkerAutoPanPoint(point.x, trackRight)) return;
      updateMarkerFromPoint(point, 0.08);
      if (markerDragRef.current && markerDragPointRef.current && isMarkerAutoPanPoint(markerDragPointRef.current.x, trackRight)) {
        markerAutoPanRef.current = window.requestAnimationFrame(tick);
      }
    };

    markerAutoPanRef.current = window.requestAnimationFrame(tick);
  }

  function updateMarkerFromPoint(point: { x: number; y: number }, panSpeed = 0.45) {
    const currentView = viewRef.current;
    const nextView = viewForMarkerDrag(point.x, currentView, record.length, markerPositionRef.current, trackRight, panSpeed);
    if (nextView.start !== currentView.start || nextView.end !== currentView.end) {
      viewRef.current = nextView;
      setView(nextView);
    }
    const tooltipX = clamp(point.x, TRACK_LEFT, trackRight);
    const nextPosition = snapPositionToCodonStep(xToPosition(tooltipX, nextView, trackRight), peak.pos, record.length);
    if (nextPosition !== markerPositionRef.current) {
      markerPositionRef.current = nextPosition;
      onPositionChange(nextPosition);
    }
    updateTooltip(tooltipX, point.y, nextPosition);
  }

  const startMarkerDrag = (event: PointerEvent<SVGElement>) => {
    event.stopPropagation();
    markerDragRef.current = true;
    markerDragPointRef.current = svgPoint(event, svgRef.current, svgWidth);
    setDrag({ mode: "marker" });
    svgRef.current?.setPointerCapture(event.pointerId);
    if (isMarkerAutoPanPoint(markerDragPointRef.current.x, trackRight)) {
      startMarkerAutoPan();
    }
  };

  const updateMarkerFromPointer = (event: PointerEvent<SVGSVGElement>) => {
    const point = svgPoint(event, svgRef.current, svgWidth);
    markerDragPointRef.current = point;
    updateMarkerFromPoint(point);
    if (isMarkerAutoPanPoint(point.x, trackRight)) {
      startMarkerAutoPan();
    } else {
      stopMarkerAutoPan();
    }
  };

  const updateTooltip = (x: number, y: number, nextPosition: number) => {
    const probability = probabilityTrackTooltipContent(
      probabilityTracks,
      probabilityTrackState,
      x,
      y,
      nextPosition,
      trackRight
    );
    const overlap = markerInView && isSelectedCursorArea(x, y, markerX)
      ? overlapContextTooltipContent(productContextOptions, position, productContextKey)
      : null;
    const product = productTooltipContent(productRows, shift, x, y, nextPosition, view, trackRight);
    const selectedContext = selectedProductContextOption(productContextOptions, productContextKey);
    const feature = selectedContext && isFeatureTrackArea(x, y, trackRight)
      ? selectedContext.feature
      : hitVisibleFeature(visibleFeatures, x, y)
        ?? (isFeatureTrackArea(x, y, trackRight) ? featureAtPosition(features, record.accession_id, nextPosition) : null);
    const tooltipContent = probability
      ?? overlap
      ?? product
      ?? sixFrameTooltipContent(activeSixFrame, x, y, nextPosition, view, trackRight)
      ?? (feature ? featureTooltipContent(feature, nextPosition, sequence) : emptyTooltipContent(nextPosition));
    const nextTooltip = {
      x,
      y,
      pos: nextPosition,
      lines: tooltipContent.lines,
      identity: tooltipContent.identity,
    };
    setTooltip((current) => {
      if (
        current &&
        current.x === nextTooltip.x &&
        current.y === nextTooltip.y &&
        current.pos === nextTooltip.pos &&
        current.identity === nextTooltip.identity
      ) {
        return current;
      }
      return nextTooltip;
    });
  };

  const pinTrackBlock = (content: TooltipContent | null, x: number, y: number, nextPosition: number) => {
    if (!content || (content.kind !== "product" && content.kind !== "six-frame")) return false;
    if (content.shift) onShiftChange(content.shift);
    const title = content.title ?? (content.kind === "product" ? "Frameshift product" : "6-frame ORF");
    onSelectedFeatureChange(null);
    onSelectedBlockChange({
      kind: content.kind,
      title,
      lines: content.lines,
    });
    setTooltip({
      x,
      y,
      pos: nextPosition,
      lines: detailNoticeLines(title),
      identity: `${content.identity}:selected`,
    });
    return true;
  };

  const onSvgPointerMove = (event: PointerEvent<SVGSVGElement>) => {
    const point = svgPoint(event, svgRef.current, svgWidth);
    if (drag?.mode === "marker") {
      updateMarkerFromPointer(event);
      return;
    }
    if (drag?.mode === "pan") {
      const dx = point.x - drag.x;
      const ntPerPx = (drag.view.end - drag.view.start) / trackWidth;
      const deltaNt = Math.round(-dx * ntPerPx);
      setView(clampView({ start: drag.view.start + deltaNt, end: drag.view.end + deltaNt }, record.length));
      return;
    }
    if (drag?.mode === "minimap") {
      setView(viewFromMinimapX(point.x, drag.viewWidth, record.length, trackRight));
      return;
    }
    if (!point.inViewBox || !isCoordinateArea(point.x, point.y, trackRight)) {
      setTooltip(null);
      return;
    }
    updateTooltip(point.x, point.y, clamp(xToPosition(point.x, view, trackRight), 1, record.length));
  };

  return (
    <section className="panel-block">
      <div className="panel-header">
        <h2>Genome Track</h2>
        <div className="track-tools">
          <span className="track-range-pill">
            view {view.start.toLocaleString()}-{view.end.toLocaleString()} / genome {record.length.toLocaleString()} nt
            {showWinningStrand ? ` · winning strand ${record.strand ?? "+"}` : ""}
          </span>
          {sequenceState === "ready" && !showInlineCodons ? (
            <span className="track-codon-hint">Zoom in to reveal aligned DNA / protein</span>
          ) : null}
          <button type="button" onClick={() => setView(zoomView(view, record.length, 0.65, position))}>Zoom in</button>
          <button type="button" onClick={() => setView(zoomView(view, record.length, 1.45, position))}>Zoom out</button>
          <button type="button" onClick={() => setView({ start: 1, end: record.length })}>Reset view</button>
        </div>
      </div>
      {annotationMessage ? <p className="annotation-note">{annotationMessage}</p> : null}
      {noPrfCall ? (
        <div className="prediction-result-note no-prf-result" role="status">
          <strong>No PRF predicted for this sequence.</strong>
          <span>
            PRForm completed successfully; all {validPeaks.length} ranked candidate {validPeaks.length === 1 ? "position was" : "positions were"} classified as type 0 (no frameshift).
          </span>
          {selectedPeakClassProbabilities ? (
            <ClassProbabilitySummary
              values={selectedPeakClassProbabilities}
              label={`Selected rank #${peak.rank} at nt ${peak.pos.toLocaleString()} (pip class probabilities)`}
            />
          ) : probabilityTrackState === "loading" ? (
            <span>Loading the pip class probabilities for the selected candidate…</span>
          ) : null}
          {qualifyingOrfCount === 0 ? (
            <span>
              {record.length < MIN_SIX_FRAME_ORF_NT
                ? `This ${record.length.toLocaleString()} nt sequence is shorter than the ${MIN_SIX_FRAME_ORF_NT} nt ORF display minimum.`
                : `No qualifying ORF of at least ${MIN_SIX_FRAME_ORF_NT} nt was found.`}
              {" DNA/RNA/protein translations and stop codons remain available below."}
            </span>
          ) : null}
        </div>
      ) : null}
      <p className="peak-tabs-label">
        {noPrfCall ? "Ranked candidate positions (all classified no PRF)" : "Ranked candidate positions"}
      </p>
      <div className="peak-tabs">
        {record.top_peaks.map((nextPeak, index) => (
          <button
            key={nextPeak.rank}
            type="button"
            className={nextPeak.rank === peak.rank ? "peak-tab active" : "peak-tab"}
            onClick={() => onPeakChange(index)}
          >
            <span className="peak-rank">#{nextPeak.rank}</span>
            <span className="peak-main">pos {nextPeak.pos.toLocaleString()}</span>
            <span className="peak-meta">{peakPredictionSummary(nextPeak)}</span>
          </button>
        ))}
      </div>
      <svg
        ref={svgRef}
        className="track-svg browser-track"
        viewBox={`0 0 ${svgWidth} ${SVG_HEIGHT}`}
        preserveAspectRatio="none"
        role="img"
        aria-label={showInlineCodons
          ? "Genome annotations, frameshift products with embedded DNA and protein codons, per-nucleotide PRF probabilities, and six-frame ORF tracks"
          : "Genome annotations, frameshift products, per-nucleotide PRF probabilities, and six-frame ORF tracks"}
        onPointerDown={(event) => {
          const point = svgPoint(event, svgRef.current, svgWidth);
          if (point.inViewBox && isMinimapArea(point.x, point.y, trackRight)) {
            const viewWidth = view.end - view.start + 1;
            setDrag({ mode: "minimap", viewWidth });
            setView(viewFromMinimapX(point.x, viewWidth, record.length, trackRight));
            setTooltip(null);
            event.currentTarget.setPointerCapture(event.pointerId);
            return;
          }
          if (!point.inViewBox || !isCoordinateArea(point.x, point.y, trackRight)) {
            return;
          }
          const nextPosition = clamp(xToPosition(point.x, view, trackRight), 1, record.length);
          const productHit = productTooltipContent(productRows, shift, point.x, point.y, nextPosition, view, trackRight);
          if (pinTrackBlock(productHit, point.x, point.y, nextPosition)) {
            return;
          }
          const sixFrameHit = sixFrameTooltipContent(activeSixFrame, point.x, point.y, nextPosition, view, trackRight);
          if (pinTrackBlock(sixFrameHit, point.x, point.y, nextPosition)) {
            return;
          }
          const hitFeature = hitVisibleFeature(visibleFeatures, point.x, point.y);
          if (hitFeature) {
            const contextChoice = clickedOverlapContextChoice(productContextOptions, hitFeature);
            if (contextChoice) {
              onProductContextChange(contextChoice.key);
              onSelectedBlockChange(null);
              onSelectedFeatureChange(null);
              const content = selectedOverlapContextTooltipContent(contextChoice, position);
              setTooltip({
                x: point.x,
                y: point.y,
                pos: position,
                lines: content.lines,
                identity: content.identity,
              });
              return;
            }
            onSelectedBlockChange(null);
            onSelectedFeatureChange({ feature: hitFeature, position: nextPosition });
            const title = featureTrackName(hitFeature);
            setTooltip({
              x: point.x,
              y: point.y,
              pos: nextPosition,
              lines: detailNoticeLines(title),
              identity: `feature:${featureIdentity(hitFeature)}:selected`,
            });
            return;
          }
          setDrag({ mode: "pan", x: point.x, view });
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={onSvgPointerMove}
        onPointerUp={(event) => {
          markerDragRef.current = false;
          markerDragPointRef.current = null;
          stopMarkerAutoPan();
          setDrag(null);
          if (event.currentTarget.hasPointerCapture(event.pointerId)) {
            event.currentTarget.releasePointerCapture(event.pointerId);
          }
        }}
        onPointerCancel={() => {
          markerDragRef.current = false;
          markerDragPointRef.current = null;
          stopMarkerAutoPan();
          setDrag(null);
        }}
        onPointerLeave={() => {
          if (!drag) setTooltip(null);
        }}
      >
        {showInlineCodons ? (
          <desc>
            Each zoomed codon cell shows its DNA triplet above the translated amino acid inside the 0, -1, and +1 frameshift rows.
          </desc>
        ) : null}
        <rect x="0" y="0" width={svgWidth} height={SVG_HEIGHT} className="track-bg" />
        <g className="track-regions" aria-hidden="true">
          <rect x={REGION_LEFT} y={FEATURE_REGION_Y} width={svgWidth - REGION_LEFT - REGION_RIGHT_PADDING} height={FEATURE_REGION_HEIGHT} rx="10" className="track-region features-region" />
          <rect x={REGION_LEFT} y={PRODUCTS_REGION_Y} width={svgWidth - REGION_LEFT - REGION_RIGHT_PADDING} height={PRODUCTS_REGION_HEIGHT} rx="10" className="track-region products-region" />
          <rect x={REGION_LEFT} y={PROBABILITY_REGION_Y} width={svgWidth - REGION_LEFT - REGION_RIGHT_PADDING} height={PROBABILITY_REGION_HEIGHT} rx="10" className="track-region probability-region" />
          <rect x={REGION_LEFT} y={FRAMES_REGION_Y} width={svgWidth - REGION_LEFT - REGION_RIGHT_PADDING} height={FRAMES_REGION_HEIGHT} rx="10" className="track-region frames-region" />
          <rect
            x={REGION_LEFT}
            y={MINIMAP_REGION_Y}
            width={svgWidth - REGION_LEFT - REGION_RIGHT_PADDING}
            height={MINIMAP_REGION_HEIGHT}
            rx="8"
            className="track-region minimap-region"
          />
        </g>
        <FeatureRows
          features={visibleFeatures}
          message={featureMessage}
          trackRight={trackRight}
        />
        <ProductRows
          products={productRows}
          selectedShift={shift}
          view={view}
          trackRight={trackRight}
          showCodons={showInlineCodons}
        />
        {showInlineCodons ? (
          <ZoomedCodonTrack
            rows={inlineCodonRows}
            view={view}
            trackRight={trackRight}
            productsReady={productRows.ready}
          />
        ) : null}

        <ProbabilityTrack
          tracks={probabilityTracks}
          state={probabilityTrackState}
          view={view}
          trackRight={trackRight}
        />

        {record.top_peaks.map((nextPeak, index) => {
          if (nextPeak.pos < view.start || nextPeak.pos > view.end) return null;
          const x = positionToX(nextPeak.pos, view, trackRight);
          return (
            <g key={nextPeak.rank} className={nextPeak.rank === peak.rank ? "peak selected-peak" : "peak"} onClick={() => onPeakChange(index)}>
              <title>{peakSourceLabel(nextPeak)} {nextPeak.rank}: click to select</title>
              <line x1={x} y1={FEATURE_PEAK_TOP} x2={x} y2={FEATURE_PEAK_BOTTOM} className="peak-hit" />
              <line x1={x} y1={FEATURE_PEAK_TOP} x2={x} y2={FEATURE_PEAK_BOTTOM} />
              <circle cx={x} cy="26" r={nextPeak.rank === peak.rank ? 6 : 4} />
            </g>
          );
        })}

        {markerInView ? (
          <g className="selected-position-cursor">
            <title>Selected position: drag left or right</title>
            <line
              x1={markerX}
              y1="18"
              x2={markerX}
              y2={MINIMAP_HANDLE_Y}
              className="marker-line"
            />
            <circle cx={markerX} cy="18" r="13" className="marker-halo draggable" onPointerDown={startMarkerDrag} />
            <circle
              cx={markerX}
              cy="18"
              r="9"
              className="marker-dot draggable"
              onPointerDown={startMarkerDrag}
            />
            <line x1={markerX - 4} y1="18" x2={markerX + 4} y2="18" className="marker-grip" />
          </g>
        ) : null}

        <g className="six-frame-track">
          <g className="track-label-badge track-section-badge" aria-hidden="true">
            <rect x="78" y={FRAME_BADGE_Y} width="174" height="26" rx="7" />
            <text x="92" y={FRAME_BADGE_TEXT_Y}>6-frame ORFs and stops</text>
          </g>
          <g className="track-legend" aria-hidden="true" transform={`translate(${svgWidth - 364} ${FRAME_LEGEND_Y})`}>
            <rect x="0" y="0" width="324" height="22" rx="7" />
            {FRAME_ORDER.map((frame, legendIndex) => (
              <g key={`legend-${frame}`} transform={`translate(${12 + legendIndex * 40} 0)`}>
                <rect x="0" y="7" width="13" height="8" rx="2" className={`legend-frame orf-frame ${FRAME_ORF_CLASS[frame]}`} />
                <text x="18" y="15">{frame}</text>
              </g>
            ))}
            <line x1="258" y1="5" x2="258" y2="17" className="legend-stop" />
            <text x="270" y="15">stop</text>
          </g>
          {FRAME_ORDER.map((frame, index) => {
            const y = FRAME_FIRST_ROW_Y + index * FRAME_ROW_GAP;
            const frameData = visibleSixFrame[frame];
            return (
              <g key={frame}>
                <text x={ROW_LABEL_X} y={y + 5} textAnchor="middle" className="frame-row-label">{frame}</text>
                <line x1={TRACK_LEFT} y1={y} x2={trackRight} y2={y} className="frame-axis" />
                {frameData.orfs.map((orf, orfIndex) => (
                  <rect
                    key={`${frame}-orf-${orfIndex}`}
                    x={orf.x}
                    y={y - 8}
                    width={orf.width}
                    height="16"
                    rx="3"
                    className={`orf-frame genome-orf-block ${FRAME_ORF_CLASS[frame] ?? ""}`}
                  />
                ))}
                {frameData.stops.map((x, stopIndex) => (
                  <line key={`${frame}-stop-${stopIndex}`} x1={x} y1={y - 11} x2={x} y2={y + 11} className="stop-tick" />
                ))}
              </g>
            );
          })}
        </g>

        <g className="minimap">
          <line x1={TRACK_LEFT} y1={MINIMAP_AXIS_Y} x2={trackRight} y2={MINIMAP_AXIS_Y} className="minimap-axis" />
          <rect
            x={minimapHandleX}
            y={MINIMAP_HANDLE_Y}
            width={minimapHandleWidth}
            height={MINIMAP_HANDLE_HEIGHT}
            rx="3"
          />
        </g>

        {tooltip ? <TrackTooltip tooltip={tooltip} svgWidth={svgWidth} /> : null}
      </svg>
    </section>
  );
}

function ClassProbabilitySummary({
  values,
  label,
}: {
  values: ClassProbabilityValues;
  label?: string;
}) {
  return (
    <div className="class-probability-summary">
      {label ? <p>{label}</p> : null}
      <dl>
        <div>
          <dt>P(0)</dt>
          <dd>{formatPercent(values.noPrf)}</dd>
          <span>no PRF</span>
        </div>
        <div>
          <dt>P(−1)</dt>
          <dd>{formatPercent(values.minus1)}</dd>
          <span>−1 PRF</span>
        </div>
        <div>
          <dt>P(+1)</dt>
          <dd>{formatPercent(values.plus1)}</dd>
          <span>+1 PRF</span>
        </div>
        <div>
          <dt>P(any PRF)</dt>
          <dd>{formatPercent(values.anyPrf)}</dd>
          <span>P(−1) + P(+1)</span>
        </div>
      </dl>
    </div>
  );
}

function ProbabilityTrack({
  tracks,
  state,
  view,
  trackRight,
}: {
  tracks: TrackBundle | null;
  state: ProbabilityTrackState;
  view: ViewWindow;
  trackRight: number;
}) {
  const visibleStart0 = tracks ? clamp(view.start - 1, 0, tracks.length) : 0;
  const visibleEnd0 = tracks ? clamp(view.end, visibleStart0, tracks.length) : 0;
  const maxBars = Math.min(1400, Math.max(360, Math.round(trackRight - TRACK_LEFT)));
  const series = tracks ? [
    {
      key: "minus1",
      label: "P(-1 PRF)",
      points: downsampleWindow(tracks.minus1, visibleStart0, visibleEnd0, maxBars),
      laneTop: PROBABILITY_PLOT_TOP,
      baseline: PROBABILITY_MINUS_BASELINE,
      className: "probability-line-minus",
      labelClassName: "probability-label-minus",
    },
    {
      key: "plus1",
      label: "P(+1 PRF)",
      points: downsampleWindow(tracks.plus1, visibleStart0, visibleEnd0, maxBars),
      laneTop: PROBABILITY_PLUS_TOP,
      baseline: PROBABILITY_PLUS_BASELINE,
      className: "probability-line-plus",
      labelClassName: "probability-label-plus",
    },
  ] : [];
  const message = state === "loading"
    ? "Loading per-nucleotide probability values…"
    : "Per-nucleotide probability values are unavailable for this record.";

  return (
    <g className="probability-track">
      <g className="track-label-badge probability-section-badge" aria-hidden="true">
        <rect x="78" y={PROBABILITY_BADGE_Y} width="204" height="26" rx="7" />
        <text x="92" y={PROBABILITY_BADGE_TEXT_Y}>PRF probability per nucleotide</text>
      </g>
      {tracks ? (
        <g className="probability-bar-tracks">
          {series.map((nextSeries) => (
            <g key={nextSeries.key}>
              <rect
                x={TRACK_LEFT}
                y={nextSeries.laneTop}
                width={trackRight - TRACK_LEFT}
                height={PROBABILITY_LANE_HEIGHT}
                className="probability-track-lane-bg"
              />
              <line
                x1={TRACK_LEFT}
                y1={nextSeries.laneTop + PROBABILITY_LANE_HEIGHT / 2}
                x2={trackRight}
                y2={nextSeries.laneTop + PROBABILITY_LANE_HEIGHT / 2}
                className="probability-track-grid"
              />
              <line
                x1={TRACK_LEFT}
                y1={nextSeries.baseline}
                x2={trackRight}
                y2={nextSeries.baseline}
                className="probability-track-axis"
              />
              <text
                x={ROW_LABEL_X}
                y={nextSeries.laneTop + PROBABILITY_LANE_HEIGHT / 2 + 4}
                textAnchor="middle"
                className={`probability-track-row-label ${nextSeries.labelClassName}`}
              >
                {nextSeries.label}
              </text>
              <path
                d={probabilityBarsPath(
                  nextSeries.points,
                  view,
                  nextSeries.baseline,
                  PROBABILITY_LANE_HEIGHT,
                  trackRight
                )}
                className={`probability-track-bars ${nextSeries.className}`}
                strokeWidth={probabilityBarStrokeWidth(nextSeries.points.length, trackRight)}
              >
                <title>{nextSeries.label}</title>
              </path>
            </g>
          ))}
        </g>
      ) : (
        <text x={TRACK_LEFT} y={PROBABILITY_REGION_Y + 91} className="probability-track-message">{message}</text>
      )}
    </g>
  );
}

function RecordDetailsModal({
  record,
  showWinningStrand,
  onClose,
}: {
  record: RecordResult;
  showWinningStrand: boolean;
  onClose: () => void;
}) {
  const [tracks, setTracks] = useState<TrackBundle | null>(null);
  const [tracksLoading, setTracksLoading] = useState(false);
  const [tracksError, setTracksError] = useState<string | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [onClose]);

  useEffect(() => {
    let cancelled = false;
    setTracks(null);
    setTracksError(null);
    setTracksLoading(true);
    fetchProbabilityTracks(record.tracks_url, record.length)
      .catch((caught) => {
        if (!cancelled) setTracksError(caught instanceof Error ? caught.message : "Could not load probability tracks.");
      })
      .then((bundle) => {
        if (!cancelled && bundle) setTracks(bundle);
      })
      .finally(() => {
        if (!cancelled) setTracksLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [record.tracks_url, record.length]);

  const tracksMessage = tracksLoading
    ? "Loading per-nucleotide probability outputs..."
    : tracksError ?? "Per-nucleotide probability outputs unavailable.";
  const validPeaks = record.top_peaks.filter(isValidPeak);
  const noPrfCall = validPeaks.length > 0 && !validPeaks.some(isPrfCall);

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <section
        className="record-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="record-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="record-modal-header">
          <div>
            <p className="eyebrow">Record Details</p>
            <h2 id="record-modal-title">{record.accession_id}</h2>
          </div>
          <button type="button" onClick={onClose}>Close</button>
        </div>

        <div className="record-detail-grid">
          <div>
            <span>Length</span>
            <strong>{record.length.toLocaleString()} nt</strong>
          </div>
          <div>
            <span>Highest P(any PRF)</span>
            <strong>{formatProbabilityDetail(record.sequence_prob)}</strong>
          </div>
          {showWinningStrand ? (
            <div>
              <span>Winning Strand</span>
              <strong>{record.strand ?? "+"}</strong>
            </div>
          ) : null}
        </div>

        {noPrfCall ? (
          <div className="prediction-result-note no-prf-result compact-result-note">
            <strong>No PRF predicted.</strong>
            <span>Every ranked candidate position was classified as type 0; the probability tracks are still available below.</span>
          </div>
        ) : null}

        <h3>{noPrfCall ? "Ranked Candidate Positions" : "Top Predictions"}</h3>
        <table className="record-detail-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Position</th>
              <th>Final Call</th>
              <th>P(0)</th>
              <th>P(−1)</th>
              <th>P(+1)</th>
              <th>P(any PRF)</th>
            </tr>
          </thead>
          <tbody>
            {record.top_peaks.length > 0 ? record.top_peaks.map((peak) => {
              const probabilities = classProbabilityValuesAtPosition(tracks, peak.pos);
              return (
                <tr key={`${peak.rank}-${peak.pos}-${peak.type}`}>
                  <td>{peak.rank}</td>
                  <td>{peak.pos.toLocaleString()}</td>
                  <td>{peak.type === 0 ? "0 / No PRF" : labelType(peak.type)}</td>
                  <td>{formatProbabilityDetail(probabilities?.noPrf ?? peak.no_PRF_prob ?? null)}</td>
                  <td>{formatProbabilityDetail(probabilities?.minus1 ?? peak.minus1_PRF_prob ?? null)}</td>
                  <td>{formatProbabilityDetail(probabilities?.plus1 ?? peak.plus1_PRF_prob ?? null)}</td>
                  <td>{formatProbabilityDetail(probabilities?.anyPrf ?? peak.prob)}</td>
                </tr>
              );
            }) : (
              <tr>
                <td colSpan={7}>No predicted sites were returned.</td>
              </tr>
            )}
          </tbody>
        </table>

        <div className="record-probability-panel">
          <h3>Per-Nucleotide Probability Outputs</h3>
          <p className="record-probability-note">
            The model returns arrays of length {record.length.toLocaleString()}: one probability value for each nucleotide position.
          </p>
          {tracks ? (
            <ProbabilityLinePlot tracks={tracks} peaks={record.top_peaks} />
          ) : (
            <div className="record-probability-empty">{tracksMessage}</div>
          )}
        </div>
      </section>
    </div>
  );
}

function ProbabilityLinePlot({ tracks, peaks }: { tracks: TrackBundle; peaks: Peak[] }) {
  const fullPlotWidth = probabilityTrackPlotWidth(tracks.length);
  const zoomWindow = probabilityZoomWindow(tracks.length, peaks[0]?.pos ?? 1);
  const zoomPlotWidth = 1040;
  const height = 330;
  const plotLeft = 58;
  const plotRight = 24;
  const plotTop = 18;
  const plotBottom = 46;
  const fullWidth = plotLeft + fullPlotWidth + plotRight;
  const zoomWidth = plotLeft + zoomPlotWidth + plotRight;
  const plotHeight = height - plotTop - plotBottom;
  const series = [
    { key: "minus1", label: "P(-1 PRF)", values: tracks.minus1, className: "probability-line-minus" },
    { key: "plus1", label: "P(+1 PRF)", values: tracks.plus1, className: "probability-line-plus" },
  ];
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const positionTicks = probabilityPositionTicks(tracks.length);
  const maxLinePoints = Math.min(tracks.length, 50000);
  const xForFullIndex = (index0: number) => plotLeft + (index0 / Math.max(1, tracks.length - 1)) * fullPlotWidth;
  const xForZoomIndex = (index0: number) => plotLeft + ((index0 - zoomWindow.start0) / Math.max(1, zoomWindow.end0 - zoomWindow.start0 - 1)) * zoomPlotWidth;
  const yForValue = (value: number) => plotTop + plotHeight - safeProbability(value) * plotHeight;
  const visiblePeaks = peaks
    .map((peak) => ({ peak, index0: clamp(peak.pos - 1, 0, tracks.length - 1) }))
    .slice(0, 10);
  const zoomPeaks = visiblePeaks.filter(({ index0 }) => index0 >= zoomWindow.start0 && index0 < zoomWindow.end0);
  const zoomPositionTicks = [zoomWindow.start0 + 1, zoomWindow.end0];
  const renderLegend = () => (
    <div className="probability-chart-legend">
      {series.map((nextSeries) => (
        <span key={nextSeries.key}>
          <i className={nextSeries.className} aria-hidden="true" />
          {nextSeries.label}
        </span>
      ))}
    </div>
  );

  return (
    <>
      <div className="probability-chart-shell probability-track-shell">
        <div className="probability-chart-copy">
          <strong>Scrollable probability track</strong>
          <span>
            Scroll left/right to inspect the full record. The x-axis is absolute nucleotide position; the two tracks show P(-1 PRF) and P(+1 PRF) at every nucleotide.
          </span>
        </div>
        {renderLegend()}
        <div className="probability-track-viewport" tabIndex={0} aria-label="Scrollable per-nucleotide probability track">
          <svg
            className="probability-line-chart probability-track-chart"
            viewBox={`0 0 ${fullWidth} ${height}`}
            role="img"
            aria-label="Per-nucleotide probability track"
            style={{ width: `${fullWidth}px` }}
          >
            <rect x={plotLeft} y={plotTop} width={fullPlotWidth} height={plotHeight} className="probability-plot-bg" />
            {ticks.map((tick) => {
              const y = yForValue(tick);
              return (
                <g key={tick}>
                  <line x1={plotLeft} y1={y} x2={fullWidth - plotRight} y2={y} className="probability-grid-line" />
                  <text x={plotLeft - 10} y={y + 4} textAnchor="end" className="probability-axis-label">
                    {Math.round(tick * 100)}%
                  </text>
                </g>
              );
            })}
            {positionTicks.map((position1) => {
              const x = xForFullIndex(position1 - 1);
              return (
                <g key={position1}>
                  <line x1={x} y1={plotTop} x2={x} y2={plotTop + plotHeight} className="probability-position-grid" />
                  <text x={x} y={height - 12} textAnchor="middle" className="probability-axis-label">
                    {position1.toLocaleString()}
                  </text>
                </g>
              );
            })}
            <line x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotTop + plotHeight} className="probability-axis" />
            <line x1={plotLeft} y1={plotTop + plotHeight} x2={fullWidth - plotRight} y2={plotTop + plotHeight} className="probability-axis" />
            <text x={plotLeft + fullPlotWidth / 2} y={height - 28} textAnchor="middle" className="probability-axis-label">
              absolute nucleotide position
            </text>
            <text
              x={18}
              y={plotTop + plotHeight / 2}
              textAnchor="middle"
              className="probability-axis-label"
              transform={`rotate(-90 18 ${plotTop + plotHeight / 2})`}
            >
              probability
            </text>
            {series.map((nextSeries) => (
              <path
                key={nextSeries.key}
                d={probabilityLinePath(nextSeries.values, plotLeft, plotTop, fullPlotWidth, plotHeight, 0, tracks.length, maxLinePoints)}
                className={`probability-line ${nextSeries.className}`}
              >
                <title>{nextSeries.label}</title>
              </path>
            ))}
            {visiblePeaks.map(({ peak, index0 }) => {
              const x = xForFullIndex(index0);
              const value = probabilityAtPeak(tracks, peak);
              const y = value === null ? plotTop + 12 : yForValue(value);
              const labelX = clamp(x + 7, plotLeft + 4, fullWidth - plotRight - 20);
              const labelY = clamp(y - 8 - ((peak.rank - 1) % 3) * 12, plotTop + 12, plotTop + plotHeight - 4);
              return (
                <g key={`${peak.rank}-${peak.pos}-${peak.type}`} className="probability-peak-marker">
                  <title>
                    Rank {peak.rank}, pos {peak.pos.toLocaleString()}, {peakPredictionSummary(peak)}
                  </title>
                  <line x1={x} y1={plotTop} x2={x} y2={plotTop + plotHeight} />
                  {value === null ? null : <circle cx={x} cy={y} r="4" />}
                  <text x={labelX} y={labelY}>#{peak.rank}</text>
                </g>
              );
            })}
          </svg>
        </div>
        <div className="probability-track-scroll-hint">
          Horizontal scroll track: drag the scrollbar or use Shift + mouse wheel to move along the record.
        </div>
        {visiblePeaks.length > 0 ? (
          <div className="probability-peak-list" aria-label="Top prediction markers visible in this track">
            {visiblePeaks.map(({ peak }) => (
              <span key={`${peak.rank}-${peak.pos}-${peak.type}-summary`}>
                <strong>#{peak.rank}</strong>
                pos {peak.pos.toLocaleString()}, {peakPredictionSummary(peak)}
              </span>
            ))}
          </div>
        ) : null}
      </div>

      <div className="probability-chart-shell">
        <div className="probability-chart-copy">
          <strong>Zoom around top prediction cluster</strong>
          <span>
            Absolute positions {zoomWindow.start0 + 1}-{zoomWindow.end0}, centered on rank 1 at pos {peaks[0]?.pos.toLocaleString() ?? "1"}. The bottom is 0% probability and the top is 100%.
          </span>
        </div>
        {renderLegend()}
        <svg
          className="probability-line-chart"
          viewBox={`0 0 ${zoomWidth} ${height}`}
          role="img"
          aria-label="Zoomed per-nucleotide probability plot around top prediction cluster"
        >
          <rect x={plotLeft} y={plotTop} width={zoomPlotWidth} height={plotHeight} className="probability-plot-bg" />
          {ticks.map((tick) => {
            const y = yForValue(tick);
            return (
              <g key={tick}>
                <line x1={plotLeft} y1={y} x2={zoomWidth - plotRight} y2={y} className="probability-grid-line" />
                <text x={plotLeft - 10} y={y + 4} textAnchor="end" className="probability-axis-label">
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          })}
          {zoomPositionTicks.map((position1) => {
            const x = xForZoomIndex(position1 - 1);
            return (
              <g key={position1}>
                <line x1={x} y1={plotTop} x2={x} y2={plotTop + plotHeight} className="probability-position-grid" />
                <text x={x} y={height - 12} textAnchor="middle" className="probability-axis-label">
                  {position1.toLocaleString()}
                </text>
              </g>
            );
          })}
          <line x1={plotLeft} y1={plotTop} x2={plotLeft} y2={plotTop + plotHeight} className="probability-axis" />
          <line x1={plotLeft} y1={plotTop + plotHeight} x2={zoomWidth - plotRight} y2={plotTop + plotHeight} className="probability-axis" />
          <text x={plotLeft + zoomPlotWidth / 2} y={height - 28} textAnchor="middle" className="probability-axis-label">
            absolute nucleotide position
          </text>
          <text
            x={18}
            y={plotTop + plotHeight / 2}
            textAnchor="middle"
            className="probability-axis-label"
            transform={`rotate(-90 18 ${plotTop + plotHeight / 2})`}
          >
            probability
          </text>
          {series.map((nextSeries) => (
            <path
              key={nextSeries.key}
              d={probabilityLinePath(
                nextSeries.values,
                plotLeft,
                plotTop,
                zoomPlotWidth,
                plotHeight,
                zoomWindow.start0,
                zoomWindow.end0,
                Math.min(zoomWindow.end0 - zoomWindow.start0, 1600)
              )}
              className={`probability-line ${nextSeries.className}`}
            >
              <title>{nextSeries.label}</title>
            </path>
          ))}
          {zoomPeaks.map(({ peak, index0 }) => {
            const x = xForZoomIndex(index0);
            const value = probabilityAtPeak(tracks, peak);
            const y = value === null ? plotTop + 12 : yForValue(value);
            const labelX = clamp(x + 7, plotLeft + 4, zoomWidth - plotRight - 20);
            const labelY = clamp(y - 8 - ((peak.rank - 1) % 3) * 12, plotTop + 12, plotTop + plotHeight - 4);
            return (
              <g key={`${peak.rank}-${peak.pos}-${peak.type}-zoom`} className="probability-peak-marker">
                <title>
                  Rank {peak.rank}, pos {peak.pos.toLocaleString()}, {peakPredictionSummary(peak)}
                </title>
                <line x1={x} y1={plotTop} x2={x} y2={plotTop + plotHeight} />
                {value === null ? null : <circle cx={x} cy={y} r="4" />}
                <text x={labelX} y={labelY}>#{peak.rank}</text>
              </g>
            );
          })}
        </svg>
      </div>
    </>
  );
}

function probabilityTrackPlotWidth(length: number) {
  return clamp(Math.round(length * 0.35), 1040, 18000);
}

function probabilityZoomWindow(length: number, anchorPosition1: number) {
  const windowSize = Math.min(501, Math.max(1, length));
  const anchor0 = clamp(anchorPosition1 - 1, 0, Math.max(0, length - 1));
  const start0 = clamp(anchor0 - Math.floor(windowSize / 2), 0, Math.max(0, length - windowSize));
  return {
    start0,
    end0: start0 + windowSize,
  };
}

function probabilityPositionTicks(length: number) {
  const step = niceProbabilityTickStep(Math.max(1, length / 18));
  const ticks = [1];
  for (let position = step <= 1 ? 2 : step; position < length; position += step) {
    ticks.push(position);
  }
  if (ticks[ticks.length - 1] !== length) ticks.push(length);
  return ticks;
}

function niceProbabilityTickStep(rawStep: number) {
  const power = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const fraction = rawStep / power;
  const niceFraction = fraction <= 1 ? 1 : fraction <= 2 ? 2 : fraction <= 5 ? 5 : 10;
  return Math.max(1, niceFraction * power);
}

function TrackTooltip({ tooltip, svgWidth }: { tooltip: TrackTooltipState; svgWidth: number }) {
  const lines = tooltipLines(tooltip);
  const dimensions = tooltipDimensions(lines, svgWidth);

  return (
    <g
      className="track-tooltip"
      transform={tooltipTransform(tooltip.x, tooltip.y, dimensions.width, dimensions.height, svgWidth)}
    >
      <rect x="0" y="0" width={dimensions.width} height={dimensions.height} rx="5" />
      {lines.map((line, index) => (
        <text
          key={`${line}-${index}`}
          x={TOOLTIP_PADDING_X}
          y={TOOLTIP_PADDING_Y + 8 + index * TOOLTIP_LINE_HEIGHT}
        >
          {line}
        </text>
      ))}
    </g>
  );
}

function ProteinInspector({
  selection,
  sequence,
  onClose,
}: {
  selection: FeatureSelection | null;
  sequence: string;
  onClose: () => void;
}) {
  if (!selection) return null;

  const { feature } = selection;
  const ntSequence = featureSequence(feature, sequence);
  const aaSequence = ntSequence ? translate(ntSequence, false) : "";

  return (
    <aside className="protein-inspector" aria-label="Selected protein feature">
      <div className="protein-inspector-header">
        <div>
          <p className="eyebrow">Selected Protein</p>
          <h3>{featureTrackName(feature)}</h3>
          <p className="protein-inspector-subtitle">
            {feature.type}, {feature.strand} strand, frame {featureReadingFrameLabel(feature)}
          </p>
        </div>
        <button type="button" onClick={onClose}>Close</button>
      </div>
      <div className="protein-sequence-grid">
        <SequenceBox
          heading="Nucleotide Sequence"
          value={ntSequence}
          fallback="Sequence unavailable."
          copyLabel="Copy nucleotide sequence"
        />
        <SequenceBox
          heading="Protein Sequence"
          value={aaSequence}
          fallback="Translation unavailable."
          copyLabel="Copy protein sequence"
        />
      </div>
    </aside>
  );
}

function SequenceBox({
  heading,
  value,
  fallback,
  className = "",
  copyLabel,
  showCopyButton = true,
  children,
}: {
  heading?: string;
  value: string;
  fallback: string;
  className?: string;
  copyLabel?: string;
  showCopyButton?: boolean;
  children?: ReactNode;
}) {
  const hasHeadingRow = Boolean(heading || (showCopyButton && copyLabel));

  return (
    <div className="sequence-box">
      {hasHeadingRow ? (
        <div className="sequence-box-heading">
          {heading ? <div className="sequence-heading">{heading}</div> : <span aria-hidden="true" />}
          {showCopyButton && copyLabel ? <CopyIconButton value={value} label={copyLabel} /> : null}
        </div>
      ) : null}
      <div className="sequence-box-body">
        {children ?? (
          <code className={`sequence-code ${className}`.trim()}>
            {value || fallback}
          </code>
        )}
      </div>
    </div>
  );
}

function CopyIconButton({ value, label }: { value: string; label: string }) {
  const [copied, setCopied] = useState(false);
  const copiedTimerRef = useRef<number | null>(null);
  const disabled = value.length === 0;

  useEffect(() => {
    return () => {
      if (copiedTimerRef.current) window.clearTimeout(copiedTimerRef.current);
    };
  }, []);

  const copy = () => {
    if (!value) return;
    copyTextToClipboard(value).catch(() => undefined);
    if (copiedTimerRef.current) window.clearTimeout(copiedTimerRef.current);
    setCopied(true);
    copiedTimerRef.current = window.setTimeout(() => setCopied(false), 1200);
  };

  return (
    <button
      type="button"
      className={copied ? "sequence-copy-button action-confirmed" : "sequence-copy-button"}
      onClick={copy}
      disabled={disabled}
      aria-label={copied ? "Copied" : label}
      title={copied ? "Copied" : label}
    >
      <CopyIcon />
    </button>
  );
}

function CopyIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      <rect x="7" y="5" width="9" height="11" rx="1.5" />
      <path d="M4 12.5V3.5C4 2.7 4.7 2 5.5 2H12.5" />
    </svg>
  );
}

function TrackBlockInspector({
  selection,
  onClose,
}: {
  selection: TrackBlockSelection | null;
  onClose: () => void;
}) {
  if (!selection) return null;

  return (
    <aside className="protein-inspector track-block-inspector" aria-label={`Selected ${selection.kind} block`}>
      <div className="protein-inspector-header">
        <div>
          <p className="eyebrow">Selected Block</p>
        </div>
        <button type="button" onClick={onClose}>Close</button>
      </div>
      <ul className="track-block-lines">
        {selection.lines.map((line, index) => (
          <li key={`${line}-${index}`}>{line}</li>
        ))}
      </ul>
    </aside>
  );
}

function FeatureRows({
  features,
  message,
  trackRight,
}: {
  features: VisibleAnnotationFeature[];
  message: string | null;
  trackRight: number;
}) {
  const rows: Array<{ row: VisibleAnnotationFeature["row"]; label: string; y: number }> = [
    { row: "+", label: "+ strand", y: FEATURE_PLUS_AXIS_Y },
    { row: "-", label: "- strand", y: FEATURE_MINUS_AXIS_Y },
  ];
  const spacedFeatures = layoutFeatureLabels(features, trackRight);
  const drawFeatures = [...spacedFeatures].sort((a, b) => (
    featureRowRank(a) - featureRowRank(b)
    || featureLengthNt(b) - featureLengthNt(a)
    || featureDisplayStart(a) - featureDisplayStart(b)
    || featureDisplayEnd(a) - featureDisplayEnd(b)
  ));

  return (
    <g className="feature-track">
      {rows.map((row) => (
        <g key={row.row}>
          <text x={ROW_LABEL_X} y={row.y + 5} textAnchor="middle" className="feature-row-label">{row.label}</text>
          <line x1={TRACK_LEFT} y1={row.y} x2={trackRight} y2={row.y} className="feature-axis" />
        </g>
      ))}
      {message ? (
        <text x={TRACK_LEFT + 8} y="54" className="feature-message">{message}</text>
      ) : null}
      {drawFeatures.map((feature, index) => (
        <FeatureGlyph key={`${feature.seqid}-${feature.start}-${feature.end}-${feature.type}-${index}`} feature={feature} />
      ))}
      {drawFeatures.map((feature, index) => (
        <FeatureLabel key={`${feature.seqid}-${feature.start}-${feature.end}-${feature.type}-label-${index}`} feature={feature} />
      ))}
    </g>
  );
}

function FeatureGlyph({ feature }: { feature: VisibleAnnotationFeature }) {
  const height = featureRowHeight(feature.row);
  const half = height / 2;
  const className = `feature-glyph feature-${feature.strand === "+" ? "plus" : "minus"} frame-${feature.frame}`;
  const label = featureDisplayName(feature);
  const segments = feature.segments?.length
    ? feature.segments
    : [{
      start: featureDisplayStart(feature),
      end: featureDisplayEnd(feature),
      x: feature.x,
      width: feature.width,
      lane: feature.lane,
    }];

  const bridges = segments.slice(1).map((segment, index) => {
    const previous = segments[index];
    if (previous.lane === segment.lane) return null;

    const previousY = featureGlyphY({ row: feature.row, lane: previous.lane });
    const segmentY = featureGlyphY({ row: feature.row, lane: segment.lane });
    const previousRight = previous.x + Math.max(1, previous.width);
    const bridgeLeft = Math.min(previousRight, segment.x) - 0.5;
    const bridgeRight = Math.max(previousRight, segment.x) + 0.5;
    const points = `${bridgeLeft},${previousY - half} ${bridgeRight},${segmentY - half} ${bridgeRight},${segmentY + half} ${bridgeLeft},${previousY + half}`;

    return (
      <polygon
        key={`bridge-${previous.start}-${segment.start}-${index}`}
        points={points}
        className={`${className} feature-segment-bridge`}
      />
    );
  });

  return (
    <g className="feature-item">
      <title>{label}</title>
      {bridges}
      {segments.map((segment, index) => (
        <FeatureSegmentGlyph
          key={`${segment.start}-${segment.end}-${segment.lane}-${index}`}
          feature={feature}
          segment={segment}
          className={className}
        />
      ))}
    </g>
  );
}

function FeatureLabel({ feature }: { feature: VisibleAnnotationFeature }) {
  if (!feature.trackLabel || feature.trackLabelX === undefined || feature.trackLabelY === undefined) return null;

  return (
    <g className="feature-label-group" aria-hidden="true">
      <text x={feature.trackLabelX} y={feature.trackLabelY} textAnchor="middle" className="feature-label">
        {feature.trackLabel}
      </text>
    </g>
  );
}

function FeatureSegmentGlyph({
  feature,
  segment,
  className,
}: {
  feature: VisibleAnnotationFeature;
  segment: VisibleFeatureSegment;
  className: string;
}) {
  const y = featureGlyphY({ row: feature.row, lane: segment.lane });
  const height = featureRowHeight(feature.row);
  const half = height / 2;
  const x = segment.x;
  const width = Math.max(1, segment.width);
  const right = x + width;
  const arrow = Math.min(10, Math.max(4, width / 2));
  const displayStart = featureDisplayStart(feature);
  const displayEnd = featureDisplayEnd(feature);
  const isVisibleFeatureStart = segment.start <= displayStart && !feature.clippedStart;
  const isVisibleFeatureEnd = segment.end >= displayEnd && !feature.clippedEnd;
  const showPlusArrowHead = feature.strand === "+" && !feature.clippedEnd && !feature.continuesRight;
  const showMinusArrowHead = feature.strand === "-" && !feature.clippedStart && !feature.continuesLeft;

  const showSegmentPlusArrowHead = showPlusArrowHead && isVisibleFeatureEnd;
  const showSegmentMinusArrowHead = showMinusArrowHead && isVisibleFeatureStart;

  if (width < 12 || (!showSegmentPlusArrowHead && !showSegmentMinusArrowHead)) {
    return (
      <rect x={x} y={y - half} width={width} height={height} rx="2" className={className} />
    );
  }

  const points = showSegmentMinusArrowHead
    ? `${right},${y - half} ${x + arrow},${y - half} ${x},${y} ${x + arrow},${y + half} ${right},${y + half}`
    : `${x},${y - half} ${right - arrow},${y - half} ${right},${y} ${right - arrow},${y + half} ${x},${y + half}`;

  return <polygon points={points} className={className} />;
}

function layoutFeatureLabels(features: VisibleAnnotationFeature[], trackRight: number) {
  const placedFeatures = features.map((feature) => ({ ...feature }));
  const rows: VisibleAnnotationFeature["row"][] = ["+", "-"];

  for (const row of rows) {
    let previousRight = TRACK_LEFT;
    const groupAnchors = new Map<string, { feature: VisibleAnnotationFeature; index: number }>();
    const rowFeatures = placedFeatures
      .map((feature, index) => ({ feature, index }))
      .filter(({ feature }) => feature.row === row);

    for (const candidate of rowFeatures) {
      const { feature, index } = candidate;
      const labelGroupKey = featureTrackLabelGroupKey(feature, index);
      const current = groupAnchors.get(labelGroupKey);
      if (!current || feature.width > current.feature.width) {
        groupAnchors.set(labelGroupKey, { feature, index });
      }
    }

    const candidates = [...groupAnchors.values()]
      .filter(({ feature }) => shouldShowFeatureLabel(feature))
      .sort((a, b) => a.feature.x - b.feature.x || b.feature.width - a.feature.width);

    for (const { feature, index } of candidates) {
      const label = visibleFeatureLabel(feature);
      if (!label) continue;

      const labelWidth = estimateFeatureLabelWidth(label);
      const minCenter = TRACK_LEFT + labelWidth / 2 + 4;
      const maxCenter = trackRight - labelWidth / 2 - 4;
      if (maxCenter <= minCenter) continue;

      let labelX = clamp(feature.x + feature.width / 2, minCenter, maxCenter);
      const neededLeft = previousRight + FEATURE_LABEL_GAP;
      if (labelX - labelWidth / 2 < neededLeft) {
        labelX = neededLeft + labelWidth / 2;
      }
      labelX = Math.min(labelX, maxCenter);

      const labelLeft = labelX - labelWidth / 2;
      const labelRight = labelX + labelWidth / 2;
      if (labelLeft < neededLeft || labelRight > trackRight - 4) continue;

      placedFeatures[index].trackLabel = label;
      placedFeatures[index].trackLabelX = labelX;
      placedFeatures[index].trackLabelY = featureGlyphY(feature) - featureRowHeight(row) / 2 - 6;
      previousRight = labelRight;
    }
  }

  return placedFeatures;
}

function featureTrackLabelGroupKey(feature: VisibleAnnotationFeature, index: number) {
  return featureContinuationKey(feature) ?? `${feature.seqid}:${feature.type}:${feature.start}:${feature.end}:${feature.strand}:${index}`;
}

function shouldShowFeatureLabel(feature: VisibleAnnotationFeature) {
  return feature.width >= 34;
}

function visibleFeatureLabel(feature: VisibleAnnotationFeature) {
  const label = feature.label.trim();
  const fullName = featureTrackName(feature);
  const availableWidth = Math.max(0, feature.width - FEATURE_LABEL_PADDING);

  if (feature.width < 130 && label) {
    return fitFeatureLabelToWidth(label, availableWidth);
  }
  return fitFeatureLabelToWidth(fullName, availableWidth);
}

function featureTrackName(feature: Pick<AnnotationFeature, "label" | "product" | "type">) {
  const label = feature.label.trim();
  const product = feature.product.trim();
  if (label && product && product !== label) return `${label} / ${product}`;
  return label || product || feature.type;
}

function estimateFeatureLabelWidth(label: string) {
  return label.length * FEATURE_LABEL_CHAR_WIDTH + FEATURE_LABEL_PADDING;
}

function featureGlyphY(feature: Pick<VisibleAnnotationFeature, "row" | "lane">) {
  if (feature.row === "+") return FEATURE_PLUS_GLYPH_Y - feature.lane * FEATURE_LANE_GAP_Y;
  return FEATURE_MINUS_GLYPH_Y + feature.lane * FEATURE_LANE_GAP_Y;
}

function featureRowHeight(_row: VisibleAnnotationFeature["row"]) {
  return 16;
}

function FrameshiftPanel({
  record,
  peak,
  position,
  shift,
  productContextKey,
  selectedFeature,
  selectedBlock,
  onPositionChange,
  onShiftChange,
  onSelectedFeatureChange,
  onSelectedBlockChange,
}: {
  record: RecordResult;
  peak: Peak;
  position: number;
  shift: -1 | 1;
  productContextKey: string;
  selectedFeature: FeatureSelection | null;
  selectedBlock: TrackBlockSelection | null;
  onPositionChange: (position: number) => void;
  onShiftChange: (shift: -1 | 1) => void;
  onSelectedFeatureChange: (selection: FeatureSelection | null) => void;
  onSelectedBlockChange: (selection: TrackBlockSelection | null) => void;
}) {
  const [sequence, setSequence] = useState("");
  const [features, setFeatures] = useState<AnnotationFeature[]>([]);
  const [windowNt, setWindowNt] = useState(1000);
  const [fusionFlash, setFusionFlash] = useState(false);
  const [fusionAck, setFusionAck] = useState(false);
  const [copyAck, setCopyAck] = useState(false);
  const fusionSequenceRef = useRef<HTMLDivElement | null>(null);
  const fusionJunctionRef = useRef<HTMLSpanElement | null>(null);
  const fusionTimerRef = useRef<number | null>(null);
  const fusionAckTimerRef = useRef<number | null>(null);
  const copyAckTimerRef = useRef<number | null>(null);
  const selectionDetailsRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    apiJson<SequencePayload>(record.sequence_url)
      .then((payload) => {
        if (!cancelled) setSequence(payload.sequence);
      })
      .catch(() => {
        if (!cancelled) setSequence("");
      });
    return () => {
      cancelled = true;
    };
  }, [record.sequence_url]);

  useEffect(() => {
    let cancelled = false;
    setFeatures([]);
    fetch(apiUrl(record.annotations.annotation_url))
      .then(async (response) => {
        if (!response.ok) throw new Error("Annotation unavailable.");
        return response.text();
      })
      .then((text) => {
        if (!cancelled) setFeatures(parseGffFeatures(text));
      })
      .catch(() => {
        if (!cancelled) setFeatures([]);
      });
    return () => {
      cancelled = true;
    };
  }, [record.annotations.annotation_url]);

  const products = useMemo(
    () => computeFrameshiftProducts(
      sequence,
      position,
      windowNt,
      features,
      record.accession_id,
      productContextKey,
      record.strand ?? "+"
    ),
    [sequence, position, windowNt, features, record.accession_id, productContextKey, record.strand]
  );
  const product = products.byShift[shift];

  useEffect(() => {
    return () => {
      if (fusionTimerRef.current) window.clearTimeout(fusionTimerRef.current);
      if (fusionAckTimerRef.current) window.clearTimeout(fusionAckTimerRef.current);
      if (copyAckTimerRef.current) window.clearTimeout(copyAckTimerRef.current);
    };
  }, []);

  useEffect(() => {
    setFusionFlash(false);
    setFusionAck(false);
    setCopyAck(false);
  }, [record.accession_id, position, shift]);

  useEffect(() => {
    if (!selectedBlock && !selectedFeature) return;
    const frame = window.requestAnimationFrame(() => {
      selectionDetailsRef.current?.scrollIntoView({ behavior: "smooth", block: "center" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [selectedBlock, selectedFeature]);

  const showFusion = () => {
    if (!product.fusion) return;
    if (fusionTimerRef.current) window.clearTimeout(fusionTimerRef.current);
    if (fusionAckTimerRef.current) window.clearTimeout(fusionAckTimerRef.current);
    setFusionFlash(false);
    window.requestAnimationFrame(() => {
      scrollFusionJunctionIntoView(fusionSequenceRef.current, fusionJunctionRef.current);
      setFusionFlash(true);
    });
    setFusionAck(true);
    fusionTimerRef.current = window.setTimeout(() => setFusionFlash(false), 950);
    fusionAckTimerRef.current = window.setTimeout(() => setFusionAck(false), 1200);
  };

  const copyFusion = () => {
    if (!product.fusion) return;
    copyTextToClipboard(product.fusion.replace("|", "")).catch(() => undefined);
    if (copyAckTimerRef.current) window.clearTimeout(copyAckTimerRef.current);
    setCopyAck(true);
    copyAckTimerRef.current = window.setTimeout(() => setCopyAck(false), 1200);
  };

  return (
    <section className="panel-block">
      <div className="panel-header">
        <h2>{peak.type === 0 ? "Candidate Sequence Context" : "Frameshift Product"}</h2>
        {peak.type === 0 ? null : (
          <button type="button" className={copyAck ? "action-confirmed" : ""} onClick={copyFusion} disabled={!product.fusion}>
            {copyAck ? "Copied" : "Copy protein"}
          </button>
        )}
      </div>
      {peak.type === 0 ? (
        <p className="exploratory-product-note">
          No frameshift product was generated: this ranked position is a type-0 / no-PRF call. The translations below are exploratory sequence context, not a predicted fusion protein.
        </p>
      ) : null}
      <div className="control-grid">
        <label>
          Position
          <input
            type="number"
            min={positionStepBase(peak.pos)}
            max={record.length}
            step={POSITION_STEP_NT}
            value={position}
            onWheel={blurNumberInputOnWheel}
            onChange={(event) => onPositionChange(snapPositionToCodonStep(Number(event.target.value), peak.pos, record.length))}
          />
        </label>
        <label>
          Shift
          <select value={shift} onChange={(event) => onShiftChange(Number(event.target.value) as -1 | 1)}>
            <option value={-1}>-1 PRF</option>
            <option value={1}>+1 PRF</option>
          </select>
        </label>
        <label>
          ORF search nt
          <input type="number" min="90" max="5000" value={windowNt} onWheel={blurNumberInputOnWheel} onChange={(event) => setWindowNt(Number(event.target.value))} />
        </label>
        <button type="button" onClick={() => onPositionChange(peak.pos)}>Reset</button>
      </div>
      <div className="product-grid">
        <div className="product-card">
          <div className="product-card-title">
            <h3>Upstream ORF Context</h3>
            <CopyIconButton value={product.upstream} label="Copy upstream ORF context" />
          </div>
          <SequenceBox
            value={product.upstream}
            fallback={products.message}
            className="upstream-sequence"
            showCopyButton={false}
          />
          <p>{product.upstream ? product.upstreamMeta : " "}</p>
        </div>
        <div className="product-card">
          <div className="product-card-title">
            <h3>{peak.type === 0 ? "Selected-frame Translation" : "Downstream Product"}</h3>
            <CopyIconButton value={product.downstream} label={peak.type === 0 ? "Copy selected-frame translation" : "Copy downstream product"} />
          </div>
          <SequenceBox
            value={product.downstream}
            fallback="No downstream amino acids translated."
            className={shift === -1 ? "minus-sequence" : "plus-sequence"}
            showCopyButton={false}
          />
          <p>{product.stopMessage || " "}</p>
        </div>
        <div className="product-card fusion-box">
          <div className="product-card-title">
            <h3>{peak.type === 0 ? "Hypothetical Fusion" : "Fusion Product"}</h3>
            <div className="product-card-actions">
              <CopyIconButton value={product.fusion ? product.fusion.replace("|", "") : ""} label={peak.type === 0 ? "Copy hypothetical fusion" : "Copy fusion product"} />
              <button
                type="button"
                className={fusionAck ? "show-fusion-button action-confirmed" : "show-fusion-button"}
                onClick={showFusion}
                disabled={!product.fusion}
              >
                {fusionAck ? "Shown" : peak.type === 0 ? "Show hypothetical" : "Show fusion"}
              </button>
            </div>
          </div>
          <SequenceBox
            value={product.fusion ? product.fusion.replace("|", "") : ""}
            fallback={products.message}
            className={product.fusion ? "" : "fusion-sequence-box"}
            showCopyButton={false}
          >
            {product.fusion ? (
              <div ref={fusionSequenceRef} className="fusion-sequence" aria-label="Fusion amino acid sequence">
                <span className="fusion-upstream">{product.upstream}</span>
                <span ref={fusionJunctionRef} className={`fusion-junction${fusionFlash ? " fusion-flash-target" : ""}`}>|</span>
                <span className={shift === -1 ? "fusion-downstream-minus" : "fusion-downstream-plus"}>
                  {product.downstream}
                </span>
              </div>
            ) : null}
          </SequenceBox>
          <p>{product.fusion ? `${product.fusion.replace("|", "").length.toLocaleString()} aa total` : " "}</p>
        </div>
      </div>
      <div ref={selectionDetailsRef} className="selection-detail-stack">
        <TrackBlockInspector
          selection={selectedBlock}
          onClose={() => onSelectedBlockChange(null)}
        />
        <ProteinInspector
          selection={selectedFeature}
          sequence={sequence}
          onClose={() => onSelectedFeatureChange(null)}
        />
      </div>
    </section>
  );
}

function CodonFrameView({
  sequence,
  sequenceState,
  products,
  shift,
  view,
  position,
  fallbackStrand,
  onShiftChange,
}: {
  sequence: string;
  sequenceState: "loading" | "ready" | "unavailable";
  products: ProductSet;
  shift: -1 | 1;
  view: ViewWindow;
  position: number;
  fallbackStrand: "+" | "-";
  onShiftChange: (shift: -1 | 1) => void;
}) {
  const scrollerRef = useRef<HTMLDivElement>(null);
  const rows = useMemo(
    () => buildCodonFrameRows(sequence, products, shift, position, fallbackStrand, view),
    [sequence, products, shift, position, fallbackStrand, view.start, view.end]
  );
  const strand = products.ready ? products.strand : fallbackStrand;
  const site = products.ready ? products.slip0 + 1 : position;
  const incompleteRelevantFrames = rows.filter(
    (row) => (row.key === "zero" || row.selected) && !row.siteCodonComplete
  );

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller || rows.length === 0) return;

    const selectedSite = scroller.querySelector<HTMLElement>(".selected-codon-frame .codon-site")
      ?? scroller.querySelector<HTMLElement>(".codon-site");
    if (selectedSite) {
      const scrollerRect = scroller.getBoundingClientRect();
      const siteRect = selectedSite.getBoundingClientRect();
      scroller.scrollLeft = Math.max(
        0,
        scroller.scrollLeft + siteRect.left - scrollerRect.left + siteRect.width / 2 - scroller.clientWidth / 2
      );
      return;
    }

    const viewWidth = Math.max(1, view.end - view.start);
    const siteRatio = strand === "+"
      ? (site - view.start) / viewWidth
      : (view.end - site) / viewWidth;
    scroller.scrollLeft = clamp(siteRatio, 0, 1) * Math.max(0, scroller.scrollWidth - scroller.clientWidth);
  }, [rows, site, strand, view.start, view.end]);

  if (!sequence || rows.length === 0) {
    const message = sequenceState === "loading"
      ? "Loading the nucleotide sequence..."
      : sequence
        ? "No complete codons are available in this sequence window."
        : "The nucleotide sequence is unavailable for this job.";
    return (
      <div className="codon-view" aria-label="DNA, RNA, and protein codon view" aria-live="polite">
        <div className="codon-view-header">
          <div>
            <h3>Codon View</h3>
            <p>{message}</p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="codon-view" aria-label="Zoomed DNA, RNA, and protein translation around selected site">
      <div className="codon-view-header">
        <div>
          <h3>Codon View</h3>
          <p>Each codon column shows DNA, RNA, then translated protein.</p>
          {!products.ready ? <p className="codon-view-note">No upstream ORF was found; showing sequence-relative frames.</p> : null}
          {incompleteRelevantFrames.length > 0 ? (
            <p className="codon-view-note">
              The selected position is in an incomplete terminal codon for {incompleteRelevantFrames.map((row) => row.label).join(" and ")}; only complete codons are translated.
            </p>
          ) : null}
        </div>
        <span>
          view {view.start.toLocaleString()}-{view.end.toLocaleString()} · {strand} strand, site {site.toLocaleString()}
        </span>
      </div>
      <div ref={scrollerRef} className="codon-frame-scroller">
        <div className="codon-frame-list">
          {rows.map((row) => {
            const selectable = row.shift === -1 || row.shift === 1;
            return (
              <div
                key={row.key}
                className={[
                  "codon-frame-row",
                  selectable ? "selectable-codon-frame" : "",
                  row.selected ? "selected-codon-frame" : "",
                ].filter(Boolean).join(" ")}
                role={selectable ? "button" : undefined}
                tabIndex={selectable ? 0 : undefined}
                aria-pressed={selectable ? row.selected : undefined}
                onClick={selectable ? () => onShiftChange(row.shift as -1 | 1) : undefined}
                onKeyDown={selectable ? (event) => {
                  if (event.key !== "Enter" && event.key !== " ") return;
                  event.preventDefault();
                  onShiftChange(row.shift as -1 | 1);
                } : undefined}
              >
                <div className="codon-frame-label">
                  <strong>{row.label}</strong>
                  <span>{row.detail}</span>
                </div>
                <div className="codon-row-body">
                  <div className="codon-ruler" aria-hidden="true">
                    <span>{row.startLabel}</span>
                    <span>{row.endLabel}</span>
                  </div>
                  <div className="codon-strip">
                    {row.cells.map((cell) => (
                      <div
                        key={cell.key}
                        className={[
                          "codon-cell",
                          cell.isSite ? "codon-site" : "",
                          cell.isTranslationStart ? "codon-translation-start" : "",
                          cell.isStop ? "codon-stop" : "",
                        ].filter(Boolean).join(" ")}
                        title={`${cell.coordLabel}: DNA ${cell.dna}, RNA ${cell.rna}, amino acid ${cell.aa}`}
                      >
                        <span className="codon-coord">{cell.relativeLabel}</span>
                        <span className="codon-dna">{cell.dna}</span>
                        <span className="codon-rna">{cell.rna}</span>
                        <span className="codon-aa">{cell.aa}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}

function ZoomedCodonTrack({
  rows,
  view,
  trackRight,
  productsReady,
}: {
  rows: CodonFrameRow[];
  view: ViewWindow;
  trackRight: number;
  productsReady: boolean;
}) {
  const ntWidth = (trackRight - TRACK_LEFT) / Math.max(1, view.end - view.start + 1);
  const cellWidth = clamp(ntWidth * 3 - 2, 11, 56);
  const compact = cellWidth < 24;
  const rowY = (row: CodonFrameRow) => row.shift === -1
    ? PRODUCT_ROW_MINUS_AXIS_Y
    : row.shift === 1
      ? PRODUCT_ROW_PLUS_AXIS_Y
      : PRODUCT_ROW_NO_AXIS_Y;
  const caption = productsReady
    ? "Zoomed codons: DNA / protein"
    : "No upstream ORF: sequence-relative DNA / protein";

  return (
    <g
      className="zoomed-codon-track"
      data-testid="inline-codon-track"
      role="group"
      aria-label="Zoomed DNA and protein codons inside frameshift tracks"
    >
      <title>Zoomed DNA and translated protein codons aligned with the frameshift tracks</title>
      <text x={trackRight - 4} y={PRODUCTS_BADGE_TEXT_Y} textAnchor="end" className="zoomed-codon-caption">
        {caption}
      </text>
      {rows.map((row) => (
        <g key={row.key} className={row.selected ? "zoomed-codon-row selected" : "zoomed-codon-row"}>
          <title>{row.label}: {row.detail}</title>
          {row.cells
            .filter((cell) => cell.genomicStart1 >= view.start && cell.genomicEnd1 <= view.end)
            .map((cell) => {
              const center1 = (cell.genomicStart1 + cell.genomicEnd1) / 2;
              const x = positionToX(center1, view, trackRight);
              const classes = [
                "zoomed-codon-cell",
                compact ? "compact" : "",
                cell.isSite ? "site" : "",
                cell.isTranslationStart ? "start" : "",
                cell.isStop ? "stop" : "",
              ].filter(Boolean).join(" ");
              return (
                <g key={cell.key} className={classes}>
                  <title>{cell.coordLabel}: DNA {cell.dna}, RNA {cell.rna}, amino acid {cell.aa}</title>
                  <rect x={x - cellWidth / 2} y={rowY(row) - 11} width={cellWidth} height="22" rx="2" />
                  <text x={x} y={rowY(row) - 2} textAnchor="middle" className="zoomed-codon-dna">{cell.dna}</text>
                  <text x={x} y={rowY(row) + 8} textAnchor="middle" className="zoomed-codon-aa">{cell.aa}</text>
                </g>
              );
            })}
        </g>
      ))}
    </g>
  );
}

function ProductRows({
  products,
  selectedShift,
  view,
  trackRight,
  showCodons,
}: {
  products: ProductSet;
  selectedShift: -1 | 1;
  view: ViewWindow;
  trackRight: number;
  showCodons: boolean;
}) {
  const drawSegment = (start0: number, end0: number, y: number, className: string, key: string, rx = 3) => {
    const start1 = start0 + 1;
    const end1 = Math.max(start1, end0);
    if (end1 < view.start || start1 > view.end) return null;
    const x1 = clamp(positionToX(start1, view, trackRight), TRACK_LEFT, trackRight);
    const x2 = clamp(positionToX(end1, view, trackRight), TRACK_LEFT, trackRight);
    return <rect key={key} x={Math.min(x1, x2)} y={y} width={Math.max(2, Math.abs(x2 - x1))} height="18" rx={rx} className={className} />;
  };

  const slipX = products.ready ? positionToX(products.slip0 + 1, view, trackRight) : null;
  const upstreamSpan = products.ready ? productUpstreamSpan(products) : null;
  const minusDownstreamSpan = products.ready ? productDisplayDownstreamSpan(products, products.byShift[-1]) : null;
  const plusDownstreamSpan = products.ready ? productDisplayDownstreamSpan(products, products.byShift[1]) : null;
  const rowClass = (shift: -1 | 1) => shift === selectedShift ? "selected-product-row" : "";
  const labelClass = (shift: -1 | 1) => shift === selectedShift ? "product-bar-label selected-product-label" : "product-bar-label";

  return (
    <g className="product-rows-track">
      <g className="track-label-badge product-section-badge" aria-hidden="true">
        <rect x="78" y={PRODUCTS_BADGE_Y} width="170" height="26" rx="7" />
        <text x="92" y={PRODUCTS_BADGE_TEXT_Y}>Frameshift products</text>
      </g>
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_NO_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_NO_AXIS_Y} className="product-axis" />
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_MINUS_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_MINUS_AXIS_Y} className="product-axis" />
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_PLUS_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_PLUS_AXIS_Y} className="product-axis" />
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_NO_AXIS_Y + 4} textAnchor="middle" className="product-row-label">0</text>
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_MINUS_AXIS_Y + 4} textAnchor="middle" className="product-row-label">-1</text>
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_PLUS_AXIS_Y + 4} textAnchor="middle" className="product-row-label">+1</text>
      {products.ready && slipX !== null ? (
        <>
          <line x1={slipX} y1={PRODUCT_SLIP_TOP} x2={slipX} y2={PRODUCT_SLIP_BOTTOM} className="product-slip-line" />
          {!showCodons ? (
            <text x={clamp(slipX + 8, TRACK_LEFT + 4, trackRight - 80)} y={PRODUCTS_BADGE_TEXT_Y} className="product-slip-label">
              site {products.slip0 + 1}
            </text>
          ) : null}
          {drawSegment(products.displayOrfStart0, products.displayNoShiftEnd0, PRODUCT_ROW_NO_Y, "product-bar product-no-shift", "no-shift")}
          <g className={rowClass(-1)}>
            {upstreamSpan ? drawProductSegment(drawSegment, upstreamSpan, PRODUCT_ROW_MINUS_Y, "product-bar product-upstream", "minus-upstream", 0) : null}
            {minusDownstreamSpan ? drawProductSegment(drawSegment, minusDownstreamSpan, PRODUCT_ROW_MINUS_Y, "product-bar product-minus", "minus-downstream", 0) : null}
            {!showCodons ? (
              <text x={clamp(slipX + 10, TRACK_LEFT + 4, trackRight - 160)} y={PRODUCT_ROW_MINUS_AXIS_Y + 5} className={labelClass(-1)}>
                {frameshiftShiftLabel(-1)}
              </text>
            ) : null}
          </g>
          <g className={rowClass(1)}>
            {upstreamSpan ? drawProductSegment(drawSegment, upstreamSpan, PRODUCT_ROW_PLUS_Y, "product-bar product-upstream", "plus-upstream", 0) : null}
            {plusDownstreamSpan ? drawProductSegment(drawSegment, plusDownstreamSpan, PRODUCT_ROW_PLUS_Y, "product-bar product-plus", "plus-downstream", 0) : null}
            {!showCodons ? (
              <text x={clamp(slipX + 10, TRACK_LEFT + 4, trackRight - 160)} y={PRODUCT_ROW_PLUS_AXIS_Y + 5} className={labelClass(1)}>
                {frameshiftShiftLabel(1)}
              </text>
            ) : null}
          </g>
        </>
      ) : !showCodons ? (
        <text x="278" y={PRODUCT_ROW_MINUS_Y} className="product-scale-label">{products.message}</text>
      ) : null}
    </g>
  );
}

function drawProductSegment(
  drawSegment: (start0: number, end0: number, y: number, className: string, key: string, rx?: number) => ReactNode,
  span: ProductSpan,
  y: number,
  className: string,
  key: string,
  rx?: number
) {
  return drawSegment(span.start0, span.end0, y, className, key, rx);
}

function productUpstreamSpan(products: ProductSet): ProductSpan {
  if (products.strand === "-") {
    return normalizeSpan(products.slip0, products.displayNoShiftEnd0);
  }
  return normalizeSpan(products.displayOrfStart0, products.slip0 + 1);
}

function productDisplayDownstreamSpan(products: ProductSet, product: ShiftProduct): ProductSpan {
  if (products.strand === "-") {
    return normalizeSpan(product.downstreamStart0, products.slip0 + 1);
  }
  return normalizeSpan(products.slip0, product.downstreamEnd0);
}

function normalizeSpan(start0: number, end0: number): ProductSpan {
  return {
    start0: Math.min(start0, end0),
    end0: Math.max(start0, end0),
  };
}

function buildCodonFrameRows(
  sequence: string,
  products: ProductSet,
  shift: -1 | 1,
  position1: number,
  fallbackStrand: "+" | "-",
  view: ViewWindow
): CodonFrameRow[] {
  const seq = sequence.toUpperCase().replaceAll("U", "T").replace(/[^ACGTN]/g, "N");
  if (!seq) return [];

  const strand = products.ready ? products.strand : fallbackStrand;
  const slip0 = products.ready
    ? products.slip0
    : clamp(position1 - 1, 0, seq.length - 1);
  const orientedSeq = strand === "-" ? reverseComplement(seq) : seq;
  const slipOriented0 = strand === "-" ? seq.length - 1 - slip0 : slip0;
  const contextStartOriented0 = products.ready
    ? strand === "-"
      ? seq.length - products.noShiftEnd0
      : products.orfStart0
    : 0;
  const zeroCodonStart0 = codonStartForPosition(contextStartOriented0, slipOriented0);
  const shiftedRow = (nextShift: -1 | 1): CodonFrameRow => {
    const product = products.byShift[nextShift];
    const shiftedStartOriented0 = products.ready
      ? strand === "-"
        ? seq.length - product.downstreamEnd0
        : product.downstreamStart0
      : slipOriented0 + nextShift + 1;
    const cells = buildCodonCells({
      orientedSeq,
      originalLength: seq.length,
      strand,
      centerCodonStart0: shiftedStartOriented0,
      siteOriented0: slipOriented0,
      translationStartOriented0: shiftedStartOriented0,
      view,
    });
    return {
      key: `shifted-${nextShift}`,
      label: `${nextShift > 0 ? "+" : ""}${nextShift} frame`,
      detail: products.ready
        ? nextShift === shift ? "selected downstream reading frame" : "alternate downstream reading frame"
        : nextShift === shift ? "selected sequence-relative frame; no upstream ORF" : "alternate sequence-relative frame; no upstream ORF",
      shift: nextShift,
      selected: nextShift === shift,
      siteCodonComplete: isCompleteCodonAtPosition(shiftedStartOriented0, slipOriented0, seq.length),
      ...codonRowRuler(cells),
      cells,
    };
  };

  const zeroCells = buildCodonCells({
    orientedSeq,
    originalLength: seq.length,
    strand,
    centerCodonStart0: zeroCodonStart0,
    siteOriented0: slipOriented0,
    translationStartOriented0: products.ready ? contextStartOriented0 : zeroCodonStart0,
    view,
  });

  return [
    {
      key: "zero",
      label: "0 frame",
      detail: products.ready ? "coding context before frameshift" : "sequence-relative frame; no upstream ORF",
      selected: false,
      siteCodonComplete: isCompleteCodonAtPosition(zeroCodonStart0, slipOriented0, seq.length),
      ...codonRowRuler(zeroCells),
      cells: zeroCells,
    },
    shiftedRow(-1),
    shiftedRow(1),
  ].filter((row) => row.cells.length > 0);
}

function codonStartForPosition(frameStart0: number, position0: number) {
  const offset = Math.max(0, position0 - frameStart0);
  return frameStart0 + Math.floor(offset / 3) * 3;
}

function isCompleteCodonAtPosition(frameStart0: number, position0: number, sequenceLength: number) {
  const codonStart0 = frameStart0 + Math.floor((position0 - frameStart0) / 3) * 3;
  return codonStart0 >= 0 && codonStart0 + 3 <= sequenceLength;
}

function codonRowRuler(cells: CodonCell[]) {
  return {
    startLabel: cells[0]?.coordLabel ?? "",
    endLabel: cells[cells.length - 1]?.coordLabel ?? "",
  };
}

function buildCodonCells({
  orientedSeq,
  originalLength,
  strand,
  centerCodonStart0,
  siteOriented0,
  translationStartOriented0,
  view,
}: {
  orientedSeq: string;
  originalLength: number;
  strand: "+" | "-";
  centerCodonStart0: number;
  siteOriented0: number;
  translationStartOriented0: number;
  view: ViewWindow;
}): CodonCell[] {
  const cells: CodonCell[] = [];
  const visibleStart0 = strand === "+" ? view.start - 1 : originalLength - view.end;
  const visibleEnd0 = strand === "+" ? view.end : originalLength - view.start + 1;
  const framePhase = ((centerCodonStart0 % 3) + 3) % 3;
  const phaseOffset = ((framePhase - visibleStart0) % 3 + 3) % 3;
  const firstCodonStart0 = visibleStart0 + phaseOffset;

  for (let codonStart0 = firstCodonStart0; codonStart0 + 3 <= visibleEnd0; codonStart0 += 3) {
    if (codonStart0 < 0 || codonStart0 + 3 > orientedSeq.length) continue;
    const dna = orientedSeq.slice(codonStart0, codonStart0 + 3);
    const aa = CODON_TABLE[dna] ?? "X";
    const offsetCodons = Math.round((codonStart0 - centerCodonStart0) / 3);
    const isSite = siteOriented0 >= codonStart0 && siteOriented0 < codonStart0 + 3;
    const isTranslationStart = translationStartOriented0 >= codonStart0 && translationStartOriented0 < codonStart0 + 3;
    const genomicStart1 = strand === "-" ? originalLength - (codonStart0 + 2) : codonStart0 + 1;
    const genomicEnd1 = strand === "-" ? originalLength - codonStart0 : codonStart0 + 3;
    cells.push({
      key: `${strand}:${codonStart0}`,
      coordLabel: codonCoordinateLabel(codonStart0, originalLength, strand),
      genomicStart1,
      genomicEnd1,
      relativeLabel: isSite ? "site" : isTranslationStart ? "start" : codonRelativeLabel(offsetCodons),
      dna,
      rna: dna.replaceAll("T", "U"),
      aa,
      isSite,
      isTranslationStart,
      isStop: aa === "*",
    });
  }

  return cells;
}

function codonRelativeLabel(offsetCodons: number) {
  if (offsetCodons === 0) return "0";
  return offsetCodons > 0 ? `+${offsetCodons}` : `${offsetCodons}`;
}

function codonCoordinateLabel(codonStart0: number, originalLength: number, strand: "+" | "-") {
  if (codonStart0 < 0 || codonStart0 + 3 > originalLength) return "";
  if (strand === "-") {
    const genomicStart1 = originalLength - (codonStart0 + 2);
    const genomicEnd1 = originalLength - codonStart0;
    return `${genomicStart1.toLocaleString()}-${genomicEnd1.toLocaleString()}`;
  }
  return `${(codonStart0 + 1).toLocaleString()}-${(codonStart0 + 3).toLocaleString()}`;
}

function scrollFusionJunctionIntoView(container: HTMLDivElement | null, junction: HTMLSpanElement | null) {
  if (!container || !junction) return;
  const containerRect = container.getBoundingClientRect();
  const junctionRect = junction.getBoundingClientRect();
  const nextLeft = container.scrollLeft + (junctionRect.left - containerRect.left) - container.clientWidth * 0.38;
  const nextTop = container.scrollTop + (junctionRect.top - containerRect.top) - container.clientHeight * 0.48;
  container.scrollTo({
    left: Math.max(0, nextLeft),
    top: Math.max(0, nextTop),
    behavior: "smooth",
  });
}

function blurNumberInputOnWheel(event: ReactWheelEvent<HTMLInputElement>) {
  event.currentTarget.blur();
}

async function copyTextToClipboard(text: string) {
  if (!text) return;
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.setAttribute("readonly", "");
  textarea.style.position = "fixed";
  textarea.style.left = "-9999px";
  textarea.style.top = "0";
  document.body.appendChild(textarea);
  textarea.select();
  document.execCommand("copy");
  document.body.removeChild(textarea);
}

function DownloadPanel({ downloads }: { downloads: Record<string, string> }) {
  return (
    <section className="panel-block">
      <h2>Downloads</h2>
      <div className="download-grid">
        {Object.entries(downloads).map(([key, value]) => (
          <a key={key} href={apiUrl(value)}>{key.replaceAll("_", " ")}</a>
        ))}
      </div>
    </section>
  );
}

async function fetchProbabilityTracks(url: string, fallbackLength: number): Promise<TrackBundle> {
  const response = await fetch(apiUrl(url));
  if (!response.ok) throw new Error("Per-nucleotide probability tracks are unavailable.");
  const length = Number(response.headers.get("X-Track-Length")) || fallbackLength;
  return splitTracks(await response.arrayBuffer(), length);
}

function splitTracks(buffer: ArrayBuffer, length: number): TrackBundle {
  if (!Number.isSafeInteger(length) || length < 1) {
    throw new Error("The probability-track length is invalid.");
  }
  const stride = length * Float32Array.BYTES_PER_ELEMENT;
  const expectedByteLength = stride * 3;
  if (buffer.byteLength !== expectedByteLength) {
    throw new Error("The probability-track data do not match the current PRForm format.");
  }
  return {
    length,
    noPrf: new Float32Array(buffer.slice(0, stride)),
    minus1: new Float32Array(buffer.slice(stride, stride * 2)),
    plus1: new Float32Array(buffer.slice(stride * 2, stride * 3)),
  };
}

function classProbabilityValuesAtPosition(tracks: TrackBundle | null, position: number): ClassProbabilityValues | null {
  if (!tracks || !Number.isSafeInteger(position)) return null;
  const index = position - 1;
  if (index < 0 || index >= tracks.length) return null;

  const toProbability = (value: number | undefined) => Number.isFinite(value) ? clamp(value ?? 0, 0, 1) : null;
  const noPrf = toProbability(tracks.noPrf[index]);
  const minus1 = toProbability(tracks.minus1[index]);
  const plus1 = toProbability(tracks.plus1[index]);
  return {
    noPrf,
    minus1,
    plus1,
    anyPrf: minus1 === null || plus1 === null ? null : clamp(minus1 + plus1, 0, 1),
  };
}

function downsampleWindow(values: Float32Array, start: number, end: number, maxPoints: number) {
  const safeStart = clamp(start, 0, values.length);
  const safeEnd = clamp(end, safeStart, values.length);
  const length = safeEnd - safeStart;
  if (length <= maxPoints) {
    return Array.from(values.slice(safeStart, safeEnd), (value, index) => ({ index: safeStart + index, value }));
  }
  const bin = Math.ceil(length / maxPoints);
  const points: Array<{ index: number; value: number }> = [];
  for (let binStart = safeStart; binStart < safeEnd; binStart += bin) {
    let bestIndex = binStart;
    let bestValue = values[binStart] ?? 0;
    for (let i = binStart; i < Math.min(safeEnd, binStart + bin); i += 1) {
      if (values[i] > bestValue) {
        bestValue = values[i];
        bestIndex = i;
      }
    }
    points.push({ index: bestIndex, value: bestValue });
  }
  return points;
}

function probabilityBarsPath(points: Array<{ index: number; value: number }>, view: ViewWindow, baseline: number, height: number, trackRight = TRACK_RIGHT) {
  if (!points.length) return "";
  return points
    .map((point) => {
      const x = positionToX(point.index + 1, view, trackRight);
      const y = baseline - safeProbability(point.value) * height;
      return `M ${x.toFixed(2)} ${baseline.toFixed(2)} V ${y.toFixed(2)}`;
    })
    .join(" ");
}

function probabilityBarStrokeWidth(pointCount: number, trackRight = TRACK_RIGHT) {
  return clamp(((trackRight - TRACK_LEFT) / Math.max(1, pointCount)) * 0.82, 1, 8);
}

function probabilityLinePath(
  values: Float32Array,
  plotLeft: number,
  plotTop: number,
  plotWidth: number,
  plotHeight: number,
  start0: number,
  end0: number,
  maxPoints = 900
) {
  const safeStart0 = clamp(start0, 0, values.length);
  const safeEnd0 = clamp(end0, safeStart0, values.length);
  const windowLength = safeEnd0 - safeStart0;
  const points = downsampleWindow(values, safeStart0, safeEnd0, maxPoints);
  if (!points.length) return "";
  return points
    .map((point, index) => {
      const x = plotLeft + ((point.index - safeStart0) / Math.max(1, windowLength - 1)) * plotWidth;
      const y = plotTop + plotHeight - safeProbability(point.value) * plotHeight;
      return `${index === 0 ? "M" : "L"} ${x.toFixed(2)} ${y.toFixed(2)}`;
    })
    .join(" ");
}

function safeProbability(value: number | undefined) {
  return Number.isFinite(value) ? clamp(value ?? 0, 0, 1) : 0;
}

function probabilityAtPeak(tracks: TrackBundle, peak: Peak) {
  const index0 = clamp(peak.pos - 1, 0, tracks.length - 1);
  if (peak.type === -1) return safeProbability(tracks.minus1[index0]);
  if (peak.type === 1) return safeProbability(tracks.plus1[index0]);
  return null;
}

function computeFrameshiftProducts(
  sequence: string,
  pos1: number,
  searchWindow: number,
  features: AnnotationFeature[] = [],
  accessionId = "",
  productContextKey = AUTO_PRODUCT_CONTEXT_KEY,
  preferredStrand: "+" | "-" = "+"
): ProductSet {
  const seq = sequence.toUpperCase().replaceAll("U", "T");
  if (!seq) {
    return emptyProductSet("Sequence is loading.");
  }
  const slip0 = clamp(pos1 - 1, 0, seq.length - 1);

  const resolvedContext = resolveAnnotatedProductContext(
    features,
    accessionId,
    pos1,
    productContextKey,
    preferredStrand
  );
  const annotatedContext = resolvedContext.feature;
  const hasAnnotatedCodingFeatures = featuresForRecord(features, accessionId).some((feature) => isCodingFeature(feature));
  if (!annotatedContext && hasAnnotatedCodingFeatures) {
    return emptyProductSet("PRF site is outside annotated coding features.");
  }

  const useJoinedContext = !resolvedContext.explicit;

  if (annotatedContext && annotatedContext.strand === "-") {
    return computeMinusStrandFrameshiftProducts(seq, slip0, annotatedContext, useJoinedContext);
  }

  if (!annotatedContext && preferredStrand === "-") {
    return computeHeuristicMinusStrandFrameshiftProducts(seq, slip0, searchWindow);
  }

  const heuristicStart = findContainingOrfStart(seq, slip0, searchWindow);
  const context = annotatedContext && annotatedContext.strand === "+"
      ? {
          start0: (useJoinedContext ? featureContextStart(annotatedContext) : annotatedContext.start) - 1,
          end0: useJoinedContext ? featureContextEnd(annotatedContext) : annotatedContext.end,
          displayStart0: annotatedContext.start - 1,
          displayEnd0: annotatedContext.end,
          label: featureTrackName(annotatedContext),
          source: "annotation" as const,
        }
    : heuristicStart >= 0
      ? {
          start0: heuristicStart,
          end0: 0,
          displayStart0: heuristicStart,
          displayEnd0: 0,
          label: "upstream ORF",
          source: "orf-search" as const,
        }
      : null;

  if (context === null) {
    return emptyProductSet(`No upstream ORF found within ${searchWindow.toLocaleString()} nt.`);
  }

  const noShift = translateToStop(seq.slice(context.start0));
  const noShiftEnd0 = context.source === "annotation"
    ? context.end0
    : context.start0 + noShift.aa.length * 3;
  const displayNoShiftEnd0 = context.source === "annotation"
    ? context.displayEnd0
    : noShiftEnd0;
  const upstream = translate(seq.slice(context.start0, slip0), false);

  const buildShiftProduct = (nextShift: -1 | 1): ShiftProduct => {
    const downstreamStart0 = clamp(slip0 + nextShift + 1, 0, seq.length - 1);
    const downstreamResult = translateToStop(seq.slice(downstreamStart0));
    const downstreamEnd0 = downstreamStart0 + downstreamResult.aa.length * 3;
    const contextMeta = context.source === "annotation"
      ? `${context.label}; feature ${context.start0 + 1}-${context.end0}`
      : `ORF start ${context.start0 + 1}`;
    return {
      shift: nextShift,
      upstream,
      downstream: downstreamResult.aa,
      fusion: `${upstream}|${downstreamResult.aa}`,
      stopMessage: downstreamResult.hitStop ? "Stopped at the next in-frame stop codon." : "No stop codon before end of sequence.",
      upstreamMeta: `${contextMeta}; upstream ${upstream.length.toLocaleString()} aa; downstream starts at nt ${downstreamStart0 + 1}.`,
      downstreamStart0,
      downstreamEnd0,
      hitStop: downstreamResult.hitStop,
    };
  };

  return {
    ready: true,
    message: "",
    strand: "+",
    orfStart0: context.start0,
    noShiftEnd0,
    displayOrfStart0: context.displayStart0,
    displayNoShiftEnd0,
    slip0,
    noShiftAa: noShift.aa,
    contextLabel: context.label,
    contextSource: context.source,
    byShift: {
      [-1]: buildShiftProduct(-1),
      [1]: buildShiftProduct(1),
    }
  };
}

function computeMinusStrandFrameshiftProducts(
  seq: string,
  slip0: number,
  contextFeature: AnnotationFeature,
  useJoinedContext = true
): ProductSet {
  const rcSeq = reverseComplement(seq);
  const contextStart0 = (useJoinedContext ? featureContextStart(contextFeature) : contextFeature.start) - 1;
  const contextEnd0 = useJoinedContext ? featureContextEnd(contextFeature) : contextFeature.end;
  const displayContextStart0 = contextFeature.start - 1;
  const displayContextEnd0 = contextFeature.end;
  const rcContextStart0 = seq.length - contextEnd0;
  const rcContextEnd0 = seq.length - contextStart0;
  const rcSlip0 = seq.length - 1 - slip0;

  if (rcSlip0 <= rcContextStart0 || rcSlip0 >= rcContextEnd0) {
    return emptyProductSet("PRF site is outside the minus-strand coding feature.");
  }

  const noShift = translateToStop(rcSeq.slice(rcContextStart0, rcContextEnd0));
  const upstreamNt = trimToCodonBoundary(rcSeq.slice(rcContextStart0, rcSlip0));
  const upstream = translate(upstreamNt, false);
  const contextLabel = featureTrackName(contextFeature);
  const contextMeta = `${contextLabel}; feature ${contextFeature.start}-${contextFeature.end}; strand -`;

  const buildShiftProduct = (nextShift: -1 | 1): ShiftProduct => {
    const downstreamStartRc0 = clamp(rcSlip0 + nextShift + 1, 0, rcSeq.length - 1);
    const downstreamResult = translateToStop(rcSeq.slice(downstreamStartRc0));
    const downstreamEndRc0 = downstreamStartRc0 + downstreamResult.aa.length * 3;
    const downstreamStart0 = Math.max(0, seq.length - downstreamEndRc0);
    const downstreamEnd0 = Math.min(seq.length, seq.length - downstreamStartRc0);
    return {
      shift: nextShift,
      upstream,
      downstream: downstreamResult.aa,
      fusion: `${upstream}|${downstreamResult.aa}`,
      stopMessage: downstreamResult.hitStop ? "Stopped at the next in-frame stop codon." : "No stop codon before end of sequence.",
      upstreamMeta: `${contextMeta}; upstream ${upstream.length.toLocaleString()} aa; downstream starts at nt ${downstreamEnd0}.`,
      downstreamStart0,
      downstreamEnd0,
      hitStop: downstreamResult.hitStop,
    };
  };

  return {
    ready: true,
    message: "",
    strand: "-",
    orfStart0: contextStart0,
    noShiftEnd0: contextEnd0,
    displayOrfStart0: displayContextStart0,
    displayNoShiftEnd0: displayContextEnd0,
    slip0,
    noShiftAa: noShift.aa,
    contextLabel,
    contextSource: "annotation",
    byShift: {
      [-1]: buildShiftProduct(-1),
      [1]: buildShiftProduct(1),
    }
  };
}

function computeHeuristicMinusStrandFrameshiftProducts(
  seq: string,
  slip0: number,
  searchWindow: number
): ProductSet {
  const rcSeq = reverseComplement(seq);
  const rcSlip0 = seq.length - 1 - slip0;
  const rcOrfStart0 = findContainingOrfStart(rcSeq, rcSlip0, searchWindow);
  if (rcOrfStart0 < 0) {
    return emptyProductSet(`No upstream ORF found within ${searchWindow.toLocaleString()} nt on the - strand.`);
  }

  const noShift = translateToStop(rcSeq.slice(rcOrfStart0));
  const rcNoShiftEnd0 = rcOrfStart0 + noShift.aa.length * 3;
  const contextStart0 = Math.max(0, seq.length - rcNoShiftEnd0);
  const contextEnd0 = Math.min(seq.length, seq.length - rcOrfStart0);
  const upstream = translate(rcSeq.slice(rcOrfStart0, rcSlip0), false);
  const contextLabel = "upstream ORF (- strand)";
  const orfStart1 = seq.length - rcOrfStart0;

  const buildShiftProduct = (nextShift: -1 | 1): ShiftProduct => {
    const downstreamStartRc0 = clamp(rcSlip0 + nextShift + 1, 0, rcSeq.length - 1);
    const downstreamResult = translateToStop(rcSeq.slice(downstreamStartRc0));
    const downstreamEndRc0 = downstreamStartRc0 + downstreamResult.aa.length * 3;
    const downstreamStart0 = Math.max(0, seq.length - downstreamEndRc0);
    const downstreamEnd0 = Math.min(seq.length, seq.length - downstreamStartRc0);
    return {
      shift: nextShift,
      upstream,
      downstream: downstreamResult.aa,
      fusion: `${upstream}|${downstreamResult.aa}`,
      stopMessage: downstreamResult.hitStop ? "Stopped at the next in-frame stop codon." : "No stop codon before end of sequence.",
      upstreamMeta: `ORF start near nt ${orfStart1}; strand -; upstream ${upstream.length.toLocaleString()} aa; downstream starts at nt ${downstreamEnd0}.`,
      downstreamStart0,
      downstreamEnd0,
      hitStop: downstreamResult.hitStop,
    };
  };

  return {
    ready: true,
    message: "",
    strand: "-",
    orfStart0: contextStart0,
    noShiftEnd0: contextEnd0,
    displayOrfStart0: contextStart0,
    displayNoShiftEnd0: contextEnd0,
    slip0,
    noShiftAa: noShift.aa,
    contextLabel,
    contextSource: "orf-search",
    byShift: {
      [-1]: buildShiftProduct(-1),
      [1]: buildShiftProduct(1),
    },
  };
}

function emptyProductSet(message: string): ProductSet {
  const emptyShift = (shift: -1 | 1): ShiftProduct => ({
    shift,
    upstream: "",
    downstream: "",
    fusion: "",
    stopMessage: "",
    upstreamMeta: "",
    downstreamStart0: 0,
    downstreamEnd0: 0,
    hitStop: false,
  });

  return {
    ready: false,
    message,
    strand: "+",
    orfStart0: 0,
    noShiftEnd0: 0,
    displayOrfStart0: 0,
    displayNoShiftEnd0: 0,
    slip0: 0,
    noShiftAa: "",
    contextLabel: "",
    contextSource: null,
    byShift: {
      [-1]: emptyShift(-1),
      [1]: emptyShift(1),
    }
  };
}

function productContextOptionsAtPosition(
  features: AnnotationFeature[],
  accessionId: string,
  position: number,
  preferredStrand: "+" | "-" = "+"
): ProductContextOption[] {
  return productContextCandidatesAtPosition(features, accessionId, position, preferredStrand).map((feature) => ({
    key: featureIdentity(feature),
    label: productContextOptionLabel(feature),
    feature,
  }));
}

function productContextCandidatesAtPosition(
  features: AnnotationFeature[],
  accessionId: string,
  position: number,
  preferredStrand: "+" | "-" = "+"
) {
  return featuresForRecord(features, accessionId)
    .filter((feature) => isCodingFeature(feature))
    .filter((feature) => feature.start <= position && feature.end >= position)
    .sort((a, b) => (
      productStrandRank(a, preferredStrand) - productStrandRank(b, preferredStrand)
      || productContextRank(a, position) - productContextRank(b, position)
      || productTypeRank(a) - productTypeRank(b)
      || productContextTransitionRank(a) - productContextTransitionRank(b)
      || featureLengthNt(b) - featureLengthNt(a)
      || a.start - b.start
    ));
}

function resolveAnnotatedProductContext(
  features: AnnotationFeature[],
  accessionId: string,
  position: number,
  productContextKey = AUTO_PRODUCT_CONTEXT_KEY,
  preferredStrand: "+" | "-" = "+"
) {
  const candidates = productContextCandidatesAtPosition(features, accessionId, position, preferredStrand);
  if (productContextKey !== AUTO_PRODUCT_CONTEXT_KEY) {
    const selected = candidates.find((feature) => featureIdentity(feature) === productContextKey);
    if (selected) return { feature: selected, explicit: true };
  }
  return { feature: candidates[0] ?? null, explicit: false };
}

function productContextOptionLabel(feature: AnnotationFeature) {
  const suffix = feature.isRibosomalSlippage ? "; ribosomal slippage" : "";
  return `${featureTrackName(feature)} (${feature.start.toLocaleString()}-${feature.end.toLocaleString()}${suffix})`;
}

function overlapContextTooltipContent(
  options: ProductContextOption[],
  position: number,
  productContextKey: string
): TooltipContent | null {
  if (options.length < 2) return null;

  const selected = productContextKey === AUTO_PRODUCT_CONTEXT_KEY
    ? options[0]
    : options.find((option) => option.key === productContextKey) ?? options[0];
  const prefix = productContextKey === AUTO_PRODUCT_CONTEXT_KEY ? "Auto context" : "Using";

  return {
    identity: `overlap-context:${position}:${selected.key}`,
    kind: "feature",
    title: "Overlapping coding annotations",
    lines: [
      `site ${position.toLocaleString()} lies within overlapping CDS annotations`,
      `${prefix}: ${selected.label}`,
      "auto keeps the earlier product through the overlap, then switches after that product ends",
      "click an overlapping protein/CDS bar to override the auto context for this site",
    ],
  };
}

function selectedOverlapContextTooltipContent(option: ProductContextOption, position: number): TooltipContent {
  return {
    identity: `overlap-context-selected:${position}:${option.key}`,
    kind: "feature",
    title: "Coding context selected",
    lines: [
      `site ${position.toLocaleString()} lies within overlapping CDS annotations`,
      `using: ${option.label}`,
      "this applies only to the current selected site",
    ],
  };
}

function selectedProductContextOption(options: ProductContextOption[], productContextKey: string) {
  if (productContextKey === AUTO_PRODUCT_CONTEXT_KEY) return null;
  return options.find((option) => option.key === productContextKey) ?? null;
}

function clickedOverlapContextChoice(options: ProductContextOption[], feature: AnnotationFeature) {
  if (options.length < 2) return null;
  const key = featureIdentity(feature);
  return options.find((option) => option.key === key)
    ?? options.find((option) => (
      option.feature.seqid === feature.seqid
      && option.feature.type === feature.type
      && option.feature.strand === feature.strand
      && option.feature.groupKey === feature.groupKey
    ))
    ?? null;
}

function featureContextStart(feature: AnnotationFeature) {
  return feature.contextStart ?? feature.start;
}

function featureContextEnd(feature: AnnotationFeature) {
  return feature.contextEnd ?? feature.end;
}

function productContextRank(feature: AnnotationFeature, position: number) {
  return feature.start < position && feature.end > position ? 0 : 1;
}

function productStrandRank(feature: AnnotationFeature, preferredStrand: "+" | "-") {
  if (feature.strand === preferredStrand) return 0;
  if (feature.strand === "+" || feature.strand === "-") return 1;
  return 2;
}

function productContextTransitionRank(feature: AnnotationFeature) {
  if (feature.strand === "-") return -feature.start;
  return feature.end;
}

function productTypeRank(feature: AnnotationFeature) {
  if (feature.type === "CDS" || feature.type === "ORF") return 0;
  if (feature.type === "gene") return 1;
  return 2;
}

function findContainingOrfStart(seq: string, slip0: number, searchWindow: number) {
  const frame = slip0 % 3;
  const searchStart = Math.max(frame, slip0 - searchWindow + ((frame - (slip0 - searchWindow)) % 3 + 3) % 3);
  let currentStart = -1;
  for (let i = searchStart; i + 2 < slip0; i += 3) {
    const codon = seq.slice(i, i + 3);
    if (codon === "ATG" && currentStart < 0) currentStart = i;
    if (currentStart >= 0 && isStop(codon)) currentStart = -1;
  }
  return currentStart;
}

function translate(nt: string, stopAtStop: boolean) {
  let aa = "";
  for (let i = 0; i + 2 < nt.length; i += 3) {
    const next = CODON_TABLE[nt.slice(i, i + 3)] ?? "X";
    if (next === "*" && stopAtStop) break;
    aa += next;
  }
  return aa.replace(/\*+$/, "");
}

function translateToStop(nt: string) {
  let aa = "";
  for (let i = 0; i + 2 < nt.length; i += 3) {
    const next = CODON_TABLE[nt.slice(i, i + 3)] ?? "X";
    if (next === "*") return { aa, hitStop: true };
    aa += next;
  }
  return { aa, hitStop: false };
}

function trimToCodonBoundary(nt: string) {
  const trim = nt.length % 3;
  return trim ? nt.slice(0, -trim) : nt;
}

function positionStepBase(anchor: number) {
  return ((Math.round(anchor) - 1) % POSITION_STEP_NT + POSITION_STEP_NT) % POSITION_STEP_NT + 1;
}

function snapPositionToCodonStep(position: number, anchor: number, length: number) {
  const safeAnchor = clamp(Math.round(anchor), 1, length);
  const safePosition = clamp(Math.round(position), 1, length);
  const snapped = safeAnchor + Math.round((safePosition - safeAnchor) / POSITION_STEP_NT) * POSITION_STEP_NT;
  return clamp(snapped, 1, length);
}

function frameLabelForShift(slip0: number, shift: -1 | 1, strand: "+" | "-" = "+") {
  const frame = ((slip0 + shift + 1) % 3 + 3) % 3;
  return `${strand}${frame + 1}`;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}

function clampView(view: ViewWindow, length: number): ViewWindow {
  const width = clamp(view.end - view.start + 1, MIN_ZOOM_WINDOW_NT, length);
  let start = Math.round(view.start);
  let end = start + width - 1;
  if (start < 1) {
    start = 1;
    end = width;
  }
  if (end > length) {
    end = length;
    start = Math.max(1, end - width + 1);
  }
  return { start, end };
}

function zoomView(view: ViewWindow, length: number, scale: number, focusPosition?: number) {
  const width = view.end - view.start + 1;
  const center = focusPosition === undefined
    ? view.start + width / 2
    : clamp(focusPosition, 1, length);
  const nextWidth = clamp(Math.round(width * scale), MIN_ZOOM_WINDOW_NT, length);
  return clampView({ start: Math.round(center - nextWidth / 2), end: Math.round(center + nextWidth / 2) }, length);
}

function centerViewOnPosition(position: number, view: ViewWindow, length: number) {
  const width = clamp(view.end - view.start + 1, MIN_ZOOM_WINDOW_NT, length);
  const start = Math.round(position - width / 2);
  return clampView({ start, end: start + width - 1 }, length);
}

function viewFromMinimapX(x: number, viewWidth: number, length: number, trackRight = TRACK_RIGHT) {
  const ratio = clamp((x - TRACK_LEFT) / Math.max(1, trackRight - TRACK_LEFT), 0, 1);
  const center = 1 + ratio * Math.max(1, length - 1);
  const width = clamp(viewWidth, MIN_ZOOM_WINDOW_NT, length);
  const start = Math.round(center - width / 2);
  return clampView({ start, end: start + width - 1 }, length);
}

function buildVisibleSixFrame(record: SixFrameRecord | null, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const fallback = { orfs: [] as Array<{ x: number; width: number }>, stops: [] as number[] };
  const visible: Record<string, typeof fallback> = {};

  for (const frame of FRAME_ORDER) {
    const frameData = record?.frames[frame];
    if (!frameData) {
      visible[frame] = fallback;
      continue;
    }
    visible[frame] = {
      orfs: mergeVisibleOrfs(frameData.orfs, frameData.stops, frame, view, trackRight),
      stops: thinVisibleStops(frameData.stops, frame, view, trackRight),
    };
  }

  return visible;
}

function mergeVisibleOrfs(
  orfs: SixFrameOrf[],
  stops: number[],
  frame: string,
  view: ViewWindow,
  trackRight = TRACK_RIGHT
) {
  const segments = orfs
    .map((orf) => displayOrfSpan(orf, stops, frame))
    .filter((orf) => orf.end >= orf.start && orf.end >= view.start && orf.start <= view.end)
    .map((orf) => {
      const x1 = clamp(spanStartToX(orf.start, view, trackRight), TRACK_LEFT, trackRight);
      const x2 = clamp(spanEndToX(orf.end, view, trackRight), TRACK_LEFT, trackRight);
      return { x1: Math.min(x1, x2), x2: Math.max(x1, x2) };
    })
    .sort((a, b) => a.x1 - b.x1);
  const merged: Array<{ x: number; width: number }> = [];

  for (const segment of segments) {
    const last = merged[merged.length - 1];
    if (last && segment.x1 <= last.x + last.width + 0.75) {
      last.width = Math.max(last.width, segment.x2 - last.x);
    } else {
      merged.push({ x: segment.x1, width: Math.max(1, segment.x2 - segment.x1) });
    }
  }

  return merged.slice(0, 750);
}

function displayOrfSpan(orf: SixFrameOrf, stops: number[], frame: string) {
  if (isValidCoordinate(orf.coding_start) && isValidCoordinate(orf.coding_end)) {
    return {
      start: Math.min(orf.coding_start, orf.coding_end),
      end: Math.max(orf.coding_start, orf.coding_end),
    };
  }
  return inferLegacyCodingSpan(orf, stops, frame);
}

function inferLegacyCodingSpan(orf: SixFrameOrf, stops: number[], frame: string) {
  const codingNtLength = Math.max(0, orf.aa.length * 3);
  const stopInside = stops
    .filter((stop) => stop >= orf.start && stop <= orf.end)
    .sort((a, b) => a - b);
  const isMinusFrame = frame.startsWith("-") || orf.strand === "-";

  if (codingNtLength === 0) {
    return { start: orf.start, end: orf.end };
  }

  if (isMinusFrame) {
    const stop = stopInside[0];
    return {
      start: Math.max(orf.start, stop !== undefined ? stop + 1 : orf.end - codingNtLength + 1),
      end: orf.end,
    };
  }

  const stop = stopInside[0];
  return {
    start: orf.start,
    end: Math.min(orf.end, stop !== undefined ? stop - 1 : orf.start + codingNtLength - 1),
  };
}

function isValidCoordinate(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value > 0;
}

function thinVisibleStops(stops: number[], frame: string, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const seen = new Set<number>();
  const visible: number[] = [];

  for (const stop of stops) {
    if (stop < view.start || stop > view.end) continue;
    const x = Math.round(stopBoundaryToX(stop, frame, view, trackRight) * 2) / 2;
    const key = Math.round(x * 2);
    if (seen.has(key)) continue;
    seen.add(key);
    visible.push(x);
    if (visible.length >= 900) break;
  }

  return visible;
}

function isMarkerAutoPanPoint(x: number, trackRight = TRACK_RIGHT) {
  const edgePanZone = 70;
  const leftBoundary = TRACK_LEFT + edgePanZone;
  const rightBoundary = trackRight - edgePanZone;
  return x < leftBoundary || x > rightBoundary;
}

function viewForMarkerDrag(x: number, view: ViewWindow, length: number, position: number, trackRight = TRACK_RIGHT, speed = 0.45) {
  const edgePanZone = 70;
  const leftBoundary = TRACK_LEFT + edgePanZone;
  const rightBoundary = trackRight - edgePanZone;
  const ntPerPx = Math.max(1, (view.end - view.start) / Math.max(1, trackRight - TRACK_LEFT));
  let deltaNt = 0;

  if (x < leftBoundary) {
    deltaNt = -Math.max(1, Math.round((leftBoundary - x) * ntPerPx * speed));
  } else if (x > rightBoundary) {
    deltaNt = Math.max(1, Math.round((x - rightBoundary) * ntPerPx * speed));
  }

  if (!deltaNt) return view;
  const nextView = clampView({ start: view.start + deltaNt, end: view.end + deltaNt }, length);
  return position >= nextView.start && position <= nextView.end ? nextView : view;
}

function positionToX(position: number, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const width = Math.max(1, view.end - view.start);
  return TRACK_LEFT + ((position - view.start) / width) * (trackRight - TRACK_LEFT);
}

function spanStartToX(position: number, view: ViewWindow, trackRight = TRACK_RIGHT) {
  return positionToX(position - 0.5, view, trackRight);
}

function spanEndToX(position: number, view: ViewWindow, trackRight = TRACK_RIGHT) {
  return positionToX(position + 0.5, view, trackRight);
}

function stopBoundaryToX(stop: number, frame: string, view: ViewWindow, trackRight = TRACK_RIGHT) {
  return positionToX(frame.startsWith("-") ? stop + 0.5 : stop - 0.5, view, trackRight);
}

function xToPosition(x: number, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const width = Math.max(1, view.end - view.start);
  return Math.round(view.start + (clamp(x, TRACK_LEFT, trackRight) - TRACK_LEFT) / Math.max(1, trackRight - TRACK_LEFT) * width);
}

function isCoordinateArea(x: number, y: number, trackRight = TRACK_RIGHT) {
  const inGenomeX = x >= TRACK_LEFT && x <= trackRight;
  const inFeatureBands = y >= FEATURE_HIT_TOP && y <= FEATURE_HIT_BOTTOM;
  const inProductBands = y >= PRODUCTS_REGION_Y && y <= PRODUCTS_REGION_Y + PRODUCTS_REGION_HEIGHT;
  const inProbabilityBand = y >= PROBABILITY_REGION_Y && y <= PROBABILITY_REGION_Y + PROBABILITY_REGION_HEIGHT;
  const inFrameBands = y >= FRAMES_REGION_Y && y <= FRAMES_REGION_Y + FRAMES_REGION_HEIGHT;
  return inGenomeX && (inFeatureBands || inProductBands || inProbabilityBand || inFrameBands);
}

function isFeatureTrackArea(x: number, y: number, trackRight = TRACK_RIGHT) {
  return x >= TRACK_LEFT && x <= trackRight && y >= FEATURE_HIT_TOP && y <= FEATURE_HIT_BOTTOM;
}

function isProbabilityTrackArea(x: number, y: number, trackRight = TRACK_RIGHT) {
  return x >= TRACK_LEFT
    && x <= trackRight
    && y >= PROBABILITY_REGION_Y
    && y <= PROBABILITY_REGION_Y + PROBABILITY_REGION_HEIGHT;
}

function isSelectedCursorArea(x: number, y: number, markerX: number) {
  return Math.abs(x - markerX) <= 10 && y >= FEATURE_REGION_Y && y <= PRODUCTS_REGION_Y + PRODUCTS_REGION_HEIGHT;
}

function isMinimapArea(x: number, y: number, trackRight = TRACK_RIGHT) {
  const inGenomeX = x >= TRACK_LEFT && x <= trackRight;
  const inMinimapBand = y >= MINIMAP_REGION_Y && y <= MINIMAP_REGION_Y + MINIMAP_REGION_HEIGHT;
  return inGenomeX && inMinimapBand;
}

function isTrackWheelArea(x: number, y: number, trackRight = TRACK_RIGHT) {
  const inGenomeX = x >= TRACK_LEFT && x <= trackRight;
  const inTrackPanel = y >= FEATURE_HIT_TOP && y <= MINIMAP_REGION_Y + MINIMAP_REGION_HEIGHT;
  return inGenomeX && inTrackPanel;
}

function svgPoint(event: { clientX: number; clientY: number }, svg: SVGSVGElement | null, svgWidth = SVG_WIDTH) {
  if (!svg) return { x: 0, y: 0, inViewBox: false };
  const rect = svg.getBoundingClientRect();
  const localX = event.clientX - rect.left;
  const localY = event.clientY - rect.top;
  const inViewBox = localX >= 0 && localX <= rect.width && localY >= 0 && localY <= rect.height;

  return {
    x: clamp((localX / rect.width) * svgWidth, 0, svgWidth),
    y: clamp((localY / rect.height) * SVG_HEIGHT, 0, SVG_HEIGHT),
    inViewBox,
  };
}

function tooltipTransform(
  x: number,
  y: number,
  tooltipWidth: number,
  tooltipHeight: number,
  svgWidth = SVG_WIDTH
) {
  const horizontalGap = 22;
  const verticalGap = 22;
  const maxX = Math.max(8, svgWidth - tooltipWidth - 8);
  const maxY = Math.max(8, SVG_HEIGHT - tooltipHeight - 8);
  const tooltipX = x + horizontalGap + tooltipWidth > svgWidth - 8
    ? x - tooltipWidth - horizontalGap
    : x + horizontalGap;
  const tooltipY = y - tooltipHeight - verticalGap < 8
    ? y + verticalGap
    : y - tooltipHeight - verticalGap;
  return `translate(${clamp(tooltipX, 8, maxX)} ${clamp(tooltipY, 8, maxY)})`;
}

function tooltipLines(tooltip: TrackTooltipState) {
  return tooltip.lines;
}

function detailNoticeLines(title: string) {
  return ["Details shown below.", title];
}

function emptyTooltipContent(position: number): TooltipContent {
  return {
    identity: `empty:${position}`,
    kind: "empty",
    lines: [`pos ${position.toLocaleString()}`, "no protein or ORF block at cursor"],
  };
}

function featureTooltipContent(feature: AnnotationFeature, position: number, sequence: string): TooltipContent {
  const ntSequence = featureSequence(feature, sequence);
  const aaSequence = ntSequence ? translate(ntSequence, false) : "";
  const lines = [featureTrackName(feature)];
  const offset = featureOffsetAtPosition(feature, position);
  const codonIndex = offset > 0 ? Math.floor((offset - 1) / 3) + 1 : null;
  lines.push(`${feature.type}, ${feature.strand} strand, frame ${featureReadingFrameLabel(feature)}`);
  lines.push(aaSequence ? `Protein sequence ${compactSequence(aaSequence, 72)}` : "Protein sequence unavailable");
  lines.push(`${aaSequence.length.toLocaleString()} amino acids`);
  if (codonIndex) lines.push(`cursor is near codon ${codonIndex.toLocaleString()}`);
  return {
    identity: `feature:${featureIdentity(feature)}:${position}`,
    kind: "feature",
    title: featureTrackName(feature),
    lines,
  };
}

function productTooltipContent(
  products: ProductSet,
  selectedShift: -1 | 1,
  x: number,
  y: number,
  position: number,
  view: ViewWindow,
  trackRight: number
): TooltipContent | null {
  if (!products.ready) return null;

  const upstreamSpan = productUpstreamSpan(products);
  const minusDownstreamSpan = productDisplayDownstreamSpan(products, products.byShift[-1]);
  const plusDownstreamSpan = productDisplayDownstreamSpan(products, products.byShift[1]);
  const productSegments = [
    {
      key: "no-shift",
      label: "No-PRF product",
      detail: `${products.contextLabel}; 0-frame translation`,
      start0: products.displayOrfStart0,
      end0: products.displayNoShiftEnd0,
      y: PRODUCT_ROW_NO_Y,
      aaLength: products.noShiftAa.length,
      aaSequence: products.noShiftAa,
    },
    {
      key: "minus-upstream",
      label: `${frameshiftShiftLabel(-1)} upstream portion`,
      detail: "shared 0-frame sequence before the slip site",
      start0: upstreamSpan.start0,
      end0: upstreamSpan.end0,
      shift: -1 as const,
      y: PRODUCT_ROW_MINUS_Y,
      aaLength: products.byShift[-1].upstream.length,
      aaSequence: products.byShift[-1].upstream,
    },
    {
      key: "minus-downstream",
      label: `${frameshiftShiftLabel(-1)} downstream portion`,
      detail: `new frame ${frameLabelForShift(products.slip0, -1, products.strand)} after ${frameshiftShiftLabel(-1)}`,
      start0: minusDownstreamSpan.start0,
      end0: minusDownstreamSpan.end0,
      translatedStart0: products.byShift[-1].downstreamStart0,
      shift: -1 as const,
      y: PRODUCT_ROW_MINUS_Y,
      aaLength: products.byShift[-1].downstream.length,
      aaSequence: products.byShift[-1].downstream,
    },
    {
      key: "plus-upstream",
      label: `${frameshiftShiftLabel(1)} upstream portion`,
      detail: "shared 0-frame sequence before the slip site",
      start0: upstreamSpan.start0,
      end0: upstreamSpan.end0,
      shift: 1 as const,
      y: PRODUCT_ROW_PLUS_Y,
      aaLength: products.byShift[1].upstream.length,
      aaSequence: products.byShift[1].upstream,
    },
    {
      key: "plus-downstream",
      label: `${frameshiftShiftLabel(1)} downstream portion`,
      detail: `new frame ${frameLabelForShift(products.slip0, 1, products.strand)} after ${frameshiftShiftLabel(1)}`,
      start0: plusDownstreamSpan.start0,
      end0: plusDownstreamSpan.end0,
      translatedStart0: products.byShift[1].downstreamStart0,
      shift: 1 as const,
      y: PRODUCT_ROW_PLUS_Y,
      aaLength: products.byShift[1].downstream.length,
      aaSequence: products.byShift[1].downstream,
    },
  ];

  for (const segment of productSegments) {
    const hit = productSegmentHit(segment.start0, segment.end0, segment.y, x, y, view, trackRight);
    if (!hit) continue;
    return {
      identity: `product:${segment.key}:${position}`,
      kind: "product",
      title: segment.label,
      shift: segment.shift,
      lines: [
        segment.label,
        segment.detail,
        `Protein sequence ${compactSequence(segment.aaSequence, 72) || "unavailable"}`,
        `${segment.aaLength.toLocaleString()} amino acids in this portion`,
      ],
    };
  }
  return null;
}

function productSegmentHit(
  start0: number,
  end0: number,
  rowY: number,
  x: number,
  y: number,
  view: ViewWindow,
  trackRight: number
) {
  const start1 = start0 + 1;
  const end1 = Math.max(start1, end0);
  if (end1 < view.start || start1 > view.end) return null;
  const x1 = clamp(positionToX(start1, view, trackRight), TRACK_LEFT, trackRight);
  const x2 = clamp(positionToX(end1, view, trackRight), TRACK_LEFT, trackRight);
  const left = Math.min(x1, x2);
  const right = Math.max(x1, x2);
  if (x < left || x > right || y < rowY || y > rowY + PRODUCT_ROW_HEIGHT) return null;
  return { start1, end1 };
}

function sixFrameTooltipContent(
  record: SixFrameRecord | null,
  x: number,
  y: number,
  position: number,
  view: ViewWindow,
  trackRight: number
): TooltipContent | null {
  if (!record) return null;

  for (const [index, frame] of FRAME_ORDER.entries()) {
    const rowY = FRAME_FIRST_ROW_Y + index * FRAME_ROW_GAP;
    if (y < rowY - 8 || y > rowY + 8) continue;
    const frameData = record.frames[frame];
    if (!frameData) return null;

    const hitOrf = frameData.orfs
      .map((orf) => ({ orf, span: displayOrfSpan(orf, frameData.stops, frame) }))
      .filter(({ span }) => span.end >= span.start && span.end >= view.start && span.start <= view.end)
      .find(({ span }) => {
        const x1 = clamp(spanStartToX(span.start, view, trackRight), TRACK_LEFT, trackRight);
        const x2 = clamp(spanEndToX(span.end, view, trackRight), TRACK_LEFT, trackRight);
        return x >= Math.min(x1, x2) && x <= Math.max(x1, x2);
      });
    if (!hitOrf) return null;

    const { orf, span } = hitOrf;
    return {
      identity: `sixframe:${frame}:${span.start}:${span.end}:${position}`,
      kind: "six-frame",
      title: `6-frame ORF ${frame}`,
      lines: [
        `6-frame ORF ${frame}`,
        `Protein sequence ${compactSequence(orf.aa, 72)}`,
        `${orf.aa.length.toLocaleString()} amino acids; red ticks are stop codons`,
      ],
    };
  }
  return null;
}

function tooltipDimensions(lines: string[], svgWidth: number) {
  const longestLine = Math.max(...lines.map((line) => line.length));
  const maxWidth = Math.max(TOOLTIP_MIN_WIDTH, svgWidth - 16);
  const width = clamp(
    Math.ceil(longestLine * TOOLTIP_CHAR_WIDTH + TOOLTIP_PADDING_X * 2),
    TOOLTIP_MIN_WIDTH,
    maxWidth
  );
  const height = TOOLTIP_PADDING_Y * 2 + lines.length * TOOLTIP_LINE_HEIGHT;
  return { width, height };
}

function splitTooltipFeature(feature: string | null) {
  if (!feature) return ["", ""];

  const cleaned = feature.replace(/\s+/g, " ").trim();
  const match = cleaned.match(/^(.*)\s+\(([^()]*)\)$/);
  if (!match) return [cleaned, ""];

  return [
    match[1],
    match[2],
  ];
}

function isStop(codon: string) {
  return codon === "TAA" || codon === "TAG" || codon === "TGA";
}

function getSixFrameRecord(payload: SixFramePayload, accessionId: string): SixFrameRecord | null {
  if ("records" in payload) {
    return payload.records[accessionId] ?? null;
  }
  return payload;
}

function parseGffFeatures(text: string): AnnotationFeature[] {
  const rawFeatures: AnnotationFeature[] = [];

  for (const line of text.split(/\r?\n/)) {
    if (!line || line.startsWith("#")) continue;
    const fields = line.split("\t");
    if (fields.length < 9) continue;

    const [seqid, , type, rawStart, rawEnd, , rawStrand, , rawAttributes] = fields;
    if (type === "source") continue;
    const start = Number(rawStart);
    const end = Number(rawEnd);
    if (!Number.isFinite(start) || !Number.isFinite(end)) continue;
    const normalizedStart = Math.min(start, end);
    const normalizedEnd = Math.max(start, end);

    const attributes = parseGffAttributes(rawAttributes);
    const strand = rawStrand === "+" || rawStrand === "-" ? rawStrand : ".";
    const label = firstPresent(attributes, ["Name", "gene", "locus_tag", "ID", "product"]) || type;
    const product = firstPresent(attributes, ["product", "Note", "description"]) || "";
    const isRibosomalSlippage = attributes.exception?.toLowerCase().includes("ribosomal slippage") ?? false;
    const groupKey = isCodingFeatureType(type)
      ? firstPresent(attributes, ["protein_id", "ID", "Name", "Parent", "product"]) || `${type}:${label}`
      : `${type}:${label}:${start}:${end}`;
    rawFeatures.push({
      seqid,
      type,
      start: normalizedStart,
      end: normalizedEnd,
      displayStart: normalizedStart,
      displayEnd: normalizedEnd,
      strand,
      label,
      product,
      groupKey,
      isRibosomalSlippage,
      continuesLeft: false,
      continuesRight: false,
    });
  }

  markSplitFeatureContinuations(rawFeatures);

  const codingSpans = new Set(
    rawFeatures
      .filter((feature) => feature.type === "CDS" || feature.type === "ORF")
      .map((feature) => `${feature.seqid}:${feature.start}:${feature.end}:${feature.strand}`)
  );

  return rawFeatures.filter((feature) => (
    !(feature.type === "gene" && codingSpans.has(`${feature.seqid}:${feature.start}:${feature.end}:${feature.strand}`))
    && !isSharedSlippageLeadIn(feature, rawFeatures)
  ));
}

function parseGffAttributes(raw: string) {
  const attributes: Record<string, string> = {};
  for (const part of raw.split(";")) {
    const [key, ...rest] = part.split("=");
    if (!key || rest.length === 0) continue;
    attributes[key] = decodeGffValue(rest.join("="));
  }
  return attributes;
}

function isCodingFeatureType(type: string) {
  return type === "CDS" || type === "ORF" || type === "gene";
}

function isSharedSlippageLeadIn(feature: AnnotationFeature, features: AnnotationFeature[]) {
  if (!feature.isRibosomalSlippage || !feature.continuesRight || feature.continuesLeft) return false;
  if (feature.type !== "CDS" && feature.type !== "ORF") return false;

  return features.some((candidate) => (
    candidate !== feature
    && isCodingFeature(candidate)
    && !candidate.isRibosomalSlippage
    && candidate.seqid === feature.seqid
    && candidate.strand === feature.strand
    && candidate.start === feature.start
    && candidate.end >= feature.end
  ));
}

function markSplitFeatureContinuations(features: AnnotationFeature[]) {
  const groups = new Map<string, AnnotationFeature[]>();
  for (const feature of features) {
    if (!isCodingFeature(feature)) continue;
    const key = `${feature.seqid}|${feature.strand}|${feature.type}|${feature.groupKey}`;
    const group = groups.get(key) ?? [];
    group.push(feature);
    groups.set(key, group);
  }

  for (const group of groups.values()) {
    if (group.length < 2) continue;
    group.sort((a, b) => a.start - b.start || a.end - b.end);
    const groupStart = Math.min(...group.map((feature) => feature.start));
    const groupEnd = Math.max(...group.map((feature) => feature.end));
    for (const feature of group) {
      feature.contextStart = groupStart;
      feature.contextEnd = groupEnd;
    }
    for (let index = 0; index < group.length - 1; index += 1) {
      const current = group[index];
      const next = group[index + 1];
      if (next.start - current.end > 30) continue;
      current.continuesRight = true;
      next.continuesLeft = true;
    }
  }
}

function decodeGffValue(value: string) {
  try {
    return decodeURIComponent(value.replace(/\+/g, "%20"));
  } catch {
    return value;
  }
}

function firstPresent(attributes: Record<string, string>, keys: string[]) {
  for (const key of keys) {
    const value = attributes[key]?.trim();
    if (value) return value;
  }
  return "";
}

function buildVisibleFeatures(features: AnnotationFeature[], accessionId: string, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const projectedFeatures = featuresForRecord(features, accessionId)
    .filter((feature) => featureRow(feature) !== null)
    .filter((feature) => featureDisplayEnd(feature) >= view.start && featureDisplayStart(feature) <= view.end)
    .sort((a, b) => (
      featureRowRank(a) - featureRowRank(b)
      || featureDisplayStart(a) - featureDisplayStart(b)
      || featureDisplayEnd(a) - featureDisplayEnd(b)
    ))
    .slice(0, 500)
    .map((feature) => {
      const displayStart = featureDisplayStart(feature);
      const displayEnd = featureDisplayEnd(feature);
      const x1 = clamp(positionToX(displayStart, view, trackRight), TRACK_LEFT, trackRight);
      const x2 = clamp(positionToX(displayEnd, view, trackRight), TRACK_LEFT, trackRight);
      return {
        ...feature,
        row: feature.strand === "-" ? "-" as const : "+" as const,
        frame: featureFrame(feature),
        lane: 0,
        x: Math.min(x1, x2),
        width: Math.max(1, Math.abs(x2 - x1)),
        clippedStart: displayStart < view.start,
        clippedEnd: displayEnd > view.end,
      };
    });
  return assignVisibleFeatureLanes(projectedFeatures, view, trackRight);
}

function assignVisibleFeatureLanes(features: VisibleAnnotationFeature[], view: ViewWindow, trackRight = TRACK_RIGHT) {
  const previousByRow = new Map<VisibleAnnotationFeature["row"], Array<{ start: number; end: number }>>();

  return features.map((feature) => {
    const displayStart = featureDisplayStart(feature);
    const displayEnd = featureDisplayEnd(feature);
    const visibleStart = Math.max(displayStart, view.start);
    const visibleEnd = Math.min(displayEnd, view.end);
    const previousFeatures = previousByRow.get(feature.row) ?? [];
    const overlapIntervals = mergeFeatureIntervals(
      previousFeatures
        .map((previous) => ({
          start: Math.max(visibleStart, previous.start),
          end: Math.min(visibleEnd, previous.end),
        }))
        .filter((interval) => interval.start <= interval.end)
    );
    const segments = overlapIntervals.length
      ? splitVisibleFeatureSegments(visibleStart, visibleEnd, overlapIntervals, view, trackRight)
      : [projectFeatureSegment(visibleStart, visibleEnd, 0, view, trackRight)];
    const primarySegment = segments.reduce((best, segment) => (
      segment.width > best.width ? segment : best
    ), segments[0]);

    previousFeatures.push({ start: displayStart, end: displayEnd });
    previousByRow.set(feature.row, previousFeatures);
    return { ...feature, lane: primarySegment.lane, segments };
  });
}

function splitVisibleFeatureSegments(
  visibleStart: number,
  visibleEnd: number,
  overlapIntervals: Array<{ start: number; end: number }>,
  view: ViewWindow,
  trackRight = TRACK_RIGHT
) {
  const segments: VisibleFeatureSegment[] = [];
  let cursor = visibleStart;

  for (const overlap of overlapIntervals) {
    if (cursor < overlap.start) {
      segments.push(projectFeatureSegment(cursor, overlap.start - 1, 0, view, trackRight));
    }
    segments.push(projectFeatureSegment(overlap.start, overlap.end, 1, view, trackRight));
    cursor = overlap.end + 1;
  }

  if (cursor <= visibleEnd) {
    segments.push(projectFeatureSegment(cursor, visibleEnd, 0, view, trackRight));
  }

  return segments.length ? segments : [projectFeatureSegment(visibleStart, visibleEnd, 0, view, trackRight)];
}

function projectFeatureSegment(start: number, end: number, lane: number, view: ViewWindow, trackRight = TRACK_RIGHT): VisibleFeatureSegment {
  const x1 = clamp(positionToX(start, view, trackRight), TRACK_LEFT, trackRight);
  const x2 = clamp(positionToX(end, view, trackRight), TRACK_LEFT, trackRight);
  return {
    start,
    end,
    lane,
    x: Math.min(x1, x2),
    width: Math.max(1, Math.abs(x2 - x1)),
  };
}

function probabilityTrackTooltipContent(
  tracks: TrackBundle | null,
  state: ProbabilityTrackState,
  x: number,
  y: number,
  position: number,
  trackRight = TRACK_RIGHT
): TooltipContent | null {
  if (!isProbabilityTrackArea(x, y, trackRight)) return null;
  if (state === "loading") {
    return {
      identity: "probability:loading",
      kind: "empty",
      lines: ["Per-nucleotide probability", "Loading values…"],
    };
  }
  if (!tracks) {
    return {
      identity: "probability:unavailable",
      kind: "empty",
      lines: ["Per-nucleotide probability", "Values are unavailable for this record."],
    };
  }
  const index0 = clamp(position - 1, 0, tracks.length - 1);
  return {
    identity: `probability:${position}`,
    kind: "empty",
    lines: [
      `pos ${position.toLocaleString()}`,
      `P(-1 PRF): ${formatPercent(safeProbability(tracks.minus1[index0]))}`,
      `P(+1 PRF): ${formatPercent(safeProbability(tracks.plus1[index0]))}`,
    ],
  };
}

function mergeFeatureIntervals(intervals: Array<{ start: number; end: number }>) {
  if (intervals.length < 2) return intervals;
  const sorted = [...intervals].sort((a, b) => a.start - b.start || a.end - b.end);
  const merged: Array<{ start: number; end: number }> = [];

  for (const interval of sorted) {
    const last = merged[merged.length - 1];
    if (!last || interval.start > last.end + 1) {
      merged.push({ ...interval });
      continue;
    }
    last.end = Math.max(last.end, interval.end);
  }

  return merged;
}

function featureDisplayStart(feature: Pick<AnnotationFeature, "start" | "displayStart">) {
  return feature.displayStart ?? feature.start;
}

function featureDisplayEnd(feature: Pick<AnnotationFeature, "end" | "displayEnd">) {
  return feature.displayEnd ?? feature.end;
}

function hitVisibleFeature(features: VisibleAnnotationFeature[], x: number, y: number) {
  return features
    .map((feature) => {
      const halfHeight = featureRowHeight(feature.row) / 2 + 3;
      const segments = feature.segments?.length
        ? feature.segments
        : [{ x: feature.x, width: feature.width, lane: feature.lane }];

      let bestDistance: number | null = null;
      for (const segment of segments) {
        const rowY = featureGlyphY({ row: feature.row, lane: segment.lane });
        if (
          x >= segment.x
          && x <= segment.x + segment.width
          && y >= rowY - halfHeight
          && y <= rowY + halfHeight
        ) {
          const distance = Math.abs(y - rowY);
          bestDistance = bestDistance === null ? distance : Math.min(bestDistance, distance);
        }
      }
      return bestDistance === null ? null : { feature, distance: bestDistance };
    })
    .filter((hit): hit is { feature: VisibleAnnotationFeature; distance: number } => hit !== null)
    .sort((a, b) => (
      a.distance - b.distance
      || featureRowRank(a.feature) - featureRowRank(b.feature)
      || featureLengthNt(a.feature) - featureLengthNt(b.feature)
      || a.feature.start - b.feature.start
    ))[0]?.feature ?? null;
}

function featureIdentity(feature: AnnotationFeature | null) {
  if (!feature) return "";
  return `${feature.seqid}:${feature.type}:${feature.start}:${feature.end}:${feature.strand}:${feature.groupKey}`;
}

function featureContinuationKey(feature: Pick<AnnotationFeature, "seqid" | "strand" | "type" | "groupKey" | "continuesLeft" | "continuesRight">) {
  if (!feature.continuesLeft && !feature.continuesRight) return null;
  return `${feature.seqid}|${feature.strand}|${feature.type}|${feature.groupKey}`;
}

function featuresForRecord(features: AnnotationFeature[], accessionId: string) {
  const exact = features.filter((feature) => feature.seqid === accessionId);
  return exact.length > 0 ? exact : features;
}

function featureAtPosition(features: AnnotationFeature[], accessionId: string, position: number) {
  return featuresForRecord(features, accessionId)
    .filter((feature) => featureRow(feature) !== null)
    .filter((feature) => featureDisplayStart(feature) <= position && featureDisplayEnd(feature) >= position)
    .sort((a, b) => (
      featureRowRank(a) - featureRowRank(b)
      || (featureDisplayEnd(a) - featureDisplayStart(a)) - (featureDisplayEnd(b) - featureDisplayStart(b))
    ))[0] ?? null;
}

function featureRow(feature: AnnotationFeature): VisibleAnnotationFeature["row"] | null {
  if (isCodingFeature(feature) && feature.strand === "+") return "+";
  if (isCodingFeature(feature) && feature.strand === "-") return "-";
  return null;
}

function featureRowRank(feature: AnnotationFeature) {
  const row = featureRow(feature);
  if (row === "+") return 0;
  if (row === "-") return 1;
  return 2;
}

function isCodingFeature(feature: AnnotationFeature) {
  return feature.type === "CDS" || feature.type === "ORF" || feature.type === "gene";
}

function featureFrame(feature: AnnotationFeature): 0 | 1 | 2 {
  const anchor = feature.strand === "-" ? feature.end : feature.start;
  return ((anchor - 1) % 3) as 0 | 1 | 2;
}

function featureDisplayName(feature: Pick<AnnotationFeature, "label" | "product" | "type" | "strand" | "start" | "end">) {
  const name = feature.product && feature.product !== feature.label
    ? `${feature.label} / ${feature.product}`
    : feature.label;
  return `${name} (${feature.type}, ${feature.strand} ${feature.start.toLocaleString()}-${feature.end.toLocaleString()})`;
}

function featureReadingFrameLabel(feature: AnnotationFeature) {
  if (feature.strand === "+") return `+${featureFrame(feature) + 1}`;
  if (feature.strand === "-") return `-${featureFrame(feature) + 1}`;
  return ".";
}

function featureLengthNt(feature: Pick<AnnotationFeature, "start" | "end">) {
  return Math.max(0, feature.end - feature.start + 1);
}

function featureOffsetAtPosition(feature: AnnotationFeature, position: number) {
  if (position < feature.start || position > feature.end) return 0;
  if (feature.strand === "-") return feature.end - position + 1;
  return position - feature.start + 1;
}

function featureSequence(feature: AnnotationFeature, sequence: string) {
  const seq = sequence.toUpperCase().replaceAll("U", "T");
  if (!seq) return "";
  const start = clamp(feature.start, 1, seq.length);
  const end = clamp(feature.end, start, seq.length);
  const nt = seq.slice(start - 1, end).replace(/[^ACGTN]/g, "N");
  return feature.strand === "-" ? reverseComplement(nt) : nt;
}

function reverseComplement(nt: string) {
  const complement: Record<string, string> = { A: "T", C: "G", G: "C", T: "A", N: "N" };
  let rc = "";
  for (let index = nt.length - 1; index >= 0; index -= 1) {
    rc += complement[nt[index]] ?? "N";
  }
  return rc;
}

function compactSequence(seq: string, maxLength: number) {
  if (!seq) return "";
  if (seq.length <= maxLength) return seq;
  const headLength = Math.max(1, Math.floor(maxLength * 0.65));
  const tailLength = Math.max(1, maxLength - headLength - 3);
  return `${seq.slice(0, headLength)}...${seq.slice(seq.length - tailLength)}`;
}

function fitFeatureLabelToWidth(label: string, availableWidth: number) {
  const cleaned = label.replace(/\s+/g, " ");
  const maxLength = Math.floor(availableWidth / FEATURE_LABEL_CHAR_WIDTH);
  if (maxLength <= 0) return "";
  return cleaned.length > maxLength ? `${cleaned.slice(0, Math.max(1, maxLength - 3))}...` : cleaned;
}

function labelType(type: Peak["type"]) {
  if (type === -1) return "-1";
  if (type === 1) return "+1";
  return "0";
}

function peakClassProbability(peak: Peak): number | null | undefined {
  if (peak.type === -1) return peak.minus1_PRF_prob;
  if (peak.type === 1) return peak.plus1_PRF_prob;
  return peak.no_PRF_prob;
}

function peakPredictionSummary(peak: Peak) {
  if (peak.source === "gff_ribosomal_slippage") {
    return `annotated shift ${labelType(peak.type)}`;
  }

  const call = peak.type === 0 ? "no PRF" : `shift ${labelType(peak.type)}`;
  const probability = peakClassProbability(peak);
  if (probability !== undefined) {
    const probabilityLabel = peak.type === 0 ? "P(0)" : `P(${labelType(peak.type)} PRF)`;
    return `${call} / ${probabilityLabel} ${formatPercent(probability)}`;
  }
  return `${call} / P(any PRF) ${formatPercent(peak.prob)}`;
}

function isValidPeak(peak: Peak) {
  return Number.isFinite(peak.pos) && peak.pos >= 1;
}

function isPrfCall(peak: Peak) {
  return peak.type === -1 || peak.type === 1;
}

function frameshiftShiftLabel(shift: -1 | 1) {
  return `frameshift ${labelType(shift)}`;
}

function peakSourceLabel(peak: Peak) {
  if (peak.source === "gff_ribosomal_slippage") return "annotated PRF site";
  return peak.type === 0 ? "ranked no-PRF candidate" : "predicted PRF site";
}

function formatProb(value: number | null) {
  return value === null ? "n/a" : value.toFixed(3);
}

function formatPercent(value: number | null) {
  return value === null ? "n/a" : `${(value * 100).toFixed(1)}%`;
}

function formatProbRaw(value: number | null) {
  return value === null ? "n/a" : value.toFixed(6);
}

function formatProbabilityDetail(value: number | null) {
  return value === null ? "n/a" : `${formatPercent(value)} (${formatProbRaw(value)})`;
}
