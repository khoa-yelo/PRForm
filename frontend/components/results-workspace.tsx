"use client";

import Link from "next/link";
import { PointerEvent, ReactNode, WheelEvent as ReactWheelEvent, useCallback, useEffect, useMemo, useRef, useState } from "react";

import { ApiError, apiJson, apiUrl, JobStatus, JobWarning, Peak, RecordResult, ResultsPayload } from "../lib/api";

const MAX_SITE_SCORE_LABEL = "Maximum per-position P(PRF)";
const MAX_SITE_SCORE_DESCRIPTION = "Largest P(-1) + P(+1) at a single position in the displayed model tracks. This is not a calibrated whole-sequence probability.";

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
  phase: number;
  phaseKnown: boolean;
  segmentCount?: number;
  /** Every piece of a gene split across several GFF rows, in reading order. */
  pieces?: FeaturePiece[];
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

type FeaturePiece = {
  start: number;
  end: number;
  phase: number;
  phaseKnown: boolean;
};

/**
 * A gene's pieces joined in reading order (most genes have one piece), followed
 * by the genome after its last piece. `oriented0[t]` is the oriented genome
 * index of letter `t`; a base shared by two pieces appears twice.
 */
type ReadingTranscript = {
  seq: string;
  oriented0: Int32Array;
  /** Index where each piece starts. */
  pieceStarts: number[];
  piecesEnd: number;
};

/** What a preview reads: a gene in its own orientation, or an ORF found without annotation. */
type ReadingContext = {
  strand: "+" | "-";
  /** The gene's pieces in reading order. */
  pieces: FeaturePiece[];
  label: string;
  source: "annotation" | "orf-search";
};

type ProductReading = {
  transcript: ReadingTranscript;
  codingStart: number;
  /** Transcript index just after the codon after which the frame shifts. */
  boundary: number;
  pieceCount: number;
  /** Genome intervals the transcript covers (1-based, inclusive), for drawing bars only over pieces. */
  coverage: Array<{ start1: number; end1: number }>;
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
  downstreamStartOriented0: number;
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
  sequenceLength: number;
  frameStartOriented0: number | null;
  suggestedBoundary1: number | null;
  /** The selected position, when it is inside a codon and slip0 is that codon's last base instead. */
  insideCodonSite1?: number;
  /** The gene the product was read along; set on every built product. */
  reading?: ProductReading;
  noShiftAa: string;
  contextLabel: string;
  contextSource: ReadingContext["source"] | null;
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
  /** Strand the codon is read on; a - strand codon reads right to left on screen. */
  strand?: "+" | "-";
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
const REGION_LEFT = 12;
const REGION_RIGHT_PADDING = 16;
const TRACK_LEFT = 112;
const TRACK_RIGHT = 984;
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
// Typography sets the row geometry; all layers and hit areas use these metrics.
const CODON_FONT_MIN_PX = 12;
const CODON_FONT_MAX_PX = 16;
const CODON_TEXT_PADDING_PX = 4;
const CODON_CHARACTER_WIDTH_EM = 0.65;
const CODON_LINE_HEIGHT = CODON_FONT_MAX_PX * 1.25;
const CODON_LABEL_MIN_WIDTH = 3 * CODON_FONT_MIN_PX * CODON_CHARACTER_WIDTH_EM + 2 * CODON_TEXT_PADDING_PX;
const PRODUCTS_REGION_Y = 202;
const PRODUCTS_BADGE_Y = PRODUCTS_REGION_Y + 8;
const PRODUCTS_BADGE_TEXT_Y = PRODUCTS_BADGE_Y + 17;
const PRODUCT_SLIP_TOP = PRODUCTS_REGION_Y + 6;
const PRODUCT_ROW_HEIGHT = 2 * CODON_LINE_HEIGHT + 2 * CODON_TEXT_PADDING_PX;
const PRODUCT_ROW_GAP = PRODUCT_ROW_HEIGHT + 8;
const PRODUCT_ROW_NO_AXIS_Y = PRODUCTS_BADGE_Y + 26 + 8 + PRODUCT_ROW_HEIGHT / 2;
const PRODUCT_ROW_MINUS_AXIS_Y = PRODUCT_ROW_NO_AXIS_Y + PRODUCT_ROW_GAP;
const PRODUCT_ROW_PLUS_AXIS_Y = PRODUCT_ROW_MINUS_AXIS_Y + PRODUCT_ROW_GAP;
const PRODUCTS_REGION_HEIGHT = PRODUCT_ROW_PLUS_AXIS_Y + PRODUCT_ROW_HEIGHT / 2 + 12 - PRODUCTS_REGION_Y;
const PRODUCT_SLIP_BOTTOM = PRODUCTS_REGION_Y + PRODUCTS_REGION_HEIGHT;
const PRODUCT_ROW_NO_Y = PRODUCT_ROW_NO_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PRODUCT_ROW_MINUS_Y = PRODUCT_ROW_MINUS_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PRODUCT_ROW_PLUS_Y = PRODUCT_ROW_PLUS_AXIS_Y - PRODUCT_ROW_HEIGHT / 2;
const PROBABILITY_REGION_Y = PRODUCTS_REGION_Y + PRODUCTS_REGION_HEIGHT + 14;
const PROBABILITY_REGION_HEIGHT = 146;
const PROBABILITY_BADGE_Y = PROBABILITY_REGION_Y + 8;
const PROBABILITY_BADGE_TEXT_Y = PROBABILITY_BADGE_Y + 17;
const PROBABILITY_PLOT_TOP = PROBABILITY_REGION_Y + 43;
const PROBABILITY_LANE_HEIGHT = 37;
const PROBABILITY_LANE_GAP = 9;
const PROBABILITY_MINUS_BASELINE = PROBABILITY_PLOT_TOP + PROBABILITY_LANE_HEIGHT;
const PROBABILITY_PLUS_TOP = PROBABILITY_MINUS_BASELINE + PROBABILITY_LANE_GAP;
const PROBABILITY_PLUS_BASELINE = PROBABILITY_PLUS_TOP + PROBABILITY_LANE_HEIGHT;
const FRAMES_REGION_Y = PROBABILITY_REGION_Y + PROBABILITY_REGION_HEIGHT + 14;
const FRAMES_REGION_HEIGHT = 250;
const FRAME_BADGE_Y = FRAMES_REGION_Y + 8;
const FRAME_BADGE_TEXT_Y = FRAME_BADGE_Y + 17;
const FRAME_LEGEND_Y = FRAMES_REGION_Y + 11;
const FRAME_FIRST_ROW_Y = FRAMES_REGION_Y + 48;
const FRAME_ROW_GAP = 36;
const MINIMAP_REGION_Y = FRAMES_REGION_Y + FRAMES_REGION_HEIGHT + 24;
const MINIMAP_REGION_HEIGHT = 42;
const SVG_HEIGHT = MINIMAP_REGION_Y + MINIMAP_REGION_HEIGHT + 20;
const MINIMAP_AXIS_Y = MINIMAP_REGION_Y + 21;
const MINIMAP_HANDLE_Y = MINIMAP_REGION_Y + 11;
const MINIMAP_HANDLE_HEIGHT = 20;
const TOOLTIP_MIN_WIDTH = 220;
const TOOLTIP_PADDING_X = 8;
const TOOLTIP_PADDING_Y = 10;
const TOOLTIP_LINE_HEIGHT = 20;
const TOOLTIP_CHAR_WIDTH = 7.2;
const ROW_LABEL_X = (REGION_LEFT + TRACK_LEFT) / 2;
const PRODUCTS_BADGE_RIGHT = 78 + 170;
const PRODUCT_LABEL_GAP = 8;
const PRODUCT_LABEL_CHAR_WIDTH = 7;
const SLIP_LABEL_TEXT = "frame shifts here";
const FEATURE_LABEL_GAP = 14;
const FEATURE_LABEL_CHAR_WIDTH = 5.8;
const FEATURE_LABEL_PADDING = 10;
const POSITION_STEP_NT = 1;
const AUTO_PRODUCT_CONTEXT_KEY = "auto";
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
  const [loadedResults, setResults] = useState<ResultsPayload | null>(null);
  const results = loadedResults?.job_id === jobId ? loadedResults : null;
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
    setStatus(null);
    setResults(null);
    setError(null);
    setSelectedRecordIndex(0);
    setSelectedPeakIndex(0);
    setViewRecordIndex(null);
    setSelectedFeature(null);
    setSelectedBlock(null);

    let failures = 0;
    const poll = async () => {
      try {
        const next = await apiJson<JobStatus>(`/api/jobs/${jobId}`);
        if (cancelled) return;
        failures = 0;
        setStatus(next);
        setError(next.status === "done" ? null : next.error_message);
        if (next.status === "done") {
          const payload = await apiJson<ResultsPayload>(`/api/jobs/${jobId}/results`);
          if (!cancelled) setResults(payload);
          return;
        }
        if (next.status === "failed" || next.status === "expired") return;
        pollCount += 1;
        timeout = window.setTimeout(poll, pollCount < 30 ? 2000 : 5000);
      } catch (caught) {
        if (cancelled) return;
        const message = caught instanceof ApiError || caught instanceof Error ? caught.message : "Could not load job status.";
        // A bad, missing or expired job will not come back; anything else may be a brief outage.
        const httpStatus = caught instanceof ApiError ? caught.status : null;
        if (httpStatus === 400 || httpStatus === 404 || httpStatus === 410) {
          setError(message);
          return;
        }
        failures += 1;
        setError(`${message} Retrying automatically…`);
        timeout = window.setTimeout(poll, Math.min(15000, 2000 * 2 ** (failures - 1)));
      }
    };
    poll();
    return () => {
      cancelled = true;
      if (timeout) window.clearTimeout(timeout);
    };
  }, [jobId]);

  const activeRecord = results?.records[selectedRecordIndex] ?? null;
  const activePeaks = activeRecord ? validPeaksForRecord(activeRecord) : [];
  const activePeak = activePeaks[selectedPeakIndex] ?? activePeaks[0] ?? null;
  const viewRecord = viewRecordIndex === null ? null : results?.records[viewRecordIndex] ?? null;
  const warnings = results?.warnings?.length ? results.warnings : (
    status?.status === "done" && status.error_message
      ? [{ code: "annotation_failed", message: status.error_message }]
      : []
  );
  const statusLabel = !status ? "Loading job" : status.status === "done"
    ? (warnings.some((warning) => warning.code === "annotation_failed") ? "Completed with annotation warning" : "Completed")
    : `${status.stage} (${status.status})`;

  useEffect(() => {
    if (!activePeak) return;
    setSelectedPosition(activePeak.pos);
    setSelectedShift(activePeak.type === 1 ? 1 : -1);
    setSelectedProductContextKey(AUTO_PRODUCT_CONTEXT_KEY);
    setSelectedFeature(null);
    setSelectedBlock(null);
  }, [jobId, activeRecord?.accession_id, activePeak?.pos, activePeak?.type]);

  const updateSelectedPosition = (position: number) => {
    setSelectedPosition(position);
  };

  return (
    <main className="workspace">
      <header className="topbar">
        <Link href="/" className="secondary-button">New Job</Link>
        <div>
          <h1>PRForm Results</h1>
          <p>{statusLabel}</p>
        </div>
        <div className="progress-shell">
          <div style={{ width: `${status?.progress ?? 0}%` }} />
        </div>
      </header>

      {error ? <div className="alert" role="alert">{error}</div> : null}
      <JobWarnings warnings={warnings} logUrl={results?.downloads.annotation_log} />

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
          {activeRecord ? (
            <section className="analysis-pane">
              {activePeak ? <>
              <TrackPanel
                key={`track:${jobId}:${activeRecord.accession_id}`}
                record={activeRecord}
                runSixFrame={results.options.run_six_frame}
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
                key={`frameshift:${jobId}:${activeRecord.accession_id}`}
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
              </> : (
                <section className="panel-block">
                  <h2>No ranked candidates were returned.</h2>
                  <a href={apiUrl(activeRecord.sequence_url)}>Original sequence (JSON)</a>
                </section>
              )}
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

function JobWarnings({ warnings, logUrl }: { warnings: JobWarning[]; logUrl?: string }) {
  // Renamed record names are information, not a failure, so they get a neutral box.
  const notices = warnings.filter((warning) => warning.code === "records_renamed");
  const problems = warnings.filter((warning) => warning.code !== "records_renamed");
  if (!warnings.length) return null;
  return (
    <>
      {problems.length ? (
        <div className="alert" role="alert">
          {problems.map((warning, index) => <p key={`${warning.code}:${index}`}>{warning.message}</p>)}
          {logUrl ? <a href={apiUrl(logUrl)}>Download annotation log</a> : null}
        </div>
      ) : null}
      {notices.length ? (
        <div className="notice" role="status">
          {notices.map((warning, index) => <p key={`${warning.code}:${index}`}>{warning.message}</p>)}
        </div>
      ) : null}
    </>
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
      <h2>Sequences in this upload ({records.length})</h2>
      <p className="score-explanation">
        Each record has its own candidates and scores. P(0), P(−1), and P(+1) are model probabilities at a position; n/a means unavailable.
      </p>
      <div className="record-list">
        {records.map((record, index) => {
          const validPeaks = validPeaksForRecord(record);
          const top = validPeaks[0];
          const noPrfCall = allCandidatesAreNoPrf(validPeaks);
          const score = sequenceScorePresentation(record);
          const candidateOrder = candidateOrderPresentation(validPeaks);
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
                  <span className="record-label" title={score.description}>{score.label}</span>
                  <span className="probability-value">{score.isProbability ? formatPercent(record.sequence_prob) : formatProb(record.sequence_prob)}</span>
                  <span className="probability-raw">{score.isProbability ? formatProb(record.sequence_prob) : "Meaning unspecified"}</span>
                </div>
                <div className="record-metric">
                  <span className="record-label">
                    {noPrfCall ? "Returned candidate calls" : candidateOrder.firstLabel}
                  </span>
                  {noPrfCall ? (
                    <>
                      <strong>No PRF calls among returned candidates</strong>
                      <span>{validPeaks.length} returned {validPeaks.length === 1 ? "position" : "positions"} classified type 0</span>
                    </>
                  ) : top ? (
                    <>
                      <strong>pos {top.pos.toLocaleString()}</strong>
                      <span>{peakPredictionSummary(top)}</span>
                    </>
                  ) : (
                    <strong>None</strong>
                  )}
                  {showWinningStrand ? <span>selected strand {record.strand ?? "unspecified"}</span> : null}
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
  runSixFrame,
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
  runSixFrame?: boolean;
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
  const svgResizeObserverRef = useRef<ResizeObserver | null>(null);
  const markerDragRef = useRef(false);
  const markerPressRef = useRef<{ x: number; y: number; moved: boolean } | null>(null);
  const trackClickRef = useRef<{ x: number; y: number; moved: boolean; placeMarker: boolean } | null>(null);
  const markerPickedUpRef = useRef(false);
  const [markerPickedUp, setMarkerPickedUp] = useState(false);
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
    setFeatureMessage("Loading genome annotations…");
    fetch(apiUrl(record.annotations.annotation_url))
      .then(async (response) => {
        if (!response.ok) throw new Error("Genome annotations are unavailable for this job.");
        return response.text();
      })
      .then((text) => {
        if (cancelled) return;
        const recordFeatures = parseGffFeatures(text).filter((feature) => feature.seqid === record.accession_id);
        setFeatures(recordFeatures);
        setFeatureMessage(null);
        if (recordFeatures.length === 0) {
          setFeatureMessage("No annotated features were returned for this record.");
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
  }, [record.annotations.annotation_url, record.accession_id]);

  useEffect(() => {
    let cancelled = false;
    setSixFrame(null);
    if (runSixFrame === false) {
      setAnnotationMessage("Six-frame output was not requested.");
      return;
    }
    setAnnotationMessage("Loading six-frame output…");
    apiJson<SixFramePayload>(record.annotations.six_frame_url)
      .then((payload) => {
        if (cancelled) return;
        setSixFrame(payload);
        setAnnotationMessage(getSixFrameRecord(payload, record.accession_id) ? null : "Six-frame output has no entry for this record.");
      })
      .catch(() => {
        if (!cancelled) setAnnotationMessage("Six-frame translation is unavailable for this job.");
      });
    return () => {
      cancelled = true;
    };
  }, [record.annotations.six_frame_url, record.accession_id, runSixFrame]);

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

  const attachSvg = useCallback((svg: SVGSVGElement | null) => {
    svgResizeObserverRef.current?.disconnect();
    svgResizeObserverRef.current = null;
    svgRef.current = svg;
    if (!svg) return;
    const updateWidth = () => {
      if (svgRef.current === svg && svg.clientWidth > 0) setSvgWidth(Math.round(svg.clientWidth));
    };
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(svg);
    svgResizeObserverRef.current = observer;
  }, []);

  useEffect(() => {
    const resetView = { start: 1, end: record.length };
    markerDragRef.current = false;
    markerPressRef.current = null;
    trackClickRef.current = null;
    markerPickedUpRef.current = false;
    setMarkerPickedUp(false);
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
    if (!markerPickedUp) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") finishMarkerMove();
    };
    const onOutsidePointerDown = (event: globalThis.PointerEvent) => {
      if (!svgRef.current?.contains(event.target as Node)) finishMarkerMove();
    };
    const onBlur = () => finishMarkerMove();
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("pointerdown", onOutsidePointerDown);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("pointerdown", onOutsidePointerDown);
      window.removeEventListener("blur", onBlur);
    };
  }, [markerPickedUp]);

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
  const codonCapacity = codonLabelCapacity(trackWidth);
  const minimumZoomWindow = Math.min(MIN_ZOOM_WINDOW_NT, codonCapacity);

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
        const nextWidth = clamp(Math.round(currentWidth * (event.deltaY > 0 ? 1.25 : 0.8)), minimumZoomWindow, record.length);
        const focus = xToPosition(point.x, current, trackRight);
        const focusRatio = clamp((point.x - TRACK_LEFT) / trackWidth, 0, 1);
        const nextStart = Math.round(focus - nextWidth * focusRatio);
        return clampView({ start: nextStart, end: nextStart + nextWidth - 1 }, record.length);
      });
    };

    svg.addEventListener("wheel", handleWheel, { passive: false });
    return () => svg.removeEventListener("wheel", handleWheel);
  }, [record.length, svgWidth, trackRight, trackWidth, minimumZoomWindow]);

  const markerInView = position >= view.start && position <= view.end;
  const markerX = markerInView ? positionToX(position, view, trackRight) : TRACK_LEFT;
  const minimapHandleX = TRACK_LEFT + ((view.start - 1) / Math.max(1, record.length - 1)) * trackWidth;
  const minimapHandleWidth = Math.max(10, ((view.end - view.start + 1) / record.length) * trackWidth);
  const activeSixFrame = sixFrame ? getSixFrameRecord(sixFrame, record.accession_id) : null;
  const qualifyingOrfCount = activeSixFrame
    ? Object.values(activeSixFrame.frames).reduce((count, frame) => count + frame.orfs.length, 0)
    : null;
  const validPeaks = validPeaksForRecord(record);
  const noPrfCall = allCandidatesAreNoPrf(validPeaks);
  const candidateOrder = candidateOrderPresentation(validPeaks);
  const selectedPeakClassProbabilities = peakProbabilityValues(peak, probabilityTracks);
  const visibleSixFrame = useMemo(
    () => buildVisibleSixFrame(activeSixFrame, view, trackRight),
    [activeSixFrame, view, trackRight]
  );
  const visibleFeatures = useMemo(
    () => buildVisibleFeatures(features, record.accession_id, view, trackRight, record.length),
    [features, record.accession_id, record.length, view, trackRight]
  );
  const productContextOptions = useMemo(
    () => productContextOptionsAtPosition(features, record.accession_id, position, record.strand ?? "+"),
    [features, record.accession_id, position, record.strand]
  );
  const productRows = useMemo(
    () => computeProductPreview(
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
  const codonZoomActive = view.end - view.start + 1 <= codonCapacity;
  const siteCodonRows = useMemo(
    () => codonZoomActive && sequenceState === "ready"
      ? buildCodonFrameRows(sequence, productRows, shift, position, record.strand ?? "+", view)
      : [],
    [codonZoomActive, sequenceState, sequence, productRows, shift, position, record.strand, view]
  );
  // The selected site's rows apply where its product, or the site itself, is on screen.
  const siteRowsApply = siteCodonRows.length > 0 && (productRows.ready || markerInView);
  const viewFrameRows = useMemo(
    () => codonZoomActive && sequenceState === "ready" && !siteRowsApply
      ? buildViewFrameRows(sequence, features, record.accession_id, view, record.strand ?? "+")
      : [],
    [codonZoomActive, sequenceState, siteRowsApply, sequence, features, record.accession_id, view, record.strand]
  );
  const showingViewFrames = viewFrameRows.length > 0;
  const inlineCodonRows = siteRowsApply ? siteCodonRows : viewFrameRows;
  const showInlineCodons = inlineCodonRows.length > 0;
  const recordIsAnnotated = featuresForRecord(features, record.accession_id).some((feature) => isCodingFeature(feature));
  const viewFramesNote = recordIsAnnotated
    ? "Showing the reading frames of the genes in this view."
    : "No annotation: showing the frames of the open reading frame found here.";
  const noCodonsNote = recordIsAnnotated
    ? "No gene in this view, so there are no codons to show."
    : "No open reading frame found here, so there are no codons to show.";
  const emptyCodonView = codonZoomActive && sequenceState === "ready" && !showInlineCodons;

  function stopMarkerAutoPan() {
    if (markerAutoPanRef.current !== null) {
      window.cancelAnimationFrame(markerAutoPanRef.current);
      markerAutoPanRef.current = null;
    }
  }

  function finishMarkerMove() {
    markerDragRef.current = false;
    markerPressRef.current = null;
    markerPickedUpRef.current = false;
    markerDragPointRef.current = null;
    stopMarkerAutoPan();
    setMarkerPickedUp(false);
    setDrag(null);
    setTooltip(null);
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
    if (event.button !== 0) return;
    event.preventDefault();
    event.stopPropagation();
    markerPressRef.current = { x: event.clientX, y: event.clientY, moved: false };
    markerDragRef.current = true;
    markerDragPointRef.current = svgPoint(event, svgRef.current, svgWidth);
    setDrag({ mode: "marker" });
    svgRef.current?.setPointerCapture(event.pointerId);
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
    const product = productTooltipContent(productRows, x, y, nextPosition, view, trackRight);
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
      const press = markerPressRef.current;
      if (press && !press.moved) {
        press.moved = Math.hypot(event.clientX - press.x, event.clientY - press.y) > 4;
        if (!press.moved) return;
      }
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
            {showWinningStrand ? ` · selected strand ${record.strand ?? "unspecified"}` : ""}
          </span>
          {sequenceState !== "ready" || siteRowsApply ? null : (
            <span className="track-codon-hint">
              {!codonZoomActive
                ? "Zoom in to reveal aligned DNA / protein"
                : showingViewFrames
                  ? `${viewFramesNote}${markerInView ? "" : ` The selected site (${position.toLocaleString()}) is elsewhere; click the track to preview a frameshift here.`}`
                  : `${noCodonsNote}${markerInView ? "" : ` The selected site (${position.toLocaleString()}) is elsewhere.`}`}
            </span>
          )}
          {markerInView ? null : (
            <button type="button" onClick={() => setView(centerViewOnPosition(position, view, record.length))}>Go to site</button>
          )}
          <button type="button" onClick={() => setView(zoomView(view, record.length, 0.65, position, minimumZoomWindow))}>Zoom in</button>
          <button type="button" onClick={() => setView(zoomView(view, record.length, 1.45, position, minimumZoomWindow))}>Zoom out</button>
          <button type="button" onClick={() => setView({ start: 1, end: record.length })}>Reset view</button>
        </div>
      </div>
      {annotationMessage ? <p className="annotation-note">{annotationMessage}</p> : null}
      <p className="annotation-note" role="status">
        {sequenceState === "loading" ? "Loading the original sequence…" : sequenceState === "ready" ? (
          <a href={apiUrl(record.sequence_url)}>Original sequence (JSON)</a>
        ) : "The input sequence could not be loaded. Sequence access is independent of Prokka annotation."}
      </p>
      {noPrfCall ? (
        <div className="prediction-result-note no-prf-result" role="status">
          <strong>No PRF calls among the returned candidates.</strong>
          <span>
            All {validPeaks.length} returned candidate {validPeaks.length === 1 ? "position was" : "positions were"} classified as type 0 (no frameshift). This summary covers these candidates only.
          </span>
          {qualifyingOrfCount === 0 ? (
            <span>
              {record.length < MIN_SIX_FRAME_ORF_NT
                ? `This ${record.length.toLocaleString()} nt sequence is shorter than the ${MIN_SIX_FRAME_ORF_NT} nt ORF display minimum.`
                : `No qualifying ORF of at least ${MIN_SIX_FRAME_ORF_NT} nt was found.`}
              {" Original sequence availability is reported separately."}
            </span>
          ) : null}
        </div>
      ) : null}
      <ClassProbabilitySummary
        values={selectedPeakClassProbabilities}
        label={`Model class probabilities at candidate #${peak.rank}, position ${peak.pos.toLocaleString()} (1-based) · model-track strand ${record.probability_strand ?? "unspecified"}`}
      />
      {probabilityTrackState !== "ready" ? (
        <p className="annotation-note" role="status">
          {probabilityTrackState === "loading"
            ? "Loading full probability tracks; showing returned candidate values where available."
            : "Full probability tracks could not be loaded. Showing returned candidate values where available; n/a means unavailable."}
        </p>
      ) : null}
      <p className="peak-tabs-label">{candidateOrder.heading}</p>
      <p className="score-explanation">{candidateOrder.description}</p>
      <div className="peak-tabs">
        {validPeaks.map((nextPeak, index) => (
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
      <p className="score-explanation">
        When zoomed out, each probability bar shows the highest class probability in a group of positions. Zoom in for individual positions.
      </p>
      <p className="marker-interaction-hint" role="status">
        {markerPickedUp
          ? "Marker picked up — move the pointer, then click to place. Escape releases it."
          : "Click empty track space to place the marker. Click a block to inspect it. Click the black marker to pick it up, or drag it normally."}
      </p>
      <svg
        ref={attachSvg}
        className={`track-svg browser-track${markerPickedUp ? " marker-picked-up" : ""}`}
        viewBox={`0 0 ${svgWidth} ${SVG_HEIGHT}`}
        height={SVG_HEIGHT}
        preserveAspectRatio="none"
        role="img"
        aria-label={showInlineCodons
          ? "Genome annotations, frameshift products with embedded DNA and protein codons, per-nucleotide PRF probabilities, and six-frame ORF tracks"
          : "Genome annotations, frameshift products, per-nucleotide PRF probabilities, and six-frame ORF tracks"}
        onPointerDownCapture={(event) => {
          trackClickRef.current = event.button === 0 ? {
            x: event.clientX,
            y: event.clientY,
            moved: false,
            placeMarker: false,
          } : null;
          if (!markerPickedUpRef.current || event.button !== 0) return;
          event.preventDefault();
          event.stopPropagation();
          updateMarkerFromPointer(event);
          finishMarkerMove();
        }}
        onPointerMoveCapture={(event) => {
          const press = trackClickRef.current;
          if (press && Math.hypot(event.clientX - press.x, event.clientY - press.y) > 4) {
            press.moved = true;
          }
        }}
        onClick={(event) => {
          const press = trackClickRef.current;
          trackClickRef.current = null;
          // Only a gesture that started on empty coordinate space can place a
          // marker. Block selection, controls and marker dragging own theirs.
          if (!press || press.moved || !press.placeMarker || event.button !== 0) return;
          const point = svgPoint(event, svgRef.current, svgWidth);
          if (!point.inViewBox || !isCoordinateArea(point.x, point.y, trackRight)) return;
          const nextPosition = clamp(xToPosition(point.x, viewRef.current, trackRight), 1, record.length);
          markerPositionRef.current = nextPosition;
          onPositionChange(nextPosition);
        }}
        onPointerDown={(event) => {
          if (event.button !== 0) return;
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
          const productHit = productTooltipContent(productRows, point.x, point.y, nextPosition, view, trackRight);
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
          // No block or control handled this press: a click places the marker,
          // while movement turns the same background gesture into a pan.
          if (trackClickRef.current) trackClickRef.current.placeMarker = true;
          setDrag({ mode: "pan", x: point.x, view });
          event.currentTarget.setPointerCapture(event.pointerId);
        }}
        onPointerMove={onSvgPointerMove}
        onPointerUp={(event) => {
          const press = markerPressRef.current;
          if (markerDragRef.current && press && !press.moved) {
            markerPressRef.current = null;
            markerPickedUpRef.current = true;
            setMarkerPickedUp(true);
          } else {
            finishMarkerMove();
          }
          if (event.currentTarget.hasPointerCapture(event.pointerId)) {
            event.currentTarget.releasePointerCapture(event.pointerId);
          }
        }}
        onPointerCancel={() => {
          trackClickRef.current = null;
          finishMarkerMove();
        }}
        onPointerLeave={() => {
          if (markerPickedUpRef.current) {
            markerDragPointRef.current = null;
            stopMarkerAutoPan();
            setTooltip(null);
          }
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
          viewFrames={showingViewFrames}
          emptyMessage={emptyCodonView ? noCodonsNote : null}
        />
        {showInlineCodons ? (
          <ZoomedCodonTrack
            rows={inlineCodonRows}
            view={view}
            trackRight={trackRight}
            productsReady={productRows.ready && !showingViewFrames}
          />
        ) : null}

        <ProbabilityTrack
          tracks={probabilityTracks}
          state={probabilityTrackState}
          view={view}
          trackRight={trackRight}
        />

        {validPeaks.map((nextPeak, index) => {
          if (nextPeak.pos < view.start || nextPeak.pos > view.end) return null;
          const x = positionToX(nextPeak.pos, view, trackRight);
          return (
            <g
              key={nextPeak.rank}
              className={nextPeak.rank === peak.rank ? "peak selected-peak" : "peak"}
              onPointerDown={(event) => event.stopPropagation()}
              onClick={() => onPeakChange(index)}
            >
              <title>{`${peakSourceLabel(nextPeak)} ${nextPeak.rank}: click to select`}</title>
              <line x1={x} y1={FEATURE_PEAK_TOP} x2={x} y2={FEATURE_PEAK_BOTTOM} className="peak-hit" />
              <line x1={x} y1={FEATURE_PEAK_TOP} x2={x} y2={FEATURE_PEAK_BOTTOM} />
              <circle cx={x} cy="26" r={nextPeak.rank === peak.rank ? 6 : 4} />
            </g>
          );
        })}

        {markerInView ? (
          <g className="selected-position-cursor">
            <title>Selected position: click to pick up and click to place, or drag left or right</title>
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
        <FeatureRows
          features={visibleFeatures}
          message={featureMessage}
          trackRight={trackRight}
          layer="labels"
        />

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
          <dt>P(PRF)</dt>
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
              {nextSeries.points.some((point) => !Number.isFinite(point.value)) ? (
                <text x={TRACK_LEFT + 4} y={nextSeries.laneTop + 12} className="probability-track-message">
                  {nextSeries.points.every((point) => !Number.isFinite(point.value))
                    ? "Values unavailable (n/a)" : "Missing values shown as gaps (n/a)"}
                </text>
              ) : null}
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

  const validPeaks = validPeaksForRecord(record);
  const noPrfCall = allCandidatesAreNoPrf(validPeaks);
  const score = sequenceScorePresentation(record);
  const candidateOrder = candidateOrderPresentation(validPeaks);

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
            <span title={score.description}>{score.label}</span>
            <strong>{score.isProbability ? formatProbabilityDetail(record.sequence_prob) : formatProbRaw(record.sequence_prob)}</strong>
          </div>
          {showWinningStrand ? (
            <div>
              <span>Selected Strand</span>
              <strong>{record.strand ?? "unspecified"}</strong>
            </div>
          ) : null}
        </div>

        <p className="score-explanation">{score.description}</p>
        {validPeaks.some((peak) => peak.source === "gff_ribosomal_slippage") ? (
          <p className="score-explanation">
            Annotation calls use strand {record.strand ?? "unspecified"}.
            Probabilities describe model tracks on strand {record.probability_strand ?? "unspecified"}; they are not annotation confidence scores.
          </p>
        ) : null}

        {noPrfCall ? (
          <div className="prediction-result-note no-prf-result compact-result-note">
            <strong>No PRF calls among the returned candidates.</strong>
            <span>Every returned candidate position was classified as type 0 (no PRF). This summary covers these candidates only.</span>
          </div>
        ) : null}

        <h3>{candidateOrder.heading}</h3>
        <p className="score-explanation">
          {candidateOrder.description} Missing probabilities appear as n/a; zero is a returned value of zero.
        </p>
        {tracksLoading || tracksError ? (
          <p role="status">
            {tracksLoading ? "Loading per-position values..." : "Could not load tracks; showing candidate values where available (n/a otherwise)."}
          </p>
        ) : null}
        <table className="record-detail-table">
          <thead>
            <tr>
              <th>Rank / order</th>
              <th>Position (1-based)</th>
              <th>Candidate class</th>
              <th>Call source</th>
              <th>P(0)</th>
              <th>P(−1)</th>
              <th>P(+1)</th>
              <th>P(−1) + P(+1)</th>
            </tr>
          </thead>
          <tbody>
            {validPeaks.length > 0 ? validPeaks.map((peak) => {
              const probabilities = peakProbabilityValues(peak, tracks);
              return (
                <tr key={`${peak.rank}-${peak.pos}-${peak.type}`}>
                  <td>{peak.rank}</td>
                  <td>{peak.pos.toLocaleString()}</td>
                  <td>{peak.type === 0 ? "0 / No PRF" : labelType(peak.type)}</td>
                  <td>{peak.source === "gff_ribosomal_slippage" ? "Annotation" : peak.source === "model" ? "Model" : "Unspecified"}</td>
                  <td>{formatProbabilityDetail(probabilities.noPrf)}</td>
                  <td>{formatProbabilityDetail(probabilities.minus1)}</td>
                  <td>{formatProbabilityDetail(probabilities.plus1)}</td>
                  <td>{formatProbabilityDetail(probabilities.anyPrf)}</td>
                </tr>
              );
            }) : (
              <tr>
                <td colSpan={8}>No ranked candidates were returned.</td>
              </tr>
            )}
          </tbody>
        </table>

      </section>
    </div>
  );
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
  const aaSequence = ntSequence && feature.phaseKnown ? translate(ntSequence.slice(feature.phase), false) : "";

  return (
    <aside className="protein-inspector" aria-label="Selected protein feature">
      <div className="protein-inspector-header">
        <div>
          <p className="eyebrow">Selected Protein</p>
          <h3>{featureTrackName(feature)}</h3>
          <p className="protein-inspector-subtitle">
            {feature.type}, {feature.strand} strand, frame {featureReadingFrameLabel(feature, sequence.length)}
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
  layer = "glyphs",
}: {
  features: VisibleAnnotationFeature[];
  message: string | null;
  trackRight: number;
  /** Names are drawn in their own layer, above the marker line, so the line never runs through them. */
  layer?: "glyphs" | "labels";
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

  if (layer === "labels") {
    return (
      <g className="feature-label-layer" aria-hidden="true">
        {drawFeatures.map((feature, index) => (
          <FeatureLabel key={`${feature.seqid}-${feature.start}-${feature.end}-${feature.type}-label-${index}`} feature={feature} />
        ))}
      </g>
    );
  }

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

  const fitted = feature.width < 130 && label
    ? fitFeatureLabelToWidth(label, availableWidth)
    : fitFeatureLabelToWidth(fullName, availableWidth);
  // A name cut to a few letters ("W...") says nothing; leave that bar unlabelled.
  return fitted.endsWith("...") && fitted.length < 9 ? "" : fitted;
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
  const [sequenceState, setSequenceState] = useState<"loading" | "ready" | "unavailable">("loading");
  const [windowNt, setWindowNt] = useState(1000);
  const [fusionFlash, setFusionFlash] = useState(false);
  const [fusionAck, setFusionAck] = useState(false);
  const [copyAck, setCopyAck] = useState(false);
  const fusionSequenceRef = useRef<HTMLDivElement | null>(null);
  const fusionJunctionRef = useRef<HTMLSpanElement | null>(null);
  const fusionTimerRef = useRef<number | null>(null);
  const fusionAckTimerRef = useRef<number | null>(null);
  const copyAckTimerRef = useRef<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    setSequence("");
    setSequenceState("loading");
    apiJson<SequencePayload>(record.sequence_url)
      .then((payload) => {
        if (!cancelled) {
          setSequence(payload.sequence);
          setSequenceState(payload.sequence ? "ready" : "unavailable");
        }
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
    setFeatures([]);
    fetch(apiUrl(record.annotations.annotation_url))
      .then(async (response) => {
        if (!response.ok) throw new Error("Annotation unavailable.");
        return response.text();
      })
      .then((text) => {
        if (!cancelled) {
          setFeatures(parseGffFeatures(text).filter((feature) => feature.seqid === record.accession_id));
        }
      })
      .catch(() => {
        if (!cancelled) setFeatures([]);
      });
    return () => {
      cancelled = true;
    };
  }, [record.annotations.annotation_url, record.accession_id]);

  const products = useMemo(
    () => computeProductPreview(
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
  const exploratoryProduct = (peak.type !== -1 && peak.type !== 1) || position !== peak.pos || shift !== peak.type;
  const productMessage = sequenceState === "unavailable"
    ? "The input sequence could not be loaded. Refresh the page to retry."
    : products.message;
  // With the sequence loaded, the reason is stated once above the product cards.
  const previewUnavailable = sequenceState === "ready" && !products.ready;
  const cardFallback = previewUnavailable ? "Not available at this position." : productMessage;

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
        <h2>{exploratoryProduct || previewUnavailable ? "Candidate Sequence Context" : "Frameshift Product Preview"}</h2>
        {exploratoryProduct || previewUnavailable ? null : (
          <button type="button" className={copyAck ? "action-confirmed" : ""} onClick={copyFusion} disabled={!product.fusion}>
            {copyAck ? "Copied" : "Copy preview protein"}
          </button>
        )}
      </div>
      <p className="exploratory-product-note">
        {peak.type === 0
          ? "This returned candidate is classified as no PRF (type 0). "
          : peak.type !== -1 && peak.type !== 1
            ? "This returned candidate has no recorded class. "
            : `Candidate #${peak.rank}: ${peakPredictionSummary(peak)}. `}
        Translations are previews for the selected position and shift. Moving the marker or changing the shift does not change the returned call or its probabilities.
      </p>
      {products.ready ? (
        <p className="helper-text">{shiftCodonSentence(sequence, products)}</p>
      ) : sequenceState === "ready" ? (
        <p className="helper-text" role="status">{products.message}</p>
      ) : null}
      {products.suggestedBoundary1 !== null ? (
        <button type="button" className="secondary-button" onClick={() => onPositionChange(products.suggestedBoundary1!)}>
          Preview at codon end {products.suggestedBoundary1}
        </button>
      ) : null}
      {sequenceState === "ready" && !products.ready ? (
        <p className="helper-text" role="status">The original sequence is loaded. Protein context is unavailable at this position.</p>
      ) : null}
      <div className="control-grid">
        <label>
          Position (1-based)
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
        <button
          type="button"
          onClick={() => {
            onPositionChange(peak.pos);
            onShiftChange(peak.type === 1 ? 1 : -1);
          }}
        >
          Reset
        </button>
      </div>
      <div className="product-grid">
        <div className="product-card">
          <div className="product-card-title">
            <h3>Upstream ORF Context</h3>
            <CopyIconButton value={product.upstream} label="Copy upstream ORF context" />
          </div>
          <SequenceBox
            value={product.upstream}
            fallback={cardFallback}
            className="upstream-sequence"
            showCopyButton={false}
          />
          <p>{product.upstream ? product.upstreamMeta : " "}</p>
        </div>
        <div className="product-card">
          <div className="product-card-title">
            <h3>{exploratoryProduct ? "Selected-frame Translation" : "Downstream Product Preview"}</h3>
            <CopyIconButton value={product.downstream} label={exploratoryProduct ? "Copy selected-frame translation" : "Copy downstream product"} />
          </div>
          <SequenceBox
            value={product.downstream}
            fallback={products.ready ? "No downstream amino acids translated." : cardFallback}
            className={shift === -1 ? "minus-sequence" : "plus-sequence"}
            showCopyButton={false}
          />
          <p>{product.stopMessage || " "}</p>
        </div>
        <div className="product-card fusion-box">
          <div className="product-card-title">
            <h3>{exploratoryProduct ? "Hypothetical Fusion" : "Fusion Product Preview"}</h3>
            <div className="product-card-actions">
              <CopyIconButton value={product.fusion ? product.fusion.replace("|", "") : ""} label={exploratoryProduct ? "Copy hypothetical fusion" : "Copy fusion product"} />
              <button
                type="button"
                className={fusionAck ? "show-fusion-button action-confirmed" : "show-fusion-button"}
                onClick={showFusion}
                disabled={!product.fusion}
              >
                {fusionAck ? "Shown" : exploratoryProduct ? "Show hypothetical" : "Show fusion"}
              </button>
            </div>
          </div>
          <SequenceBox
            value={product.fusion ? product.fusion.replace("|", "") : ""}
            fallback={cardFallback}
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
      <div className="selection-detail-stack">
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

// Names, in plain words, the codon after which the frame shifts. It is the
// highlighted codon in the zoomed rows, so the sentence can be checked on screen.
function shiftCodonSentence(sequence: string, products: ProductSet) {
  const site1 = products.insideCodonSite1 ?? products.slip0 + 1;
  const { codon, positions } = shiftCodon(sequence, products);
  const letter = positions.indexOf(site1) + 1;
  const where = letter === 3 ? "last" : letter === 2 ? "second" : "first";
  const codonText = codon.length === 3 ? `codon ${codon} (${codonPositionsText(positions)})` : "its codon";
  return letter === 3
    ? `Position ${site1.toLocaleString()} is the last letter of ${codonText}, so the frame shifts right after this codon.`
    : `Position ${site1.toLocaleString()} is the ${where} letter of ${codonText}. A frame can only shift between codons, so it shifts after this codon. The model's position does not change.`;
}

// The codon after which the frame shifts, with its three genome positions in reading order.
function shiftCodon(sequence: string, products: ProductSet): { codon: string; positions: number[] } {
  if (!products.reading) return { codon: "", positions: [] };
  const { transcript, boundary } = products.reading;
  const positions = [boundary - 3, boundary - 2, boundary - 1].map((index) => (
    products.strand === "-" ? sequence.length - transcript.oriented0[index] : transcript.oriented0[index] + 1
  ));
  return { codon: transcript.seq.slice(boundary - 3, boundary), positions };
}

// "7–9" for a codon in one place, "50–51 + 740" for one split across two pieces.
function codonPositionsText(positions: number[]) {
  const runs: number[][] = [];
  for (const position of positions) {
    const run = runs[runs.length - 1];
    if (run && Math.abs(position - run[run.length - 1]) === 1) run.push(position);
    else runs.push([position]);
  }
  return runs.map((run) => {
    const low = Math.min(...run);
    const high = Math.max(...run);
    return low === high ? low.toLocaleString() : `${low.toLocaleString()}–${high.toLocaleString()}`;
  }).join(" + ");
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
  const rowY = (row: CodonFrameRow) => row.shift === -1
    ? PRODUCT_ROW_MINUS_AXIS_Y
    : row.shift === 1
      ? PRODUCT_ROW_PLUS_AXIS_Y
      : PRODUCT_ROW_NO_AXIS_Y;
  const caption = productsReady
    ? "Zoomed codons: DNA / protein"
    : "Reading frames only: no frameshift product is built here";
  // Codons sit at their genomic position, so a - strand gene is read right to left.
  const strands = new Set(rows.flatMap((row) => row.cells)
    .filter((cell) => cell.genomicStart1 >= view.start && cell.genomicEnd1 <= view.end)
    .map((cell) => cell.strand));
  const directionNote = !strands.has("-") ? null
    : strands.has("+") ? "Codons follow each gene's strand: − strand genes read right to left"
      : "− strand: read these codons right to left";

  return (
    <g
      className="zoomed-codon-track"
      data-testid="inline-codon-track"
      role="group"
      aria-label="Zoomed DNA and protein codons inside frameshift tracks"
    >
      <title>{caption}</title>
      {directionNote ? (
        <text x={trackRight - 6} y={PRODUCTS_BADGE_TEXT_Y} textAnchor="end" className="product-scale-label codon-direction-note">
          ← {directionNote}
        </text>
      ) : null}
      {rows.map((row) => (
        <g key={row.key} className={row.selected ? "zoomed-codon-row selected" : "zoomed-codon-row"}>
          <title>{`${row.label}: ${row.detail}`}</title>
          {row.cells
            .filter((cell) => cell.genomicStart1 >= view.start && cell.genomicEnd1 <= view.end)
            .map((cell) => {
              const center1 = (cell.genomicStart1 + cell.genomicEnd1) / 2;
              const x = positionToX(center1, view, trackRight);
              const bounds = projectTrackInterval(cell.genomicStart1, cell.genomicEnd1, view, trackRight);
              const fontSize = codonFontSize(bounds.width);
              const classes = [
                "zoomed-codon-cell",
                cell.isSite ? "site" : "",
                cell.isTranslationStart ? "start" : "",
                cell.isStop ? "stop" : "",
              ].filter(Boolean).join(" ");
              return (
                <g key={cell.key} className={classes}>
                  <title>{`${cell.coordLabel}: DNA ${cell.dna}, RNA ${cell.rna}, amino acid ${cell.aa}`}</title>
                  <rect x={bounds.x} y={rowY(row) - PRODUCT_ROW_HEIGHT / 2} width={bounds.width} height={PRODUCT_ROW_HEIGHT} rx="2" />
                  <text x={x} y={rowY(row) - CODON_LINE_HEIGHT / 2} textAnchor="middle" dominantBaseline="central" style={{ fontSize }} className="zoomed-codon-dna">{cell.dna}</text>
                  <text x={x} y={rowY(row) + CODON_LINE_HEIGHT / 2} textAnchor="middle" dominantBaseline="central" style={{ fontSize }} className="zoomed-codon-aa">{cell.aa}</text>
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
  viewFrames = false,
  emptyMessage = null,
}: {
  products: ProductSet;
  selectedShift: -1 | 1;
  view: ViewWindow;
  trackRight: number;
  showCodons: boolean;
  /** The codon rows describe the genes in view, not the selected site's product. */
  viewFrames?: boolean;
  /** Shown in place of the selected site's bars when a codon-level view has nothing to draw. */
  emptyMessage?: string | null;
}) {
  // A bar is drawn only over the gene's pieces, joined by a thin line across each gap.
  const coverage = products.reading?.coverage ?? [{ start1: 1, end1: products.sequenceLength }];
  const drawSegment = (start0: number, end0: number, y: number, className: string, key: string, rx = 3) => {
    if (end0 <= start0) return null;
    const start1 = start0 + 1;
    const end1 = Math.max(start1, end0);
    if (end1 < view.start || start1 > view.end) return null;
    const pieces = coverage
      .map((piece) => ({ start1: Math.max(piece.start1, start1), end1: Math.min(piece.end1, end1) }))
      .filter((piece) => piece.start1 <= piece.end1);
    return (
      <g key={key}>
        {pieces.slice(1).map((piece, index) => {
          const gapStart = spanEndToX(pieces[index].end1, view, trackRight);
          const gapEnd = spanStartToX(piece.start1, view, trackRight);
          return (
            <line key={`gap-${index}`} x1={clamp(gapStart, TRACK_LEFT, trackRight)} x2={clamp(gapEnd, TRACK_LEFT, trackRight)}
              y1={y + PRODUCT_ROW_HEIGHT / 2} y2={y + PRODUCT_ROW_HEIGHT / 2} className="product-intron" />
          );
        })}
        {pieces.map((piece, index) => {
          const bounds = projectTrackInterval(piece.start1, piece.end1, view, trackRight);
          return <rect key={index} x={bounds.x} y={y} width={bounds.width} height={PRODUCT_ROW_HEIGHT} rx={rx} className={className} />;
        })}
      </g>
    );
  };

  const slipX = products.ready ? positionToX(products.slip0 + 1, view, trackRight) : null;
  const slipInView = slipX !== null && slipX >= TRACK_LEFT && slipX <= trackRight;
  const upstreamSpan = products.ready ? productUpstreamSpan(products) : null;
  const minusDownstreamSpan = products.ready ? productDisplayDownstreamSpan(products, products.byShift[-1]) : null;
  const plusDownstreamSpan = products.ready ? productDisplayDownstreamSpan(products, products.byShift[1]) : null;
  const rowClass = (shift: -1 | 1) => shift === selectedShift ? "selected-product-row" : "";
  const labelClass = (shift: -1 | 1) => shift === selectedShift ? "product-bar-label selected-product-label" : "product-bar-label";
  const slipLabel = slipInView && slipX !== null && !showCodons ? sideLabelPlacement(slipX, SLIP_LABEL_TEXT, trackRight) : null;
  // A row's label sits inside its shifted bar, and only when the bar can hold it;
  // the row names on the left already identify each row.
  const barLabel = (span: ProductSpan | null, axisY: number, shift: -1 | 1) => {
    if (!span || showCodons) return null;
    const bounds = projectTrackInterval(span.start0 + 1, span.end0, view, trackRight);
    const text = frameshiftShiftLabel(shift);
    if (bounds.width < text.length * PRODUCT_LABEL_CHAR_WIDTH + 2 * PRODUCT_LABEL_GAP) return null;
    return (
      <text x={bounds.x + PRODUCT_LABEL_GAP} y={axisY + 5} className={`${labelClass(shift)} ${shift === -1 ? "inside-minus" : "inside-plus"}`}>
        {text}
      </text>
    );
  };

  return (
    <g className="product-rows-track">
      <g className="track-label-badge product-section-badge" aria-hidden="true">
        <rect x="78" y={PRODUCTS_BADGE_Y} width="170" height="26" rx="7" />
        <text x="92" y={PRODUCTS_BADGE_TEXT_Y}>{viewFrames || emptyMessage ? "Reading frames in view" : products.ready ? "Frameshift products" : "Reading-frame context"}</text>
      </g>
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_NO_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_NO_AXIS_Y} className="product-axis" />
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_MINUS_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_MINUS_AXIS_Y} className="product-axis" />
      <line x1={TRACK_LEFT} y1={PRODUCT_ROW_PLUS_AXIS_Y} x2={trackRight} y2={PRODUCT_ROW_PLUS_AXIS_Y} className="product-axis" />
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_NO_AXIS_Y + 4} textAnchor="middle" className="product-row-label">0</text>
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_MINUS_AXIS_Y + 4} textAnchor="middle" className="product-row-label">-1</text>
      <text x={ROW_LABEL_X} y={PRODUCT_ROW_PLUS_AXIS_Y + 4} textAnchor="middle" className="product-row-label">+1</text>
      {viewFrames ? null : emptyMessage ? (
        <text x={TRACK_LEFT + 12} y={PRODUCT_ROW_MINUS_AXIS_Y + 4} className="product-scale-label">{emptyMessage}</text>
      ) : products.ready && slipX !== null ? (
        <>
          {slipInView ? <line x1={slipX} y1={PRODUCT_SLIP_TOP} x2={slipX} y2={PRODUCT_SLIP_BOTTOM} className="product-slip-line" /> : null}
          {slipLabel ? (
            // The line marks where the frame changes; the marker above stays on the model's position.
            <text x={slipLabel.x} y={PRODUCTS_BADGE_TEXT_Y} textAnchor={slipLabel.anchor} className="product-slip-label">
              {SLIP_LABEL_TEXT}
            </text>
          ) : null}
          {drawSegment(products.displayOrfStart0, products.displayNoShiftEnd0, PRODUCT_ROW_NO_Y, "product-bar product-no-shift", "no-shift")}
          <g className={rowClass(-1)}>
            {upstreamSpan ? drawProductSegment(drawSegment, upstreamSpan, PRODUCT_ROW_MINUS_Y, "product-bar product-upstream", "minus-upstream", 0) : null}
            {minusDownstreamSpan ? drawProductSegment(drawSegment, minusDownstreamSpan, PRODUCT_ROW_MINUS_Y, "product-bar product-minus", "minus-downstream", 0) : null}
            {barLabel(minusDownstreamSpan, PRODUCT_ROW_MINUS_AXIS_Y, -1)}
          </g>
          <g className={rowClass(1)}>
            {upstreamSpan ? drawProductSegment(drawSegment, upstreamSpan, PRODUCT_ROW_PLUS_Y, "product-bar product-upstream", "plus-upstream", 0) : null}
            {plusDownstreamSpan ? drawProductSegment(drawSegment, plusDownstreamSpan, PRODUCT_ROW_PLUS_Y, "product-bar product-plus", "plus-downstream", 0) : null}
            {barLabel(plusDownstreamSpan, PRODUCT_ROW_PLUS_AXIS_Y, 1)}
          </g>
        </>
      ) : !showCodons ? (
        <text x={TRACK_LEFT + 12} y={PRODUCT_ROW_MINUS_AXIS_Y + 4} className="product-scale-label">{products.message}</text>
      ) : null}
    </g>
  );
}

// Places a label beside a vertical line, on whichever side has room, so the line
// never runs through the text and the label never covers the section badge.
function sideLabelPlacement(lineX: number, text: string, trackRight: number): { x: number; anchor: "start" | "end" } | null {
  const width = text.length * PRODUCT_LABEL_CHAR_WIDTH;
  const leftLimit = PRODUCTS_BADGE_RIGHT + PRODUCT_LABEL_GAP;
  if (lineX + PRODUCT_LABEL_GAP >= leftLimit && lineX + PRODUCT_LABEL_GAP + width <= trackRight) {
    return { x: lineX + PRODUCT_LABEL_GAP, anchor: "start" };
  }
  if (lineX - PRODUCT_LABEL_GAP - width >= leftLimit) {
    return { x: lineX - PRODUCT_LABEL_GAP, anchor: "end" };
  }
  return null;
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
  return normalizeSpan(product.downstreamStart0, product.downstreamEnd0);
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
  if (products.ready && products.reading) return buildReadingCodonRows(products, products.reading, shift, view, seq.length);

  // No product here: the gene's reading frame and the frames one base back and forward.
  const hasCodingContext = products.frameStartOriented0 != null;
  const strand = hasCodingContext ? products.strand : fallbackStrand;
  const slip0 = clamp(position1 - 1, 0, seq.length - 1);
  const orientedSeq = strand === "-" ? reverseComplement(seq) : seq;
  const slipOriented0 = strand === "-" ? seq.length - 1 - slip0 : slip0;
  const zeroCodonStart0 = codonStartForPosition(products.frameStartOriented0 ?? 0, slipOriented0);
  const cellsFrom = (codonStart0: number) => buildCodonCells({
    orientedSeq,
    originalLength: seq.length,
    strand,
    centerCodonStart0: codonStart0,
    siteOriented0: slipOriented0,
    translationStartOriented0: codonStart0,
    view,
  });
  const shiftedRow = (nextShift: -1 | 1): CodonFrameRow => {
    const cells = cellsFrom(zeroCodonStart0 + nextShift);
    return {
      key: `shifted-${nextShift}`,
      label: `${nextShift > 0 ? "+" : ""}${nextShift} frame`,
      detail: hasCodingContext
        ? "reading frame of this gene; no frameshift product is built here"
        : nextShift === shift ? "selected sequence-relative frame; no upstream ORF" : "alternate sequence-relative frame; no upstream ORF",
      shift: nextShift,
      selected: nextShift === shift,
      siteCodonComplete: isCompleteCodonAtPosition(zeroCodonStart0 + nextShift, slipOriented0, seq.length),
      ...codonRowRuler(cells),
      cells,
    };
  };
  const zeroCells = cellsFrom(zeroCodonStart0);

  return [
    {
      key: "zero",
      label: "0 frame",
      detail: hasCodingContext ? "original coding frame" : "sequence-relative frame; no upstream ORF",
      selected: false,
      siteCodonComplete: isCompleteCodonAtPosition(zeroCodonStart0, slipOriented0, seq.length),
      ...codonRowRuler(zeroCells),
      cells: zeroCells,
    },
    shiftedRow(-1),
    shiftedRow(1),
  ].filter((row) => row.cells.length > 0);
}

// Codon rows for a built product. Codons are read along the same gene sequence
// as the protein, so the letters match it exactly.
function buildReadingCodonRows(
  products: ProductSet,
  reading: ProductReading,
  shift: -1 | 1,
  view: ViewWindow,
  sequenceLength: number
): CodonFrameRow[] {
  const { transcript, codingStart, boundary } = reading;
  const strand = products.strand;
  const junction1 = products.slip0 + 1;
  const codons = (fromT: number, toT: number, startT: number) =>
    transcriptCodonCells(transcript, fromT, toT, strand, sequenceLength, view, junction1, startT);
  const throughStop = (fromT: number, aaLength: number) => {
    const endT = fromT + aaLength * 3;
    return endT + (isStop(transcript.seq.slice(endT, endT + 3)) ? 3 : 0);
  };
  const upstreamCells = codons(codingStart, boundary, codingStart);
  const zeroCells = codons(codingStart, throughStop(codingStart, products.noShiftAa.length), codingStart);
  const shiftedRow = (nextShift: -1 | 1): CodonFrameRow => {
    const startT = boundary + nextShift;
    const cells = [...upstreamCells, ...codons(startT, throughStop(startT, products.byShift[nextShift].downstream.length), startT)];
    return {
      key: `shifted-${nextShift}`,
      label: `${nextShift > 0 ? "+" : ""}${nextShift} frame`,
      detail: "shared original-frame upstream codons, then shifted downstream codons",
      shift: nextShift,
      selected: nextShift === shift,
      siteCodonComplete: true,
      ...codonRowRuler(cells),
      cells,
    };
  };
  return [
    {
      key: "zero",
      label: "0 frame",
      detail: reading.pieceCount > 1 ? `original coding frame, joined from ${reading.pieceCount} pieces` : "original coding frame",
      selected: false,
      siteCodonComplete: true,
      ...codonRowRuler(zeroCells),
      cells: zeroCells,
    },
    shiftedRow(-1),
    shiftedRow(1),
  ].filter((row) => row.cells.length > 0);
}

// One box per run of genome-adjacent bases: a codon that a junction splits (for
// example across an intron) is drawn as two boxes, and only the box holding its
// middle base carries the amino acid.
function transcriptCodonCells(
  transcript: ReadingTranscript,
  fromT: number,
  toT: number,
  strand: "+" | "-",
  sequenceLength: number,
  view: ViewWindow,
  junction1: number,
  translationStartT: number
): CodonCell[] {
  const cells: CodonCell[] = [];
  const genomic1 = (index: number) => strand === "-" ? sequenceLength - transcript.oriented0[index] : transcript.oriented0[index] + 1;
  const range = (positions: number[]) => {
    const low = Math.min(...positions);
    const high = Math.max(...positions);
    return low === high ? low.toLocaleString() : `${low.toLocaleString()}-${high.toLocaleString()}`;
  };
  for (let codonT = Math.max(0, fromT); codonT + 3 <= Math.min(toT, transcript.seq.length); codonT += 3) {
    const positions = [genomic1(codonT), genomic1(codonT + 1), genomic1(codonT + 2)];
    if (Math.max(...positions) < view.start || Math.min(...positions) > view.end) continue;
    const dna = transcript.seq.slice(codonT, codonT + 3);
    const aa = CODON_TABLE[dna] ?? "X";
    const parts: number[][] = [];
    for (let base = 0; base < 3; base += 1) {
      const current = parts[parts.length - 1];
      if (current && Math.abs(positions[base] - positions[current[current.length - 1]]) === 1) current.push(base);
      else parts.push([base]);
    }
    const coordLabel = parts.map((part) => range(part.map((base) => positions[base]))).join(" + ")
      + (parts.length > 1 ? " (codon split across pieces)" : "");
    parts.forEach((part, partIndex) => {
      const partPositions = part.map((base) => positions[base]);
      const carriesAminoAcid = part.includes(1);
      const partDna = part.map((base) => dna[base]).join("");
      cells.push({
        key: `reading:${strand}:${codonT}:${partIndex}`,
        coordLabel,
        genomicStart1: Math.min(...partPositions),
        genomicEnd1: Math.max(...partPositions),
        relativeLabel: "",
        dna: partDna,
        rna: partDna.replaceAll("T", "U"),
        aa: carriesAminoAcid ? aa : "",
        isSite: partPositions.includes(junction1),
        isTranslationStart: codonT === translationStartT,
        isStop: carriesAminoAcid && aa === "*",
        strand,
      });
    });
  }
  return cells;
}

// Away from the selected site the rows show what is on screen: each annotated
// coding feature's own frame, plus the frames one base back and forward of it.
// A record without annotation uses the ORF that a marker placed here would use.
function buildViewFrameRows(
  sequence: string,
  features: AnnotationFeature[],
  accessionId: string,
  view: ViewWindow,
  preferredStrand: "+" | "-"
): CodonFrameRow[] {
  const seq = sequence.toUpperCase().replaceAll("U", "T").replace(/[^ACGTN]/g, "N");
  if (!seq) return [];

  const recordFeatures = featuresForRecord(features, accessionId);
  const stranded = recordFeatures.filter((feature) => feature.strand === "+" || feature.strand === "-");
  const cds = stranded.filter((feature) => feature.type === "CDS" || feature.type === "ORF");
  // A gene row stands in for a coding span only when the record has no CDS rows.
  const coding = (cds.length > 0 ? cds : stranded.filter((feature) => feature.type === "gene"))
    .filter((feature) => feature.phaseKnown && feature.end >= view.start && feature.start <= view.end)
    .sort((a, b) => productStrandRank(a, preferredStrand) - productStrandRank(b, preferredStrand) || a.start - b.start);

  // Each visible base belongs to at most one feature, so overlapping genes never share a cell.
  const segments: Array<{ strand: "+" | "-"; frameStart0: number; view: ViewWindow }> = [];
  let free: ViewWindow[] = [view];
  for (const feature of coding) {
    const strand = feature.strand === "-" ? "-" : "+";
    const frameStart0 = (strand === "-" ? seq.length - feature.end : feature.start - 1) + feature.phase;
    const remaining: ViewWindow[] = [];
    for (const span of free) {
      const start = Math.max(span.start, feature.start);
      const end = Math.min(span.end, feature.end);
      if (start > end) {
        remaining.push(span);
        continue;
      }
      segments.push({ strand, frameStart0, view: { start, end } });
      if (span.start < start) remaining.push({ start: span.start, end: start - 1 });
      if (end < span.end) remaining.push({ start: end + 1, end: span.end });
    }
    free = remaining;
  }

  const annotated = recordFeatures.some((feature) => isCodingFeature(feature));
  if (!annotated) {
    const center = computeProductPreview(
      seq, Math.round((view.start + view.end) / 2), 1000, [], accessionId, AUTO_PRODUCT_CONTEXT_KEY, preferredStrand
    );
    if (center.frameStartOriented0 !== null) {
      segments.push({ strand: center.strand, frameStart0: center.frameStartOriented0, view });
    }
  }

  let reverse: string | null = null;
  const cellsFor = (shift: -1 | 0 | 1) => segments.flatMap((segment) => buildCodonCells({
    orientedSeq: segment.strand === "-" ? (reverse ??= reverseComplement(seq)) : seq,
    originalLength: seq.length,
    strand: segment.strand,
    centerCodonStart0: segment.frameStart0 + shift,
    siteOriented0: -1,
    translationStartOriented0: shift === 0 ? segment.frameStart0 : -1,
    view: segment.view,
  }));
  const row = (key: string, label: string, detail: string, cells: CodonCell[], shift?: -1 | 1): CodonFrameRow => ({
    key, label, detail, shift, selected: false, siteCodonComplete: true, ...codonRowRuler(cells), cells,
  });

  return [
    row("zero", "0 frame", annotated ? "coding frame of each annotated gene in view" : "frame of the open reading frame at the centre of the view", cellsFor(0)),
    row("shifted--1", "-1 frame", "one base back from that frame; no site is selected here", cellsFor(-1), -1),
    row("shifted-1", "+1 frame", "one base forward from that frame; no site is selected here", cellsFor(1), 1),
  ].filter((frameRow) => frameRow.cells.length > 0);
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
      strand,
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
  const labels: Record<string, string> = {
    csv: "Candidates (CSV)",
    h5: "Probability tracks (HDF5)",
    bundle: "Job files (ZIP)",
    annotation_gff: "Annotation (GFF)",
    annotation_log: "Annotation log",
    six_frame: "Six-frame translations (FASTA)",
  };
  return (
    <section className="panel-block">
      <h2>Downloads</h2>
      <p className="score-explanation">Files keep the format used when the job ran. <Link href="/help">See the format guide</Link>.</p>
      <div className="download-grid">
        {Object.entries(downloads).map(([key, value]) => (
          <a key={key} href={apiUrl(value)}>{labels[key] ?? key.replaceAll("_", " ")}</a>
        ))}
      </div>
    </section>
  );
}

async function fetchProbabilityTracks(url: string, fallbackLength: number): Promise<TrackBundle> {
  const response = await fetch(apiUrl(url));
  if (!response.ok) throw new Error("Per-nucleotide probability tracks are unavailable.");
  const lengthHeader = response.headers.get("X-Track-Length");
  const length = lengthHeader === null ? fallbackLength : Number(lengthHeader);
  const order = response.headers.get("X-Track-Order");
  const dtype = response.headers.get("X-Track-Dtype");
  if (length !== fallbackLength || (order !== null && order !== "no_prf,minus1_prf,plus1_prf") ||
      (dtype !== null && dtype !== "float32-little-endian")) {
    throw new Error("The probability-track metadata do not match this record.");
  }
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
    let bestValue = Number.NEGATIVE_INFINITY;
    for (let i = binStart; i < Math.min(safeEnd, binStart + bin); i += 1) {
      if (Number.isFinite(values[i]) && values[i] > bestValue) {
        bestValue = values[i];
        bestIndex = i;
      }
    }
    points.push({ index: bestIndex, value: Number.isFinite(bestValue) ? bestValue : Number.NaN });
  }
  return points;
}

function probabilityBarsPath(points: Array<{ index: number; value: number }>, view: ViewWindow, baseline: number, height: number, trackRight = TRACK_RIGHT) {
  if (!points.length) return "";
  return points
    .filter((point) => Number.isFinite(point.value))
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


function safeProbability(value: number | undefined) {
  return Number.isFinite(value) ? clamp(value ?? 0, 0, 1) : 0;
}


// Every preview is built the same way: along the gene's pieces in reading order
// (most genes have one), then the genome after the last piece. A position inside
// a codon keeps its place; the frame shifts after the codon that holds it.
function computeProductPreview(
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
  const context = readingContextAt(seq, slip0, searchWindow, features, accessionId, productContextKey, preferredStrand);
  return typeof context === "string" ? emptyProductSet(context) : computeReadingProducts(seq, slip0, context);
}

// The gene chosen at the position, with all its pieces unless one piece was picked
// by hand; without annotation, the open reading frame found upstream. A string
// says why there is none.
function readingContextAt(
  seq: string,
  slip0: number,
  searchWindow: number,
  features: AnnotationFeature[],
  accessionId: string,
  productContextKey: string,
  preferredStrand: "+" | "-"
): ReadingContext | string {
  const { feature, explicit } = resolveAnnotatedProductContext(features, accessionId, slip0 + 1, productContextKey, preferredStrand);
  if (feature && !feature.phaseKnown) {
    return "This CDS has no valid GFF phase. Its coding frame and fusion are unresolved.";
  }
  if (feature && (feature.strand === "+" || feature.strand === "-")) {
    const pieces = !explicit && feature.pieces
      ? feature.pieces
      : [{ start: feature.start, end: feature.end, phase: feature.phase, phaseKnown: feature.phaseKnown }];
    return { strand: feature.strand, pieces, label: featureTrackName(feature), source: "annotation" };
  }
  if (!feature && featuresForRecord(features, accessionId).some((candidate) => isCodingFeature(candidate))) {
    return "PRF site is outside annotated coding features.";
  }
  const minus = preferredStrand === "-";
  const orfStart0 = findContainingOrfStart(minus ? reverseComplement(seq) : seq, minus ? seq.length - 1 - slip0 : slip0, searchWindow);
  if (orfStart0 < 0) {
    return `No upstream ORF found within ${searchWindow.toLocaleString()} nt${minus ? " on the - strand" : ""}.`;
  }
  // The ORF's end is not known in advance: it reads on to its first stop.
  return minus
    ? { strand: "-", pieces: [{ start: 1, end: seq.length - orfStart0, phase: 0, phaseKnown: true }], label: "upstream ORF (- strand)", source: "orf-search" }
    : { strand: "+", pieces: [{ start: orfStart0 + 1, end: seq.length, phase: 0, phaseKnown: true }], label: "upstream ORF", source: "orf-search" };
}

// Joins the pieces in reading order and appends the genome after the last one,
// so a shifted frame can read past the annotated end to its own stop.
function buildReadingTranscript(seq: string, pieces: FeaturePiece[], strand: "+" | "-"): ReadingTranscript {
  const oriented = strand === "-" ? reverseComplement(seq) : seq;
  const ranges: Array<[number, number]> = pieces.map((piece) => strand === "-"
    ? [seq.length - piece.end, seq.length - piece.start + 1]
    : [piece.start - 1, piece.end]);
  const pieceStarts: number[] = [];
  let piecesEnd = 0;
  for (const [from0, to0] of ranges) {
    pieceStarts.push(piecesEnd);
    piecesEnd += to0 - from0;
  }
  ranges.push([ranges.length ? ranges[ranges.length - 1][1] : 0, seq.length]);
  const oriented0 = new Int32Array(ranges.reduce((total, [from0, to0]) => total + Math.max(0, to0 - from0), 0));
  let next = 0;
  for (const [from0, to0] of ranges) {
    for (let index = from0; index < to0; index += 1) oriented0[next++] = index;
  }
  return { seq: ranges.map(([from0, to0]) => oriented.slice(from0, to0)).join(""), oriented0, pieceStarts, piecesEnd };
}

// The shared part is the gene's protein up to the codon holding the position;
// each shifted frame continues from one base back or forward until its first stop.
function computeReadingProducts(seq: string, slip0: number, context: ReadingContext): ProductSet {
  const { strand, pieces } = context;
  const transcript = buildReadingTranscript(seq, pieces, strand);
  const codingStart = pieces[0].phase;
  const genomic0 = (index: number) => strand === "-" ? seq.length - 1 - transcript.oriented0[index] : transcript.oriented0[index];
  // A base shared by two pieces (an annotated slippage) counts at its first appearance.
  const siteOriented0 = strand === "-" ? seq.length - 1 - slip0 : slip0;
  const siteT = transcript.oriented0.subarray(0, transcript.piecesEnd).indexOf(siteOriented0);
  if (siteT < 0) {
    return emptyProductSet("PRF site is outside the selected coding feature.");
  }
  // Without a product, the rows show the reading frame of the piece holding the position.
  const pieceStartT = transcript.pieceStarts.reduce((found, start) => start <= siteT ? start : found, 0);
  const pieceFrameT = pieceStartT + (((codingStart - pieceStartT) % 3) + 3) % 3;
  const unresolved = (message: string, suggestedBoundary1: number | null = null) => unresolvedProductSet(
    seq.length, strand, transcript.oriented0[pieceFrameT] ?? transcript.oriented0[codingStart], slip0, message, suggestedBoundary1
  );
  if (!pieces[0].phaseKnown) {
    return unresolved("The first piece of this gene has no valid GFF phase, so its joined reading frame is unresolved.");
  }
  if (siteT < codingStart) {
    // Bases before the first complete codon belong to no codon; offer that codon's end.
    return {
      ...unresolved(
        "This position is before the gene's first complete codon. Reading frames are shown; a fusion needs a codon-end boundary.",
        codingStart + 2 < transcript.seq.length ? genomic0(codingStart + 2) + 1 : null
      ),
      frameStartOriented0: transcript.oriented0[codingStart],
    };
  }
  const boundary = codingStart + (Math.floor((siteT - codingStart) / 3) + 1) * 3;
  if (boundary > transcript.seq.length) {
    return unresolved("The codon at this position runs past the end of the sequence.");
  }
  const upstreamResult = translateToStop(transcript.seq.slice(codingStart, boundary));
  if (upstreamResult.hitStop) {
    return unresolved("The original frame reaches a stop codon before this fusion boundary.");
  }
  const upstream = upstreamResult.aa;
  // The gene's own protein: to its first stop, within its annotated pieces.
  const noShift = translateToStop(transcript.seq.slice(codingStart, transcript.piecesEnd));
  // Genome span of letters [fromT, toT); an empty span sits where fromT would begin.
  const span = (fromT: number, toT: number): ProductSpan => {
    if (toT <= fromT) {
      const at0 = fromT < transcript.oriented0.length
        ? genomic0(fromT) + (strand === "-" ? 1 : 0)
        : strand === "-" ? 0 : seq.length;
      return { start0: at0, end0: at0 };
    }
    const first = genomic0(fromT);
    const last = genomic0(toT - 1);
    return { start0: Math.min(first, last), end0: Math.max(first, last) + 1 };
  };
  const zero = span(codingStart, codingStart + noShift.aa.length * 3);
  const junction0 = genomic0(boundary - 1);
  const strandNote = strand === "-" ? "; strand -" : "";
  const contextMeta = context.source === "orf-search"
    ? `ORF start ${genomic0(codingStart) + 1}${strandNote}`
    : `${context.label}; feature ${Math.min(...pieces.map((piece) => piece.start))}-${Math.max(...pieces.map((piece) => piece.end))}`
      + `${pieces.length > 1 ? `; joined from ${pieces.length} pieces` : ""}${strandNote}`;

  const buildShiftProduct = (nextShift: -1 | 1): ShiftProduct => {
    const startT = boundary + nextShift;
    const downstreamResult = translateToStop(transcript.seq.slice(startT));
    const downstream = span(startT, startT + downstreamResult.aa.length * 3);
    return {
      shift: nextShift,
      upstream,
      downstream: downstreamResult.aa,
      fusion: `${upstream}|${downstreamResult.aa}`,
      stopMessage: downstreamResult.hitStop ? "Stopped at the next in-frame stop codon." : "No stop codon before end of sequence.",
      upstreamMeta: `${contextMeta}; upstream ${upstream.length.toLocaleString()} aa; downstream starts at nt ${strand === "-" ? downstream.end0 : downstream.start0 + 1}.`,
      downstreamStart0: downstream.start0,
      downstreamEnd0: downstream.end0,
      downstreamStartOriented0: startT < transcript.oriented0.length ? transcript.oriented0[startT] : seq.length,
      hitStop: downstreamResult.hitStop,
    };
  };

  return {
    ready: true,
    message: "",
    strand,
    orfStart0: zero.start0,
    noShiftEnd0: zero.end0,
    displayOrfStart0: zero.start0,
    displayNoShiftEnd0: zero.end0,
    slip0: junction0,
    sequenceLength: seq.length,
    frameStartOriented0: transcript.oriented0[codingStart],
    suggestedBoundary1: null,
    insideCodonSite1: junction0 === slip0 ? undefined : slip0 + 1,
    noShiftAa: noShift.aa,
    contextLabel: context.label,
    contextSource: context.source,
    reading: {
      transcript,
      codingStart,
      boundary,
      pieceCount: pieces.length,
      coverage: transcriptCoverage(transcript, strand, seq.length),
    },
    byShift: {
      [-1]: buildShiftProduct(-1),
      [1]: buildShiftProduct(1),
    },
  };
}

function transcriptCoverage(transcript: ReadingTranscript, strand: "+" | "-", sequenceLength: number) {
  const intervals: Array<{ start1: number; end1: number }> = [];
  for (let index = 0; index < transcript.oriented0.length; index += 1) {
    const position1 = strand === "-" ? sequenceLength - transcript.oriented0[index] : transcript.oriented0[index] + 1;
    const last = intervals[intervals.length - 1];
    if (last && position1 >= last.start1 - 1 && position1 <= last.end1 + 1) {
      last.start1 = Math.min(last.start1, position1);
      last.end1 = Math.max(last.end1, position1);
    } else {
      intervals.push({ start1: position1, end1: position1 });
    }
  }
  return intervals.sort((a, b) => a.start1 - b.start1);
}

function emptyProductSet(message: string): ProductSet {
  const emptyShift = (shift: -1 | 1): ShiftProduct => ({
    shift,
    upstream: "",
    downstream: "",
    fusion: "",
    stopMessage: "",
    upstreamMeta: "",
    downstreamStartOriented0: 0,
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
    sequenceLength: 0,
    frameStartOriented0: null,
    suggestedBoundary1: null,
    noShiftAa: "",
    contextLabel: "",
    contextSource: null,
    byShift: {
      [-1]: emptyShift(-1),
      [1]: emptyShift(1),
    }
  };
}

// No product at this position: the reported position and the frame used for the
// reading-frame rows, plus a codon end to jump to where that helps.
function unresolvedProductSet(
  length: number,
  strand: "+" | "-",
  frameStart0: number,
  site0: number,
  message: string,
  suggestedBoundary1: number | null = null
): ProductSet {
  return {
    ...emptyProductSet(message),
    strand, slip0: site0, sequenceLength: length, frameStartOriented0: frameStart0, suggestedBoundary1,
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
    // A CDS beats a gene row and a one-piece gene beats a joined one, as in the
    // Python export; the choice depends only on which genes cover the position.
    .sort((a, b) => (
      productStrandRank(a, preferredStrand) - productStrandRank(b, preferredStrand)
      || productTypeRank(a) - productTypeRank(b)
      || productPieceRank(a) - productPieceRank(b)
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
      "auto prefers a gene annotated in one piece, then keeps the earlier product through the overlap",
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

function productStrandRank(feature: AnnotationFeature, preferredStrand: "+" | "-") {
  if (feature.strand === preferredStrand) return 0;
  if (feature.strand === "+" || feature.strand === "-") return 1;
  return 2;
}

function productContextTransitionRank(feature: AnnotationFeature) {
  if (feature.strand === "-") return -feature.start;
  return feature.end;
}

// Where a gene in one piece also covers the site, it is the context; a gene split
// into pieces is joined only where nothing simpler covers the position.
function productPieceRank(feature: AnnotationFeature) {
  return (feature.segmentCount ?? 1) > 1 ? 1 : 0;
}

function productTypeRank(feature: AnnotationFeature) {
  if (feature.type === "CDS" || feature.type === "ORF") return 0;
  if (feature.type === "gene") return 1;
  return 2;
}

function findContainingOrfStart(seq: string, slip0: number, searchWindow: number) {
  const starts: number[] = [];
  const lower = Math.max(0, slip0 - searchWindow);
  for (let frame = 0; frame < 3; frame += 1) {
    const searchStart = lower + ((frame - lower) % 3 + 3) % 3;
    let currentStart = -1;
    for (let i = searchStart; i <= slip0 && i + 2 < seq.length; i += 3) {
      const codon = seq.slice(i, i + 3);
      if (codon === "ATG" && currentStart < 0) currentStart = i;
      if (currentStart >= 0 && isStop(codon)) currentStart = -1;
    }
    if (currentStart >= 0) starts.push(currentStart);
  }
  // Explicit heuristic: prefer the longest upstream ATG ORF within the window.
  return starts.length ? Math.min(...starts) : -1;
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

function positionStepBase(anchor: number) {
  return ((Math.round(anchor) - 1) % POSITION_STEP_NT + POSITION_STEP_NT) % POSITION_STEP_NT + 1;
}

function snapPositionToCodonStep(position: number, anchor: number, length: number) {
  const safeAnchor = clamp(Math.round(anchor), 1, length);
  const safePosition = clamp(Math.round(position), 1, length);
  const snapped = safeAnchor + Math.round((safePosition - safeAnchor) / POSITION_STEP_NT) * POSITION_STEP_NT;
  return clamp(snapped, 1, length);
}

function frameLabelForShift(products: ProductSet, shift: -1 | 1) {
  const frame = ((products.byShift[shift].downstreamStartOriented0 % 3) + 3) % 3;
  return `${products.strand}${frame + 1}`;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, Number.isFinite(value) ? value : min));
}

function clampView(view: ViewWindow, length: number): ViewWindow {
  const width = clamp(view.end - view.start + 1, 1, length);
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

function zoomView(view: ViewWindow, length: number, scale: number, focusPosition?: number, minimumWidth = MIN_ZOOM_WINDOW_NT) {
  const width = view.end - view.start + 1;
  const center = focusPosition === undefined
    ? (view.start + view.end) / 2
    : clamp(focusPosition, 1, length);
  const nextWidth = clamp(Math.round(width * scale), minimumWidth, length);
  const start = Math.round(center - (nextWidth - 1) / 2);
  return clampView({ start, end: start + nextWidth - 1 }, length);
}

function centerViewOnPosition(position: number, view: ViewWindow, length: number) {
  const width = clamp(view.end - view.start + 1, 1, length);
  const start = Math.round(position - width / 2);
  return clampView({ start, end: start + width - 1 }, length);
}

function viewFromMinimapX(x: number, viewWidth: number, length: number, trackRight = TRACK_RIGHT) {
  const ratio = clamp((x - TRACK_LEFT) / Math.max(1, trackRight - TRACK_LEFT), 0, 1);
  const center = 1 + ratio * Math.max(1, length - 1);
  const width = clamp(viewWidth, 1, length);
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
      const bounds = projectTrackInterval(orf.start, orf.end, view, trackRight);
      return { x1: bounds.x, x2: bounds.x + bounds.width };
    })
    .sort((a, b) => a.x1 - b.x1);
  const merged: Array<{ x: number; width: number }> = [];

  for (const segment of segments) {
    const last = merged[merged.length - 1];
    if (last && segment.x1 <= last.x + last.width + 0.75) {
      last.width = Math.max(last.width, segment.x2 - last.x);
    } else {
      merged.push({ x: segment.x1, width: segment.x2 - segment.x1 });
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

// Points are 1-based centers; inclusive intervals extend half a unit beyond
// their endpoint centers. Every interval renderer and hit test shares these
// projected, clipped bounds instead of sizing blocks independently in pixels.
function projectTrackInterval(start: number, end: number, view: ViewWindow, trackRight = TRACK_RIGHT) {
  const x = clamp(spanStartToX(start, view, trackRight), TRACK_LEFT, trackRight);
  const right = clamp(spanEndToX(end, view, trackRight), TRACK_LEFT, trackRight);
  return { x, width: Math.max(0, right - x) };
}

function codonLabelCapacity(trackWidth: number) {
  return Math.max(1, Math.floor(3 * Math.max(0, trackWidth) / CODON_LABEL_MIN_WIDTH) + 1);
}

function codonFontSize(cellWidth: number) {
  const available = (cellWidth - 2 * CODON_TEXT_PADDING_PX) / (3 * CODON_CHARACTER_WIDTH_EM);
  return clamp(Math.floor(available), CODON_FONT_MIN_PX, CODON_FONT_MAX_PX);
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
  const aaSequence = ntSequence && feature.phaseKnown ? translate(ntSequence.slice(feature.phase), false) : "";
  const lines = [featureTrackName(feature)];
  // Count codons from the first complete codon, so the number is the protein's residue number.
  const codingOffset = featureOffsetAtPosition(feature, position) - (feature.phaseKnown ? feature.phase : 0);
  const residue = codingOffset > 0 ? Math.floor((codingOffset - 1) / 3) + 1 : null;
  lines.push(`${feature.type}, ${feature.strand} strand, frame ${featureReadingFrameLabel(feature, sequence.length)}`);
  lines.push(aaSequence ? `Protein sequence ${compactSequence(aaSequence, 72)}` : "Protein sequence unavailable");
  lines.push(`${aaSequence.length.toLocaleString()} amino acids`);
  if (residue && residue <= aaSequence.length) {
    lines.push(`under the cursor: amino acid ${residue.toLocaleString()} of ${aaSequence.length.toLocaleString()} (${aaSequence[residue - 1]})`);
  }
  return {
    identity: `feature:${featureIdentity(feature)}:${position}`,
    kind: "feature",
    title: featureTrackName(feature),
    lines,
  };
}

function productTooltipContent(
  products: ProductSet,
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
      detail: `new frame ${frameLabelForShift(products, -1)} after ${frameshiftShiftLabel(-1)}`,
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
      detail: `new frame ${frameLabelForShift(products, 1)} after ${frameshiftShiftLabel(1)}`,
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
  const bounds = projectTrackInterval(start1, end1, view, trackRight);
  if (x < bounds.x || x > bounds.x + bounds.width || y < rowY || y > rowY + PRODUCT_ROW_HEIGHT) return null;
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
        const bounds = projectTrackInterval(span.start, span.end, view, trackRight);
        return x >= bounds.x && x <= bounds.x + bounds.width;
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

    const [seqid, , type, rawStart, rawEnd, , rawStrand, rawPhase, rawAttributes] = fields;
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
      phase: type === "CDS" && /^[012]$/.test(rawPhase) ? Number(rawPhase) : 0,
      phaseKnown: type !== "CDS" || /^[012]$/.test(rawPhase),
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
  if (!feature.isRibosomalSlippage) return false;
  if (feature.type !== "CDS" && feature.type !== "ORF") return false;
  // The lead-in is the piece read first: leftmost on the + strand, rightmost on the - strand.
  const minus = feature.strand === "-";
  const readFirst = minus
    ? feature.continuesLeft && !feature.continuesRight
    : feature.continuesRight && !feature.continuesLeft;
  if (!readFirst) return false;

  return features.some((candidate) => (
    candidate !== feature
    && isCodingFeature(candidate)
    && !candidate.isRibosomalSlippage
    && candidate.seqid === feature.seqid
    && candidate.strand === feature.strand
    && (minus
      ? candidate.end === feature.end && candidate.start <= feature.start
      : candidate.start === feature.start && candidate.end >= feature.end)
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
    const readingOrder = group[0].strand === "-" ? [...group].reverse() : group;
    const pieces = readingOrder.map((piece) => ({ start: piece.start, end: piece.end, phase: piece.phase, phaseKnown: piece.phaseKnown }));
    for (const feature of group) {
      feature.segmentCount = group.length;
      feature.pieces = pieces;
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

function buildVisibleFeatures(features: AnnotationFeature[], accessionId: string, view: ViewWindow, trackRight = TRACK_RIGHT, sequenceLength = 0) {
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
      const bounds = projectTrackInterval(displayStart, displayEnd, view, trackRight);
      return {
        ...feature,
        row: feature.strand === "-" ? "-" as const : "+" as const,
        frame: featureFrame(feature, sequenceLength),
        lane: 0,
        x: bounds.x,
        width: bounds.width,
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
  const bounds = projectTrackInterval(start, end, view, trackRight);
  return {
    start,
    end,
    lane,
    x: bounds.x,
    width: bounds.width,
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

function featureFrame(feature: AnnotationFeature, sequenceLength: number): 0 | 1 | 2 {
  const anchor0 = feature.strand === "-" ? sequenceLength - feature.end : feature.start - 1;
  return (((anchor0 + feature.phase) % 3 + 3) % 3) as 0 | 1 | 2;
}

function featureDisplayName(feature: Pick<AnnotationFeature, "label" | "product" | "type" | "strand" | "start" | "end">) {
  const name = feature.product && feature.product !== feature.label
    ? `${feature.label} / ${feature.product}`
    : feature.label;
  return `${name} (${feature.type}, ${feature.strand} ${feature.start.toLocaleString()}-${feature.end.toLocaleString()})`;
}

function featureReadingFrameLabel(feature: AnnotationFeature, sequenceLength: number) {
  if (!feature.phaseKnown) return "unavailable";
  if (feature.strand === "+") return `+${featureFrame(feature, sequenceLength) + 1}`;
  if (feature.strand === "-") return sequenceLength ? `-${featureFrame(feature, sequenceLength) + 1}` : "unavailable";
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

function sequenceScorePresentation(record: RecordResult) {
  if (record.sequence_prob_kind === "max_per_position_prf") {
    return { label: MAX_SITE_SCORE_LABEL, description: MAX_SITE_SCORE_DESCRIPTION, isProbability: true };
  }
  if (record.sequence_prob_kind === "legacy_sequence_probability") {
    return {
      label: "Legacy sequence probability",
      description: "Separately calibrated whole-sequence probability from the legacy output contract.",
      isProbability: true,
    };
  }
  return {
    label: "Stored score (meaning unspecified)",
    description: "This saved response has no recognized score meaning. Do not interpret its stored score as a per-position maximum or a calibrated whole-sequence probability.",
    isProbability: false,
  };
}

function labelType(type: Peak["type"]) {
  if (type === -1) return "-1";
  if (type === 1) return "+1";
  return type === 0 ? "0" : "unknown";
}

function peakClassProbability(peak: Peak): number | null {
  if (peak.type === -1) return peak.minus1_PRF_prob ?? null;
  if (peak.type === 1) return peak.plus1_PRF_prob ?? null;
  return peak.type === 0 ? peak.no_PRF_prob ?? null : null;
}

function peakProbabilityValues(peak: Peak, tracks: TrackBundle | null): ClassProbabilityValues {
  const loaded = classProbabilityValuesAtPosition(tracks, peak.pos);
  if (loaded) return loaded;
  const noPrf = finiteNumber(peak.no_PRF_prob);
  const minus1 = finiteNumber(peak.minus1_PRF_prob);
  const plus1 = finiteNumber(peak.plus1_PRF_prob);
  return { noPrf, minus1, plus1, anyPrf: minus1 === null || plus1 === null ? null : minus1 + plus1 };
}

function peakPredictionSummary(peak: Peak) {
  if (peak.type !== -1 && peak.type !== 0 && peak.type !== 1) return "class unspecified";
  if (peak.source === "gff_ribosomal_slippage") {
    return peak.type === 0 ? "annotated no PRF" : `annotated shift ${labelType(peak.type)}`;
  }
  const call = peak.type === 0 ? "no PRF" : `shift ${labelType(peak.type)}`;
  const probability = peakClassProbability(peak);
  const probabilityLabel = peak.type === 0 ? "P(0)" : `P(${labelType(peak.type)} PRF)`;
  return `${call} / ${probabilityLabel} ${formatPercent(probability)}`;
}

function isValidPeak(peak: Peak) {
  return Number.isSafeInteger(peak.pos) && peak.pos >= 1;
}

function validPeaksForRecord(record: RecordResult) {
  return (record.top_peaks ?? []).filter((peak) => isValidPeak(peak) && peak.pos <= record.length);
}

function candidateOrderPresentation(peaks: Peak[]) {
  if (peaks.length > 0 && peaks.every((peak) => peak.source === "gff_ribosomal_slippage")) {
    return {
      heading: "Annotation-supplied candidates",
      firstLabel: "First annotation call",
      description: "Calls and their coordinate order come from the annotation. Model probabilities do not determine these calls or their order.",
    };
  }
  if (peaks.length > 0 && peaks.every((peak) => peak.source === "model")) {
    return {
      heading: "Ranked model candidates",
      firstLabel: "Top ranked candidate",
      description: "Model candidates are ranked by P(-1) + P(+1). The model class is the largest of P(0), P(-1), and P(+1).",
    };
  }
  return {
    heading: "Returned candidates",
    firstLabel: "First returned candidate",
    description: "Candidates are shown in the returned order. A model ranking is not established for every candidate; see Call source in View.",
  };
}

function allCandidatesAreNoPrf(peaks: Peak[]) {
  return peaks.length > 0 && peaks.every((peak) => peak.type === 0);
}

function frameshiftShiftLabel(shift: -1 | 1) {
  return `frameshift ${labelType(shift)}`;
}

function peakSourceLabel(peak: Peak) {
  if (peak.type !== -1 && peak.type !== 0 && peak.type !== 1) return "candidate (class unspecified)";
  if (peak.source === "gff_ribosomal_slippage") return peak.type === 0 ? "annotated no-PRF candidate" : "annotated PRF site";
  if (peak.source !== "model") return "returned candidate (source unspecified)";
  return peak.type === 0 ? "ranked no-PRF candidate" : "predicted PRF site";
}

function finiteNumber(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function formatProb(value: number | null | undefined) {
  const number = finiteNumber(value);
  return number === null ? "n/a" : number.toFixed(3);
}

function formatPercent(value: number | null | undefined) {
  const number = finiteNumber(value);
  return number === null ? "n/a" : `${(number * 100).toFixed(1)}%`;
}

function formatProbRaw(value: number | null | undefined) {
  const number = finiteNumber(value);
  return number === null ? "n/a" : number.toFixed(6);
}

function formatProbabilityDetail(value: number | null | undefined) {
  return finiteNumber(value) === null ? "n/a" : `${formatPercent(value)} (${formatProbRaw(value)})`;
}
