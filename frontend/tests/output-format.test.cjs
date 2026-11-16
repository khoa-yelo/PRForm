// Source-only UI contract tests. Every response is constructed in memory.
// No browser, real job URL, installed predictor, or saved artifact is opened.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const ts = require("typescript");

const frontend = path.resolve(__dirname, "..");
const exposed = [
  "SummaryPanel", "RecordDetailsModal", "TrackPanel", "FrameshiftPanel", "ProbabilityTrack", "DownloadPanel", "JobWarnings", "peakSourceLabel",
  "sequenceScorePresentation", "peakProbabilityValues", "peakPredictionSummary",
  "validPeaksForRecord", "allCandidatesAreNoPrf", "formatProb", "formatPercent",
  "formatProbRaw", "formatProbabilityDetail", "splitTracks", "fetchProbabilityTracks",
  "classProbabilityValuesAtPosition", "downsampleWindow", "probabilityBarsPath",
  "ProductRows", "ZoomedCodonTrack", "positionToX", "spanStartToX", "spanEndToX", "productSegmentHit",
  "projectTrackInterval", "projectFeatureSegment", "mergeVisibleOrfs",
  "codonLabelCapacity", "codonFontSize", "zoomView", "clampView", "viewFromMinimapX", "centerViewOnPosition",
];
const compile = (source, fileName) => ts.transpileModule(source, {
  fileName,
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
}).outputText;
const workspaceCode = compile(
  readFileSync(path.join(frontend, "components/results-workspace.tsx"), "utf8") +
    "\nexport { " + exposed.join(", ") + " };",
  "results-workspace.tsx",
);
const apiCode = compile(readFileSync(path.join(frontend, "lib/api.ts"), "utf8"), "api.ts");
const neverFetch = async () => { throw new Error("Unmocked network access is forbidden in this test."); };

function loadWorkspace({ hooks = React, fetchMock = neverFetch, productSet, resizeObserver, timers } = {}) {
  const browser = {
    location: { hostname: "localhost", origin: "http://localhost:8000" },
    addEventListener() {}, removeEventListener() {},
    setTimeout: timers?.setTimeout ?? (() => 1), clearTimeout() {},
    requestAnimationFrame() { return 1; }, cancelAnimationFrame() {},
  };
  const evaluate = (code, dependencies) => {
    const module = { exports: {} };
    const context = {
      module, exports: module.exports, require: dependencies,
      process: { env: {} }, window: browser, fetch: fetchMock,
      URL, ArrayBuffer, Float32Array, console,
      __syntheticProducts: productSet,
      ResizeObserver: resizeObserver ?? class { observe() {} disconnect() {} },
    };
    vm.runInNewContext(code, context);
    return module.exports;
  };
  const api = evaluate(apiCode, require);
  // Interaction tests supply already-computed display objects. No translation
  // or prediction calculation is needed to reproduce pointer event routing.
  const displayStubs = productSet
    ? "\ncomputeProductPreview = () => __syntheticProducts;\nbuildCodonFrameRows = () => [];\nbuildViewFrameRows = () => [];"
    : "";
  return evaluate(workspaceCode + displayStubs, (name) => {
    if (name === "../lib/api") return api;
    if (name === "react") return hooks;
    if (name === "next/link") return { default: ({ children, ...props }) => React.createElement("a", props, children) };
    return require(name);
  });
}

function record(overrides = {}) {
  return {
    accession_id: "synthetic_a", length: 3, strand: "+",
    sequence_prob: 0.3, sequence_prob_kind: "max_per_position_prf", probability_strand: "+",
    top_peaks: [{ rank: 1, pos: 2, type: 0, source: "model", prob: 0.3,
      no_PRF_prob: 0.7, minus1_PRF_prob: 0.2, plus1_PRF_prob: 0.1 }],
    tracks_url: "/synthetic/a/tracks", sequence_url: "/synthetic/a/sequence",
    annotations: { annotation_url: "/synthetic/a/annotation", six_frame_url: "/synthetic/a/sixframe" },
    ...overrides,
  };
}
const noop = () => {};
const summaryProps = (records) => ({ records, showWinningStrand: false, selectedIndex: 0, onSelect: noop, onView: noop });
const render = (component, props) => renderToStaticMarkup(React.createElement(component, props));
const jsonResponse = (payload) => ({ ok: true, text: async () => JSON.stringify(payload) });
const failedResponse = () => ({ ok: false, text: async () => "{}" });
const ui = loadWorkspace();

test("annotation warnings show the failure and a diagnostic download without hiding predictions", async () => {
  const warning = { code: "annotation_failed", message: "Prokka annotation failed. Predictions are available." };
  const logUrl = "/api/jobs/synthetic-job/annotation.log";
  const html = render(ui.JobWarnings, { warnings: [warning], logUrl });
  assert.match(html, /role="alert"/);
  assert.match(html, /Prokka annotation failed/);
  assert.match(html, /Download annotation log/);
  assert.match(html, /href="http:\/\/localhost:8000\/api\/jobs\/synthetic-job\/annotation.log"/);
  assert.equal(render(ui.JobWarnings, { warnings: [] }), "");
  const calls = [];
  const harness = hookHarness(async (url) => {
    const pathname = new URL(url).pathname;
    calls.push(pathname);
    if (pathname === "/api/jobs/synthetic-job") return jsonResponse({
      job_id: "synthetic-job", status: "done", progress: 100,
      stage: "predictions completed; annotation failed", error_message: warning.message,
    });
    if (pathname.endsWith("/results")) return jsonResponse({
      job_id: "synthetic-job", options: {}, records: [record({ top_peaks: [] })],
      downloads: { annotation_log: logUrl, csv: "/synthetic/predictions.csv" }, warnings: [warning],
    });
    throw new Error("Unexpected mocked URL: " + pathname);
  });
  const tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.match(textOf(tree), /Completed with annotation warning/);
  assert.doesNotMatch(textOf(tree), /Waiting for results/);
  assert.equal(findComponent(tree, "JobWarnings").props.warnings.length, 1);
  assert.equal(findComponent(tree, "DownloadPanel").props.downloads.csv, "/synthetic/predictions.csv");
  assert.deepEqual(calls, ["/api/jobs/synthetic-job", "/api/jobs/synthetic-job/results"]);
});

test("current, explicitly legacy, and unmarked scores get different rendered labels", () => {
  const current = render(ui.SummaryPanel, summaryProps([record()]));
  assert.match(current, /Maximum per-position P\(PRF\)/);
  const legacy = render(ui.SummaryPanel, summaryProps([record({ sequence_prob_kind: "legacy_sequence_probability" })]));
  assert.match(legacy, /Legacy sequence probability/);
  assert.doesNotMatch(legacy, /Maximum per-position/);
  for (const kind of [undefined, "future-unrecognized-format"]) {
    const unmarked = render(ui.SummaryPanel, summaryProps([record({ sequence_prob_kind: kind })]));
    assert.match(unmarked, /Stored score \(meaning unspecified\)/);
    assert.doesNotMatch(unmarked, /Maximum per-position|Legacy sequence probability/);
  }
});

test("a missing class probability never borrows the combined score", () => {
  const peak = { rank: 1, pos: 2, type: -1, prob: 0.99, source: "model" };
  assert.match(ui.peakPredictionSummary(peak), /P\(-1 PRF\) n\/a/);
  assert.doesNotMatch(ui.peakPredictionSummary(peak), /99/);
  assert.equal(ui.peakProbabilityValues(peak, null).anyPrf, null);
  assert.equal(ui.peakPredictionSummary({ ...peak, type: undefined }), "class unspecified");
});

test("annotation sentinel is not displayed as combined model probability when tracks are unavailable", () => {
  const annotated = record({
    strand: "-", probability_strand: "+",
    top_peaks: [{ rank: 1, pos: 2, type: -1, source: "gff_ribosomal_slippage", prob: 1,
      no_PRF_prob: 0.7, minus1_PRF_prob: 0.2, plus1_PRF_prob: 0.1 }],
  });
  const html = render(ui.RecordDetailsModal, { record: annotated, showWinningStrand: true, onClose: noop });
  assert.match(html, /Annotation/);
  assert.match(html, /30\.0%/);
  assert.doesNotMatch(html, /100\.0%/);
  assert.match(html, /model tracks on strand \+/);
});

test("missing, null, and nonfinite values render n/a while numeric zero remains zero", () => {
  for (const format of [ui.formatProb, ui.formatPercent, ui.formatProbRaw, ui.formatProbabilityDetail]) {
    for (const value of [undefined, null, NaN, Infinity, -Infinity]) assert.equal(format(value), "n/a");
    assert.notEqual(format(0), "n/a");
  }
  const tracks = ui.splitTracks(new Float32Array([0, NaN, 0.2, 0.1, 0.3, 0.2]).buffer, 2);
  assert.equal(ui.classProbabilityValuesAtPosition(tracks, 1).noPrf, 0);
  assert.equal(ui.classProbabilityValuesAtPosition(tracks, 2).noPrf, null);
  assert.equal(ui.classProbabilityValuesAtPosition(tracks, 0), null);
  assert.equal(ui.classProbabilityValuesAtPosition(tracks, 3), null);
  // Loaded missing data stays missing instead of being replaced by stale JSON.
  const peak = { pos: 2, no_PRF_prob: 0.9, minus1_PRF_prob: 0.5, plus1_PRF_prob: 0.4 };
  assert.equal(ui.peakProbabilityValues(peak, tracks).noPrf, null);
});

test("padding and invalid coordinates are excluded without reordering or reranking candidates", () => {
  const peaks = [
    { rank: 1, pos: -1, type: 0 }, { rank: 2, pos: 3, type: 0 },
    { rank: 3, pos: 1.5, type: 0 }, { rank: 4, pos: 4, type: 0 },
    { rank: 5, pos: 1, type: -1 },
  ];
  const valid = ui.validPeaksForRecord(record({ top_peaks: peaks }));
  assert.deepEqual(Array.from(valid, (p) => [p.rank, p.pos]), [[2, 3], [5, 1]]);
  const html = render(ui.RecordDetailsModal, { record: record({ top_peaks: peaks }), showWinningStrand: false, onClose: noop });
  const positions = Array.from(html.matchAll(/<tr><td>\d+<\/td><td>([^<]+)<\/td>/g), (match) => Number(match[1]));
  assert.deepEqual(positions, [3, 1]);
});

test("no-PRF summaries are limited to returned candidates and require known type zero", () => {
  assert.equal(ui.allCandidatesAreNoPrf([]), false);
  assert.equal(ui.allCandidatesAreNoPrf([{ type: 0 }, { type: null }]), false);
  const html = render(ui.SummaryPanel, summaryProps([record()]));
  assert.match(html, /No PRF calls among returned candidates/);
  assert.doesNotMatch(html, /entire sequence has no|whole sequence has no/);
});

test("binary length, channel layout, zero, and header mismatches are checked with mock bytes", async () => {
  const bytes = new Float32Array([0.7, 0.1, 0.2, 0.6, 0.1, 0.3]).buffer;
  const tracks = ui.splitTracks(bytes, 2);
  assert.ok(Math.abs(tracks.minus1[1] - 0.6) < 1e-6);
  assert.ok(Math.abs(tracks.plus1[0] - 0.1) < 1e-6);
  assert.throws(() => ui.splitTracks(bytes.slice(4), 2), /do not match/);
  assert.throws(() => ui.splitTracks(bytes, 0), /length is invalid/);
  for (const headers of [
    { "X-Track-Length": "0" }, { "X-Track-Length": "3" },
    { "X-Track-Order": "plus1_prf,minus1_prf,no_prf" },
    { "X-Track-Dtype": "float64" },
  ]) {
    const mocked = loadWorkspace({ fetchMock: async () => ({
      ok: true, headers: { get: (key) => headers[key] ?? null }, arrayBuffer: async () => bytes,
    }) });
    await assert.rejects(mocked.fetchProbabilityTracks("/synthetic/tracks", 2), /metadata|length/);
  }
});

test("missing plot values produce gaps and do not hide a finite value later in a bin", () => {
  const sampled = ui.downsampleWindow(new Float32Array([NaN, 0.8, 0, NaN]), 0, 4, 2);
  assert.equal(sampled[0].index, 1);
  assert.ok(Math.abs(sampled[0].value - 0.8) < 1e-6);
  assert.equal(sampled[1].value, 0);
  const pathData = ui.probabilityBarsPath([{ index: 0, value: NaN }, { index: 1, value: 0 }], { start: 1, end: 2 }, 100, 40);
  assert.equal((pathData.match(/M /g) || []).length, 1);
  assert.doesNotMatch(pathData, /NaN/);
  const missing = new Float32Array([NaN, NaN]);
  const html = render(ui.ProbabilityTrack, {
    tracks: { length: 2, noPrf: missing, minus1: missing, plus1: missing },
    state: "ready", view: { start: 1, end: 2 }, trackRight: 984,
  });
  assert.match(html, /Values unavailable \(n\/a\)/);
});

// A small effect harness runs the actual component's hooks against mocked
// fetches. It tests state separation and cancellation, not browser layout.
function hookHarness(fetchMock, displayMocks = {}) {
  let cursor = 0;
  const slots = [];
  let queued = [];
  const hooks = {
    ...React,
    useState(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = typeof initial === "function" ? initial() : initial;
      return [slots[index], (next) => { slots[index] = typeof next === "function" ? next(slots[index]) : next; }];
    },
    useRef(initial) {
      const index = cursor++;
      if (!(index in slots)) slots[index] = { current: initial };
      return slots[index];
    },
    useMemo(factory) { cursor++; return factory(); },
    useCallback(callback) { cursor++; return callback; },
    useEffect(effect, deps) {
      const index = cursor++;
      const previous = slots[index];
      if (!previous || deps.some((dep, i) => !Object.is(dep, previous.deps[i]))) {
        queued.push(() => {
          if (previous?.cleanup) previous.cleanup();
          slots[index] = { deps, cleanup: effect() };
        });
      }
    },
  };
  const loaded = loadWorkspace({ hooks, fetchMock, ...displayMocks });
  const renderComponent = (name, props) => { cursor = 0; return loaded[name](props); };
  return {
    loaded,
    async settle(name, props) {
      let tree = renderComponent(name, props);
      for (let pass = 0; pass < 8; pass++) {
        const pending = queued;
        queued = [];
        pending.forEach((effect) => effect());
        await new Promise(setImmediate);
        tree = renderComponent(name, props);
        if (!queued.length) return tree;
      }
      throw new Error("Mock effects did not settle");
    },
  };
}
function textOf(node) {
  if (node === null || node === undefined || typeof node === "boolean") return "";
  if (Array.isArray(node)) return node.map(textOf).join(" ");
  if (typeof node === "string" || typeof node === "number") return String(node);
  return textOf(node.props?.children);
}
function findComponent(node, name) {
  if (!node || typeof node !== "object") return null;
  if (Array.isArray(node)) {
    for (const child of node) { const found = findComponent(child, name); if (found) return found; }
    return null;
  }
  if (node.type?.name === name) return node;
  return findComponent(node.props?.children, name);
}
function panelProps(rec, extra = {}) {
  return {
    record: rec, peak: rec.top_peaks[0], position: 2, shift: -1,
    showWinningStrand: false, productContextKey: "auto",
    selectedFeature: null, selectedBlock: null,
    onPositionChange: noop, onPeakChange: noop, onShiftChange: noop,
    onProductContextChange: noop, onSelectedFeatureChange: noop, onSelectedBlockChange: noop,
    ...extra,
  };
}
function resourceMock({ sequenceOk = true, annotationOk = false, annotationText = "##gff-version 3\n", sixPayload = { frames: {} } } = {}) {
  const calls = [];
  const fetchMock = async (url) => {
    const pathname = new URL(url).pathname;
    calls.push(pathname);
    if (pathname.endsWith("/sequence")) return sequenceOk
      ? jsonResponse({ accession_id: "synthetic_a", sequence: "NNN", length: 3 }) : failedResponse();
    if (pathname.endsWith("/annotation")) return annotationOk
      ? { ok: true, text: async () => annotationText } : failedResponse();
    if (pathname.endsWith("/sixframe")) return jsonResponse(sixPayload);
    if (pathname.endsWith("/tracks")) return failedResponse();
    throw new Error("Unexpected mocked URL: " + pathname);
  };
  return { calls, fetchMock };
}

test("loaded original sequence remains distinct from unavailable protein context", async () => {
  const mock = resourceMock();
  const harness = hookHarness(mock.fetchMock);
  const tree = await harness.settle("FrameshiftPanel", panelProps(record()));
  assert.match(textOf(tree), /original sequence is loaded.*Protein context is unavailable/);
  assert.doesNotMatch(textOf(tree), /input sequence could not be loaded/);
  assert.equal(mock.calls.filter((url) => url.endsWith("/sequence")).length, 1);
});

test("disabled six-frame output, empty annotation, and original sequence have separate states", async () => {
  const mock = resourceMock({ annotationOk: true });
  const harness = hookHarness(mock.fetchMock);
  const tree = await harness.settle("TrackPanel", panelProps(record(), { runSixFrame: false }));
  assert.match(textOf(tree), /Six-frame output was not requested/);
  assert.equal(mock.calls.some((url) => url.endsWith("/sixframe")), false);
  assert.doesNotMatch(textOf(tree), /input sequence could not be loaded/);
  assert.equal(mock.calls.some((url) => url.endsWith("/annotation")), true);
});

test("six-frame payload for another record is not used for this record", async () => {
  const mock = resourceMock({ sequenceOk: false, sixPayload: { records: { synthetic_b: { frames: {} } } } });
  const harness = hookHarness(mock.fetchMock);
  const tree = await harness.settle("TrackPanel", panelProps(record(), { runSixFrame: true }));
  assert.match(textOf(tree), /Six-frame output has no entry for this record/);
  assert.match(textOf(tree), /input sequence could not be loaded/);
});

function jobMock(records, jobId = "synthetic-job") {
  return async (url) => {
    const pathname = new URL(url).pathname;
    if (pathname === `/api/jobs/${jobId}`) return jsonResponse({ status: "done", stage: "done", progress: 100, error_message: null });
    if (pathname === `/api/jobs/${jobId}/results`) return jsonResponse({
      job_id: jobId, options: { both_strands: false, run_six_frame: false }, records,
      downloads: { csv: "/synthetic/download.csv" },
    });
    throw new Error("Unexpected mocked URL: " + pathname);
  };
}

test("no-candidate responses retain downloads and a separate original-sequence link", async () => {
  const harness = hookHarness(jobMock([record({ top_peaks: [{ rank: 1, pos: -1, type: 0 }] })]));
  const tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  const html = renderToStaticMarkup(tree);
  assert.match(html, /No ranked candidates were returned/);
  assert.match(html, /Original sequence \(JSON\)/);
  assert.match(html, /Downloads/);
  assert.match(html, /download\.csv/);
});

test("switching between records with the same candidate coordinates resets record-specific selection", async () => {
  const first = record();
  const second = record({ accession_id: "synthetic_b" });
  const harness = hookHarness(jobMock([first, second]));
  let tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  findComponent(tree, "TrackPanel").props.onPositionChange(1);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.equal(findComponent(tree, "TrackPanel").props.position, 1);
  findComponent(tree, "SummaryPanel").props.onSelect(1);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.equal(findComponent(tree, "TrackPanel").props.record.accession_id, "synthetic_b");
  assert.equal(findComponent(tree, "TrackPanel").props.position, 2);
  assert.equal(findComponent(tree, "SummaryPanel").props.records.length, 2);
});

test("analysis panels have distinct stable identities and reset when switching records", async () => {
  const harness = hookHarness(jobMock([record(), record({ accession_id: "synthetic_b" })]));
  const identities = (tree) => ["TrackPanel", "FrameshiftPanel"].map((name) => {
    const panel = findComponent(tree, name);
    assert.ok(panel);
    assert.notEqual(panel.key, null, `${name} needs a record-specific identity`);
    return panel.key;
  });
  let tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  const first = identities(tree);
  assert.equal(new Set(first).size, first.length, "sibling panels must not share a React key");

  findComponent(tree, "TrackPanel").props.onPositionChange(1);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.deepEqual(identities(tree), first, "moving the marker must preserve panel state");

  findComponent(tree, "SummaryPanel").props.onSelect(1);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  const second = identities(tree);
  assert.equal(new Set(second).size, second.length);
  second.forEach((identity, index) => assert.notEqual(identity, first[index], "switching records must reset each panel"));

  findComponent(tree, "SummaryPanel").props.onSelect(0);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.deepEqual(identities(tree), first, "panel identities must be deterministic");
});

test("the same accession in different jobs gets new analysis panel identities", async () => {
  const firstJob = jobMock([record()]);
  const nextJob = jobMock([record()], "synthetic-next");
  const harness = hookHarness((url) => new URL(url).pathname.startsWith("/api/jobs/synthetic-next")
    ? nextJob(url)
    : firstJob(url));
  const first = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  const next = await harness.settle("ResultsWorkspace", { jobId: "synthetic-next" });

  for (const name of ["TrackPanel", "FrameshiftPanel"]) {
    const before = findComponent(first, name);
    const after = findComponent(next, name);
    assert.ok(before && after);
    assert.equal(after.props.record.accession_id, before.props.record.accession_id);
    assert.notEqual(after.key, before.key, `${name} must reset when the job changes even if the accession is unchanged`);
  }
});

test("annotation calls use coordinate-order labels in cards, details, and tracks", async () => {
  const annotated = record({
    top_peaks: [{ rank: 1, pos: 2, type: -1, source: "gff_ribosomal_slippage" }],
  });
  const card = render(ui.SummaryPanel, summaryProps([annotated]));
  assert.match(card, /First annotation call/);
  assert.doesNotMatch(card, /Top ranked candidate/);
  const details = render(ui.RecordDetailsModal, { record: annotated, showWinningStrand: false, onClose: noop });
  assert.match(details, /Annotation-supplied candidates/);
  assert.match(details, /coordinate order come from the annotation/);
  assert.doesNotMatch(details, /Ranked model candidates/);
  const harness = hookHarness(resourceMock().fetchMock);
  const track = await harness.settle("TrackPanel", panelProps(annotated));
  assert.match(textOf(track), /Annotation-supplied candidates/);
  assert.doesNotMatch(textOf(track), /Model candidates are ranked/);
});

test("known model order and unspecified saved-response order remain distinct", () => {
  const candidate = { rank: 1, pos: 2, type: -1 };
  const model = record({ top_peaks: [{ ...candidate, source: "model" }] });
  assert.match(render(ui.SummaryPanel, summaryProps([model])), /Top ranked candidate/);
  assert.match(render(ui.RecordDetailsModal, { record: model, showWinningStrand: false, onClose: noop }), /Ranked model candidates/);
  for (const source of [undefined, "future-call-source"]) {
    const saved = record({ sequence_prob_kind: undefined, top_peaks: [{ ...candidate, source }] });
    assert.match(render(ui.SummaryPanel, summaryProps([saved])), /First returned candidate/);
    const details = render(ui.RecordDetailsModal, { record: saved, showWinningStrand: false, onClose: noop });
    assert.match(details, /A model ranking is not established/);
    assert.doesNotMatch(details, /Ranked model candidates/);
  }
});

test("missing selected and model-track strands are displayed as unspecified", async () => {
  const saved = record({ strand: undefined, probability_strand: undefined, sequence_prob_kind: undefined });
  const card = render(ui.SummaryPanel, { ...summaryProps([saved]), showWinningStrand: true });
  assert.match(card, /selected strand unspecified/);
  const details = render(ui.RecordDetailsModal, { record: saved, showWinningStrand: true, onClose: noop });
  assert.match(details, /Selected Strand<\/span><strong>unspecified/);
  const harness = hookHarness(resourceMock().fetchMock);
  const track = await harness.settle("TrackPanel", panelProps(saved, { showWinningStrand: true }));
  assert.match(textOf(track), /selected strand unspecified/);
  assert.match(findComponent(track, "ClassProbabilitySummary").props.label, /model-track strand unspecified/);
});

test("track failures still show available candidate classes and preserve missing versus zero", async () => {
  const rec = record({
    top_peaks: [{ rank: 1, pos: 2, type: 1, source: "model", prob: 0.99,
      no_PRF_prob: 1, minus1_PRF_prob: null, plus1_PRF_prob: 0 }],
  });
  const harness = hookHarness(resourceMock().fetchMock);
  const track = await harness.settle("TrackPanel", panelProps(rec, { position: 1 }));
  const summary = findComponent(track, "ClassProbabilitySummary");
  assert.equal(summary.props.values.noPrf, 1);
  assert.equal(summary.props.values.minus1, null);
  assert.equal(summary.props.values.plus1, 0);
  assert.equal(summary.props.values.anyPrf, null);
  assert.match(summary.props.label, /candidate #1, position 2 \(1-based\)/);
  assert.match(textOf(track), /Full probability tracks could not be loaded/);
  assert.match(textOf(track), /n\/a means unavailable/);
  assert.match(textOf(track), /Original sequence \(JSON\)/);
});

test("no-PRF details do not promise unavailable tracks", async () => {
  const harness = hookHarness(resourceMock().fetchMock);
  const tree = await harness.settle("RecordDetailsModal", { record: record(), showWinningStrand: false, onClose: noop });
  assert.match(textOf(tree), /No PRF calls among the returned candidates/);
  assert.match(textOf(tree), /Could not load tracks; showing candidate values where available/);
  assert.doesNotMatch(textOf(tree), /tracks remain available|every position in the sequence/);
});

test("missing annotations are described for the selected record only", async () => {
  const mock = resourceMock({
    annotationOk: true,
    annotationText: "##gff-version 3\nsynthetic_b\tmock\tCDS\t1\t3\t.\t+\t0\tID=synthetic_feature\n",
  });
  const harness = hookHarness(mock.fetchMock);
  let track = await harness.settle("TrackPanel", panelProps(record()));
  assert.equal(findComponent(track, "FeatureRows").props.message, "No annotated features were returned for this record.");
  assert.equal(findComponent(track, "FeatureRows").props.features.length, 0);
  const matching = record({ accession_id: "synthetic_b" });
  // The annotation endpoint can return the same job-wide GFF for every record.
  track = await harness.settle("TrackPanel", panelProps(matching));
  assert.equal(findComponent(track, "FeatureRows").props.message, null);
  assert.ok(findComponent(track, "FeatureRows").props.features.length > 0);
  track = await harness.settle("TrackPanel", panelProps(record()));
  assert.equal(findComponent(track, "FeatureRows").props.features.length, 0);
  const productHarness = hookHarness(mock.fetchMock);
  const product = await productHarness.settle("FrameshiftPanel", panelProps(record()));
  assert.match(textOf(product), /original sequence is loaded.*Protein context is unavailable/);
});

test("unknown classes and changed preview controls never imply a new predicted PRF call", () => {
  for (const type of [undefined, null]) {
    const rec = record({ top_peaks: [{ rank: 1, pos: 2, type, source: "model" }] });
    const html = render(ui.FrameshiftPanel, panelProps(rec));
    assert.match(html, /Candidate Sequence Context/);
    assert.match(html, /has no recorded class/);
    assert.match(html, /Hypothetical Fusion/);
    assert.doesNotMatch(html, /Frameshift Product Preview/);
    assert.equal(ui.peakSourceLabel(rec.top_peaks[0]), "candidate (class unspecified)");
    assert.equal(ui.peakPredictionSummary({ ...rec.top_peaks[0], source: "gff_ribosomal_slippage" }), "class unspecified");
  }
  const rec = record({ top_peaks: [{ rank: 1, pos: 2, type: -1, source: "model" }] });
  assert.match(render(ui.FrameshiftPanel, panelProps(rec)), /Frameshift Product Preview/);
  for (const controls of [{ position: 1 }, { shift: 1 }]) {
    const html = render(ui.FrameshiftPanel, panelProps(rec, controls));
    assert.match(html, /Candidate Sequence Context/);
    assert.match(html, /does not change the returned call or its probabilities/);
    assert.doesNotMatch(html, /Frameshift Product Preview/);
  }
});

test("download names explain file types and preserve unknown compatibility links", () => {
  const downloads = {
    csv: "/synthetic/candidates.csv", h5: "/synthetic/tracks.h5", bundle: "/synthetic/files.zip",
    annotation_gff: "/synthetic/annotation.gff", six_frame: "/synthetic/frames.fasta",
    future_export: "/synthetic/extra.txt",
  };
  const html = render(ui.DownloadPanel, { downloads });
  for (const label of ["Candidates (CSV)", "Probability tracks (HDF5)", "Job files (ZIP)",
    "Annotation (GFF)", "Six-frame translations (FASTA)", "future export"]) {
    assert.ok(html.includes(label), label);
  }
  for (const url of Object.values(downloads)) assert.ok(html.includes(url), url);
  assert.match(html, /Files keep the format used when the job ran/);
});

test("all three classes render the matching probability and a separate combined score", async () => {
  for (const [type, channels, classLabel, percentage] of [
    [0, [0.7, 0.2, 0.1], "P(0)", "70.0%"],
    [-1, [0.1, 0.6, 0.3], "P(-1 PRF)", "60.0%"],
    [1, [0.1, 0.3, 0.6], "P(+1 PRF)", "60.0%"],
  ]) {
    const peak = { rank: 1, pos: 2, type, source: "model", prob: 0.99,
      no_PRF_prob: channels[0], minus1_PRF_prob: channels[1], plus1_PRF_prob: channels[2] };
    assert.ok(ui.peakPredictionSummary(peak).includes(classLabel + " " + percentage));
    assert.ok(!ui.peakPredictionSummary(peak).includes("99.0%"));
    const bytes = new Float32Array(channels.flatMap((value) => [value, value, value])).buffer;
    const resources = resourceMock();
    const harness = hookHarness(async (url) => new URL(url).pathname.endsWith("/tracks")
      ? { ok: true, headers: { get: () => null }, arrayBuffer: async () => bytes }
      : resources.fetchMock(url));
    const track = await harness.settle("TrackPanel", panelProps(record({ top_peaks: [peak] })));
    const summary = findComponent(track, "ClassProbabilitySummary");
    const html = render(summary.type, summary.props);
    for (const [label, value] of [["P(0)", channels[0]], ["P(−1)", channels[1]],
      ["P(+1)", channels[2]], ["P(PRF)", channels[1] + channels[2]]]) {
      assert.ok(html.includes("<dt>" + label + "</dt><dd>" + (value * 100).toFixed(1) + "%</dd>"), label);
    }
    assert.equal(findComponent(track, "ProbabilityTrack").props.state, "ready");
    assert.doesNotMatch(textOf(track), /tracks could not be loaded|Loading full probability tracks/);
  }
});

test("loading resources remain distinct until their mocked requests settle", async () => {
  let release;
  const pending = new Promise((resolve) => { release = resolve; });
  const resources = resourceMock({ annotationOk: true });
  const harness = hookHarness(async (url) => { await pending; return resources.fetchMock(url); });
  let track = await harness.settle("TrackPanel", panelProps(record(), { runSixFrame: true }));
  assert.match(textOf(track), /Loading the original sequence/);
  assert.match(textOf(track), /Loading six-frame output/);
  assert.equal(findComponent(track, "FeatureRows").props.message, "Loading genome annotations…");
  assert.equal(findComponent(track, "ProbabilityTrack").props.state, "loading");
  assert.doesNotMatch(textOf(track), /input sequence could not be loaded|Six-frame translation is unavailable/);
  release();
  track = await harness.settle("TrackPanel", panelProps(record(), { runSixFrame: true }));
  assert.match(textOf(track), /Original sequence \(JSON\)/);
  assert.equal(findComponent(track, "FeatureRows").props.message, "No annotated features were returned for this record.");
  assert.equal(findComponent(track, "ProbabilityTrack").props.state, "unavailable");
});

test("changing jobs clears old results, record selection, and the open details view", async () => {
  const firstJob = jobMock([record(), record({ accession_id: "synthetic_b" })]);
  const harness = hookHarness(async (url) => {
    const pathname = new URL(url).pathname;
    if (pathname.startsWith("/api/jobs/synthetic-job")) return firstJob(url);
    if (pathname === "/api/jobs/synthetic-pending") return jsonResponse({
      job_id: "synthetic-pending", status: "queued", stage: "queued", progress: 0, error_message: null,
    });
    if (pathname === "/api/jobs/synthetic-next") return jsonResponse({
      job_id: "synthetic-next", status: "done", stage: "done", progress: 100, error_message: null,
    });
    if (pathname === "/api/jobs/synthetic-next/results") return jsonResponse({
      job_id: "synthetic-next", options: { run_six_frame: false, both_strands: false },
      records: [record({ accession_id: "synthetic_new" })], downloads: {},
    });
    throw new Error("Unexpected mocked URL: " + pathname);
  });
  let tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  findComponent(tree, "SummaryPanel").props.onSelect(1);
  findComponent(tree, "SummaryPanel").props.onView(1);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-job" });
  assert.equal(findComponent(tree, "TrackPanel").props.record.accession_id, "synthetic_b");
  assert.ok(findComponent(tree, "RecordDetailsModal"));
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-pending" });
  assert.equal(findComponent(tree, "TrackPanel"), null);
  assert.equal(findComponent(tree, "SummaryPanel"), null);
  assert.equal(findComponent(tree, "RecordDetailsModal"), null);
  tree = await harness.settle("ResultsWorkspace", { jobId: "synthetic-next" });
  assert.equal(findComponent(tree, "TrackPanel").props.record.accession_id, "synthetic_new");
  assert.equal(findComponent(tree, "SummaryPanel").props.selectedIndex, 0);
});

function findNode(node, predicate) {
  if (!node || typeof node !== "object") return null;
  if (Array.isArray(node)) {
    for (const child of node) {
      const found = findNode(child, predicate);
      if (found) return found;
    }
    return null;
  }
  return predicate(node) ? node : findNode(node.props?.children, predicate);
}

function nodeWithClass(tree, className) {
  return findNode(tree, (node) => node.props?.className?.split(" ").includes(className));
}

// Hand-built display fixtures, deliberately independent of model/translation code.
function displayProducts(overrides = {}) {
  const shift = (value) => ({
    shift: value, upstream: "", downstream: "", fusion: "", stopMessage: "",
    upstreamMeta: "", downstreamStart0: 60, downstreamEnd0: 100, downstreamStartOriented0: 60, hitStop: false,
  });
  return {
    ready: true, message: "", strand: "+", orfStart0: 20, noShiftEnd0: 100,
    displayOrfStart0: 20, displayNoShiftEnd0: 100, slip0: 59,
    sequenceLength: 120, frameStartOriented0: 20, suggestedBoundary1: null,
    noShiftAa: "", contextLabel: "mock", contextSource: null,
    byShift: { "-1": shift(-1), "1": shift(1) }, ...overrides,
  };
}

// A one-piece gene over the whole mocked record, with the frame shifting after the codon ending at slip0.
function withReading(products) {
  const length = products.sequenceLength;
  return {
    ...products,
    reading: {
      transcript: { seq: "", oriented0: Int32Array.from({ length }, (_, index) => index), pieceStarts: [0], piecesEnd: length },
      codingStart: products.frameStartOriented0, boundary: products.slip0 + 1, pieceCount: 1,
      coverage: [{ start1: 1, end1: length }],
    },
  };
}

async function clickTrack(harness, props, tree, x, y, { moveTo, target } = {}) {
  const initialSvg = nodeWithClass(tree, "track-svg");
  const [, , canvasWidth, canvasHeight] = initialSvg.props.viewBox.split(" ").map(Number);
  const element = {
    getBoundingClientRect: () => ({ left: 0, top: 0, width: canvasWidth, height: canvasHeight }),
    setPointerCapture() {}, hasPointerCapture: () => false,
  };
  let stopped = false;
  const event = {
    button: 0, pointerId: 1, clientX: x, clientY: y,
    target: { closest: () => null }, currentTarget: element,
    preventDefault() {}, stopPropagation() { stopped = true; },
  };
  let svg = nodeWithClass(tree, "track-svg");
  svg.props.ref(element);
  svg.props.onPointerDownCapture(event);
  target?.props.onPointerDown?.(event);
  if (!stopped) svg.props.onPointerDown(event);
  tree = await harness.settle("TrackPanel", props);
  if (moveTo) {
    event.clientX = moveTo.x;
    event.clientY = moveTo.y;
    svg = nodeWithClass(tree, "track-svg");
    svg.props.onPointerMoveCapture(event);
    svg.props.onPointerMove(event);
    tree = await harness.settle("TrackPanel", props);
  }
  nodeWithClass(tree, "track-svg").props.onPointerUp(event);
  tree = await harness.settle("TrackPanel", props);
  target?.props.onClick?.(event);
  nodeWithClass(tree, "track-svg").props.onClick(event);
  return harness.settle("TrackPanel", props);
}

test("selecting either product row does not also place the marker", async (t) => {
  for (const selectedShift of [-1, 1]) {
    await t.test(`row ${selectedShift}`, async () => {
      const moves = [], shifts = [], selections = [];
      const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
      const rec = record({ length: 120 });
      const props = panelProps(rec, {
        position: 60, onPositionChange: (value) => moves.push(value),
        onShiftChange: (value) => shifts.push(value),
        onSelectedBlockChange: (value) => { if (value) selections.push(value); },
      });
      let tree = await harness.settle("TrackPanel", props);
      const productComponent = findComponent(tree, "ProductRows");
      const rendered = ui.ProductRows(productComponent.props);
      const rect = nodeWithClass(rendered, selectedShift === -1 ? "product-minus" : "product-plus");
      for (let click = 0; click < 2; click++) {
        tree = await clickTrack(harness, props, tree,
          rect.props.x + rect.props.width / 2, rect.props.y + rect.props.height / 2);
      }
      assert.deepEqual(shifts, [selectedShift, selectedShift]);
      assert.equal(selections.length, 2);
      assert.deepEqual(moves, [], "block selection must not invoke background marker placement");
    });
  }
});

test("an empty-track click still places the marker once", async () => {
  const moves = [];
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const props = panelProps(record({ length: 120 }), {
    position: 60, onPositionChange: (value) => moves.push(value),
  });
  const tree = await harness.settle("TrackPanel", props);
  const region = nodeWithClass(tree, "probability-region");
  await clickTrack(harness, props, tree, 500, region.props.y + region.props.height / 2);
  assert.equal(moves.length, 1);
  assert.ok(moves[0] >= 1 && moves[0] <= 120);
});

test("dragging empty space pans without also placing a marker", async () => {
  const moves = [];
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const props = panelProps(record({ length: 500 }), {
    position: 250, onPositionChange: (value) => moves.push(value),
  });
  let tree = await harness.settle("TrackPanel", props);
  findNode(tree, (node) => node.type === "button" && textOf(node) === "Zoom in").props.onClick();
  tree = await harness.settle("TrackPanel", props);
  const before = findComponent(tree, "ProductRows").props.view;
  const region = nodeWithClass(tree, "probability-region");
  const y = region.props.y + region.props.height / 2;
  tree = await clickTrack(harness, props, tree, 500, y, { moveTo: { x: 400, y } });
  const after = findComponent(tree, "ProductRows").props.view;
  assert.ok(after.start > before.start);
  assert.equal(after.end - after.start, before.end - before.start);
  assert.deepEqual(moves, []);
});

test("a candidate control selects its candidate without a background marker action", async () => {
  const moves = [], selections = [];
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const props = panelProps(record({ length: 120 }), {
    position: 60, onPositionChange: (value) => moves.push(value),
    onPeakChange: (value) => selections.push(value),
  });
  const tree = await harness.settle("TrackPanel", props);
  const peak = nodeWithClass(tree, "peak");
  const line = findNode(peak, (node) => node.type === "line");
  await clickTrack(harness, props, tree, line.props.x1, (line.props.y1 + line.props.y2) / 2, { target: peak });
  assert.deepEqual(selections, [0]);
  assert.deepEqual(moves, []);
});

test("the same interval has matching block and overlay bounds at different zooms and widths", () => {
  const cell = {
    key: "mock-cell", coordLabel: "mock", genomicStart1: 31, genomicEnd1: 33,
    relativeLabel: "mock", dna: "XYZ", rna: "XYZ", aa: "?",
    isSite: false, isTranslationStart: false, isStop: false,
  };
  const row = { key: "mock-row", label: "mock", detail: "mock", selected: false,
    siteCodonComplete: true, startLabel: "", endLabel: "", cells: [cell] };
  for (const view of [{ start: 1, end: 120 }, { start: 20, end: 79 }]) {
    for (const trackRight of [984, 1984]) {
      const block = nodeWithClass(ui.ProductRows({
        products: displayProducts({ displayOrfStart0: 30, displayNoShiftEnd0: 33 }),
        selectedShift: -1, view, trackRight, showCodons: true,
      }), "product-no-shift");
      const overlay = nodeWithClass(ui.ZoomedCodonTrack({
        rows: [row], view, trackRight, productsReady: true,
      }), "zoomed-codon-cell");
      const box = findNode(overlay, (node) => node.type === "rect");
      assert.ok(Math.abs(block.props.x - box.props.x) < 1e-9,
        `left edge differs at view ${view.start}-${view.end}, width ${trackRight}`);
      assert.ok(Math.abs(block.props.width - box.props.width) < 1e-9,
        `interval width differs at view ${view.start}-${view.end}, width ${trackRight}`);
      const feature = ui.projectFeatureSegment(31, 33, 0, view, trackRight);
      const [orf] = ui.mergeVisibleOrfs([
        { start: 31, end: 33, coding_start: 31, coding_end: 33, aa: "?" },
      ], [], "+1", view, trackRight);
      for (const other of [feature, orf]) {
        assert.ok(Math.abs(other.x - block.props.x) < 1e-9);
        assert.ok(Math.abs(other.width - block.props.width) < 1e-9);
      }
      for (const [x, hit] of [
        [block.props.x - 0.1, false], [block.props.x + 0.1, true],
        [block.props.x + block.props.width - 0.1, true],
        [block.props.x + block.props.width + 0.1, false],
      ]) {
        assert.equal(Boolean(ui.productSegmentHit(30, 33, block.props.y,
          x, block.props.y + block.props.height / 2, view, trackRight)), hit);
      }
    }
  }
});

test("interval projection uses endpoint boundaries and clips only at viewport edges", () => {
  // 100 center-to-center units across 1,000 pixels: each unit spans 10 pixels.
  const view = { start: 1, end: 101 };
  const bounds = ui.projectTrackInterval(31, 33, view, 1112);
  assert.equal(bounds.x, 407);
  assert.equal(bounds.width, 30);
  const leftClipped = ui.projectTrackInterval(-10, 2, view, 1112);
  assert.equal(leftClipped.x, 112);
  assert.equal(leftClipped.width, 15);
  const rightClipped = ui.projectTrackInterval(100, 110, view, 1112);
  assert.equal(rightClipped.x + rightClipped.width, 1112);
  assert.equal(rightClipped.width, 15);
});

test("readable text zoom adapts to the available track width", () => {
  let previousCapacity = 0;
  for (const canvasWidth of [320, 768, 1280, 1920]) {
    const trackWidth = canvasWidth - 112 - 16;
    const capacity = ui.codonLabelCapacity(trackWidth);
    assert.ok(capacity > previousCapacity);
    previousCapacity = capacity;
    const minimum = Math.min(60, capacity);
    let view = { start: 1, end: 500 };
    for (let i = 0; i < 24; i++) view = ui.zoomView(view, 500, 0.65, 250, minimum);
    assert.equal(view.end - view.start + 1, minimum);
    assert.ok(minimum <= capacity, "zoom controls must be able to reach a readable label density");
    const font = ui.codonFontSize(3 * trackWidth / Math.max(1, minimum - 1));
    assert.ok(font >= 12 && font <= 16);
    assert.equal(ui.clampView({ start: 490, end: 489 + minimum }, 500).end, 500);
    for (const moved of [ui.centerViewOnPosition(490, view, 500), ui.viewFromMinimapX(300, minimum, 500, canvasWidth - 16)]) {
      assert.equal(moved.end - moved.start + 1, minimum, "navigation must preserve a narrow zoom window");
    }
  }
});

test("larger two-line text stays within the same row geometry as its clickable block", () => {
  const cell = { key: "mock", coordLabel: "mock", genomicStart1: 31, genomicEnd1: 33,
    relativeLabel: "mock", dna: "XYZ", rna: "XYZ", aa: "?",
    isSite: false, isTranslationStart: false, isStop: false };
  const view = { start: 1, end: 60 };
  const row = { key: "mock", label: "mock", detail: "mock", selected: false,
    siteCodonComplete: true, startLabel: "", endLabel: "", cells: [cell] };
  const rendered = ui.ZoomedCodonTrack({ rows: [row], view, trackRight: 984, productsReady: true });
  const box = findNode(nodeWithClass(rendered, "zoomed-codon-cell"), (node) => node.type === "rect");
  const dna = nodeWithClass(rendered, "zoomed-codon-dna");
  const aa = nodeWithClass(rendered, "zoomed-codon-aa");
  assert.ok(dna.props.style.fontSize >= 12);
  assert.ok(aa.props.y - dna.props.y >= dna.props.style.fontSize);
  const block = nodeWithClass(ui.ProductRows({
    products: displayProducts({ displayOrfStart0: 30, displayNoShiftEnd0: 33 }),
    selectedShift: -1, view, trackRight: 984, showCodons: true,
  }), "product-no-shift");
  assert.equal(box.props.y, block.props.y);
  assert.equal(box.props.height, block.props.height);
});

test("SVG sizing follows the mounted element and ignores notifications from replaced elements", async () => {
  const observers = [];
  class Observer {
    constructor(callback) { this.callback = callback; this.disconnected = false; observers.push(this); }
    observe() {}
    disconnect() { this.disconnected = true; }
  }
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts(), resizeObserver: Observer });
  const props = panelProps(record({ length: 120 }));
  let tree = await harness.settle("TrackPanel", props);
  const element = { clientWidth: 1429, addEventListener() {}, removeEventListener() {} };
  nodeWithClass(tree, "track-svg").props.ref(element);
  tree = await harness.settle("TrackPanel", props);
  assert.equal(Number(nodeWithClass(tree, "track-svg").props.viewBox.split(" ")[2]), 1429);
  element.clientWidth = 689;
  observers[0].callback();
  tree = await harness.settle("TrackPanel", props);
  assert.equal(Number(nodeWithClass(tree, "track-svg").props.viewBox.split(" ")[2]), 689);
  nodeWithClass(tree, "track-svg").props.ref(null);
  assert.equal(observers[0].disconnected, true);
  const replacement = { clientWidth: 241, addEventListener() {}, removeEventListener() {} };
  nodeWithClass(tree, "track-svg").props.ref(replacement);
  observers[0].callback();
  tree = await harness.settle("TrackPanel", props);
  assert.equal(Number(nodeWithClass(tree, "track-svg").props.viewBox.split(" ")[2]), 241);
  nodeWithClass(tree, "track-svg").props.ref(null);
  assert.equal(observers.at(-1).disconnected, true);
});

function findAllNodes(node, predicate, found = []) {
  if (!node || typeof node !== "object") return found;
  if (Array.isArray(node)) {
    node.forEach((child) => findAllNodes(child, predicate, found));
    return found;
  }
  if (predicate(node)) found.push(node);
  return findAllNodes(node.props?.children, predicate, found);
}

test("an unavailable preview is titled as context and states its reason once", async () => {
  const harness = hookHarness(resourceMock().fetchMock);
  const rec = record({ top_peaks: [{ rank: 1, pos: 2, type: -1, source: "model" }] });
  const tree = await harness.settle("FrameshiftPanel", panelProps(rec));
  assert.equal(textOf(findNode(tree, (node) => node.type === "h2")), "Candidate Sequence Context");
  assert.doesNotMatch(textOf(tree), /Frameshift Product Preview|Copy preview protein/);
  assert.equal(textOf(tree).split("No upstream ORF found").length - 1, 1);
  const fallbacks = findAllNodes(tree, (node) => node.type?.name === "SequenceBox").map((node) => node.props.fallback);
  assert.deepEqual(fallbacks, Array(3).fill("Not available at this position."));
});

test("Reset restores both the returned position and the returned shift", async () => {
  const moves = [], shifts = [];
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const rec = record({ length: 120, top_peaks: [{ rank: 1, pos: 60, type: 1, source: "model" }] });
  const tree = await harness.settle("FrameshiftPanel", panelProps(rec, {
    position: 63, shift: -1,
    onPositionChange: (value) => moves.push(value), onShiftChange: (value) => shifts.push(value),
  }));
  findNode(tree, (node) => node.type === "button" && textOf(node).trim() === "Reset").props.onClick();
  assert.deepEqual(moves, [60]);
  assert.deepEqual(shifts, [1]);
});

test("a codon-end preview explains in plain words where the frame shifts", async () => {
  const harness = hookHarness(resourceMock().fetchMock, {
    productSet: withReading(displayProducts({ slip0: 62, insideCodonSite1: 61 })),
  });
  const rec = record({ length: 120, top_peaks: [{ rank: 1, pos: 61, type: -1, source: "model" }] });
  const tree = await harness.settle("FrameshiftPanel", panelProps(rec, { position: 61 }));
  // The mocked sequence is too short to name the codon's letters.
  assert.match(textOf(tree), /Position 61 is the first letter of its codon\..*shifts after this codon\. The model's position does not change\./);
  assert.doesNotMatch(textOf(tree), /junction|last base of the upstream codon/);
  assert.equal(textOf(findNode(tree, (node) => node.type === "h2")), "Frameshift Product Preview");
  assert.equal(findNode(tree, (node) => node.type === "button" && /^Preview at codon end/.test(textOf(node))), null);
});

test("at codon zoom with nothing to draw, the hint says why instead of asking to zoom in", async () => {
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const tree = await harness.settle("TrackPanel", panelProps(record({ length: 30 }), { position: 10 }));
  const hint = textOf(nodeWithClass(tree, "track-codon-hint"));
  // This mocked record has no annotation, so the wording names the ORF search.
  assert.match(hint, /No open reading frame found here, so there are no codons to show\./);
  assert.doesNotMatch(hint, /Zoom in to reveal|is elsewhere/);
  // The rows carry the same reason instead of the selected site's bars and labels.
  const productRows = findComponent(tree, "ProductRows");
  assert.equal(productRows.props.emptyMessage, "No open reading frame found here, so there are no codons to show.");
  const rendered = render(ui.ProductRows, productRows.props);
  assert.match(rendered, /Reading frames in view/);
  assert.match(rendered, /No open reading frame found here/);
  assert.doesNotMatch(rendered, /Frameshift products|product-slip-line|product-minus/);
  // The marker is in view here, so there is nothing to return to.
  assert.equal(findNode(tree, (node) => node.type === "button" && textOf(node).trim() === "Go to site"), null);
});

test("rows that describe the genes in view are not labelled or decorated as a frameshift product", () => {
  const props = { products: displayProducts(), selectedShift: -1, view: { start: 40, end: 80 }, trackRight: 984, showCodons: true };
  const product = render(ui.ProductRows, props);
  assert.match(product, /Frameshift products/);
  assert.match(product, /product-slip-line/);
  const frames = render(ui.ProductRows, { ...props, viewFrames: true });
  assert.match(frames, /Reading frames in view/);
  assert.doesNotMatch(frames, /Frameshift products|product-slip-line|product-minus|product-plus/);
});

test("codon rows on the minus strand say that they read right to left", () => {
  const cell = (strand, start) => ({
    key: `${strand}:${start}`, coordLabel: "", genomicStart1: start, genomicEnd1: start + 2, relativeLabel: "",
    dna: "ATG", rna: "AUG", aa: "M", isSite: false, isTranslationStart: false, isStop: false, strand,
  });
  const props = (cells) => ({
    rows: [{ key: "zero", label: "0 frame", detail: "", selected: false, siteCodonComplete: true, startLabel: "", endLabel: "", cells }],
    view: { start: 1, end: 30 }, trackRight: 984, productsReady: true,
  });
  assert.doesNotMatch(render(ui.ZoomedCodonTrack, props([cell("+", 1)])), /right to left/);
  assert.match(render(ui.ZoomedCodonTrack, props([cell("-", 1)])), /− strand: read these codons right to left/);
  assert.match(render(ui.ZoomedCodonTrack, props([cell("+", 1), cell("-", 7)])), /each gene(&#x27;|')s strand/);
  // A - strand codon outside the view does not trigger the note.
  assert.doesNotMatch(render(ui.ZoomedCodonTrack, props([cell("+", 1), cell("-", 40)])), /right to left/);
});

test("the line where the frame changes carries a plain label without a coordinate", () => {
  const props = { selectedShift: -1, view: { start: 40, end: 80 }, trackRight: 984, showCodons: false };
  for (const products of [displayProducts({ slip0: 62 }), displayProducts({ slip0: 62, insideCodonSite1: 61 })]) {
    const html = render(ui.ProductRows, { ...props, products });
    assert.match(html, />frame shifts here</);
    assert.doesNotMatch(html, /junction|site 6/);
  }
});

test("track labels sit beside the line, inside bars only where they fit, and never under the badge", () => {
  const base = { selectedShift: -1, trackRight: 984, showCodons: false, products: displayProducts({ slip0: 62 }) };
  // Line in the middle of the view: the label reads to its right, and the wide shifted bars carry their names.
  const middle = render(ui.ProductRows, { ...base, view: { start: 1, end: 120 } });
  assert.match(middle, /text-anchor="start"[^>]*>frame shifts here</);
  assert.match(middle, />frameshift -1</);
  assert.match(middle, />frameshift \+1</);
  // Line near the right edge: the label moves to the left of the line instead of being crossed by it.
  const nearRight = render(ui.ProductRows, { ...base, view: { start: 1, end: 64 } });
  assert.match(nearRight, /text-anchor="end"[^>]*>frame shifts here</);
  // Zoomed far out: the bars are slivers, so no floating names, and no label would fit beside the badge.
  const zoomedOut = render(ui.ProductRows, { ...base, view: { start: 1, end: 100000 } });
  assert.doesNotMatch(zoomedOut, /frame shifts here|frameshift -1|frameshift \+1/);
});

function loadApi(fetchMock) {
  const module = { exports: {} };
  vm.runInNewContext(apiCode, {
    module, exports: module.exports, require, process: { env: {} }, fetch: fetchMock, JSON,
    window: { location: { hostname: "localhost", origin: "http://localhost:8000" } },
  });
  return module.exports;
}

test("request failures explain what went wrong instead of showing a browser or parser message", async () => {
  const failure = async (fetchMock) => {
    try {
      await loadApi(fetchMock).apiJson("/api/jobs/x");
    } catch (error) {
      return { message: error.message, status: error.status };
    }
    throw new Error("expected the request to fail");
  };
  const offline = await failure(async () => { throw new TypeError("Failed to fetch"); });
  assert.equal(offline.status, null);
  assert.match(offline.message, /Could not reach the PRForm server/);
  const proxyPage = await failure(async () => ({ ok: false, status: 502, text: async () => "<html>Bad gateway</html>" }));
  assert.equal(proxyPage.status, 502);
  assert.match(proxyPage.message, /could not complete the request \(HTTP 502\)/);
  const garbled = await failure(async () => ({ ok: true, status: 200, text: async () => "<html>" }));
  assert.match(garbled.message, /could not be read/);
  const explained = await failure(async () => ({ ok: false, status: 404, text: async () => JSON.stringify({ detail: "Job not found." }) }));
  assert.deepEqual(explained, { message: "Job not found.", status: 404 });
  const validation = await failure(async () => ({ ok: false, status: 422, text: async () => JSON.stringify({ detail: [{ msg: "first problem" }, { msg: "second problem" }] }) }));
  assert.equal(validation.message, "first problem; second problem");
});

test("the results page keeps checking after a brief outage but stops for a job that does not exist", async () => {
  const scheduled = [];
  const timers = { setTimeout: (callback, delay) => { scheduled.push({ callback, delay }); return scheduled.length; } };
  let statusCalls = 0;
  const harness = hookHarness(async (url) => {
    const pathname = new URL(url).pathname;
    if (pathname === "/api/jobs/brief-outage") {
      statusCalls += 1;
      if (statusCalls === 1) throw new TypeError("Failed to fetch");
      return jsonResponse({ job_id: "brief-outage", status: "done", progress: 100, stage: "done", error_message: null });
    }
    if (pathname === "/api/jobs/brief-outage/results") {
      return jsonResponse({ job_id: "brief-outage", options: {}, records: [record({ top_peaks: [] })], downloads: {}, warnings: [] });
    }
    throw new Error("Unexpected mocked URL: " + pathname);
  }, { timers });
  let tree = await harness.settle("ResultsWorkspace", { jobId: "brief-outage" });
  assert.match(textOf(tree), /Could not reach the PRForm server.*Retrying automatically/);
  assert.deepEqual(scheduled.map((entry) => entry.delay), [2000]);
  scheduled[0].callback();
  tree = await harness.settle("ResultsWorkspace", { jobId: "brief-outage" });
  assert.doesNotMatch(textOf(tree), /Could not reach|Retrying/);
  assert.match(textOf(tree), /Completed/);
  assert.equal(statusCalls, 2);

  const missingScheduled = [];
  const missing = hookHarness(async () => ({ ok: false, status: 404, text: async () => JSON.stringify({ detail: "Job not found." }) }), {
    timers: { setTimeout: (_callback, delay) => { missingScheduled.push(delay); return 1; } },
  });
  const missingTree = await missing.settle("ResultsWorkspace", { jobId: "no-such-job" });
  assert.match(textOf(missingTree), /Job not found\./);
  assert.doesNotMatch(textOf(missingTree), /Retrying/);
  assert.deepEqual(missingScheduled, []);
});

test("renamed record names show as a neutral notice and do not count as an annotation warning", async () => {
  const notice = { code: "records_renamed", message: "Some record names contained characters that cannot be used in links, so they were renamed: A/duck/1 → A_duck_1." };
  const html = render(ui.JobWarnings, { warnings: [notice] });
  assert.match(html, /class="notice" role="status"/);
  assert.doesNotMatch(html, /role="alert"/);
  const failure = { code: "annotation_failed", message: "Prokka annotation failed." };
  const both = render(ui.JobWarnings, { warnings: [failure, notice], logUrl: "/api/jobs/x/annotation.log" });
  assert.match(both, /role="alert"[^]*Prokka annotation failed[^]*Download annotation log/);
  assert.match(both, /role="status"[^]*A_duck_1/);

  const harness = hookHarness(async (url) => {
    const pathname = new URL(url).pathname;
    if (pathname === "/api/jobs/renamed") return jsonResponse({ job_id: "renamed", status: "done", progress: 100, stage: "done", error_message: null });
    if (pathname === "/api/jobs/renamed/results") {
      return jsonResponse({ job_id: "renamed", options: {}, records: [record({ top_peaks: [] })], downloads: {}, warnings: [notice] });
    }
    throw new Error("Unexpected mocked URL: " + pathname);
  });
  const tree = await harness.settle("ResultsWorkspace", { jobId: "renamed" });
  assert.match(textOf(tree), /Completed/);
  assert.doesNotMatch(textOf(tree), /annotation warning/);
});

test("gene names are drawn after the marker so the marker line never runs through them", async () => {
  const harness = hookHarness(resourceMock().fetchMock, { productSet: displayProducts() });
  const tree = await harness.settle("TrackPanel", panelProps(record({ length: 120 }), { position: 60 }));
  const order = [];
  const walk = (node) => {
    if (!node || typeof node !== "object") return;
    if (Array.isArray(node)) { node.forEach(walk); return; }
    if (node.props?.className === "selected-position-cursor") order.push("marker");
    if (node.type?.name === "FeatureRows") order.push(`features:${node.props.layer ?? "glyphs"}`);
    walk(node.props?.children);
  };
  walk(tree);
  assert.deepEqual(order, ["features:glyphs", "marker", "features:labels"]);
});
