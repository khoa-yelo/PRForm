"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { ChangeEvent, DragEvent, FormEvent, useRef, useState } from "react";

import { apiJson } from "../lib/api";

const DEFAULT_STATUS = "Paste FASTA text or choose a file.";

type WebExample = {
  id: "influenza-genome" | "sars-cov2" | "nanovirus-no-prf";
  label: string;
  expected: string;
};

type LoadedWebExample = WebExample & {
  fasta_text: string;
  annotation_filename?: string | null;
  annotation_text?: string | null;
};

const WEB_EXAMPLES: WebExample[] = [
  { id: "influenza-genome", label: "Influenza A — full genome", expected: "Full genome (all segments)" },
  { id: "sars-cov2", label: "SARS-CoV-2", expected: "Full genome" },
  { id: "nanovirus-no-prf", label: "Nanovirus", expected: "no PRF call" },
];

export function UploadForm() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [annotationFile, setAnnotationFile] = useState<File | null>(null);
  const [annotationFromExample, setAnnotationFromExample] = useState(false);
  const [fastaText, setFastaText] = useState("");
  const [runProkka, setRunProkka] = useState(true);
  const [runSixFrame, setRunSixFrame] = useState(true);
  const [bothStrands, setBothStrands] = useState(false);
  const [topK, setTopK] = useState("3");
  const [status, setStatus] = useState(DEFAULT_STATUS);
  const [submitting, setSubmitting] = useState(false);
  const [loadingExampleId, setLoadingExampleId] = useState<WebExample["id"] | null>(null);
  const [dragTarget, setDragTarget] = useState<null | "fasta" | "annotation">(null);
  const fastaInputRef = useRef<HTMLInputElement | null>(null);
  const annotationInputRef = useRef<HTMLInputElement | null>(null);

  const setSelectedFastaFile = (next: File | null) => {
    setFile(next);
    if (next) {
      setFastaText("");
      setStatus(`Selected ${next.name}`);
      return;
    }
    setStatus(DEFAULT_STATUS);
  };

  const fallbackStatus = () => {
    if (file) {
      return `Selected ${file.name}`;
    }
    if (fastaText.trim()) {
      return "Using pasted FASTA text.";
    }
    return DEFAULT_STATUS;
  };

  const onFile = (event: ChangeEvent<HTMLInputElement>) => {
    const next = event.target.files?.[0] ?? null;
    setSelectedFastaFile(next);
  };

  const setSelectedAnnotationFile = (next: File | null) => {
    setAnnotationFile(next);
    setAnnotationFromExample(false);
    if (next) {
      setStatus(`Selected ${next.name} as the annotation file.`);
      return;
    }
    setStatus(fallbackStatus());
  };

  const onAnnotationFile = (event: ChangeEvent<HTMLInputElement>) => {
    const next = event.target.files?.[0] ?? null;
    setSelectedAnnotationFile(next);
  };

  const clearFastaFile = () => {
    setSelectedFastaFile(null);
    if (fastaInputRef.current) {
      fastaInputRef.current.value = "";
    }
  };

  const clearAnnotationFile = () => {
    setSelectedAnnotationFile(null);
    if (annotationInputRef.current) {
      annotationInputRef.current.value = "";
    }
  };

  const loadExample = async (example: WebExample) => {
    setLoadingExampleId(example.id);
    setStatus(`Loading ${example.label} test data...`);
    try {
      const loaded = await apiJson<LoadedWebExample>(`/api/examples/${example.id}`);
      // The example's GFF appears in the annotation field, so it can be cleared before running.
      const annotation = loaded.annotation_text
        ? new File([loaded.annotation_text], loaded.annotation_filename || `${example.id}.gff`, { type: "text/plain" })
        : null;
      setFile(null);
      setAnnotationFile(annotation);
      setAnnotationFromExample(annotation !== null);
      setFastaText(loaded.fasta_text);
      setRunProkka(false);
      setBothStrands(false);
      if (fastaInputRef.current) fastaInputRef.current.value = "";
      if (annotationInputRef.current) annotationInputRef.current.value = "";
      setStatus(annotation
        ? `Loaded ${loaded.label}: ${loaded.expected}. Its annotation GFF is attached as gene context; candidates still come from the model.`
        : `Loaded ${loaded.label}: ${loaded.expected}. Prokka is off for this quick PRF test.`);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not load the example FASTA.");
    } finally {
      setLoadingExampleId(null);
    }
  };

  const onDropZoneDragOver = (event: DragEvent<HTMLDivElement>, target: "fasta" | "annotation") => {
    event.preventDefault();
    if (dragTarget !== target) {
      setDragTarget(target);
    }
  };

  const onDropZoneDragLeave = (event: DragEvent<HTMLDivElement>, target: "fasta" | "annotation") => {
    event.preventDefault();
    const related = event.relatedTarget as Node | null;
    if (!related || !event.currentTarget.contains(related)) {
      if (dragTarget === target) {
        setDragTarget(null);
      }
    }
  };

  const onDropZoneDrop = (event: DragEvent<HTMLDivElement>, target: "fasta" | "annotation") => {
    event.preventDefault();
    setDragTarget(null);
    const next = event.dataTransfer.files?.[0] ?? null;
    if (!next) {
      return;
    }
    if (target === "annotation") {
      setSelectedAnnotationFile(next);
      return;
    }
    setSelectedFastaFile(next);
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const requestedTopK = Number(topK);
    if (!Number.isSafeInteger(requestedTopK) || requestedTopK < 1) {
      setStatus("Enter a positive whole number for Top-K peaks.");
      return;
    }
    setSubmitting(true);
    setStatus("Creating job...");
    try {
      const form = new FormData();
      if (file) {
        form.set("fasta_file", file);
      } else if (fastaText.trim()) {
        form.set("fasta_text", fastaText);
      }
      if (annotationFile) {
        form.set("annotation_file", annotationFile);
      }
      form.set(
        "options",
        JSON.stringify({
          // An example's GFF is gene context only: curated sites must not replace its model candidates.
          submission_mode: annotationFile && !annotationFromExample ? "annotated" : "predict",
          run_prokka: annotationFile ? false : runProkka,
          run_six_frame: runSixFrame,
          both_strands: bothStrands,
          top_k: requestedTopK,
        })
      );
      const response = await apiJson<{ job_id: string }>("/api/jobs", { method: "POST", body: form });
      router.push(`/jobs/?jobId=${encodeURIComponent(response.job_id)}`);
    } catch (error) {
      setStatus(error instanceof Error ? error.message : "Could not create job.");
      setSubmitting(false);
    }
  };

  const hasFastaInput = Boolean(file || fastaText.trim());
  const canSubmit = Boolean(annotationFile || hasFastaInput);
  const canRunProkka = !annotationFile;

  return (
    <main className="shell">
      <form className="submit-grid" onSubmit={submit}>
        <section className="input-pane">
          <div className="brand-row">
            <img src="/PRForm_Logo.png" alt="" className="logo" />
            <div>
              <h1>PRForm</h1>
              <p>Predict programmed ribosomal frameshift sites from viral FASTA.</p>
              <div className="brand-links">
                <a href="#examples">Try test data</a>
                <Link href="/help/">Help &amp; interpret results</Link>
              </div>
            </div>
          </div>

          <section id="examples" className="example-panel" aria-labelledby="example-panel-title">
            <div>
              <strong id="example-panel-title">Try a test sequence</strong>
              <span>Loads a packaged FASTA, its matching annotation GFF, and the expected outcome before you run it.</span>
            </div>
            <div className="example-actions">
              {WEB_EXAMPLES.map((example) => (
                <button
                  key={example.id}
                  type="button"
                  className="secondary-button example-button"
                  disabled={loadingExampleId !== null}
                  onClick={() => loadExample(example)}
                >
                  <strong>{example.label}</strong>
                  <span>{loadingExampleId === example.id ? "Loading..." : example.expected}</span>
                </button>
              ))}
            </div>
          </section>

          <label className="field-label" htmlFor="fasta-text">Genome FASTA</label>
          <textarea
            id="fasta-text"
            value={fastaText}
            onChange={(event) => {
              setFastaText(event.target.value);
              if (event.target.value) {
                setFile(null);
                if (fastaInputRef.current) {
                  fastaInputRef.current.value = "";
                }
              }
            }}
            spellCheck={false}
            placeholder={">NC_000000.1\nACGTACGT..."}
          />

          <div
            className={`drop-zone${dragTarget === "fasta" ? " active" : ""}`}
            onDragOver={(event) => onDropZoneDragOver(event, "fasta")}
            onDragLeave={(event) => onDropZoneDragLeave(event, "fasta")}
            onDrop={(event) => onDropZoneDrop(event, "fasta")}
          >
            <div className="drop-zone-title">Drop FASTA file here</div>
            <div className="drop-zone-meta">Accepts `.fasta`, `.fa`, `.fna`, `.txt`, `.gz`</div>
          </div>
          <div className="file-row">
            <input ref={fastaInputRef} id="fasta-file" type="file" accept=".fasta,.fa,.fna,.txt,.gz" onChange={onFile} />
            <label htmlFor="fasta-file" className="secondary-button">Choose File</label>
            <span>{file ? file.name : "No file selected"}</span>
            {file ? (
              <button type="button" className="secondary-button" onClick={clearFastaFile}>Clear</button>
            ) : null}
          </div>

          <label className="field-label" htmlFor="annotation-file">Annotation GFF (optional)</label>
          <div
            className={`drop-zone${dragTarget === "annotation" ? " active" : ""}`}
            onDragOver={(event) => onDropZoneDragOver(event, "annotation")}
            onDragLeave={(event) => onDropZoneDragLeave(event, "annotation")}
            onDrop={(event) => onDropZoneDrop(event, "annotation")}
          >
            <div className="drop-zone-title">Drop GFF file here</div>
            <div className="drop-zone-meta">Accepts `.gff`, `.gff3`, `.txt`, `.gz`</div>
          </div>
          <div className="file-row">
            <input
              ref={annotationInputRef}
              id="annotation-file"
              type="file"
              accept=".gff,.gff3,.txt,.gz"
              onChange={onAnnotationFile}
            />
            <label htmlFor="annotation-file" className="secondary-button">Choose File</label>
            <span>{annotationFile ? annotationFile.name : "No annotation selected"}</span>
            {annotationFile ? (
              <button type="button" className="secondary-button" onClick={clearAnnotationFile}>Clear</button>
            ) : null}
          </div>
          <p className="helper-text">
            {annotationFromExample
              ? "This example's GFF supplies gene context only. Candidates come from the model and Prokka is skipped."
              : "Uploaded GFF is optional. If present, curated ribosomal-slippage sites are used and Prokka is skipped."}
          </p>
        </section>

        <aside className="options-pane">
          <h2>Run Options</h2>
          <label className="check-row">
            <input
              type="checkbox"
              checked={canRunProkka ? runProkka : false}
              disabled={!canRunProkka}
              onChange={(event) => setRunProkka(event.target.checked)}
            />
            <span>Run Prokka annotation</span>
          </label>
          <p className="option-note">
            Prokka may fail to annotate some viral genomes. Upload an annotation GFF file if available.
          </p>
          <label className="check-row">
            <input type="checkbox" checked={runSixFrame} onChange={(event) => setRunSixFrame(event.target.checked)} />
            <span>Generate 6-frame translation</span>
          </label>
          <label className="check-row">
            <input type="checkbox" checked={bothStrands} onChange={(event) => setBothStrands(event.target.checked)} />
            <span>Score both strands (about 2× runtime)</span>
          </label>
          <div className="top-k-control">
            <label htmlFor="top-k">Top-K peaks</label>
            <input
              id="top-k"
              type="number"
              min="1"
              step="1"
              required
              aria-describedby="top-k-help"
              value={topK}
              onChange={(event) => setTopK(event.target.value)}
            />
          </div>
          <p id="top-k-help" className="option-note">
            Type a positive whole number or use the up/down arrows. Returns up to that many ranked candidates
            per sequence, limited by available positions. Larger values increase processing time and download size.
          </p>

          <div className="status-line" role="status" aria-live="polite">{status}</div>
          <button className="primary-button" disabled={!canSubmit || submitting}>
            {submitting ? "Submitting" : "Run"}
          </button>
        </aside>
      </form>
    </main>
  );
}
