"use client";

import { useRouter } from "next/navigation";
import { ChangeEvent, DragEvent, FormEvent, useRef, useState } from "react";

import { apiJson } from "../lib/api";

const DEFAULT_STATUS = "Paste FASTA text or choose a file.";

export function UploadForm() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [annotationFile, setAnnotationFile] = useState<File | null>(null);
  const [fastaText, setFastaText] = useState("");
  const [runProkka, setRunProkka] = useState(true);
  const [runSixFrame, setRunSixFrame] = useState(true);
  const [bothStrands, setBothStrands] = useState(false);
  const [topK, setTopK] = useState(3);
  const [status, setStatus] = useState(DEFAULT_STATUS);
  const [submitting, setSubmitting] = useState(false);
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
          submission_mode: annotationFile ? "annotated" : "predict",
          run_prokka: annotationFile ? false : runProkka,
          run_six_frame: runSixFrame,
          both_strands: bothStrands,
          top_k: topK,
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
            </div>
          </div>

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

          <label className="field-label" htmlFor="annotation-file">Trusted annotation GFF (optional)</label>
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
          <p className="helper-text">Uploaded GFF is optional. If present, curated ribosomal-slippage sites are used and Prokka is skipped.</p>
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
          <label className="check-row">
            <input type="checkbox" checked={runSixFrame} onChange={(event) => setRunSixFrame(event.target.checked)} />
            <span>Generate 6-frame translation</span>
          </label>
          <label className="check-row">
            <input type="checkbox" checked={bothStrands} onChange={(event) => setBothStrands(event.target.checked)} />
            <span>Score both strands (about 2× runtime)</span>
          </label>
          <label className="range-row" htmlFor="top-k">
            <span>Top-K peaks</span>
            <strong>{topK}</strong>
          </label>
          <input id="top-k" type="range" min="1" max="10" value={topK} onChange={(event) => setTopK(Number(event.target.value))} />

          <div className="status-line">{status}</div>
          <button className="primary-button" disabled={!canSubmit || submitting}>
            {submitting ? "Submitting" : "Run"}
          </button>
        </aside>
      </form>
    </main>
  );
}
