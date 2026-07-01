"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";

import { ResultsWorkspace } from "./results-workspace";

export function JobResultsPage() {
  const searchParams = useSearchParams();
  const jobId = searchParams.get("jobId")?.trim();

  if (!jobId) {
    return (
      <main className="shell">
        <section className="input-pane">
          <h1>Job link missing</h1>
          <p className="helper-text">Open this page from a submitted PRForm job so the job ID is included in the URL.</p>
          <Link className="secondary-button" href="/">Back to upload</Link>
        </section>
      </main>
    );
  }

  return <ResultsWorkspace jobId={jobId} />;
}
