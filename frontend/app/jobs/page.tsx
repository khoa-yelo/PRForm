import { Suspense } from "react";

import { JobResultsPage } from "../../components/job-results-page";

export default function JobsPage() {
  return (
    <Suspense
      fallback={(
        <main className="shell">
          <section className="input-pane">
            <h1>Loading job</h1>
            <p className="helper-text">Preparing the result workspace.</p>
          </section>
        </main>
      )}
    >
      <JobResultsPage />
    </Suspense>
  );
}
