import Link from "next/link";

export const metadata = {
  title: "PRForm Help",
  description: "How to submit viral FASTA to PRForm and interpret its results.",
};

export default function HelpPage() {
  return (
    <main className="help-shell">
      <header className="help-header">
        <div>
          <p className="eyebrow">PRForm guide</p>
          <h1>Run PRForm and interpret the results</h1>
          <p>
            PRForm scores every nucleotide in a viral FASTA record for the three calibrated classes: no PRF (0), -1 PRF, and +1 PRF.
          </p>
        </div>
        <Link className="secondary-button" href="/">Back to PRForm</Link>
      </header>

      <section className="help-card">
        <h2>Quick start</h2>
        <ol>
          <li>Paste a FASTA record or select a FASTA file.</li>
          <li>For a reproducible first run, use one of the three <Link href="/#examples">test-data buttons</Link>.</li>
          <li>Choose options, then select <strong>Run</strong>.</li>
          <li>Use the ranked candidates, Genome Track, and downloads to inspect the result.</li>
        </ol>
        <p className="help-note">
          The test buttons load Influenza PA (+1 PRF near nt 582), Khosta-2 (-1 PRF near nt 13,248), and a Nanovirus no-PRF control.
        </p>
      </section>

      <section className="help-grid">
        <article className="help-card">
          <h2>Input and options</h2>
          <dl>
            <div>
              <dt>Top-K peaks</dt>
              <dd>Enter a positive whole number or use the up/down arrows. There is no fixed 10-peak limit. Requests exceeding the longest input sequence are reduced to its number of positions. Candidates may still be classified as no PRF; larger counts increase processing time and download size.</dd>
            </div>
            <div>
              <dt>Genome FASTA</dt>
              <dd>One or more nucleotide records in FASTA format.</dd>
            </div>
            <div>
              <dt>Trusted annotation GFF</dt>
              <dd>Optional curated annotation. When supplied, it is retained instead of running Prokka.</dd>
            </div>
            <div>
              <dt>Run Prokka annotation</dt>
              <dd>Creates a de-novo annotation when possible. A run may validly return no feature rows for some viral genomes; that does not stop PRForm prediction.</dd>
            </div>
            <div>
              <dt>Score both strands</dt>
              <dd>Scores the input and reverse-complement orientations, retaining the winning orientation while keeping positions in the submitted genome coordinates.</dd>
            </div>
            <div>
              <dt>Generate 6-frame translation</dt>
              <dd>Shows open reading frames and stop codons in all six reading frames.</dd>
            </div>
          </dl>
        </article>

        <article className="help-card">
          <h2>Prediction calls</h2>
          <dl>
            <div>
              <dt>-1 or +1</dt>
              <dd>The candidate is classified as a predicted programmed frameshift in that direction.</dd>
            </div>
            <div>
              <dt>0 / no PRF</dt>
              <dd>The candidate was classified as no frameshift. This is a completed result, not a failed job.</dd>
            </div>
            <div>
              <dt>Ranked candidates</dt>
              <dd>Top positions are ranked by their PRF-like score. Select one to move the marker and product context.</dd>
            </div>
            <div>
              <dt>Sequence probability</dt>
              <dd>Summarizes the strongest site-level PRF signal for the record; inspect the per-nucleotide track for the underlying class values.</dd>
            </div>
          </dl>
        </article>
      </section>

      <section className="help-card">
        <h2>Genome Track</h2>
        <ul>
          <li><strong>Annotation rows</strong> show stranded coding features from the supplied or generated GFF on separate + and − rows. Unstranded and noncoding features are omitted from this compact genome view.</li>
          <li><strong>Frameshift products</strong> use green for the annotated/original frame and the shared sequence before the slip site, blue after a -1 shift, and orange after a +1 shift.</li>
          <li><strong>PRF probability per nucleotide</strong> shows separate P(-1 PRF) and P(+1 PRF) bar tracks. Taller bars indicate a higher class probability at that nucleotide.</li>
          <li><strong>6-frame ORFs and stops</strong> is independent of the annotation GFF, so it remains useful when annotation is empty.</li>
          <li>Use <strong>Zoom in</strong> or the mouse wheel. At close zoom, aligned DNA triplets and translated amino acids appear directly in the upper Frameshift products rows.</li>
        </ul>
      </section>

      <section className="help-card">
        <h2>Downloads</h2>
        <ul>
          <li><strong>CSV</strong> contains top-ranked positions, types, and separate <code>minus1_PRF_prob</code> and <code>plus1_PRF_prob</code> values. Add the two probabilities at a position to obtain P(PRF); there is no separate sequence-probability column.</li>
          <li><strong>H5</strong> contains full per-nucleotide arrays named <code>no_PRF_prob</code>, <code>minus1_PRF_prob</code>, and <code>plus1_PRF_prob</code>.</li>
          <li><strong>Annotation GFF</strong>, when present, is the annotation used in the Genome Track.</li>
          <li><strong>Six frame</strong> contains the generated translations and stop-codon context.</li>
        </ul>
        <p>Previously saved downloads retain their original format. Submit a new job to generate updated CSV, H5, and ZIP files.</p>
      </section>

      <p className="help-footer">
        Need to start a new analysis? <Link href="/">Return to the submission page</Link>.
      </p>
    </main>
  );
}
