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
          The test buttons load the full Influenza A genome (all segments), the full SARS-CoV-2 genome, and a Nanovirus no-PRF control.
          Each loads with its NCBI RefSeq annotation GFF attached as gene context; its candidates still come from the model.
          Clear the annotation to run the sequence without it.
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
              <dd>One or more nucleotide records in FASTA format. Each record has its own result card. The original sequence remains available independently of Prokka. Record names may contain any characters: ones that cannot be used in links, such as <code>/</code>, <code>|</code>, <code>:</code> and <code>;</code>, are replaced with <code>_</code>, and the results page lists every renamed record.</dd>
            </div>
            <div>
              <dt>Trusted annotation GFF</dt>
              <dd>Optional curated annotation. When supplied, it is retained instead of running Prokka.</dd>
            </div>
            <div>
              <dt>Run Prokka annotation</dt>
              <dd>Requests annotation. If annotation fails or produces no usable features, completed predictions remain available and the results page shows an annotation warning with a diagnostic log.</dd>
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
          <h2>Candidate calls and scores</h2>
          <dl>
            <div>
              <dt>-1 or +1</dt>
              <dd>For a model-supplied call, this is the model’s predicted frameshift class. For an annotation-supplied call, the direction comes from the annotation and may differ from the model’s highest-probability class.</dd>
            </div>
            <div>
              <dt>0 / no PRF</dt>
              <dd>The candidate was classified as no frameshift. A summary saying there are no PRF calls among returned candidates applies to those candidates only, not every position in the sequence.</dd>
            </div>
            <div>
              <dt>Candidate order and coordinates</dt>
              <dd>Model candidates are ranked by P(-1) + P(+1), while the model class is the largest of P(0), P(-1), and P(+1). Annotation-supplied candidates use the annotation’s coordinate order. When the source is unspecified, the interface preserves the returned order without claiming a model ranking. Positions start at 1 on the submitted sequence, including reverse-strand calls.</dd>
            </div>
            <div>
              <dt>Maximum per-position P(PRF)</dt>
              <dd>For current results, the largest P(-1) + P(+1) at a single position in the model tracks. This is not a separately calibrated probability that the whole sequence contains a frameshift. Older results show “Legacy sequence probability” when that meaning is known; otherwise they show “Stored score (meaning unspecified)”.</dd>
            </div>
            <div>
              <dt>Class probabilities</dt>
              <dd>P(0), P(-1), and P(+1) describe the model tracks at the selected position. P(PRF) is the sum of the two available frameshift class probabilities. Unavailable values are shown as n/a, distinct from a returned probability of zero. Missing plot values appear as gaps. Annotation confidence scores are not substituted for these probabilities. The View note distinguishes annotation strand from model-track strand when they differ.</dd>
            </div>
          </dl>
        </article>
      </section>

      <section className="help-card">
        <h2>Genome Track</h2>
        <ul>
          <li><strong>Annotation rows</strong> show stranded coding features from the supplied or generated GFF on separate + and − rows. Unstranded and noncoding features are omitted from this compact genome view.</li>
          <li><strong>Frameshift products</strong> use green for the annotated/original frame and the shared sequence before the slip site, blue after a -1 shift, and orange after a +1 shift. These are translation previews at the selected position and shift. Moving the marker or changing the shift does not change the returned candidate call or probabilities.</li>
          <li><strong>Where the frame shifts:</strong> a frame can only shift between codons, so the preview shifts it right after the codon that contains the selected position. The panel names that codon, and a line marked “frame shifts here” shows the spot; the model’s position and probabilities are not changed. A gene annotated in several pieces, such as one with an intron or an annotated frameshift like SARS-CoV-2 ORF1ab, is joined in reading order first; its bars are drawn only over the pieces, and a codon split by a junction appears as one box per part. Missing CDS phase or an earlier stop codon can leave the product unresolved, in which case only the reading frames are shown.</li>
          <li><strong>PRF probability per nucleotide</strong> shows separate P(-1 PRF) and P(+1 PRF) bar tracks. At close zoom, bars show individual positions. When zoomed out, each bar shows the highest class probability in a group of positions; the two tracks can reach their maxima at different positions.</li>
          <li><strong>6-frame ORFs and stops</strong> appears when six-frame output was requested and is available for the selected record. Its loading and availability states are separate from annotation and original-sequence access.</li>
          <li><strong>Sequence and product availability</strong> are separate. A product panel without usable coding context does not mean the original nucleotide sequence is missing.</li>
          <li>Use <strong>Zoom in</strong> or the mouse wheel. At close zoom, aligned DNA triplets and translated amino acids appear directly in the upper Frameshift products rows. Near the selected site they show its frameshift product. Elsewhere they show the reading frames in view: row 0 is each annotated gene’s own frame, and rows -1 and +1 are one base back and forward of it. Click the track to preview a frameshift there, or use <strong>Go to site</strong> to return. Codons of a − strand gene read right to left, and the track says so.</li>
        </ul>
      </section>

      <section className="help-card">
        <h2>Downloads</h2>
        <p>New jobs use the formats below. Previously saved downloads retain their original format.</p>
        <ul>
          <li><strong>Candidates (CSV)</strong> contains model-ranked or annotation-supplied positions, types, and separate <code>minus1_PRF_prob</code> and <code>plus1_PRF_prob</code> model values. Add the two available probabilities at a position to obtain P(PRF); there is no separate sequence-probability column.</li>
          <li><strong>Probability tracks (HDF5)</strong> contains full per-nucleotide arrays named <code>no_PRF_prob</code>, <code>minus1_PRF_prob</code>, and <code>plus1_PRF_prob</code>.</li>
          <li><strong>Annotation GFF</strong>, when present, is the annotation used in the Genome Track.</li>
          <li><strong>Annotation log</strong> records diagnostics when Prokka was requested and is also included in the job ZIP.</li>
          <li><strong>Six-frame translations (FASTA)</strong> contains the generated translations. ORF and stop-codon context is shown separately in the Genome Track.</li>
          <li><strong>Job files (ZIP)</strong> bundles the files generated for that job. When an annotation is available, its <code>products/</code> folder holds the hypothetical -1 and +1 fusion proteins for the top candidates called as PRF, listed in <code>prf_products_manifest.json</code>; each records the candidate position and the junction used.</li>
        </ul>
      </section>

      <p className="help-footer">
        Need to start a new analysis? <Link href="/">Return to the submission page</Link>.
      </p>
    </main>
  );
}
