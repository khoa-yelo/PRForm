# Frameshift coordinates and protein previews

Updated 2026-10-12. This document separates established annotation rules from
the application's conservative preview convention. It does not assert that
every biological PRF mechanism occurs after a complete codon.

## Sources and what they establish

| Source | What it establishes |
| --- | --- |
| [GFF3 specification, column 8](https://github.com/The-Sequence-Ontology/Specifications/blob/master/gff3.md#description-of-the-format) | CDS phase locates the next complete codon from the feature's 5-prime end. For a negative-strand feature, that end is its high genomic coordinate. |
| [NCBI GFF3 documentation](https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/#ribosomal-slippage) | Annotated ribosomal slippage is represented by split CDS intervals with gaps or overlaps. |
| [ENA ribosomal_slippage qualifier](https://www.ebi.ac.uk/ena/WebFeat/qualifiers/ribosomal_slippage.html) | The CDS join identifies the annotated slippage location. Reconstructing the annotated product requires those coding intervals. |
| [Demo et al., 2021](https://www.nature.com/articles/s41467-021-24911-1) | Experimental evidence relates a frame change to the translating ribosome's original reading frame. This work studies a specific +1 mechanism; it is not a definition of PRForm's output coordinates. |
| [Experimental PA-X frameshifting study, 2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3498833/) | Experimental work identifies the direction and junction peptide for influenza PA-X. A protein junction is supported by sequence context and experiment, not merely a high-scoring nucleotide. |

The current [README](../README.md) and installed PRForm 0.2.1 documentation
define candidate positions as 1-based coordinates on the input sequence.
They do not promise that every selected model peak is a codon end.

There is additional project history:

- The archived [web requirements, section 6.3](https://github.com/khoa-yelo/PRForm/blob/f6e6cf8d6906d3d1ce70d8143acdd1ae79ec3955/WEBAPP_REQUIREMENTS.md)
  describe approximate model peaks and an editable product playground. The
  written algorithm excludes the site upstream and says downstream starts at
  `pos + shift`; the Python implementation used an additional base. These
  descriptions therefore do not provide a consistent junction contract.
- [create_gff_slippage](../data_prep/paper/create_tables.py) assigns
  `slippage_site = end1`; the historical final-dataset builder renames that
  field to `prf_position`. This supports an upstream-end interpretation for
  that code path. It is not proof of the complete provenance of the installed
  model's training labels, especially on both strands.
- The web [annotated-site extractor](../prform_web/annotations.py) uses the
  upstream interval's final nucleotide in translation order. On the reverse
  strand this is the interval's lower genomic coordinate.

These facts justify retaining the result coordinate and resolving the coding
frame independently. They do not justify silently snapping every model peak
to the next codon end.

## Implemented behavior

1. Keep the saved candidate position and probabilities intact. Selecting a
   different preview position changes frontend state only.
2. Derive a contiguous CDS reading frame from its strand and GFF phase.
   Missing CDS phase leaves the frame unresolved. Without coding annotations,
   the existing ORF search now searches all three frames and explicitly prefers
   the longest upstream ATG ORF within its window; this remains a heuristic.
3. If the selected position is inside a codon, leave the marker and the
   reported coordinate where they are. Take the preview junction from that
   codon's last base, in the same coding context, and state both positions.
   A position before the frame's first complete codon belongs to no codon: it
   shows three CDS-relative reading frames and an explicit codon-end action.
4. For a hypothetical fusion, the junction is the **last nucleotide of the
   complete upstream codon that contains the selected position**, in
   translation order. In oriented zero-based coordinates, let `C` be the
   coding start and `B` the next original-frame codon start after the site,
   so `(B - C) % 3 == 0`. Translate the upstream interval `[C, B)`, then start
   downstream at `B - 1` or `B + 1`.
5. Label this as a hypothetical preview. If the original frame encounters a
   stop before that boundary, withhold the fusion. This does not classify the
   biological sequence as incapable of frameshifting.
6. For a valid preview, draw the actual common upstream codons and then the
   shifted downstream codons through the first stop. Use the same starts and
   peptide lengths as the product calculation; retain the overlap/gap at the
   junction. When the junction is unresolved, label the track as reading-frame
   context rather than a completed product.
7. Use reverse-complement offsets for negative absolute frame labels. The
   sign of a PRF displacement is not the same thing as the strand sign.
   At codon zoom away from the selected site, the three rows are labelled
   "Reading frames in view" and show each annotated coding feature's own
   frame and the frames one base back and forward of it, clipped to that
   feature so overlapping genes never share a cell. A view without a coding
   feature shows no codons and says so; a record without annotation uses the
   ORF that a marker placed at the view centre would use. Codons of a
   - strand feature read right to left, and the track states this.
8. Apply the same boundary convention in Python product exports. Select the
   requested FASTA record and its matching GFF sequence IDs explicitly. Use a
   `gene` row only where no CDS/ORF row on that strand covers the site, because
   it repeats its CDS or spans that CDS's introns. Record `junction_site` beside
   the unchanged `prf_site`. The web job exports the -1 and +1 products and
   includes them in the job ZIP under `products/`.

For the earlier illustrative marker at local base 47 inside `GGA` at 46-48,
the application leaves the marker at 47 and previews the junction after base
48: the downstream starts are 48 for -1 and 50 for +1; the original next codon
starts at 49. This is an explanation of the preview convention, not a claim
that a frameshift occurs at that position.

## Genes in several pieces

GFF rows that share an ID form one gene in several pieces: exons around an
intron (influenza M2, NS2), or an annotated slippage such as SARS-CoV-2 ORF1ab,
whose second piece starts one base back. Where no one-piece CDS on the strand
covers the selected position, the browser and the Python export join the pieces
in reading order, using the first piece's phase, and append the genome after
the last piece so a shifted frame can read on to its own stop. A base shared by
two pieces counts at its first appearance. The preview is then built along the
joined sequence by the same rules as for a one-piece gene. Bars are drawn only
over the pieces, with a dashed line across each gap, and a codon split by a
junction is drawn as one box per part, with the amino acid on the box holding
its middle base. Where a one-piece CDS covers the position, it remains the
context; an explicitly selected piece is still a local preview of that piece.

The browser builds every preview this one way: a gene in one piece is read as
a single piece, on either strand, and an ORF found without annotation is read
from its start codon. Where several genes on the strand cover a position, it
prefers a CDS to a gene row, then a one-piece gene to a gene in pieces, then
the gene whose product ends first in reading order. The choice depends only on
which genes cover the position, not on whether it is a gene's first or last
base, so the codon holding a position is always read in that gene's frame.

## Scope and remaining limitations

The browser continues to use the standard genetic code. This change does not
validate model accuracy, establish the exact peptide junction of an unknown
candidate, or reconstruct alternative genetic codes and other recoding events.
Previously saved results and exports are not rewritten.

## Verification

The shared [synthetic fixture](../tests/fixtures/synthetic_frame_contract.json)
has complete upstream codons `ATG AAA CCC`, giving `MKP`. Expected downstream
translations and coordinates are checked independently in the browser and
Python tests. Cases cover both strands, phases 0/1/2, all three candidate
positions within a codon, stops, missing phase, sequence ends, and selecting
the correct record in multi-record exports. A second fixture,
[synthetic_joined_contract.json](../tests/fixtures/synthetic_joined_contract.json),
covers genes in pieces: a gap, a codon split across an intron, and two pieces
sharing a base, each on both strands.

```powershell
node --test frontend/tests/frameshift-contract.test.cjs frontend/tests/output-format.test.cjs
.venv-web/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
cd frontend
.\node_modules\.bin\tsc.cmd --noEmit --incremental false
```

The automated tests use constructed sequences and temporary synthetic exports
only; they open no real genome and run no predictor.

### Checks on real results, 2026-10-12

These were run once on a local stack, in a headless browser and through the
Python export. They are not part of the automated tests.

| Input | Candidate | Observed |
| --- | --- | --- |
| Monkeypox OR160420.1 with its GenBank GFF3 | 194464, called -1; second base of a codon in CDS WJJ44249.1 (194028-195077, +) | Three rows in the CDS frame, then -1 and +1 from junction 194465; fusions of 166 and 171 aa in both browser and export. The committed code before this change drew the -1 row in the +1 frame and the +1 row in the original frame. |
| SARS-CoV-2 NC_045512.2 with its RefSeq GFF | 13468, called -1 | 4,401 + 2,695 = 7,096 aa, the annotated pp1ab length, in ORF1a context. |
| Influenza A segment 3 NC_002022.1 with its RefSeq GFF | 594, called +1 | 190 + 62 = 252 aa, the annotated PA-X length. The annotated junction is 597. |
| Reverse complement of NC_045512.2 with a mirrored GFF, both strands scored | 16436 on the - strand, called -1 | The same 7,096-aa product. |

### Checks of genes in pieces, 2026-10-28

Run the same way, against NCBI protein records and an independent Biopython
rebuild of each joined transcript. Not part of the automated tests.

| Input | Position | Observed |
| --- | --- | --- |
| SARS-CoV-2 NC_045512.2, ORF1ab (two pieces) | 13700, 15002, 21000 (ORF1b, no one-piece CDS) | Unshifted joined product 7,096 aa, identical to NCBI YP_009724389.1 (pp1ab). |
| Influenza A segment 7 NC_002016.1, M2 (two exons) | 800, 1000 | 97 aa, identical to NCBI NP_040979.2. Bars only over the exons, a dashed line over the intron, and the codon split across it drawn as two boxes. |
| Influenza A segment 8 NC_002020.1, NS2 (two exons) | 750, 850 | 121 aa, identical to NCBI NP_040983.1. |
| Reverse complement of NC_045512.2 with a mirrored GFF | the mirrored positions | The same proteins, with mirrored junctions. |
| The positions above plus 13468, PA 594 and 700, monkeypox 194464 | | The Python export gives the same 0, -1 and +1 proteins and junction as the page in 10 of 10 cases; one-piece results (ORF1a, PA, Crm-B) are unchanged. |
