// Real frontend calculations, constructed inputs only; no API or predictor.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const test = require("node:test");
const ts = require("typescript");
const root = path.resolve(__dirname, "../..");
const fixture = JSON.parse(readFileSync(path.join(root, "tests/fixtures/synthetic_frame_contract.json"), "utf8"));
const names = ["computeProductPreview", "shiftCodonSentence", "buildCodonFrameRows", "buildViewFrameRows", "parseGffFeatures", "reverseComplement",
  "frameLabelForShift", "featureReadingFrameLabel", "findContainingOrfStart", "snapPositionToCodonStep",
  "productUpstreamSpan", "productDisplayDownstreamSpan"];
const source = readFileSync(path.join(root, "frontend/components/results-workspace.tsx"), "utf8");
const code = ts.transpileModule(source + `\nexport { ${names.join(",")} };`, {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
}).outputText;
const moduleStub = { exports: {} };
vm.runInNewContext(code, { module: moduleStub, exports: moduleStub.exports, require(name) {
  return name === "../lib/api" || name === "next/link" ? {} : require(name);
}, fetch() { throw new Error("Unmocked network access"); } });
const ui = moduleStub.exports;
const gff = (length, strand, phase = 0) => `synthetic\tmock\tCDS\t1\t${length}\t.\t${strand}\t${phase}\tID=cds\n`;
const preview = (seq, position, strand = "+", annotation = gff(seq.length, strand)) =>
  ui.computeProductPreview(seq, position, 1000, ui.parseGffFeatures(annotation), "synthetic", "auto", strand);

test("both strands and CDS phases retain the complete upstream peptide and correct shifted starts", () => {
  for (const strand of ["+", "-"]) for (const phase of [0, 1, 2]) {
    const oriented = "A".repeat(phase) + fixture.sequence;
    const seq = strand === "+" ? oriented : ui.reverseComplement(oriented);
    const pos = strand === "+" ? phase + fixture.boundary1 : seq.length - phase - fixture.boundary1 + 1;
    const products = preview(seq, pos, strand, gff(seq.length, strand, phase));
    assert.equal(products.ready, true);
    assert.equal(products.slip0 + 1, pos);
    for (const [shift, expected] of [[-1, fixture.minus], [1, fixture.plus]]) {
      const product = products.byShift[shift];
      assert.equal(product.upstream, fixture.upstream);
      assert.equal(product.downstream, expected.downstream);
      assert.equal(product.hitStop, expected.hit_stop);
      assert.equal(product.downstreamStartOriented0, expected.start0 + phase);
      assert.equal(ui.frameLabelForShift(products, shift), `${strand}${(expected.start0 + phase) % 3 + 1}`);
    }
    const feature = ui.parseGffFeatures(gff(seq.length, strand, phase))[0];
    assert.equal(ui.featureReadingFrameLabel(feature, seq.length), `${strand}${phase + 1}`);
  }
});

test("a position before the first complete codon stays put, shows three CDS-relative frames, and offers that codon's end", () => {
  for (const strand of ["+", "-"]) for (const phase of [1, 2]) for (let base = 1; base <= phase; base += 1) {
    const oriented = "A".repeat(phase) + fixture.sequence;
    const seq = strand === "+" ? oriented : ui.reverseComplement(oriented);
    const pos = strand === "+" ? base : seq.length - base + 1;
    const products = preview(seq, pos, strand, gff(seq.length, strand, phase));
    assert.equal(products.ready, false);
    assert.equal(products.slip0 + 1, pos);
    assert.equal(products.byShift[-1].fusion, "");
    assert.equal(products.suggestedBoundary1, strand === "+" ? phase + 3 : seq.length - phase - 2);
    const rows = ui.buildCodonFrameRows(seq, products, -1, pos, strand, { start: 1, end: seq.length });
    const actual = Array.from(rows, (row) => {
      const first = row.cells[0];
      return ((strand === "+" ? first.genomicStart1 - 1 : seq.length - first.genomicEnd1) - phase + 3) % 3;
    });
    assert.deepEqual(actual, [0, 2, 1]);
  }
});

test("a candidate inside a codon previews at that codon's last base and keeps its reported position", () => {
  for (const strand of ["+", "-"]) for (const phase of [0, 1, 2]) for (const base of [7, 8, 9]) {
    const oriented = "A".repeat(phase) + fixture.sequence;
    const seq = strand === "+" ? oriented : ui.reverseComplement(oriented);
    const toGenomic = (oriented1) => strand === "+" ? oriented1 + phase : seq.length - oriented1 - phase + 1;
    const annotation = gff(seq.length, strand, phase);
    const products = preview(seq, toGenomic(base), strand, annotation);
    assert.equal(products.ready, true);
    assert.equal(products.slip0 + 1, toGenomic(fixture.boundary1));
    assert.equal(products.insideCodonSite1, base === fixture.boundary1 ? undefined : toGenomic(base));
    assert.equal(products.suggestedBoundary1, null);
    for (const [shift, expected] of [[-1, fixture.minus], [1, fixture.plus]]) {
      assert.equal(products.byShift[shift].upstream, fixture.upstream);
      assert.equal(products.byShift[shift].downstream, expected.downstream);
      assert.equal(products.byShift[shift].downstreamStartOriented0, expected.start0 + phase);
    }
    // The marker stays on the reported base; the rows are the fusion at the codon end.
    const rows = ui.buildCodonFrameRows(seq, products, -1, toGenomic(base), strand, { start: 1, end: seq.length });
    for (const row of rows.slice(1)) {
      assert.equal(row.cells.map((cell) => cell.aa).join("").replace(/\*$/, ""), products.byShift[row.shift].fusion.replace("|", ""));
    }
  }
});

test("an inside-codon candidate is not previewed past a stop or outside the frame's first complete codon", () => {
  const stopped = preview("ATGTAACAACAA", 8);
  assert.equal(stopped.ready, false);
  assert.match(stopped.message, /stop codon before this fusion boundary/);
  assert.equal(stopped.slip0 + 1, 8);
  assert.equal(stopped.suggestedBoundary1, null);

  const oriented = "AA" + fixture.sequence;
  const seq = ui.reverseComplement(oriented);
  const leading = preview(seq, seq.length, "-", gff(seq.length, "-", 2));
  assert.equal(leading.ready, false);
  assert.equal(leading.suggestedBoundary1, seq.length - 4);
});

test("zoomed product codons equal the peptide and share the original upstream sequence", () => {
  for (const strand of ["+", "-"]) {
    const seq = strand === "+" ? fixture.sequence : ui.reverseComplement(fixture.sequence);
    const pos = strand === "+" ? 9 : seq.length - 8;
    const products = preview(seq, pos, strand);
    const rows = ui.buildCodonFrameRows(seq, products, -1, pos, strand, { start: 1, end: seq.length });
    for (const row of rows.slice(1)) {
      const protein = row.cells.map((cell) => cell.aa).join("").replace(/\*$/, "");
      assert.equal(protein, products.byShift[row.shift].fusion.replace("|", ""));
      assert.equal(row.cells.slice(0, 3).map((cell) => cell.aa).join(""), "MKP");
      const stopIndex = row.cells.findIndex((cell) => cell.isStop);
      if (stopIndex >= 0) assert.equal(stopIndex, row.cells.length - 1);
    }
    const original = rows[0].cells.map((cell) => cell.aa).join("").replace(/\*$/, "");
    assert.equal(original, products.noShiftAa);
  }
});

test("upstream span includes the complete codon; downstream spans retain the real overlap or gap", () => {
  const products = preview(fixture.sequence, 9);
  const plain = (value) => JSON.parse(JSON.stringify(value));
  assert.deepEqual(plain(ui.productUpstreamSpan(products)), { start0: 0, end0: 9 });
  assert.deepEqual(plain(ui.productDisplayDownstreamSpan(products, products.byShift[-1])), { start0: 8, end0: 14 });
  assert.equal(ui.productDisplayDownstreamSpan(products, products.byShift[1]).start0, 10);
});

test("ORF search and single-nucleotide editing do not lock to the candidate's residue modulo three", () => {
  for (const pos of [7, 8, 9]) assert.equal(ui.findContainingOrfStart(fixture.sequence, pos - 1, 1000), 0);
  assert.equal(ui.snapPositionToCodonStep(9, 8, fixture.sequence.length), 9);
});

test("sequence end and upstream stops do not fabricate downstream codons or a fusion", () => {
  const products = preview("CAACAACAA", 9);
  assert.equal(products.ready, true);
  assert.equal(products.byShift[1].downstream, "");
  const rows = ui.buildCodonFrameRows("CAACAACAA", products, 1, 9, "+", { start: 1, end: 9 });
  assert.equal(rows[2].cells.map((cell) => cell.aa).join(""), "QQQ");
  assert.equal(preview("ATGTAACAACAA", 9).ready, false);
});

test("multipart CDS intervals are joined, not translated as a continuous genomic span", () => {
  const annotation = "synthetic\tmock\tCDS\t1\t9\t.\t+\t0\tID=joined\n"
    + "synthetic\tmock\tCDS\t13\t21\t.\t+\t0\tID=joined\n";
  const products = preview("ATGAAACCCTAAGGGTTTTAA", 15, "+", annotation);
  assert.equal(products.ready, true);
  // Read straight through, the gap's TAA would stop the protein at MKP.
  assert.equal(products.byShift[-1].upstream, "MKPG");
  assert.equal(products.noShiftAa, "MKPGF");
});

test("a missing CDS phase is reported instead of being silently treated as zero", () => {
  const products = preview(fixture.sequence, 9, "+", gff(fixture.sequence.length, "+", "."));
  assert.equal(products.ready, false);
  assert.match(products.message, /no valid GFF phase/);
});

test("a marker in the partial leading codon retains the reverse CDS phase", () => {
  const oriented = "AA" + fixture.sequence;
  const seq = ui.reverseComplement(oriented);
  const products = preview(seq, seq.length, "-", gff(seq.length, "-", 2));
  assert.equal(products.ready, false);
  assert.equal(products.strand, "-");
  assert.equal(products.frameStartOriented0, 2);
  assert.equal(products.suggestedBoundary1, seq.length - 4);
});

// The always-on codon view: what the rows show when the selected site is elsewhere.
const twoGenes = () => {
  const spacer = "ACGTACGTAC";
  const seq = fixture.sequence + spacer + ui.reverseComplement(fixture.sequence);
  const minusStart = fixture.sequence.length + spacer.length + 1;
  const annotation = `synthetic\tmock\tCDS\t1\t${fixture.sequence.length}\t.\t+\t0\tID=plus_gene\n`
    + `synthetic\tmock\tCDS\t${minusStart}\t${seq.length}\t.\t-\t0\tID=minus_gene\n`;
  return { seq, minusStart, features: ui.parseGffFeatures(annotation) };
};
const protein = "MKPGFKPGFK*";

test("away from the selected site, each gene in view shows its own protein and shifted frames", () => {
  const { seq, minusStart, features } = twoGenes();
  const rows = ui.buildViewFrameRows(seq, features, "synthetic", { start: 1, end: seq.length }, "+");
  assert.deepEqual(Array.from(rows, (row) => [row.label, row.shift, row.selected]), [["0 frame", undefined, false], ["-1 frame", -1, false], ["+1 frame", 1, false]]);
  const plus = (row) => row.cells.filter((cell) => cell.genomicEnd1 < minusStart);
  const minus = (row) => row.cells.filter((cell) => cell.genomicStart1 >= minusStart).sort((a, b) => b.genomicEnd1 - a.genomicEnd1);
  assert.equal(plus(rows[0]).map((cell) => cell.aa).join(""), protein);
  assert.equal(minus(rows[0]).map((cell) => cell.aa).join(""), protein);
  assert.equal(plus(rows[0]).length + minus(rows[0]).length, rows[0].cells.length, "no codons are drawn between the genes");
  // Each gene's shifted rows are one base back and one base forward of its own frame, on its own strand.
  const phase = (cell) => cell.genomicStart1 >= minusStart ? (seq.length - cell.genomicEnd1) % 3 : (cell.genomicStart1 - 1) % 3;
  assert.deepEqual(Array.from(rows, (row) => [...new Set(row.cells.map(phase))]), [[0], [2], [1]]);
  assert.equal(plus(rows[1])[0].dna, "GAA");
  assert.equal(plus(rows[2])[0].dna, "TGA");
  assert.equal(rows.flatMap((row) => row.cells).some((cell) => cell.isSite), false);
});

test("overlapping genes never share a codon cell, and a view without a gene shows no codons", () => {
  const seq = fixture.sequence + "A".repeat(27);
  const annotation = "synthetic\tmock\tCDS\t1\t33\t.\t+\t0\tID=first\n"
    + "synthetic\tmock\tCDS\t20\t52\t.\t+\t0\tID=second\n";
  const features = ui.parseGffFeatures(annotation);
  const [zero] = ui.buildViewFrameRows(seq, features, "synthetic", { start: 1, end: seq.length }, "+");
  const cells = zero.cells.slice().sort((a, b) => a.genomicStart1 - b.genomicStart1);
  for (let index = 1; index < cells.length; index += 1) assert.ok(cells[index].genomicStart1 > cells[index - 1].genomicEnd1);
  assert.deepEqual([...new Set(cells.filter((cell) => cell.genomicEnd1 <= 33).map((cell) => (cell.genomicStart1 - 1) % 3))], [0]);
  assert.deepEqual([...new Set(cells.filter((cell) => cell.genomicStart1 > 33).map((cell) => (cell.genomicStart1 - 20) % 3))], [0]);
  assert.equal(cells.at(-1).genomicEnd1 <= 52, true);
  assert.deepEqual(Array.from(ui.buildViewFrameRows(seq, features, "synthetic", { start: 54, end: 60 }, "+")), []);
});

test("a record without annotation follows the open reading frame at the centre of the view", () => {
  const rows = ui.buildViewFrameRows(fixture.sequence, [], "synthetic", { start: 1, end: fixture.sequence.length }, "+");
  assert.equal(rows[0].cells.map((cell) => cell.aa).join(""), protein);
  assert.match(rows[0].detail, /open reading frame/);
  assert.deepEqual(Array.from(ui.buildViewFrameRows("CCCCCCCCCCCC", [], "synthetic", { start: 1, end: 12 }, "+")), []);
});

test("the panel names the codon after which the frame shifts, on both strands", () => {
  const plus = (position) => ui.shiftCodonSentence(fixture.sequence, preview(fixture.sequence, position));
  assert.equal(plus(8), "Position 8 is the second letter of codon CCC (7–9). A frame can only shift between codons, so it shifts after this codon. The model's position does not change.");
  assert.equal(plus(7), "Position 7 is the first letter of codon CCC (7–9). A frame can only shift between codons, so it shifts after this codon. The model's position does not change.");
  assert.equal(plus(9), "Position 9 is the last letter of codon CCC (7–9), so the frame shifts right after this codon.");
  // On the minus strand the same codon reads CCC in its own direction, at the mirrored coordinates.
  const seq = ui.reverseComplement(fixture.sequence);
  const minus = (oriented) => ui.shiftCodonSentence(seq, preview(seq, seq.length - oriented + 1, "-"));
  assert.equal(minus(8), "Position 26 is the second letter of codon CCC (25–27). A frame can only shift between codons, so it shifts after this codon. The model's position does not change.");
  assert.equal(minus(9), "Position 25 is the last letter of codon CCC (25–27), so the frame shifts right after this codon.");
});

// Genes split into pieces: the shared fixture is also used by the Python export tests.
const joinedFixture = JSON.parse(readFileSync(path.join(root, "tests/fixtures/synthetic_joined_contract.json"), "utf8"));
const onStrand = (testCase, strand) => {
  const length = testCase.sequence.length;
  const mirror = (position) => length - position + 1;
  const seq = strand === "+" ? testCase.sequence : ui.reverseComplement(testCase.sequence);
  const pieces = strand === "+" ? testCase.pieces : testCase.pieces.map(([start, end, phase]) => [mirror(end), mirror(start), phase]);
  const annotation = pieces.map(([start, end, phase]) => `synthetic\tmock\tCDS\t${start}\t${end}\t.\t${strand}\t${phase}\tID=split_gene\n`).join("");
  return { seq, annotation, site: strand === "+" ? testCase.site : mirror(testCase.site), junction: strand === "+" ? testCase.junction : mirror(testCase.junction), mirror };
};
const rowProtein = (row) => row.cells.map((cell) => cell.aa).join("").replace(/\*$/, "");

test("a gene in several pieces is joined in reading order on both strands", () => {
  for (const testCase of joinedFixture.cases) for (const strand of ["+", "-"]) {
    const { seq, annotation, site, junction } = onStrand(testCase, strand);
    const products = preview(seq, site, strand, annotation);
    const label = `${testCase.name} (${strand})`;
    assert.equal(products.ready, true, label);
    assert.equal(products.reading?.pieceCount, testCase.pieces.length, label);
    assert.equal(products.noShiftAa, testCase.zero, label);
    assert.equal(products.byShift[-1].fusion, `${testCase.upstream}|${testCase.minus}`, label);
    assert.equal(products.byShift[1].fusion, `${testCase.upstream}|${testCase.plus}`, label);
    assert.equal(products.slip0 + 1, junction, label);
    // The codon rows spell out exactly the same proteins.
    const rows = ui.buildCodonFrameRows(seq, products, -1, site, strand, { start: 1, end: seq.length });
    assert.equal(rowProtein(rows[0]), testCase.zero, label);
    for (const row of rows.slice(1)) assert.equal(rowProtein(row), products.byShift[row.shift].fusion.replace("|", ""), label);
  }
});

test("joined codon rows draw nothing in a gap and split a codon that straddles one", () => {
  for (const strand of ["+", "-"]) {
    const testCase = joinedFixture.cases[1];
    const { seq, annotation, site, mirror } = onStrand(testCase, strand);
    const products = preview(seq, site, strand, annotation);
    const rows = ui.buildCodonFrameRows(seq, products, -1, site, strand, { start: 1, end: seq.length });
    const gap = strand === "+" ? [11, 13] : [mirror(13), mirror(11)];
    for (const row of rows) {
      assert.equal(row.cells.some((cell) => cell.genomicEnd1 >= gap[0] && cell.genomicStart1 <= gap[1]), false, `${strand} ${row.label}`);
    }
    const splitPositions = testCase.split_codon.positions.map((position) => strand === "+" ? position : mirror(position));
    const parts = rows[0].cells.filter((cell) => cell.coordLabel.includes("split across pieces")
      && splitPositions.some((position) => position >= cell.genomicStart1 && position <= cell.genomicEnd1));
    assert.deepEqual(Array.from(parts, (cell) => cell.dna).sort(), ["G", "GT"], strand);
    assert.deepEqual(Array.from(parts, (cell) => cell.aa).sort(), ["", "G"], strand);
  }
});

test("the panel sentence names the joined codon, including one split across pieces", () => {
  for (const testCase of joinedFixture.cases) {
    const { seq, annotation, site } = onStrand(testCase, "+");
    assert.equal(ui.shiftCodonSentence(seq, preview(seq, site, "+", annotation)), testCase.sentence);
  }
  const { seq, annotation, site } = onStrand(joinedFixture.cases[1], "-");
  assert.match(ui.shiftCodonSentence(seq, preview(seq, site, "-", annotation)), /second letter of codon GGT \(15 \+ 10–11\)/);
});

test("a gene in one piece covering the site is preferred over joining a split gene", () => {
  const testCase = joinedFixture.cases[1];
  const { seq, annotation, site } = onStrand(testCase, "+");
  const single = `synthetic\tmock\tCDS\t1\t${seq.length}\t.\t+\t0\tID=one_piece\n`;
  const products = preview(seq, site, "+", annotation + single);
  assert.equal(products.ready, true);
  assert.equal(products.reading.pieceCount, 1);
  assert.equal(products.contextLabel, "one_piece");
});

test("on a CDS's first and last base its own frame is used, not a longer gene row around it", () => {
  // As the nanovirus RefSeq GFF does: a gene row spanning the whole segment, the CDS inside it.
  const oriented = "CC" + fixture.sequence;
  const length = oriented.length;
  for (const strand of ["+", "-"]) {
    const seq = strand === "+" ? oriented : ui.reverseComplement(oriented);
    const at = (position) => strand === "+" ? position : length - position + 1;
    const cdsStart = at(3);
    const annotation = `synthetic\tmock\tgene\t1\t${length}\t.\t${strand}\t.\tID=whole_segment\n`
      + `synthetic\tmock\tCDS\t${Math.min(cdsStart, at(length))}\t${Math.max(cdsStart, at(length))}\t.\t${strand}\t0\tID=cds\n`;
    const first = preview(seq, at(3), strand, annotation);
    assert.equal(first.ready, true, strand);
    assert.equal(first.contextLabel, "cds", strand);
    assert.equal(first.slip0 + 1, at(5), strand);
    assert.equal(first.byShift[-1].upstream, "M", strand);
    const last = preview(seq, at(length), strand, annotation);
    assert.equal(last.ready, false, strand);
    assert.equal(last.frameStartOriented0, 2, strand);
    assert.match(last.message, /stop codon/, strand);
  }
});

test("at the stop codon of a one-piece gene, a split gene continuing past it is not joined instead", () => {
  // ORF1a and ORF1ab: the one-piece gene ends at its stop; the split gene restarts one base back.
  const seq = "ATGAAACCCTAAGGGTTTAAACCCGGGTTTAAATAG";
  const annotation = `synthetic\tmock\tCDS\t1\t12\t.\t+\t0\tID=short_gene\n`
    + `synthetic\tmock\tCDS\t1\t9\t.\t+\t0\tID=split_gene\n`
    + `synthetic\tmock\tCDS\t9\t${seq.length}\t.\t+\t0\tID=split_gene\n`;
  for (const position of [10, 11, 12]) {
    const products = preview(seq, position, "+", annotation);
    assert.equal(products.ready, false, String(position));
    assert.equal(products.reading, undefined, String(position));
    assert.match(products.message, /stop codon/, String(position));
  }
});

test("a nested gene is used on every base it covers, its first base included, and shifts after its own codon", () => {
  // PB1 and PB1-F2: the nested gene's first base lies inside a codon of the longer gene.
  const annotation = `synthetic\tmock\tCDS\t1\t${fixture.sequence.length}\t.\t+\t0\tID=outer\n`
    + `synthetic\tmock\tCDS\t5\t28\t.\t+\t0\tID=nested\n`;
  for (const position of [5, 6, 7]) {
    const products = preview(fixture.sequence, position, "+", annotation);
    assert.equal(products.ready, true, String(position));
    assert.equal(products.contextLabel, "nested", String(position));
    assert.equal(products.slip0 + 1, 7, String(position));
    assert.equal(products.insideCodonSite1, position === 7 ? undefined : position, String(position));
    assert.equal(products.byShift[-1].upstream, "N", String(position));
  }
  // Before the nested gene, the longer gene is used.
  assert.equal(preview(fixture.sequence, 4, "+", annotation).contextLabel, "outer");
});

test("on the minus strand the read-first piece of a frameshifted gene is the one hidden, not the last", () => {
  // As NCBI annotates ORF1ab: pieces marked as ribosomal slippage plus a gene row spanning both.
  const testCase = joinedFixture.cases[2];
  const length = testCase.sequence.length;
  const mirror = (position) => length - position + 1;
  const annotate = (strand, pieces, gene) => pieces
    .map(([start, end, phase]) => `synthetic\tmock\tCDS\t${start}\t${end}\t.\t${strand}\t${phase}\tID=split_gene;exception=ribosomal slippage\n`)
    .join("") + `synthetic\tmock\tgene\t${gene[0]}\t${gene[1]}\t.\t${strand}\t.\tID=whole_gene\n`;
  const plus = preview(testCase.sequence, 14, "+", annotate("+", testCase.pieces, [1, length]));
  const minusPieces = testCase.pieces.map(([start, end, phase]) => [mirror(end), mirror(start), phase]);
  const minusSeq = ui.reverseComplement(testCase.sequence);
  const minus = preview(minusSeq, mirror(14), "-", annotate("-", minusPieces, [1, length]));
  for (const [label, products] of [["+", plus], ["-", minus]]) {
    assert.equal(products.ready, true, label);
    assert.equal(products.reading?.pieceCount, 2, label);
    assert.equal(products.byShift[-1].upstream, "MKPRF", label);
  }
  assert.equal(minus.byShift[-1].fusion, plus.byShift[-1].fusion);
  assert.equal(minus.byShift[1].fusion, plus.byShift[1].fusion);
});
