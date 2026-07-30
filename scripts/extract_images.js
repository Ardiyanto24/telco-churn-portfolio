const fs = require('fs');
const path = require('path');

const NB_DIR = path.join(__dirname, '..', 'notebooks');
const OUT_DIR = path.join(__dirname, '..', 'assets', 'images');

function slugify(s) {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-+|-+$/g, '')
    .slice(0, 60);
}

function writePng(base64, outPath) {
  fs.writeFileSync(outPath, Buffer.from(base64, 'base64'));
  const kb = (fs.statSync(outPath).size / 1024).toFixed(0);
  console.log(`  wrote ${path.basename(outPath)} (${kb} KB)`);
}

// ── 1. EDA notebook — name by nearest preceding markdown '##' heading ───────
function extractEda() {
  console.log('\n=== tccp-eda.ipynb ===');
  const nb = JSON.parse(fs.readFileSync(path.join(NB_DIR, 'tccp-eda.ipynb'), 'utf8'));
  const cells = nb.cells;

  let lastHeading = 'unknown';
  const headingMap = {};
  cells.forEach((c, i) => {
    if (c.cell_type === 'markdown') {
      const src = Array.isArray(c.source) ? c.source.join('') : c.source;
      const m = src.match(/^##\s+(.+)/m);
      if (m) lastHeading = m[1].trim();
    }
    headingMap[i] = lastHeading;
  });

  const used = {};
  let count = 0;
  cells.forEach((c, i) => {
    if (c.cell_type !== 'code' || !c.outputs) return;
    c.outputs.forEach((o) => {
      if (!(o.data && o.data['image/png'])) return;
      let slug = slugify(headingMap[i]);
      used[slug] = (used[slug] || 0) + 1;
      const suffix = used[slug] > 1 ? `-${used[slug]}` : '';
      const fname = `eda-${slug}${suffix}.png`;
      writePng(o.data['image/png'], path.join(OUT_DIR, fname));
      count++;
    });
  });
  console.log(`  total: ${count} images`);
}

// ── 2. XAI Gate #1 — cell 19 loops over 6 candidates (dynamic shap_{key}.png),
//     cell with comparison chart -> shap_comparison_all_models.png ──────────
function extractGate1() {
  console.log('\n=== tccp-xai-gate-1.ipynb ===');
  const nb = JSON.parse(fs.readFileSync(path.join(NB_DIR, 'tccp-xai-gate-1.ipynb'), 'utf8'));
  const cells = nb.cells;

  // Same CANDIDATES order as defined in the notebook's constants cell
  const CANDIDATES_ORDER = [
    'lightgbm__class_weight',
    'xgboost__class_weight',
    'xgboost__smote',
    'lightgbm__smote',
    'logistic_regression__class_weight',
    'logistic_regression__smote',
  ];

  let count = 0;
  let candIdx = 0;
  cells.forEach((c, i) => {
    if (c.cell_type !== 'code' || !c.outputs) return;
    const imgs = c.outputs.filter((o) => o.data && o.data['image/png']);
    if (imgs.length === 0) return;

    const src = Array.isArray(c.source) ? c.source.join('') : c.source;
    const isLoopCell = /for cand in CANDIDATES/.test(src);
    const isComparisonCell = /shap_comparison_all_models/.test(src);

    imgs.forEach((o) => {
      let fname;
      if (isLoopCell) {
        fname = `gate1-shap-${CANDIDATES_ORDER[candIdx]}.png`;
        candIdx++;
      } else if (isComparisonCell) {
        fname = 'gate1-shap-comparison-all-models.png';
      } else {
        fname = `gate1-cell${i}-${count}.png`;
      }
      writePng(o.data['image/png'], path.join(OUT_DIR, fname));
      count++;
    });
  });
  console.log(`  total: ${count} images`);
}

// ── 3. Baseline notebook — single comparison chart ──────────────────────────
function extractBaseline() {
  console.log('\n=== tccp-modeling-baseline-v2.ipynb ===');
  const nb = JSON.parse(fs.readFileSync(path.join(NB_DIR, 'tccp-modeling-baseline-v2.ipynb'), 'utf8'));
  const cells = nb.cells;

  let count = 0;
  cells.forEach((c) => {
    if (c.cell_type !== 'code' || !c.outputs) return;
    c.outputs.forEach((o) => {
      if (!(o.data && o.data['image/png'])) return;
      const fname = 'baseline-comparison.png';
      writePng(o.data['image/png'], path.join(OUT_DIR, fname));
      count++;
    });
  });
  console.log(`  total: ${count} images`);
}

fs.mkdirSync(OUT_DIR, { recursive: true });
extractEda();
extractGate1();
extractBaseline();
console.log('\nDone.');
