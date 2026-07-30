// Dump a range of notebook cells (source + text outputs, skipping image/png) for inspection.
// Usage: node dump_cells.js <notebook.ipynb> <startIdx> <endIdxExclusive>
const fs = require('fs');

const [, , nbPath, startArg, endArg] = process.argv;
const start = parseInt(startArg, 10);
const end = parseInt(endArg, 10);

const nb = JSON.parse(fs.readFileSync(nbPath, 'utf8'));
const cells = nb.cells;

function srcOf(c) {
  return Array.isArray(c.source) ? c.source.join('') : c.source;
}

for (let i = start; i < Math.min(end, cells.length); i++) {
  const c = cells[i];
  console.log(`\n===== CELL ${i} [${c.cell_type}] =====`);
  console.log(srcOf(c));
  if (c.cell_type === 'code' && c.outputs) {
    c.outputs.forEach((o) => {
      if (o.output_type === 'stream') {
        console.log('--- stdout ---');
        console.log(Array.isArray(o.text) ? o.text.join('') : o.text);
      } else if (o.data) {
        if (o.data['text/plain']) {
          console.log('--- result (text/plain) ---');
          const t = o.data['text/plain'];
          console.log(Array.isArray(t) ? t.join('') : t);
        }
        if (o.data['image/png']) {
          console.log('--- [image/png output omitted] ---');
        }
      }
    });
  }
}
