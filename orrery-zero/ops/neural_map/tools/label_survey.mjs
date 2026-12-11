// Label survey of the Neural Cathedral: orbits the camera through the normal viewing range in a real browser and
// reads window.__orreryCam.labelRects() after every pose. It counts, per pose, the storey labels that are shown and
// the pairs of shown scene labels (storey labels, captions, the mask plate, floating labels and count badges,
// prompt-mode rows) whose screen rectangles overlap. Not part of the default test run: it needs a browser.
//
//   1. a page to look at: the real viewer, or the stand-in that needs no model and no extraction
//        python orrery-zero/ops/neural_map/tools/label_survey_server.py --run-dir <run dir> --port 18941
//   2. a headless Chrome with remote debugging (a scratch profile; close it afterwards)
//        chrome --headless=new --remote-debugging-port=19441 --enable-gpu --use-angle=d3d11 --user-data-dir=<scratch dir> about:blank
//   3. node orrery-zero/ops/neural_map/tools/label_survey.mjs http://127.0.0.1:18941 19441 <out dir> [--sizes 1700x960,1920x1080] [--shots]
//
// Writes <out dir>/label_survey.json (every pose) and prints one line per window size and pass. Exit code 1 when a
// pose has overlapping labels, or fewer than all lit storey labels inside the normal range. --shots also saves a
// PNG of the worst pose of each pass.
//
// Passes: "plain" (nothing selected) and "selected" (one storey selected: the under-trained count badge replaces
// its label, when the snapshot has under-trained markers).
// Normal range: azimuth all round, elevation 0 to 30 degrees, distance 0.85 to 1.2 times the default view's.
// "Far" poses (1.45 and 1.8 times) are surveyed for overlaps only: thinning the column there is intended.
import fs from 'node:fs';

const [, , base, cdpPort, outDir, ...rest] = process.argv;
if (!base || !cdpPort || !outDir) {
  console.error('usage: node label_survey.mjs <page url> <chrome remote debugging port> <out dir> [--sizes WxH,WxH] [--shots]');
  process.exit(2);
}
const opt = (name, fallback) => { const i = rest.indexOf(name); return i >= 0 && rest[i + 1] ? rest[i + 1] : fallback; };
const SIZES = opt('--sizes', '1700x960,1920x1080').split(',').map((s) => s.split('x').map(Number));
const SHOTS = rest.includes('--shots');
const AZIMUTHS = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300, 330];
const ELEVATIONS = [0, 10, 20, 30];
const NEAR = [0.85, 1, 1.1, 1.2], FAR = [1.45, 1.8];

fs.mkdirSync(outDir, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const targets = await (await fetch(`http://127.0.0.1:${cdpPort}/json`)).json();
const page = targets.find((t) => t.type === 'page');
if (!page) { console.error('no page target on that debugging port'); process.exit(2); }
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => { ws.onopen = r; });
let seq = 0;
const pending = new Map();
const pageErrors = [];
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); return; }
  if (m.method === 'Runtime.exceptionThrown') pageErrors.push(JSON.stringify(m.params.exceptionDetails).slice(0, 300));
};
const send = (method, params = {}) => new Promise((res) => { const id = ++seq; pending.set(id, res); ws.send(JSON.stringify({ id, method, params })); });
const ev = async (expression) => {
  const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
  if (r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 500));
  return r.result.result.value;
};
const evj = async (expression) => JSON.parse(await ev(`JSON.stringify(${expression})`));
const shot = async (name) => {
  const r = await send('Page.captureScreenshot', { format: 'png' });
  fs.writeFileSync(`${outDir}/${name}.png`, Buffer.from(r.result.data, 'base64'));
};
await send('Runtime.enable'); await send('Page.enable');
await send('Emulation.setFocusEmulationEnabled', { enabled: true });

const overlap = (a, b) => a[0] < b[2] - 0.05 && b[0] < a[2] - 0.05 && a[1] < b[3] - 0.05 && b[1] < a[3] - 0.05;
// every shown label of the scene with its kind; an older page has no labelRects()
function labelsOf(r) {
  const out = [];
  for (const s of r.storeys) if (s.shown && s.rect) out.push({ kind: `L${s.layer}`, rect: s.rect });
  (r.captions || []).forEach((c, i) => { if (c) out.push({ kind: `caption${i}`, rect: c }); });
  if (r.mask) out.push({ kind: 'mask', rect: r.mask });
  (r.floaters || []).forEach((f, i) => { if (f.shown && f.rect) out.push({ kind: `floater${i}`, rect: f.rect }); });
  (r.others || []).forEach((o, i) => { if (o.shown && o.rect) out.push({ kind: `row${i}`, rect: o.rect }); });
  return out;
}
function overlapsOf(r) {
  const ls = labelsOf(r), hits = [];
  for (let i = 0; i < ls.length; i++) for (let j = i + 1; j < ls.length; j++) if (overlap(ls[i].rect, ls[j].rect)) hits.push(`${ls[i].kind}/${ls[j].kind}`);
  return hits;
}

const report = { base, sizes: {}, pageErrors };
let failed = false;
for (const [W, H] of SIZES) {
  await send('Emulation.setDeviceMetricsOverride', { width: W, height: H, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: `${base}/` });
  for (let i = 0; i < 240; i++) { await sleep(500); if (await ev(`!!(window.__orreryCam && document.getElementById('loader').classList.contains('done'))`)) break; }
  await sleep(4000);                    // overlay sidecars and their markers arrive after the first frame
  if (!(await ev(`typeof window.__orreryCam.labelRects === 'function'`))) { console.error('this page has no __orreryCam.labelRects()'); process.exit(2); }
  const home = await evj('window.__orreryCam.getView()');
  const size = report.sizes[`${W}x${H}`] = { default: home, passes: {} };
  for (const pass of ['plain', 'selected']) {
    await ev(pass === 'selected' ? `window.__orreryCam.select({ layer: 3, kind: 'LAYER' })` : `window.__orreryCam.clearSelection()`);
    await sleep(700);                   // overlays.mjs swaps label and badge on its 250 ms tick
    const poses = [];
    for (const zoom of [...NEAR, ...FAR]) for (const el of ELEVATIONS) for (const az of AZIMUTHS) {
      await ev(`window.__orreryCam.setView(${JSON.stringify({ azimuthDeg: az, elevationDeg: el, distance: home.distance * zoom, target: home.target })})`);
      const r = await evj('window.__orreryCam.labelRects()');
      const lit = r.storeys.filter((s) => s.lit && s.rect).length, shown = r.storeys.filter((s) => s.shown).length;
      poses.push({ az, el, zoom, shown, lit, labelScale: r.labelScale ?? 1, overlaps: overlapsOf(r),
        floaters: (r.floaters || []).filter((f) => f.shown).map((f) => f.spot) });
    }
    const normal = poses.filter((p) => NEAR.includes(p.zoom));
    const thinned = normal.filter((p) => p.shown < p.lit), over = poses.filter((p) => p.overlaps.length);
    const sum = {
      poses: poses.length, normalPoses: normal.length,
      normalAllShown: normal.length - thinned.length, normalThinned: thinned.length,
      minShownNormal: Math.min(...normal.map((p) => p.shown)), minShownFar: Math.min(...poses.filter((p) => FAR.includes(p.zoom)).map((p) => p.shown)),
      minLabelScale: Math.min(...poses.map((p) => p.labelScale)),
      posesWithOverlaps: over.length, overlapKinds: [...new Set(over.flatMap((p) => p.overlaps))].slice(0, 12),
      floatersSeen: Math.max(0, ...poses.map((p) => p.floaters.length)), floaterMoved: poses.filter((p) => p.floaters.some((s) => s > 0)).length,
    };
    size.passes[pass] = { summary: sum, poses };
    if (sum.normalThinned || sum.posesWithOverlaps) failed = true;
    console.log(`${W}x${H} ${pass}: ${sum.normalAllShown}/${sum.normalPoses} normal poses show every storey label (fewest ${sum.minShownNormal}; far views ${sum.minShownFar}), `
      + `smallest label size ${sum.minLabelScale}, ${sum.posesWithOverlaps}/${sum.poses} poses with overlapping labels${sum.overlapKinds.length ? ` (${sum.overlapKinds.join(', ')})` : ''}, `
      + `floating labels shown ${sum.floatersSeen}, moved aside in ${sum.floaterMoved} poses`);
    if (SHOTS) {
      const worst = over[0] || thinned[0] || poses.find((p) => p.floaters.some((s) => s > 0)) || normal.find((p) => p.labelScale < 1) || normal[0];
      await ev(`window.__orreryCam.setView(${JSON.stringify({ azimuthDeg: worst.az, elevationDeg: worst.el, distance: home.distance * worst.zoom, target: home.target })})`);
      await sleep(300);
      await shot(`label_survey_${W}x${H}_${pass}`);
      size.passes[pass].shot = { az: worst.az, el: worst.el, zoom: worst.zoom };
    }
  }
  await ev('window.__orreryCam.clearSelection()');
}
fs.writeFileSync(`${outDir}/label_survey.json`, JSON.stringify(report, null, 1));
if (pageErrors.length) { console.log(`page errors: ${pageErrors.length}`); failed = true; }
ws.close();
process.exit(failed ? 1 : 0);
