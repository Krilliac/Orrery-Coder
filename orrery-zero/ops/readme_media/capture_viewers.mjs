// node capture_viewers.mjs <cdpPort> <outDir> [all|cathedral|command]
// README screenshots of the Neural Cathedral (:8789) and Command Center (:8788). The pages are only
// navigated and read (it issues no POSTs itself and logs any non-GET request the pages make).
// Start a headless Chrome first, e.g. chrome --headless=new --remote-debugging-port=<cdpPort> --enable-gpu
// --use-angle=d3d11 --user-data-dir=<scratch profile>. Then run assemble_media.py to build docs/media/*.jpg.
// HF job ids (24 hex chars) are redacted from the Command Center DOM before every capture.
import fs from 'node:fs';
const [port, out, which = 'all'] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const logs = [];
async function open() {
  let t;
  for (let i = 0; i < 80; i++) { try { t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' })).json(); break; } catch { await sleep(250); } }
  const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
  let id = 0; const pend = new Map();
  ws.onmessage = (m) => { const d = JSON.parse(m.data);
    if (d.id && pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); }
    else if (d.method === 'Runtime.exceptionThrown') logs.push('[EXC] ' + (d.params.exceptionDetails.exception?.description || d.params.exceptionDetails.text).slice(0, 200));
    else if (d.method === 'Network.requestWillBeSent' && d.params.request.method !== 'GET') logs.push('[NON-GET] ' + d.params.request.method + ' ' + d.params.request.url); };
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const ev = async (e) => { const r = await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true });
    if (r.result?.exceptionDetails) { logs.push('[EVAL] ' + (r.result.exceptionDetails.exception?.description || '').slice(0, 200)); return null; } return r.result?.result?.value; };
  await send('Runtime.enable'); await send('Page.enable'); await send('Network.enable');
  const shot = async (name, clip) => { const s = await send('Page.captureScreenshot', { format: 'png', ...(clip ? { clip: { ...clip, scale: 1 }, captureBeyondViewport: true } : {}) });
    fs.writeFileSync(`${out}/${name}.png`, Buffer.from(s.result.data, 'base64')); };
  return { send, ev, shot, ws };
}

// ---------------- Neural Cathedral
if (which === 'all' || which === 'cathedral') {
  const { send, ev, shot, ws } = await open();
  await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: 'http://127.0.0.1:8789/' });
  for (let i = 0; i < 120; i++) { if (await ev('!!(window.__orreryCam)')) break; await sleep(500); }
  await ev('window.__orreryCam.ready.then(()=>1)'); await sleep(3000);
  const C = 'window.__orreryCam';
  const B = await ev(`${C}.bounds()`); const midY = ((B.embedY + B.crownY) / 2).toFixed(2);
  const hero = `${C}.setView({azimuthDeg:35,elevationDeg:14,distance:92,target:[0,${midY},0]})`;
  const snaps = await ev(`${C}.snapshots()`);
  const last = snaps.length - 1;
  await ev(`${C}.setSnapshot(${last})`);
  // 1. full UI
  await ev(hero); await sleep(800); await shot('cathedral_ui_overview');
  // 2. inspector on a head in L13
  await ev(`${C}.select({layer:13, head:15, kind:'q'})`); await ev(`${C}.setView({azimuthDeg:30,elevationDeg:22,distance:52,target:[0,${(await ev(`${C}.layerY(13)`)).toFixed(2)},0]})`);
  await sleep(900); await shot('cathedral_ui_inspect_L13');
  await ev(`${C}.clearSelection()`);
  // 3. chrome-off beauty shots
  await ev(`${C}.setChrome(false)`);
  await ev(hero); await sleep(700); await shot('cathedral_hero');
  await ev(`${C}.setView({azimuthDeg:0,elevationDeg:89,distance:80,target:[0,${midY},0]})`); await sleep(700); await shot('cathedral_top');
  const y10 = await ev(`${C}.layerY(10)`);
  await ev(`${C}.setCamera({position:[0,${y10.toFixed(2)},0.01],target:[0,${B.crownY},0],fov:75})`); await sleep(700); await shot('cathedral_inside_spine');
  await ev(`${C}.setView({azimuthDeg:30,elevationDeg:28,distance:46,target:[0,${(await ev(`${C}.layerY(12)`)).toFixed(2)},0]})`); await sleep(700); await shot('cathedral_storeys_L10_L14');
  for (const lens of ['energy', 'cos', 'depth', 'plasticity']) { await ev(`${C}.setLens('${lens}')`); await ev(hero); await sleep(700); await shot(`cathedral_lens_${lens}`); }
  // 4. evolution strip: same pose, chosen snapshots
  const want = [0.12e9, 0.5e9, 1.0e9, 1.5e9, 2.0e9, Infinity];
  const pick = [...new Set(want.map((w) => { let bi = 0, bd = Infinity; snaps.forEach((s, i) => { const d = w === Infinity ? -i : Math.abs((s.global_tokens || 0) - w); if (d < bd) { bd = d; bi = i; } }); return bi; }))];
  const meta = [];
  for (const lens of ['plasticity', 'energy']) {
    await ev(`${C}.setLens('${lens}')`);
    for (const i of pick) {
      const r = await ev(`${C}.setSnapshot(${i})`); await ev(hero); await sleep(900);
      const tag = ((snaps[i].global_tokens || 0) / 1e9).toFixed(2);
      await shot(`evo_${lens}_${tag}B`); meta.push({ lens, i, id: snaps[i].id, tokens: snaps[i].global_tokens, bound: r && r.id });
    }
  }
  fs.writeFileSync(`${out}/evolution_meta.json`, JSON.stringify({ snapshots: snaps.length, picks: meta }, null, 1));
  ws.close();
}

// ---------------- Command Center
if (which === 'all' || which === 'command') {
  const { send, ev, shot, ws } = await open();
  await send('Emulation.setDeviceMetricsOverride', { width: 1600, height: 1000, deviceScaleFactor: 1, mobile: false });
  await send('Page.navigate', { url: 'http://127.0.0.1:8788/' });
  await sleep(9000);
  // No backslashes in this source: it sits in a template literal, where "\b" would become a backspace.
  const redact = `(() => { const re = /(?<![0-9a-f])[0-9a-f]{24}(?![0-9a-f])/g; let n = 0;
    const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    while (w.nextNode()) { const t = w.currentNode; if (re.test(t.nodeValue)) { t.nodeValue = t.nodeValue.replace(re, '‹job id›'); n++; } re.lastIndex = 0; }
    for (const el of document.querySelectorAll('input')) if (/[0-9a-f]{24}/.test(el.value)) { el.value = ''; n++; }
    return n; })()`;
  logs.push('[redact] ' + (await ev(redact)) + ' text nodes');
  // the page re-renders on its poll timer, so redact again right before each capture
  const redShot = async (...a) => { await ev(redact); await shot(...a); };
  const H = await ev('Math.ceil(document.documentElement.scrollHeight)');
  await redShot('command_center_full', { x: 0, y: 0, width: 1600, height: H });
  await redShot('command_center_top');
  const rects = await ev(`[...document.querySelectorAll('section.panel, .chart-panel, .hw-card')].map((e,i)=>{const r=e.getBoundingClientRect();return {i,cls:e.className,id:e.id,x:r.x+scrollX,y:r.y+scrollY,w:r.width,h:r.height}})`);
  for (const r of rects) {
    if (r.w < 200 || r.h < 120) continue;
    const name = 'cc_' + (r.id || r.cls.replace(/[^a-z0-9]+/gi, '_')).slice(0, 40) + '_' + r.i;
    await redShot(name, { x: Math.max(0, r.x - 8), y: Math.max(0, r.y - 8), width: r.w + 16, height: r.h + 16 });
  }
  fs.writeFileSync(`${out}/command_center_rects.json`, JSON.stringify(rects, null, 1));
  ws.close();
}
console.log('LOGS', JSON.stringify(logs));
process.exit(0);
