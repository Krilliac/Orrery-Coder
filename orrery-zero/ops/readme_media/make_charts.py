"""Build README charts (light + dark SVG) and their CSV tables from the run logs.

usage: python orrery-zero/ops/readme_media/make_charts.py <run_dir> docs/media
"""
import csv, json, math, os, sys
from bisect import bisect_left

RUN, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

THEMES = {
    'light': dict(surface='#ffffff', ink='#191919', ink2='#666666', grid='#e7e7e7', axis='#c2c2c2',
                  s1='#257de0', s2='#f47230', mid='#efefef'),
    'dark': dict(surface='#191919', ink='#efefef', ink2='#9c9c9c', grid='#303030', axis='#474747',
                 s1='#338ced', s2='#e76624', mid='#383838'),
}
SEQ = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd',
       '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
FONT = 'system-ui,-apple-system,&quot;Segoe UI&quot;,sans-serif'


def jl(path):
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except Exception:
                pass
    return out


# ---------------------------------------------------------------- data
local = jl(os.path.join(RUN, 'metrics.jsonl'))
cloud = jl(os.path.join(RUN, 'cloud_relay', 'cloud_metrics.jsonl'))
_receipt = os.path.join(RUN, 'cloud_relay', 'handoff_receipt.json')
# the step the cloud relay resumed from (12600 for the 2026-12 run); no relay -> everything is local
HANDOFF_STEP = json.load(open(_receipt, encoding='utf-8'))['step'] if os.path.isfile(_receipt) else 10**12
sync = {}
for d in local:
    if d.get('event') == 'diloco_sync' and d.get('global_tokens_seen'):
        sync[d['step']] = d['global_tokens_seen']  # last write wins after a resume
sync_s = sorted(sync)


def global_tokens(step):
    """DiLoCo global tokens (coordinator + worker) at a coordinator step, interpolated between sync rounds."""
    if step <= sync_s[0]:
        return sync[sync_s[0]] * step / sync_s[0]
    i = min(bisect_left(sync_s, step), len(sync_s) - 1)
    a, b = sync_s[i - 1], sync_s[i]
    return sync[a] + (sync[b] - sync[a]) * (step - a) / max(1, b - a)


by_step = {}
for d in local:
    if d.get('event') == 'train' and d.get('ce_loss') is not None and d['step'] <= HANDOFF_STEP:
        by_step[d['step']] = d
loc_train = sorted((global_tokens(st), d['ce_loss']) for st, d in by_step.items())
cl_train = sorted({d['step']: d for d in cloud if d.get('event') == 'train'}.values(), key=lambda d: d['step'])
cl_pts = [(d['tokens'], d['ce_loss']) for d in cl_train]
handoff = global_tokens(HANDOFF_STEP)
loc_eval = sorted({d['step']: d for d in local if d.get('event') == 'eval' and d.get('val_bpb') and d['step'] <= HANDOFF_STEP}.values(),
                  key=lambda d: d['step'])
loc_eval = [(global_tokens(d['step']), d['val_bpb'], d['step']) for d in loc_eval]
steps, toks = [d['step'] for d in cl_train], [d['tokens'] for d in cl_train]


def step_tokens(s):
    i = min(max(bisect_left(steps, s), 1), len(steps) - 1)
    s0, s1, t0, t1 = steps[i - 1], steps[i], toks[i - 1], toks[i]
    return t0 + (t1 - t0) * (s - s0) / max(1, s1 - s0)


cl_eval = sorted({d['step']: d for d in cloud if d.get('event') == 'eval'}.values(), key=lambda d: d['step'])
cl_eval = [(step_tokens(d['step']), d['val_bpb'], d['step']) for d in cl_eval]


def ema(pts, alpha):
    out, m = [], None
    for x, y in pts:
        m = y if m is None else alpha * y + (1 - alpha) * m
        out.append((x, m))
    return out


def rmed(pts, k):
    out = []
    for i in range(len(pts)):
        w = sorted(y for _, y in pts[max(0, i - k // 2): i + k // 2 + 1])
        out.append((pts[i][0], w[len(w) // 2]))
    return out


def thin(pts, n):
    if len(pts) <= n:
        return pts
    k = len(pts) / n
    return [pts[int(i * k)] for i in range(n)] + [pts[-1]]


snap_dir = os.path.join(RUN, 'neural_map', 'snapshots')
with open(os.path.join(snap_dir, 'index.json'), encoding='utf-8') as fh:
    idx = json.load(fh)
ents = idx if isinstance(idx, list) else (idx.get('snapshots') or idx.get('items'))
ents = sorted(ents, key=lambda e: e.get('global_tokens') or 0)
snaps = []
seen = set()
for e in sorted(ents, key=lambda e: (e.get('global_tokens') or 0, e.get('kind') != 'export')):
    with open(os.path.join(snap_dir, e['id'] + '.json'), encoding='utf-8') as fh:
        j = json.load(fh)
    t = j.get('global_tokens') or 0
    key = j.get('step') if j.get('step') is not None else e['id']
    if key in seen:  # the relay hand-off export and the local step-12600 .pt hold the same weights: keep the export
        continue
    seen.add(key)
    rk = [sum(h['rk'] for h in ly['q_heads']) / len(ly['q_heads']) for ly in j['layers']]
    lam = [None] + [1.0 - g for g in j['global_stats']['value_resid_gains'][1:]]
    snaps.append(dict(id=e['id'], tokens=t, rk=rk, lam=lam))
snaps.sort(key=lambda s: s['tokens'])

# ---------------------------------------------------------------- csv tables (the table view of every chart)
with open(os.path.join(OUT, 'training_loss.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['source', 'tokens', 'train_ce_loss'])
    for x, y in loc_train: w.writerow(['local_diloco', x, y])
    for x, y in cl_pts: w.writerow(['hf_cloud_relay', x, y])
with open(os.path.join(OUT, 'validation_bpb.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['source', 'step', 'tokens', 'val_bpb'])
    for x, y, s in loc_eval: w.writerow(['local_val_slice', s, int(x), y])
    for x, y, s in cl_eval: w.writerow(['cloud_val_slice', s, int(x), y])
with open(os.path.join(OUT, 'layer_dynamics.csv'), 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['snapshot', 'tokens', 'layer', 'mean_q_head_effective_rank', 'value_lambda'])
    for s in snaps:
        for l in range(20):
            w.writerow([s['id'], s['tokens'], l, round(s['rk'][l], 3), '' if s['lam'][l] is None else round(s['lam'][l], 4)])

# ---------------------------------------------------------------- svg helpers
W, H = 880, 420
ML, MR, MT, MB = 64, 140, 58, 52


def nice_ticks(lo, hi, n=5):
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10)); t += step
    return out


def frame(th, title, subtitle, xl, xr, yl, yr, xlabel, ylabel, xfmt, yfmt, w=W, h=H, mr=MR):
    pw, ph = w - ML - mr, h - MT - MB
    X = lambda v: ML + (v - xl) / (xr - xl) * pw
    Y = lambda v: MT + ph - (v - yl) / (yr - yl) * ph
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" role="img" aria-label="{title}">',
         f'<rect width="{w}" height="{h}" rx="10" fill="{th["surface"]}"/>',
         f'<text x="{ML}" y="24" font-size="16" font-weight="600" fill="{th["ink"]}">{title}</text>',
         f'<text x="{ML}" y="43" font-size="12" fill="{th["ink2"]}">{subtitle}</text>']
    for t in nice_ticks(yl, yr):
        s.append(f'<line x1="{ML}" x2="{ML+pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="{th["grid"]}" stroke-width="1"/>')
        s.append(f'<text x="{ML-8}" y="{Y(t)+4:.1f}" font-size="11" text-anchor="end" fill="{th["ink2"]}" style="font-variant-numeric:tabular-nums">{yfmt(t)}</text>')
    for t in nice_ticks(xl, xr, 7):
        s.append(f'<text x="{X(t):.1f}" y="{MT+ph+18}" font-size="11" text-anchor="middle" fill="{th["ink2"]}" style="font-variant-numeric:tabular-nums">{xfmt(t)}</text>')
    s.append(f'<line x1="{ML}" x2="{ML+pw}" y1="{MT+ph}" y2="{MT+ph}" stroke="{th["axis"]}" stroke-width="1"/>')
    s.append(f'<text x="{ML+pw/2:.0f}" y="{h-10}" font-size="11.5" text-anchor="middle" fill="{th["ink2"]}">{xlabel}</text>')
    s.append(f'<text transform="translate(16,{MT+ph/2:.0f}) rotate(-90)" font-size="11.5" text-anchor="middle" fill="{th["ink2"]}">{ylabel}</text>')
    return s, X, Y, pw, ph


def path(pts, X, Y):
    return 'M' + ' L'.join(f'{X(x):.1f},{Y(y):.1f}' for x, y in pts)


def legend(s, th, x, y, items):
    for i, (col, label, kind) in enumerate(items):
        yy = y + i * 20
        if kind == 'line':
            s.append(f'<line x1="{x}" x2="{x+18}" y1="{yy}" y2="{yy}" stroke="{col}" stroke-width="2.5" stroke-linecap="round"/>')
        else:
            s.append(f'<circle cx="{x+9}" cy="{yy}" r="4.5" fill="{col}" stroke="{th["surface"]}" stroke-width="2"/>')
        s.append(f'<text x="{x+26}" y="{yy+4}" font-size="11.5" fill="{th["ink"]}">{label}</text>')


B = lambda v: f'{v/1e9:.1f}B' if v else '0'


def chart_loss(th):
    pts_l, pts_c = rmed(loc_train, 41), rmed(cl_pts, 61)
    allx = [p[0] for p in loc_train + cl_pts]
    yl, yr = 0.9, 2.8
    s, X, Y, pw, ph = frame(th, 'Training loss: Stage 1 pre-training',
                            'Cross-entropy per token (nats). Line = rolling median; dots = logged steps. Axis clipped at 2.8; first logged loss 10.8 (uniform guessing = ln 32768 ≈ 10.4).',
                            0, max(allx) * 1.02, yl, yr, 'Tokens trained', 'Train CE loss (nats/token)', B, lambda v: f'{v:.1f}')
    clip = lambda pts: [(x, min(max(y, yl), yr)) for x, y in pts]
    for pts, col in ((loc_train, th['s1']), (cl_pts, th['s2'])):
        for x, y in thin(pts, 900):
            if yl <= y <= yr:
                s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="1.1" fill="{col}" fill-opacity="0.28"/>')
    s.append(f'<path d="{path(clip(thin(pts_l, 500)), X, Y)}" fill="none" stroke="{th["s1"]}" stroke-width="2" stroke-linejoin="round"/>')
    s.append(f'<path d="{path(clip(thin(pts_c, 500)), X, Y)}" fill="none" stroke="{th["s2"]}" stroke-width="2" stroke-linejoin="round"/>')
    if handoff:
        hx = X(handoff)
        s.append(f'<line x1="{hx:.1f}" x2="{hx:.1f}" y1="{MT}" y2="{MT+ph}" stroke="{th["axis"]}" stroke-dasharray="3 4"/>')
        s.append(f'<text x="{hx-6:.1f}" y="{MT+12}" font-size="11" text-anchor="end" fill="{th["ink2"]}">hand-off to HF cloud relay</text>')
    legend(s, th, ML + pw + 18, MT + 16, [(th['s1'], 'Local DiLoCo', 'line'), (th['s2'], 'HF cloud relay', 'line')])
    s.append('</svg>')
    return '\n'.join(s)


def chart_bpb(th):
    ys = [p[1] for p in loc_eval + cl_eval]
    xr = max(p[0] for p in loc_eval + cl_eval + cl_pts) * 1.02
    yl, yr = math.floor(min(ys) * 20) / 20 - 0.05, min(max(ys), 2.0) + 0.05
    s, X, Y, pw, ph = frame(th, 'Held-out validation: bits per byte',
                            'Lower is better. Local and cloud runs score different held-out slices, so compare within a colour.',
                            0, xr, yl, yr, 'Tokens trained', 'val_bpb (bits per UTF-8 byte)', B, lambda v: f'{v:.2f}')
    for pts, col in ((loc_eval, th['s1']), (cl_eval, th['s2'])):
        p2 = [(x, min(y, yr)) for x, y, _ in pts]
        if len(p2) > 1:
            s.append(f'<path d="{path(p2, X, Y)}" fill="none" stroke="{col}" stroke-width="2" stroke-linejoin="round"/>')
        for x, y in p2:
            s.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{col}" stroke="{th["surface"]}" stroke-width="2"/>')
    for pts, dx, dy, anc in ((loc_eval, -8, 18, 'end'), (cl_eval, 8, 16, 'start')):
        if pts:
            x, y, _ = pts[-1]
            s.append(f'<text x="{X(x)+dx:.1f}" y="{Y(min(y,yr))+dy:.1f}" font-size="11" text-anchor="{anc}" fill="{th["ink"]}" style="font-variant-numeric:tabular-nums">{y:.3f}</text>')
    legend(s, th, ML + pw + 18, MT + 16, [(th['s1'], 'Local val slice', 'dot'), (th['s2'], 'Cloud val slice', 'dot')])
    s.append('</svg>')
    return '\n'.join(s)


def heat(th, key, title, subtitle, colour, lo, hi, fmt, legend_lo, legend_hi, layers=range(20)):
    layers = list(layers)
    w, h = 880, 470
    ml, mt, mb, mr = 64, 58, 52, 168
    pw, ph = w - ml - mr, h - mt - mb
    n = len(snaps)
    cw, chh = pw / n, ph / len(layers)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="{FONT}" role="img" aria-label="{title}">',
         f'<rect width="{w}" height="{h}" rx="10" fill="{th["surface"]}"/>',
         f'<text x="{ml}" y="24" font-size="16" font-weight="600" fill="{th["ink"]}">{title}</text>',
         f'<text x="{ml}" y="43" font-size="12" fill="{th["ink2"]}">{subtitle}</text>']
    for i, sn in enumerate(snaps):
        for r, l in enumerate(reversed(layers)):
            v = sn[key][l]
            if v is None:
                continue
            s.append(f'<rect x="{ml+i*cw+1:.1f}" y="{mt+r*chh+1:.1f}" width="{cw-2:.1f}" height="{chh-2:.1f}" rx="2" fill="{colour(v)}"><title>L{l} @ {sn["tokens"]/1e9:.2f}B tokens: {fmt(v)}</title></rect>')
    for r, l in enumerate(reversed(layers)):
        if l % 2 == 1 or l == 0:
            s.append(f'<text x="{ml-8}" y="{mt+r*chh+chh/2+4:.1f}" font-size="11" text-anchor="end" fill="{th["ink2"]}">L{l}</text>')
    for i, sn in enumerate(snaps):
        if i % 4 == 0 or i == n - 1:
            s.append(f'<text x="{ml+i*cw+cw/2:.1f}" y="{mt+ph+18}" font-size="11" text-anchor="middle" fill="{th["ink2"]}" style="font-variant-numeric:tabular-nums">{sn["tokens"]/1e9:.2f}B</text>')
    s.append(f'<text x="{ml+pw/2:.0f}" y="{h-10}" font-size="11.5" text-anchor="middle" fill="{th["ink2"]}">Snapshot (tokens trained; columns are not evenly spaced in tokens)</text>')
    s.append(f'<text transform="translate(16,{mt+ph/2:.0f}) rotate(-90)" font-size="11.5" text-anchor="middle" fill="{th["ink2"]}">Layer (input at bottom)</text>')
    lx, ly0, lh = ml + pw + 30, mt + 10, ph - 20
    for k in range(40):
        v = hi - (hi - lo) * k / 39
        s.append(f'<rect x="{lx}" y="{ly0+k*lh/40:.1f}" width="14" height="{lh/40+0.5:.1f}" fill="{colour(v)}"/>')
    s.append(f'<text x="{lx+20}" y="{ly0+8}" font-size="11" fill="{th["ink"]}">{legend_hi}</text>')
    s.append(f'<text x="{lx+20}" y="{ly0+lh}" font-size="11" fill="{th["ink"]}">{legend_lo}</text>')
    s.append('</svg>')
    return '\n'.join(s)


def hexmix(a, b, t):
    a, b = [int(a[i:i+2], 16) for i in (1, 3, 5)], [int(b[i:i+2], 16) for i in (1, 3, 5)]
    return '#' + ''.join(f'{round(x+(y-x)*t):02x}' for x, y in zip(a, b))


def seq_colour(th, lo, hi):
    ramp = SEQ if th is THEMES['light'] else list(reversed(SEQ))
    def f(v):
        t = min(max((v - lo) / (hi - lo), 0), 1) * (len(ramp) - 1)
        i = min(int(t), len(ramp) - 2)
        return hexmix(ramp[i], ramp[i + 1], t - i)
    return f


def div_colour(th, lo, hi):
    blue, red, mid = ('#1757ac', '#c22f30', th['mid']) if th is THEMES['light'] else ('#519ced', '#eb6263', th['mid'])
    def f(v):
        if v >= 0:
            return hexmix(mid, blue, min(v / hi, 1))
        return hexmix(mid, red, min(v / lo, 1))
    return f


for mode, th in THEMES.items():
    open(os.path.join(OUT, f'training_loss_{mode}.svg'), 'w', encoding='utf-8').write(chart_loss(th))
    open(os.path.join(OUT, f'validation_bpb_{mode}.svg'), 'w', encoding='utf-8').write(chart_bpb(th))
    # light mode: darker = lower rank (collapse reads as "ink pooling"); dark mode reversed ramp keeps that sense
    open(os.path.join(OUT, f'qhead_rank_{mode}.svg'), 'w', encoding='utf-8').write(heat(
        th, 'rk', 'Attention query-head effective rank, by layer and training time',
        'Mean over the 16 query heads (max 128). ' + ('Darker' if mode == 'light' else 'Brighter') + ' = fewer independent directions in use.',
        seq_colour(th, 128, 40), 40, 128, lambda v: f'{v:.1f}', '40 (narrow)', '128 (full)'))
    open(os.path.join(OUT, f'value_lambda_{mode}.svg'), 'w', encoding='utf-8').write(heat(
        th, 'lam', 'Value-residual mixing weight λ, by layer and training time',
        'v = λ·v_own + (1−λ)·v_layer0. Initialised at 0.5. Red = negative λ (layer subtracts its own values).',
        div_colour(th, -2.0, 1.0), -2.0, 1.0, lambda v: f'λ={v:+.2f}', 'λ = −2', 'λ = +1', layers=range(1, 20)))

print('local train pts', len(loc_train), 'cloud train pts', len(cl_pts), 'handoff', handoff)
print('handoff global', handoff); print('local evals', [(round(x/1e9, 2), round(y, 3)) for x, y, _ in loc_eval])
print('cloud evals', [(round(x/1e9, 3), round(y, 3)) for x, y, _ in cl_eval])
print('snapshots', [(round(s['tokens']/1e9, 2)) for s in snaps])
print('lam range', min(v for s in snaps for v in s['lam'] if v is not None), max(v for s in snaps for v in s['lam'] if v is not None))
