"""Round 16: locked confirmation of everything the poster now claims, on decoders no earlier choice was made on.

    python scripts/nb_round16.py selftest
    python scripts/nb_round16.py run    --config C [--seeds 2027 2025] [--targets 2 ... 10]
    python scripts/nb_round16.py report --config C

Why. Rounds 14-15 found, on the seed-2026 decoders: a gallery predicted from pooled RN50 layers 2-4 plus a layer-3 spatial
residual (G2) beats the current predicted gallery (G0) by +3.64 top-1 with no target data; a DINOv2 residual on top (G3d)
adds +1.36; a rotation fitted on 500 labelled images (shrinkage by CV, target = measured source responses) adds +5.50 on G2
vs +3.62 on G0 (interaction +1.88, 9/9). The last two were a primary below threshold and a secondary analysis, every
selection used the same decoder seed, the same calibration draws and the same query draws, and G3d + rotation was never run.

What changes here (fixed before any of these runs):
  * Decoders: the repaug decoders of seeds 2027 (CONFIRMATION) and 2025 (REPLICATION), trained in Round 10 with the same
    recipe and never used to choose a gallery, a shrinkage rule or a threshold.
  * Calibration draws: new (RandomState 16000 + 31k + draw), k = 100 (5 draws) and 500 (3 draws) training-pool images x 2
    session-3 viewings; no official test image is ever used for calibration.
  * Query draws: new session-4 4-trial averages (RandomState 17000 + q, 3 draws); 1-trial (3 draws), 20-trial and the
    80-trial benchmark as secondary.
  * Galleries rebuilt per decoder by the locked procedures, choices made on 2 held-out SOURCE people only:
      G0     ridge, final fused CLIP features -> source-mean decoder outputs (Round 8 'anchor')
      G2     Round 14B procedure: layer-2/3/4 weights in {0, 0.5, 1}^3, then spatial residual scale in {0.5, 1, 1.5}
      G3d    Round 15B procedure on G2: DINOv2 residual head, weight in {0, 0.5, 1, 1.5, 2, 3, 4} (widened, since Round 15
             chose the old maximum for 6/9 people); G3dp (pooled DINOv2) and G3c (matched CLIP refit) as controls
      Gstar  measured source responses to the test images (privileged headroom)
  * Methods on G0, G2, G3d, Gstar: zero (label-free layer-1 offset only), rot (Round 11 rotation to the measured source
    responses of the calibration images, shrinkage by 5-fold CV), lf (Round 13 locked label-free recovery, inferred pairs
    refit with CV shrinkage).
GATE: G0 / zero with Round 6 draws and Round 4 queries must reproduce Round 10's seed-specific 'zero / anchor' cells.

CONFIRMATORY FAMILY (seed 2027, s4R4, cos, people 2-10, Wilcoxon, Holm over five; each confirmed if Holm p < .05 with the
Round 14-15 sign):
  H1  G2 - G0, zero labels                              (Round 14: +3.64)
  H2  G3d - G2, zero labels                             (Round 15: +1.36)
  H3  rot - zero on G2, k = 500                         (Round 15: +5.50)
  H4  (rot - zero on G2) - (rot - zero on G0), k = 500   (Round 15: +1.88)
  H5  rot on G3d - rot on G0, k = 500                   (new: the full system vs the poster's calibration alone)
REPLICATION: the same five on seed 2025 (Holm), and on the per-person mean of both seeds. Secondary: k = 100, label-free on
G3d, G3d - G3c and G3d - G3dp, 1-trial / 20-trial / benchmark queries, batch CSLS, the full system vs G0 with no
calibration.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
import nb_round14 as R14  # noqa: E402
import nb_round15 as R15  # noqa: E402

MON = 'posterior17'
SEEDS = (2027, 2025)
CONFIRM = 2027
TEST = list(range(2, 11))
KS = (100, 500)
NDRAW = {100: 5, 500: 3}
NQ = 3
GAMMAS16 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
QK = ['s4R1', 's4R4', 's4R20', 'bench']
GALS = ['G0', 'G2', 'G3d', 'G3dp', 'G3c', 'Gstar']
CAL_GALS = ['G0', 'G2', 'G3d', 'Gstar']
EXPECT = {'H1': 3.64, 'H2': 1.36, 'H3': 5.50, 'H4': 1.88, 'H5': None}
l2n = R14.l2n


def draw16(cand, k, draw):
    return np.sort(np.random.RandomState(16000 + 31 * k + draw).choice(cand, k, replace=False))


def qdraws(n4, R):
    if R >= n4:
        return [np.arange(n4)]
    return [np.sort(np.random.RandomState(17000 + 100 * R + q).choice(n4, R, replace=False)) for q in range(NQ)]


def selftest():
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f'  [{"ok" if cond else "FAIL"}] {name} {detail}')
    cand = np.arange(5000)
    a, b = draw16(cand, 500, 0), draw16(cand, 500, 1)
    r6 = np.sort(np.random.RandomState(7000 + 31 * 500 + 0 + 1000 * 3).choice(cand, 500, replace=False))
    check('new calibration draws differ from each other and from Round 6', len(set(a) & set(b)) < 120
          and len(set(a) & set(r6)) < 120 and len(a) == 500 and len(set(a)) == 500)
    q = qdraws(20, 4)
    r4 = [np.random.RandomState(1000 + i).choice(20, 4, replace=False) for i in range(3)]
    check('new query draws: 3 of 4 distinct trials, not Round 4\'s', len(q) == 3 and all(len(set(x)) == 4 for x in q)
          and any(set(x) != set(y) for x, y in zip(q, r4)))
    check('20 of 20 uses every trial', (qdraws(20, 20)[0] == np.arange(20)).all())
    print('SELFTEST PASSED' if ok else 'SELFTEST FAILED')
    return ok


def _m():
    return R15._m()


def odir(sub=''):
    d = os.path.join(_m()['N'].ENV['results_dir'], 'nb_round16', sub)
    os.makedirs(d, exist_ok=True)
    return d


def build16(c):
    """G2 and G3 arms by the locked procedures, selection on 2 held-out source people only."""
    M = _m()
    I, N = M['I'], M['N']
    t0 = time.time()
    Fe = R14.Feats(c)
    Zp = []
    for s in c.src:
        x = N.subject_data(s, MON, keys=('train',))['train']
        Zp.append(torch.cat([I.acts(c.f0, x[c.pool[i:i + 4096]].astype(np.float32))['z']
                             for i in range(0, len(c.pool), 4096)]))
        del x
    Zp = torch.stack(Zp)
    vpos = np.sort(np.random.RandomState(c.B).choice(len(c.src), R14.N_VAL, replace=False))
    rest = [i for i in range(len(c.src)) if i not in set(vpos)]
    Yval, Yall = Zp[rest].mean(0), c.pool_z
    vq = [c.Zsrc_held[i] for i in vpos]
    del Zp
    labels = c.labels[c.pool]
    wgrid = [dict(zip(R14.G1_BLOCKS, ws)) for ws in np.array(np.meshgrid(*[R14.W_GRID] * 3)).T.reshape(-1, 3)]
    vals = {}
    for w in wgrid:
        f = R14.fit_gallery(Fe, c.pool, [Yval], w)[0]
        vals[R14.wkey(w)] = (R14.val_score(R14.gallery_fn(Fe, f, w), c, vq), -sum(w.values()), w)
    w1 = max(vals.values(), key=lambda t: (round(t[0], 6), t[1]))[2]
    fits = R14.fit_gallery(Fe, c.pool, [Yval, Yall], w1, labels, spatial=('real',))
    sv = {s_: R14.val_score(R14.gallery_fn(Fe, fits[0], w1, 'real', s_), c, vq) for s_ in R14.S_GRID}
    s1 = max(R14.S_GRID, key=lambda s_: (round(sv[s_], 6), -abs(s_ - 1.0)))
    fns = {'G0': lambda split, idx: c.galfn['anchor']((c.ftr if split == 'train' else c.fte)[idx]),
           'G2': R14.gallery_fn(Fe, fits[1], w1, 'real', s1)}
    gals = {'G0': c.gal['anchor'][0], 'Gstar': c.gal['oracle'][0]}
    with torch.no_grad():
        gals['G2'] = fns['G2']('test')
    R15.GAMMAS = GAMMAS16
    g3, f3, info3 = R15.residual_galleries(c, Fe, w1, s1, fits, Yval, Yall, vq, labels)
    gals.update(g3)
    fns.update(f3)
    info = dict(w_G2=R14.wkey(w1), s_G2=s1, val_G2={f'{k:g}': v for k, v in sv.items()},
                val_people=[c.src[i] for i in vpos], gamma_at_edge=info3['gamma_G3d'] == GAMMAS16[-1],
                anchor_cos_to_Gstar={k: float((gals[k] * gals['Gstar']).sum(1).mean()) for k in gals},
                build_s=round(time.time() - t0), **info3)
    print(f'   galleries ({info["build_s"]}s): G2 [{info["w_G2"]}, s {s1:g}]; gamma G3d {info3["gamma_G3d"]:g}, '
          f'G3dp {info3["gamma_G3dp"]:g}, G3c {info3["gamma_G3c"]:g}', flush=True)
    return gals, fns, info


def run_target(B, seed):
    out = os.path.join(odir('eval'), f'r16_s{seed}_t{B:02d}.csv')
    if os.path.exists(out):
        print(f'[16] seed {seed} t{B}: done')
        return
    M = _m()
    N, R, R5m, R6m, R9, R11, R13, GL, X, I = (M[k] for k in ('N', 'R', 'R5m', 'R6m', 'R9', 'R11', 'R13', 'GL', 'X', 'I'))
    R5m.SEED = seed
    if not os.path.exists(N.ckpt_path('repaug', MON, B, seed, 'last')):
        print(f'[16] seed {seed} t{B}: no repaug checkpoint (Round 10 trains seeds 2025-2027), skipping')
        return
    lock = json.load(open(os.path.join(N.ENV['results_dir'], 'nb_round13', 'locked_settings.json')))
    v13 = lock['variant']
    t0 = time.time()
    ctx = R6m.Ctx('repaug', B, MON)
    c = ctx.c
    gals, fns, info = build16(c)
    tr = c.ses['train']
    reps = R.load_reps(B, MON)
    cand = np.array([i for i in c.pool if (tr[i] == GL.CS).sum() == 2])
    eye = torch.eye(512, device=c.pool_z.device)
    n4 = c.tt4.shape[1]
    Qraw = {'bench': [c.Q['bench'][0]]}
    for Rq, name in ((1, 's4R1'), (4, 's4R4'), (20, 's4R20')):
        Qraw[name] = [c.tt4[:, qi].mean(1) for qi in qdraws(n4, Rq)]

    def calib(ims):
        rr = np.stack([np.nonzero(tr[i] == GL.CS)[0] for i in ims])
        x2 = np.asarray(reps[ims[:, None], rr], np.float32)
        d1 = c.mS['h1'] - I.acts(c.f0, x2.reshape(-1, *x2.shape[2:]))['h1'].mean(0)
        return x2, d1
    # gate: Round 6 draws + Round 4 queries, G0 zero, k = 500, vs Round 10's seed-specific zero / anchor cells
    gmsg = 'Round 10 file not found'
    r10 = os.path.join(N.ENV['results_dir'], 'nb_round10', 'eval', f'r10_s{seed}_t{B:02d}_{MON}.csv')
    if os.path.exists(r10):
        r = pd.read_csv(r10)
        r = r[(r.decoder == 'eeg_aug') & (r.k == 500) & (r.method == 'zero') & (r.gallery == 'anchor') & (r.rule == 'cos')
              & (r['query'] == 's4R4')].set_index('draw').top1
        mine = {}
        for draw in range(R6m.ndraw(500)):
            _, d1 = calib(GL.draw_images(cand, 500, draw))
            mine[draw] = float(np.mean([R6m.top1(R6m.smat(z, gals['G0'], 'cos')) for z in c.zq(d1, keys=['s4R4'])['s4R4']]))
        j = [d for d in mine if d in r.index]
        gmsg = f'max |diff| vs Round 10 seed {seed} zero / anchor (k 500, s4R4) over {len(j)} draws: ' \
               f'{max(abs(mine[d] - r[d]) for d in j):.2e}' if j else 'no matching Round 10 cells'
    rows = []
    for k in KS:
        for draw in range(NDRAW[k]):
            ims = draw16(cand, k, draw)
            x2, d1 = calib(ims)
            pos = torch.as_tensor(np.array([ctx.pool_pos[int(i)] for i in ims]), device=eye.device)
            Ymeas = c.pool_z[pos]
            Xs = X.acts2(c.f0, x2.mean(1), d1)['z']
            agree = (l2n(X.acts2(c.f0, x2[:, 0], d1)['z']) * l2n(X.acts2(c.f0, x2[:, 1], d1)['z'])).sum(1)
            Zq = {qk: [X.acts2(c.f0, q, d1)['z'] for q in Qraw[qk]] for qk in QK}
            lam, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, eye), Xs, Ymeas, R11.REL, seed=draw)
            f_rot = R11.e_rot_prior(Xs, Ymeas, lam, eye)
            bank = R13.recover(Xs, Ymeas, torch.Generator().manual_seed(160000 + 1000 * B + 10 * k + draw), v13, agree)
            f_lf = None
            if len(bank['w']) >= 10:
                Xb, Yb = R13.prep(Xs[bank['eeg']], bank['mm']), Ymeas[bank['img']]
                lc, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, eye), Xb, Yb, R11.REL, seed=draw)
                g_lf = R11.e_rot_prior(Xb, Yb, lc, eye)
                f_lf = (lambda g, mm: (lambda Z: g(R13.prep(Z, mm))))(g_lf, bank['mm'])
            prec = float((bank['eeg'] == bank['img']).float().mean()) if len(bank['w']) else np.nan
            for qk in QK:
                for qi, z0 in enumerate(Zq[qk]):
                    for g in GALS:
                        maps = {'zero': None}
                        if g in CAL_GALS:
                            maps['rot'] = f_rot
                            if f_lf is not None:
                                maps['lf'] = f_lf
                        for meth, mp in maps.items():
                            z = z0 if mp is None else mp(z0)
                            for rule in ('cos', 'csls_batch'):
                                mt, _ = R14.score_rows(R6m.smat(z, gals[g], rule), np.arange(200))
                                rows.append(dict(seed=seed, target=B, k=k, draw=draw, gallery=g, method=meth, rule=rule,
                                                 query=qk, qdraw=qi, lam=lam, precision=prec, **mt))
            print(f'   seed {seed} k={k} draw {draw} ({time.time() - t0:.0f}s)', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    info.update(seed=seed, target=B, gate=gmsg, minutes=round((time.time() - t0) / 60, 1))
    json.dump(info, open(out.replace('.csv', '_meta.json'), 'w'), indent=1, default=str)
    print(f'[16] seed {seed} t{B}: {info["minutes"]} min | gate: {gmsg}', flush=True)


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * ps[k]))
        out[k] = round(run, 4)
    return out


def report():
    M = _m()
    R4m = M['R4m']
    R4m.CONTRASTS.clear()
    fs = sorted(f for f in glob.glob(os.path.join(odir('eval'), 'r16_s*_t*.csv')))
    if not fs:
        print('Round 16: no results yet')
        return
    df = pd.concat(map(pd.read_csv, fs))
    print('ROUND 16: locked confirmation on fresh decoders, calibration draws and query draws (people 2-10)')
    for f in fs:
        m = json.load(open(f.replace('.csv', '_meta.json')))
        print(f'  seed {m["seed"]} t{m["target"]}: gate {m["gate"]}; G2 [{m["w_G2"]}, s {m["s_G2"]}]; gamma G3d '
              f'{m["gamma_G3d"]:g} (edge: {m["gamma_at_edge"]}); anchor cos to G* '
              + ', '.join(f'{k} {v:.3f}' for k, v in m['anchor_cos_to_Gstar'].items()))
    pt = df.groupby(['seed', 'target', 'k', 'gallery', 'method', 'rule', 'query']).top1.mean().reset_index()
    both = pt.groupby(['target', 'k', 'gallery', 'method', 'rule', 'query']).top1.mean().reset_index()
    both['seed'] = 'both'
    pt = pd.concat([pt, both])
    seeds = [s for s in (CONFIRM, 2025) if s in set(df.seed)] + (['both'] if df.seed.nunique() > 1 else [])

    def g(seed, gal, meth='zero', k=500, rule='cos', q='s4R4'):
        x = pt[(pt.seed == seed) & (pt.gallery == gal) & (pt.method == meth) & (pt.k == k) & (pt.rule == rule)
               & (pt['query'] == q)]
        return x.set_index('target').top1
    for seed in seeds:
        x = pt[(pt.seed == seed) & pt.target.isin(TEST) & (pt.rule == 'cos')]
        for q in ('s4R4', 's4R1', 's4R20', 'bench'):
            print(f'\nseed {seed}, {q}, cos: top-1 % (rows = gallery x method, columns = calibration images)')
            print(x[x['query'] == q].pivot_table(index=['gallery', 'method'], columns='k', values='top1')
                  .reindex(GALS, level=0).round(2).to_string())
    for seed in seeds:
        tag = {CONFIRM: 'CONFIRMATORY', 2025: 'REPLICATION'}.get(seed, 'POOLED (per-person mean of both seeds)')
        print('\n' + '=' * 100 + f'\n{tag}: seed {seed}, s4R4, cos (Holm over five)')
        inter = (g(seed, 'G2', 'rot') - g(seed, 'G2')) - (g(seed, 'G0', 'rot') - g(seed, 'G0'))
        H = {'H1': (g(seed, 'G2'), g(seed, 'G0'), 'H1 G2 - G0, zero labels'),
             'H2': (g(seed, 'G3d'), g(seed, 'G2'), 'H2 G3d - G2, zero labels'),
             'H3': (g(seed, 'G2', 'rot'), g(seed, 'G2'), 'H3 G2: rot - zero, k = 500'),
             'H4': (inter, inter * 0, 'H4 rot gain on G2 - on G0, k = 500'),
             'H5': (g(seed, 'G3d', 'rot'), g(seed, 'G0', 'rot'), 'H5 rot on G3d - rot on G0, k = 500')}
        ps = {h: R4m.pstats(a, b, lab, primary=(seed == CONFIRM)) for h, (a, b, lab) in H.items()}
        hp = holm(ps)
        print('  HOLM:', hp)
        for h, (a, b, _) in H.items():
            d = float((a - b).reindex(TEST).mean())
            ok = hp[h] < 0.05 and (EXPECT[h] is None or np.sign(d) == np.sign(EXPECT[h]))
            print(f'  {h}: {d:+.2f}' + (f' (Rounds 14-15: {EXPECT[h]:+.2f})' if EXPECT[h] is not None else ' (new)')
                  + f' -> {"CONFIRMED" if ok else "not confirmed"}')
        print('  secondary:')
        R4m.pstats(g(seed, 'G3d', 'rot'), g(seed, 'G0'), 'full system (G3d + rot, k = 500) - G0 with no calibration')
        R4m.pstats(g(seed, 'G3d', 'rot', 100), g(seed, 'G0', 'rot', 100), 'rot on G3d - rot on G0, k = 100')
        R4m.pstats(g(seed, 'G2', 'rot', 100), g(seed, 'G2', k=100), 'G2: rot - zero, k = 100')
        R4m.pstats(g(seed, 'G3d', 'rot'), g(seed, 'G3d'), 'G3d: rot - zero, k = 500')
        R4m.pstats(g(seed, 'G3d', 'lf'), g(seed, 'G3d'), 'G3d: label-free - zero, k = 500')
        R4m.pstats(g(seed, 'G3d'), g(seed, 'G3c'), 'G3d - G3c (DINOv2 vs a second CLIP fit)')
        R4m.pstats(g(seed, 'G3d'), g(seed, 'G3dp'), 'G3d - G3dp (DINOv2 grids vs pooled)')
        for q in ('s4R1', 's4R20', 'bench'):
            R4m.pstats(g(seed, 'G3d', 'rot', q=q), g(seed, 'G0', q=q), f'full system - G0 zero, {q}')
        R4m.pstats(g(seed, 'G3d', 'rot', rule='csls_batch'), g(seed, 'G0', 'rot', rule='csls_batch'),
                   'H5 with batch CSLS')
    pd.DataFrame(R4m.CONTRASTS).to_csv(os.path.join(odir(), 'contrasts_per_person.csv'), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['selftest', 'run', 'report'])
    p.add_argument('--config')
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--targets', type=int, nargs='+', default=TEST)
    p.add_argument('--reps_dir', default='/content/nb_reps')
    a = p.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    from eegalign import nb as N
    N.setup(a.config)
    N.ENV.setdefault('reps_dir', a.reps_dir)
    if a.cmd == 'report':
        report()
    else:
        for seed in a.seeds:
            for t in a.targets:
                run_target(t, seed)


if __name__ == '__main__':
    main()
