"""Round 17: whose EEG does the rotation need, why two rotation recipes disagree, what the gallery should predict, and
whether calibration recovers image-specific information (frozen decoders, no EEG training).

    python scripts/nb_round17.py selftest
    python scripts/nb_round17.py check  --config C            # lists any missing decoder, setting or feature file
    python scripts/nb_round17.py a      --config C [--targets 2 ... 10]   # E0 + E0b, seed-2026 decoders
    python scripts/nb_round17.py b      --config C [--targets 2 ... 10]   # E2 + E5, seed-2027 decoders
    python scripts/nb_round17.py report --config C

Why. Round 16 confirmed that a predicted gallery (G2) plus a rotation fitted on 500 labelled images takes s4R4 top-1 from
9.3% to 17.8%. Four questions are open:
  E0   Does the rotation have to come from the person being calibrated? Round 16's +4.93 is against NO rotation, so it
       cannot tell a person-specific correction from one many people share. (Round 11's averaged population rotation,
       applied with zero labels, gave +0.02 on G0; individual other-person rotations and centring on the person's own
       calibration means were never tested.)
  E0b  Round 14's rigid alignment moved G2 by +0.09 (12.85 -> 12.94); Round 15/16's rotation moved it by about +5. The
       recipes differ in the target the EEG is mapped onto (the gallery's own predicted templates vs measured
       population responses) and in the fit (fixed shrinkage lambda = 1 with a global scale vs shrinkage by CV, no
       scale). Which one matters?
  E2   Should the gallery predict EEG or decoder embeddings? Same features, ridge rule, candidates and queries; only
       the prediction target and the scoring space change.
  E5   Does calibration only separate categories, or does it also rank the right image above same-category rivals?

PART A (seed-2026 repaug decoders; Round 6 calibration draws and Round 4 queries, so the gates reproduce Rounds 14-15;
the 45 leave-two-out "pair" decoders from Round 11, also seed 2026, make every other person a genuinely new person):

  E0, target-decoder route. For each other person j, R_j = rotation fitted in pair decoder D_Bj (where both B and j
  are unseen) from j's EEG on the SAME calibration images B used, to D_Bj's population responses (shrinkage by 5-fold
  CV, Round 11 rule), carried into B's decoder by the population-to-population rotation Q_j (Round 11). Applied to B's
  queries about B's OWN calibration means (the same centring B's own rotation uses), so only the rotation differs:
      own      B's rotation (Round 15/16 'rot': CV shrinkage, to measured responses)
      pooled   polar(mean_j Q_j' R_j Q_j), about B's means
      donor    each j's carried-over rotation about B's means (scores averaged over the 9 j within B)
      shift    identity rotation about B's means (centring only)
      zero     label-free layer-1 offset only
  E0, pair-decoder route (no mapping between spaces). Inside each D_Bj, B and j are both new people. B's queries
  through D_Bj with B's offset; galleries G0_D (ridge, fused CLIP -> D_Bj population responses) and G*_D (measured):
      own / donor / shift / zero as above, plus donor_full (j's whole map, including j's own centring).
  E0b on G0 and G2: target {meas: measured population responses, pred: the gallery's own templates} x fit {rigid:
  lambda 1 + scale (Round 14), rot1: lambda 1 no scale, rigidcv: CV lambda + scale, rotcv: CV lambda no scale
  (Round 15/16)}.
  GATES: G0/G2 zero and rigid/pred reproduce Round 14B; rotcv/meas reproduces Round 15 'rot'.

PART B (seed-2027 repaug decoders, the Round 16 confirmation decoders; Round 16 calibration and query draws; galleries
rebuilt by Round 16's locked procedure, so the G0 / G2 cells reproduce Round 16):

  E2. Feature sets f in {clip: final fused CLIP (G0's features), g1: G2's locked pooled-RN50 blocks without the spatial
  head}. One ridge (Round 14 rule, GCV per target) per feature set fits two targets on the training pool:
      A_f   the 9-person mean EEG waveform (C x 250), scored against B's raw query EEG by Pearson correlation
            (A_f_off: B's queries re-centred by B's unlabelled calibration mean, label-free)
      B_f   the same predicted waveforms passed through the frozen decoder, scored in embedding space
      C_f   the 9-person mean decoder output (C_clip is the Round 8 'anchor' rule = G0's target)
  References: A*, B*, C* from the measured 9-person responses to the test images; G0, G2. Embedding-space galleries are
  scored with zero labels and after the k = 500 rotation.

  E5. Category labels: THINGS human-rated categories (eegalign.categories, >= 5 concepts). For each query with a
  labelled image: within-category win (true image beats its best same-category rival), between-category margin and win
  (true image vs best other-category image), category accuracy, top-1 (200-way, unchanged gallery). Conditions: zero /
  rot (k = 500) x no edit / category erasure / 20 shuffled-label and 20 random edits of the same rank, each matched to
  the category edit's size per query. Erasure: orthogonal projection of the label cross-covariance span, fitted on the
  9-person responses to the held-out training images (no target data), applied to query embeddings before scoring.

PRIMARY (fixed before running; people 2-10, s4R4, cos, Wilcoxon; Holm within each experiment):
  E0-H1  own - pooled,                  target decoder, G2, k = 500
  E0-H2  own - donor (mean over 9 j),   pair decoders, G0_D, k = 500
  E0b-H1 meas - pred (mean over the four fits), G2, k = 500
  E0b-H2 rotcv - rigid, both on meas,           G2, k = 500
  E2-H1  B_clip - C_clip, zero labels  (two-sided: is TRAINING the gallery in embedding space better than scoring there)
  E2-H2  C_clip - A_clip_off, zero labels (embedding gallery vs waveform gallery scored in EEG space)
  E5-H1  rot - zero, within-category win,        G2, k = 500, no edit
  E5-H2  rot - zero, between-category margin,    G2, k = 500, no edit
Secondary (reported, not tested for confirmation): every other cell, k = 100, s4R1 / s4R20 / bench, batch CSLS, the
g1 feature set, erasure excess over the size-matched shuffled control by method.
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
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'src'), os.path.join(ROOT, 'scripts')]
import nb_round14 as R14  # noqa: E402
import nb_round15 as R15  # noqa: E402
import nb_round16 as R16  # noqa: E402

MON = 'posterior17'
PEOPLE = list(range(1, 11))
TEST = list(range(2, 11))
SEED_A, SEED_B = 2026, 2027
KS = (100, 500)
QK_A = ['s4R4', 'bench']
QK_B = ['s4R1', 's4R4', 's4R20', 'bench']
N_CTRL = 20
FITS = ('rigid', 'rot1', 'rigidcv', 'rotcv')
l2n = R14.l2n


# ---------------------------------------------------------------------------------------------------------------
# pure pieces (exercised by selftest)
# ---------------------------------------------------------------------------------------------------------------
def safe_svd(M):
    try:
        U, _, Vh = torch.linalg.svd(M.double(), full_matrices=False)
    except RuntimeError:
        U, _, Vh = np.linalg.svd(M.double().cpu().numpy(), full_matrices=False)
        U, Vh = torch.as_tensor(U, device=M.device), torch.as_tensor(Vh, device=M.device)
    return U, Vh


def polar(M):
    U, Vh = safe_svd(M)
    return (U @ Vh).float()


def rot_about(Rm, xm, ym):
    """Apply rotation Rm about the given means (B's calibration means for every E0 condition)."""
    return lambda Z: (Z - xm) @ Rm + ym


def pearson_scores(q, W):
    """Row-wise Pearson correlation between queries q (n, D) and candidates W (m, D)."""
    qz = (q - q.mean(1, keepdim=True)) / (q.std(1, keepdim=True) + 1e-8)
    wz = (W - W.mean(1, keepdim=True)) / (W.std(1, keepdim=True) + 1e-8)
    return qz @ wz.T / q.shape[1]


def erasure_basis(E, labels, tol=1e-6):
    """Orthonormal basis of the span of the cross-covariance between E (n, d) and one-hot labels (n,)."""
    E = E.double()
    Ec = E - E.mean(0)
    classes = torch.unique(labels)
    Y = (labels[:, None] == classes[None, :]).double()
    Yc = Y - Y.mean(0)
    C = Ec.T @ Yc / len(E)
    U, S, _ = torch.linalg.svd(C, full_matrices=False)
    rank = int((S > S.max() * tol).sum())
    return U[:, :rank].float(), rank


def shuffled_labels(labels, concepts, rng):
    """Permute category labels across concepts (images of one concept keep one label)."""
    u = np.unique(concepts)
    lab_of = {int(c): int(labels[np.nonzero(concepts == c)[0][0]]) for c in u}
    perm = rng.permutation(len(u))
    new = {int(c): lab_of[int(u[p])] for c, p in zip(u, perm)}
    return np.array([new[int(c)] for c in concepts])


def edit_target(Z, U, center):
    """Targeted erasure: remove the component of (Z - center) in span(U). Returns edited Z and per-row edit size."""
    d = ((Z - center) @ U) @ U.T
    return Z - d, d.norm(dim=1)


def edit_matched(Z, U, center, size):
    """Control erasure in span(U), rescaled so each row moves by `size` (the targeted edit's size for that row)."""
    d = ((Z - center) @ U) @ U.T
    n = d.norm(dim=1, keepdim=True)
    d = torch.where(n > 0, d / n.clamp_min(1e-12), U[:, :1].T.expand_as(d))
    return Z - d * size[:, None]


def cat_metrics(S, cat):
    """S: (n, n) scores, the correct candidate of row i is column i. cat: (n,) category per image, -1 = unlabelled.
    Returns top-1 (all rows, %) and, over labelled rows: within-category win rate (rows with >= 1 same-category rival),
    between-category win rate and mean margin, category accuracy of the top-scoring labelled candidate."""
    n = len(S)
    cat = torch.as_tensor(np.asarray(cat), device=S.device)
    ar = torch.arange(n, device=S.device)
    diag = S[ar, ar]
    lab = cat >= 0
    both = lab[:, None] & lab[None, :]
    same = (cat[:, None] == cat[None, :]) & both
    same[ar, ar] = False
    other = (cat[:, None] != cat[None, :]) & both
    neg = torch.finfo(S.dtype).min
    best_same = S.masked_fill(~same, neg).max(1).values
    best_other = S.masked_fill(~other, neg).max(1).values
    has_same = same.any(1)
    Sl = S.masked_fill(~lab[None, :], neg)
    pred_cat = cat[Sl.argmax(1)]
    top1 = 100 * float(((S > diag[:, None]).sum(1) == 0).float().mean())
    return dict(top1=top1,
                within_win=100 * float((diag > best_same)[has_same].float().mean()),
                between_win=100 * float((diag > best_other)[lab].float().mean()),
                between_margin=float((diag - best_other)[lab].mean()),
                cat_acc=100 * float((pred_cat == cat)[lab].float().mean()),
                n_within=int(has_same.sum()), n_lab=int(lab.sum()))


def holm(ps):
    keys = sorted(ps, key=lambda k: (np.nan_to_num(ps[k], nan=1.0)))
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * np.nan_to_num(ps[k], nan=1.0)))
        out[k] = round(run, 4)
    return out


def selftest():
    ok = True

    def check(name, cond, detail=''):
        nonlocal ok
        ok &= bool(cond)
        print(f'  [{"ok" if cond else "FAIL"}] {name} {detail}')
    g = torch.Generator().manual_seed(0)
    # rotation about B's means: a donor rotation equal to the identity is the shift condition
    xm, ym = torch.randn(8, generator=g), torch.randn(8, generator=g)
    Z = torch.randn(5, 8, generator=g)
    check('identity rotation about means = shift', torch.allclose(rot_about(torch.eye(8), xm, ym)(Z), Z - xm + ym))
    # polar of an average of identical rotations returns that rotation
    Q, _ = torch.linalg.qr(torch.randn(8, 8, generator=g))
    check('polar(mean of copies) = the rotation', torch.allclose(polar(torch.stack([Q, Q, Q]).mean(0)), Q, atol=1e-5))
    # carrying a rotation into another space and back
    P, _ = torch.linalg.qr(torch.randn(8, 8, generator=g))
    check('Q\'RQ carried back is R', torch.allclose(P @ (P.T @ Q @ P) @ P.T, Q, atol=1e-5))
    # Pearson scoring is invariant to per-row offset and scale
    q, W = torch.randn(4, 50, generator=g), torch.randn(6, 50, generator=g)
    S1, S2 = pearson_scores(q, W), pearson_scores(3 * q + 2, W - 1)
    check('pearson invariant to row offset/scale', torch.allclose(S1, S2, atol=1e-5) and S1.abs().max() <= 1 + 1e-5)
    # erasure: rank n_cat - 1, orthonormal, removes label-linear information
    n, d, kc = 600, 32, 5
    lab = torch.randint(0, kc, (n,), generator=g)
    means = torch.randn(kc, d, generator=g) * 3
    E = means[lab] + torch.randn(n, d, generator=g)
    U, r = erasure_basis(E, lab)
    check('erasure rank = categories - 1', r == kc - 1, f'(rank {r})')
    check('basis orthonormal', torch.allclose(U.T @ U, torch.eye(r), atol=1e-5))
    Ee, size = edit_target(E, U, E.mean(0))
    cm = torch.stack([Ee[lab == c].mean(0) for c in range(kc)])
    check('class means equal after erasure', float((cm - cm.mean(0)).norm(dim=1).max()) < 1e-3)
    # size-matched control moves every row by exactly the targeted size
    R_, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    Ec = edit_matched(E, R_, E.mean(0), size)
    check('matched control: same per-row displacement', torch.allclose((E - Ec).norm(dim=1), size, atol=1e-4))
    # shuffled labels keep concept grouping and label counts per concept
    concepts = np.repeat(np.arange(60), 10)
    labs = np.repeat(np.arange(60) % 5, 10)
    sh = shuffled_labels(labs, concepts, np.random.RandomState(0))
    check('shuffled labels: one label per concept, same label histogram',
          all(len(set(sh[concepts == c])) == 1 for c in range(60))
          and (np.bincount(sh) == np.bincount(labs)).all() and (sh != labs).any())
    # category metrics on a constructed case
    S = torch.tensor([[1.0, 0.9, 0.2, 0.0],
                      [0.95, 0.5, 0.1, 0.0],
                      [0.0, 0.3, 0.8, 0.9],
                      [0.0, 0.0, 0.1, 0.7]])
    m = cat_metrics(S, np.array([0, 0, 1, 1]))
    check('category metrics', abs(m['top1'] - 50) < 1e-6 and abs(m['within_win'] - 50) < 1e-6
          and abs(m['between_win'] - 100) < 1e-6 and abs(m['cat_acc'] - 100) < 1e-6,
          str({k: round(v, 3) for k, v in m.items()}))
    m2 = cat_metrics(S, np.array([0, -1, 1, 1]))
    check('unlabelled images excluded', m2['n_lab'] == 3 and m2['n_within'] == 2)
    # holm
    h = holm({'a': 0.01, 'b': 0.04})
    check('holm', h == {'a': 0.02, 'b': 0.04})
    # draws are the earlier rounds' draws
    cand = np.arange(5000)
    r6 = np.sort(np.random.RandomState(7000 + 31 * 500 + 0 + 1000 * 3).choice(cand, 500, replace=False))
    check('part B uses Round 16 calibration draws', (R16.draw16(cand, 500, 0) != r6).any())
    print('SELFTEST PASSED' if ok else 'SELFTEST FAILED')
    return ok


# ---------------------------------------------------------------------------------------------------------------
# data-dependent modules (imported after setup)
# ---------------------------------------------------------------------------------------------------------------
def _m():
    M = R15._m()
    import nb_round10 as R10
    M['R10'] = R10
    return M


def dev():
    return _m()['N'].ENV['device']


def odir(sub=''):
    d = os.path.join(_m()['N'].ENV['results_dir'], 'nb_round17', sub)
    os.makedirs(d, exist_ok=True)
    return d


def check_inputs(targets):
    M = _m()
    N, R11 = M['N'], M['R11']
    miss = []
    for B in targets:
        for s in (SEED_A, SEED_B):
            p = N.ckpt_path('repaug', MON, B, s, 'last')
            if not os.path.exists(p):
                miss.append(p)
        p = os.path.join(N.ENV['results_dir'], 'nb_round14', 'b', f'r14b_t{B:02d}_meta.json')
        if not os.path.exists(p):
            miss.append(p)
    for a in PEOPLE:
        for b in PEOPLE:
            if a < b and not os.path.exists(R11.pair_path(a, b, MON)):
                miss.append(R11.pair_path(a, b, MON))
    for v in R14.feat_paths().values():
        miss += [p for p in v if not os.path.exists(p)]
    lock = os.path.join(N.ENV['results_dir'], 'nb_round13', 'locked_settings.json')
    if not os.path.exists(lock):
        miss.append(lock)
    for split in R15.dino_paths().values():
        miss += [p for p in split.values() if not os.path.exists(p)]
    if miss:
        print(f'{len(miss)} missing inputs:')
        for p in miss:
            print('  ', p)
    else:
        print('all Round 17 inputs present: seed-2026 and seed-2027 decoders, 45 pair decoders, Round 14B settings, '
              'image features, Round 13 lock')
    return not miss


def category_labels(paths_fit, paths_apply):
    """Category per path; names fixed on paths_fit (>= 5 concepts), applied to both sets; -1 = no usable category."""
    from eegalign import categories as CAT
    lab_fit, names = CAT.labels(paths_fit)
    m = CAT.concept_map()
    lab_app = np.array([names.index(m.get(CAT.concept_of(p))) if m.get(CAT.concept_of(p)) in names else -1
                        for p in paths_apply])
    return lab_fit, lab_app, names


# ---------------------------------------------------------------------------------------------------------------
# PART A: E0 + E0b (seed 2026)
# ---------------------------------------------------------------------------------------------------------------
class SourceCache:
    """Each other person's 4-repetition training averages (pool images), test averages and 300 random pool images,
    loaded once per target and shared by the 9 pair decoders."""

    def __init__(self, c, N):
        self.pool, self.d = c.pool, {}
        sub300 = np.random.RandomState(3).choice(c.pool, 300, replace=False)
        for s in c.src:
            ds = N.subject_data(s, MON, keys=('train', 'test'))
            self.d[s] = dict(pool=np.asarray(ds['train'][c.pool], np.float16), test=np.asarray(ds['test'], np.float32),
                             s300=np.asarray(ds['train'][sub300], np.float32))
            del ds


def pair_context(B, j, c, cache, M, ims_q, PB_q):
    """Pair decoder D_Bj (B and j unseen): population responses on pool and test images, layer-1 source mean,
    G0_D / G*_D, and the rotation Q mapping D_Bj's population space onto B's decoder (Round 11 rule)."""
    N, R9, R10, R11 = M['N'], M['R9'], M['R10'], M['R11']
    D = N.load_model(R11.pair_path(B, j, MON))[0].to(dev()).eval().requires_grad_(False)
    ppl = [q for q in c.src if q != j]
    PD, H, Gs = 0, [], 0
    with torch.no_grad():
        for q in ppl:
            x = cache.d[q]
            PD = PD + torch.cat([R10.z_of(D, x['pool'][i:i + 4096]) for i in range(0, len(x['pool']), 4096)]) / len(ppl)
            H.append(R10.h1_mean(D, x['s300']))
            Gs = Gs + R10.z_of(D, x['test']) / len(ppl)
    mSD = torch.stack(H).mean(0)
    fit = R14.ridge_fit(c.ftr[torch.as_tensor(c.pool, device=dev())], [PD])[0]
    G0D = l2n(R14.apply_ridge(fit, c.fte))
    Id = torch.eye(PD.shape[1], device=dev())
    PDq = PD[ims_q]
    lam_q, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, Id), PDq, PB_q, R11.REL, seed=j)
    Q = R11.e_rot_prior(PDq, PB_q, lam_q, Id).R
    fitQ = float(F.cosine_similarity((PDq - PDq.mean(0)) @ Q, PB_q - PB_q.mean(0), dim=1).mean())
    return dict(D=D, PD=PD, mSD=mSD, G0D=G0D, GsD=l2n(Gs), Q=Q, fitQ=fitQ, lam_q=lam_q)


def run_a(B):
    out = os.path.join(odir('a'), f'r17a_t{B:02d}.csv')
    if os.path.exists(out):
        print(f'[17A] t{B}: done')
        return
    M = _m()
    N, R, R4m, R5m, R6m, R9, R10, R11, GL, X, I = (M[k] for k in ('N', 'R', 'R4m', 'R5m', 'R6m', 'R9', 'R10', 'R11',
                                                                    'GL', 'X', 'I'))
    R5m.SEED = SEED_A
    if not os.path.exists(N.ckpt_path('repaug', MON, B, SEED_A, 'last')):
        print(f'[17A] t{B}: no seed-{SEED_A} repaug checkpoint, skipping')
        return
    m14p = os.path.join(N.ENV['results_dir'], 'nb_round14', 'b', f'r14b_t{B:02d}_meta.json')
    meta14 = json.load(open(m14p))
    t0 = time.time()
    ctx = R6m.Ctx('repaug', B, MON)
    c = ctx.c
    # G2 from Round 14B's locked settings (the final fit on all 9 people, exactly as Round 14B / 15)
    Fe = R14.Feats(c)
    w14, s14 = R15.parse_w(meta14['w_G1']), float(meta14['s_G2'])
    fit2 = R14.fit_gallery(Fe, c.pool, [c.pool_z], w14, c.labels[c.pool], spatial=('real',))[0]
    fnG2 = R14.gallery_fn(Fe, fit2, w14, 'real', s14)
    fns = {'G0': lambda idx: c.galfn['anchor'](c.ftr[idx]), 'G2': lambda idx: fnG2('train', idx)}
    with torch.no_grad():
        gals = {'G0': c.gal['anchor'][0], 'G2': fnG2('test'), 'Gstar': c.gal['oracle'][0]}
    del Fe
    # pair decoders
    cache = SourceCache(c, N)
    ims_q = np.sort(np.random.RandomState(11000).choice(c.pool, R11.N_IMG, replace=False))
    pos_q = torch.as_tensor([ctx.pool_pos[int(i)] for i in ims_q], device=dev())
    PB_q = c.pool_z[pos_q]
    pcs = {}
    for j in c.src:
        pcs[j] = pair_context(B, j, c, cache, M, pos_q, PB_q)
    print(f'   pair decoders ready ({time.time() - t0:.0f}s); space fit cos '
          f'{np.mean([p["fitQ"] for p in pcs.values()]):.3f}', flush=True)
    del cache
    tr = c.ses['train']
    reps = R.load_reps(B, MON)
    cand = np.array([i for i in c.pool if (tr[i] == GL.CS).sum() == 2])
    Id = torch.eye(512, device=dev())
    Qraw = {qk: c.Q[qk] for qk in QK_A}
    rows = []

    def cv_rot(Xs, Y, seed):
        lam, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, Id), Xs, Y, R11.REL, seed=seed)
        return R11.e_rot_prior(Xs, Y, lam, Id), lam

    def emit(space, donor, gal, G, meth, fit, zlist, k, draw, mp):
        for qk, zs in zlist.items():
            for qi, z0 in enumerate(zs):
                z = z0 if mp is None else mp(z0)
                for rule in ('cos', 'csls_batch'):
                    mt, _ = R14.score_rows(R6m.smat(z, G, rule), np.arange(200))
                    rows.append(dict(target=B, part='A', space=space, donor=donor, k=k, draw=draw, gallery=gal,
                                     method=meth, fit=fit, rule=rule, query=qk, qdraw=qi, **mt))
    reps_j = {j: R.load_reps(j, MON) for j in c.src}
    for k in KS:
        for draw in range(R6m.ndraw(k)):
            ims = GL.draw_images(cand, k, draw)
            rr = np.stack([np.nonzero(tr[i] == GL.CS)[0] for i in ims])
            x2 = np.asarray(reps[ims[:, None], rr], np.float32)
            singles = x2.reshape(-1, *x2.shape[2:])
            pos = torch.as_tensor(np.array([ctx.pool_pos[int(i)] for i in ims]), device=dev())
            iims = torch.as_tensor(ims, device=dev())
            Ymeas = c.pool_z[pos]
            d1 = c.mS['h1'] - I.acts(c.f0, singles)['h1'].mean(0)
            Xs = X.acts2(c.f0, x2.mean(1), d1)['z']
            Zq = c.zq(d1, keys=QK_A)
            xm, ym = Xs.mean(0), Ymeas.mean(0)
            # ---- E0b: target x fit, on G0 and G2 (meas maps are gallery-independent)
            for g in ('G0', 'G2'):
                emit('target', 0, g, gals[g], 'zero', '', Zq, k, draw, None)
                with torch.no_grad():
                    Yp = fns[g](iims)
                for tname, Y in (('meas', Ymeas), ('pred', Yp)):
                    lam_r, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, Id), Xs, Y, R11.REL, seed=draw)
                    lam_g, _ = R9.cv_pick(lambda a, b, l: R9.e_procrustes(a, b, l, True), Xs, Y, R9.REL, seed=draw)
                    maps = {'rigid': R.m_rigid(Xs, Y, 1.0), 'rot1': R11.e_rot_prior(Xs, Y, 1.0, Id),
                            'rigidcv': R9.e_procrustes(Xs, Y, lam_g, True), 'rotcv': R11.e_rot_prior(Xs, Y, lam_r, Id)}
                    for fname, mp in maps.items():
                        emit('target', 0, g, gals[g], f'e0b_{tname}', fname, Zq, k, draw, mp)
            # ---- E0, target-decoder route
            f_own, lam_own = cv_rot(Xs, Ymeas, draw)
            Rts = {}
            pair_maps = {}
            for j, pc in pcs.items():
                D = pc['D']
                rj = np.asarray(reps_j[j][ims][:, :2], np.float32)
                d1j = pc['mSD'] - R10.h1_mean(D, rj.reshape(-1, *rj.shape[2:]))
                Xj = R10.z_of(D, rj.mean(1), d1j)
                YD = pc['PD'][pos]
                f_j, lam_j = cv_rot(Xj, YD, 1000 + j)
                Rts[j] = pc['Q'].T @ f_j.R @ pc['Q']
                pair_maps[j] = (f_j, Xj, YD)
            Rpool = polar(torch.stack(list(Rts.values())).mean(0))
            for g in ('G0', 'G2', 'Gstar'):
                for meth, mp in (('own', f_own), ('pooled', rot_about(Rpool, xm, ym)), ('shift', rot_about(Id, xm, ym))):
                    emit('target', 0, g, gals[g], meth, '', Zq, k, draw, mp)
                if g == 'Gstar':
                    emit('target', 0, g, gals[g], 'zero', '', Zq, k, draw, None)
                for j, Rt in Rts.items():
                    emit('target', j, g, gals[g], 'donor', '', Zq, k, draw, rot_about(Rt, xm, ym))
            # ---- E0, pair-decoder route (B and j both unseen by D_Bj)
            for j, pc in pcs.items():
                D = pc['D']
                f_j, Xj, YD = pair_maps[j]
                d1B = pc['mSD'] - R10.h1_mean(D, singles)
                XsB = R10.z_of(D, x2.mean(1), d1B)
                f_ownD, _ = cv_rot(XsB, YD, draw)
                xmD, ymD = XsB.mean(0), YD.mean(0)
                ZqD = {qk: [R10.z_of(D, q, d1B) for q in Qraw[qk]] for qk in QK_A}
                for gname, G in (('G0D', pc['G0D']), ('GstarD', pc['GsD'])):
                    for meth, mp in (('zero', None), ('shift', rot_about(Id, xmD, ymD)), ('own', f_ownD),
                                     ('donor', rot_about(f_j.R, xmD, ymD)), ('donor_full', f_j)):
                        emit('pair', j, gname, G, meth, '', ZqD, k, draw, mp)
            print(f'   k={k} draw {draw} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    # gates
    gm = []
    r14 = os.path.join(N.ENV['results_dir'], 'nb_round14', 'b', f'r14b_t{B:02d}.csv')
    if os.path.exists(r14):
        r = pd.read_csv(r14)
        mine = df[(df.k == 500) & (df.space == 'target') & df.gallery.isin(['G0', 'G2'])]
        for meth_r, sel in (('zero', (mine.method == 'zero')), ('rigid', (mine.method == 'e0b_pred') & (mine.fit == 'rigid'))):
            ref = r[r.gallery.isin(['G0', 'G2']) & (r.method == meth_r) & r['query'].isin(QK_A)].groupby(
                ['draw', 'gallery', 'rule', 'query', 'qdraw']).top1.mean()
            mm = mine[sel].groupby(['draw', 'gallery', 'rule', 'query', 'qdraw']).top1.mean()
            jx = mm.index.intersection(ref.index)
            gm.append(f'R14B {meth_r}: max |diff| {float((mm[jx] - ref[jx]).abs().max()) if len(jx) else np.nan:.2e} '
                      f'over {len(jx)} cells')
    r15 = os.path.join(N.ENV['results_dir'], 'nb_round15', 'eval', f'r15_t{B:02d}.csv')
    if os.path.exists(r15):
        r = pd.read_csv(r15)
        ref = r[(r.gallery == 'G2') & (r.method == 'rot') & r['query'].isin(QK_A)].groupby(
            ['k', 'draw', 'rule', 'query', 'qdraw']).top1.mean()
        mine = df[(df.space == 'target') & (df.gallery == 'G2') & (df.method == 'e0b_meas') & (df.fit == 'rotcv')]
        mm = mine.groupby(['k', 'draw', 'rule', 'query', 'qdraw']).top1.mean()
        jx = mm.index.intersection(ref.index)
        gm.append(f'R15 rot on G2: max |diff| {float((mm[jx] - ref[jx]).abs().max()) if len(jx) else np.nan:.2e} '
                  f'over {len(jx)} cells')
    df.to_csv(out, index=False)
    info = dict(target=B, gate='; '.join(gm) or 'no reference files', minutes=round((time.time() - t0) / 60, 1),
                space_fit_cos={int(j): p['fitQ'] for j, p in pcs.items()},
                lam_space={int(j): p['lam_q'] for j, p in pcs.items()})
    json.dump(info, open(out.replace('.csv', '_meta.json'), 'w'), indent=1, default=str)
    print(f'[17A] t{B}: {info["minutes"]} min | gates: {info["gate"]}', flush=True)


# ---------------------------------------------------------------------------------------------------------------
# PART B: E2 + E5 (seed 2027)
# ---------------------------------------------------------------------------------------------------------------
def run_b(B):
    out = os.path.join(odir('b'), f'r17b_t{B:02d}.csv')
    if os.path.exists(out):
        print(f'[17B] t{B}: done')
        return
    M = _m()
    N, R, R5m, R6m, R9, R11, GL, X, I = (M[k] for k in ('N', 'R', 'R5m', 'R6m', 'R9', 'R11', 'GL', 'X', 'I'))
    R5m.SEED = SEED_B
    if not os.path.exists(N.ckpt_path('repaug', MON, B, SEED_B, 'last')):
        print(f'[17B] t{B}: no seed-{SEED_B} repaug checkpoint, skipping')
        return
    t0 = time.time()
    ctx = R6m.Ctx('repaug', B, MON)
    c = ctx.c
    gals16, _, info16 = R16.build16(c)
    gals = {g: gals16[g] for g in ('G0', 'G2', 'Gstar')}
    del gals16
    # ---- E2: one ridge per feature set, two targets (population waveform, population decoder output)
    ip = torch.as_tensor(c.pool, device=dev())
    Wsum = 0
    for s in c.src:
        x = N.subject_data(s, MON, keys=('train',))['train']
        Wsum = Wsum + torch.from_numpy(np.asarray(x[c.pool], np.float32)).to(dev()) / len(c.src)
        del x
    C_, T_ = Wsum.shape[1:]
    Wpool = Wsum.reshape(len(c.pool), -1)
    del Wsum
    Wstar = torch.as_tensor(np.asarray(c.raw_test_src, np.float32), device=dev())
    mpop = Wpool.mean(0)
    Fe = R14.Feats(c)
    w1 = R15.parse_w(info16['w_G2'])
    feats = {'clip': (c.ftr[ip], c.fte), 'g1': (Fe.g1x('train', w1, ip), Fe.g1x('test', w1))}
    del Fe
    egal, wgal = {}, {}
    with torch.no_grad():
        for f, (Xtr, Xte) in feats.items():
            fw, fz = R14.ridge_fit(Xtr, [Wpool, c.pool_z])
            Wp = R14.apply_ridge(fw, Xte)
            wgal[f'A_{f}'] = Wp
            egal[f'B_{f}'] = l2n(I.acts(c.f0, Wp.reshape(200, C_, T_).cpu().numpy())['z'])
            egal[f'C_{f}'] = l2n(R14.apply_ridge(fz, Xte))
            wcos = float(F.cosine_similarity(Wp - mpop, Wstar.reshape(200, -1) - mpop, dim=1).mean())
            print(f'   E2 {f}: predicted vs measured test waveform (centred) cos {wcos:.3f}', flush=True)
        egal['Bstar'] = l2n(I.acts(c.f0, Wstar.cpu().numpy())['z'])
        wgal['Astar'] = Wstar.reshape(200, -1)
    egal.update(gals)
    del feats, Wpool
    # ---- E5: category labels and the erasure basis (9-person responses to held-out training images)
    held_paths = [c.train_paths[i] for i in c.held]
    cat_held, cat_test, cat_names = category_labels(held_paths, c.test_paths)
    keep = cat_held >= 0
    Eh = c.Zsrc_held.mean(0)[torch.as_tensor(np.nonzero(keep)[0], device=dev())]
    lab_h = torch.as_tensor(cat_held[keep], device=dev())
    Ucat, rank = erasure_basis(Eh, lab_h)
    center = Eh.mean(0)
    conc_h = c.labels[c.held][keep]
    rng = np.random.RandomState(17000 + B)
    Ushuf = [erasure_basis(Eh, torch.as_tensor(shuffled_labels(cat_held[keep], conc_h, rng), device=dev()))[0][:, :rank]
             for _ in range(N_CTRL)]
    g = torch.Generator(device='cpu').manual_seed(17100 + B)
    Urand = [torch.linalg.qr(torch.randn(512, rank, generator=g))[0].to(dev()) for _ in range(N_CTRL)]
    print(f'   E5: {len(cat_names)} categories, erasure rank {rank}, {int((cat_test >= 0).sum())}/200 test images '
          f'labelled ({time.time() - t0:.0f}s)', flush=True)
    # ---- calibration and queries (Round 16 draws)
    tr = c.ses['train']
    reps = R.load_reps(B, MON)
    cand = np.array([i for i in c.pool if (tr[i] == GL.CS).sum() == 2])
    Id = torch.eye(512, device=dev())
    n4 = c.tt4.shape[1]
    Qraw = {'bench': [c.Q['bench'][0]]}
    for Rq, name in ((1, 's4R1'), (4, 's4R4'), (20, 's4R20')):
        Qraw[name] = [c.tt4[:, qi].mean(1) for qi in R16.qdraws(n4, Rq)]
    Qflat = {qk: [torch.as_tensor(np.asarray(q, np.float32), device=dev()).reshape(200, -1) for q in v]
             for qk, v in Qraw.items()}
    rows, rows5 = [], []
    # EEG-space scores without calibration do not depend on the draw
    for qk in QK_B:
        for qi, q in enumerate(Qflat[qk]):
            for gname, W in wgal.items():
                mt, _ = R14.score_rows(pearson_scores(q, W), np.arange(200))
                rows.append(dict(target=B, part='B', k=0, draw=-1, gallery=gname, method='raw', rule='pearson',
                                 query=qk, qdraw=qi, **mt))
    for k in KS:
        for draw in range(R16.NDRAW[k]):
            ims = R16.draw16(cand, k, draw)
            rr = np.stack([np.nonzero(tr[i] == GL.CS)[0] for i in ims])
            x2 = np.asarray(reps[ims[:, None], rr], np.float32)
            singles = x2.reshape(-1, *x2.shape[2:])
            d1 = c.mS['h1'] - I.acts(c.f0, singles)['h1'].mean(0)
            pos = torch.as_tensor(np.array([ctx.pool_pos[int(i)] for i in ims]), device=dev())
            Ymeas = c.pool_z[pos]
            Xs = X.acts2(c.f0, x2.mean(1), d1)['z']
            lam, _ = R9.cv_pick(lambda a, b, l: R11.e_rot_prior(a, b, l, Id), Xs, Ymeas, R11.REL, seed=draw)
            f_rot = R11.e_rot_prior(Xs, Ymeas, lam, Id)
            mB = torch.as_tensor(singles.mean(0), device=dev()).reshape(-1)
            for qk in QK_B:
                for qi, q in enumerate(Qflat[qk]):
                    qoff = q - mB + mpop
                    for gname, W in wgal.items():
                        mt, _ = R14.score_rows(pearson_scores(qoff, W), np.arange(200))
                        rows.append(dict(target=B, part='B', k=k, draw=draw, gallery=gname, method='off', rule='pearson',
                                         query=qk, qdraw=qi, **mt))
                    z0 = X.acts2(c.f0, Qraw[qk][qi], d1)['z']
                    for meth, mp in (('zero', None), ('rot', f_rot)):
                        z = z0 if mp is None else mp(z0)
                        for gname, G in egal.items():
                            for rule in ('cos', 'csls_batch'):
                                mt, _ = R14.score_rows(R6m.smat(z, G, rule), np.arange(200))
                                rows.append(dict(target=B, part='B', k=k, draw=draw, gallery=gname, method=meth,
                                                 rule=rule, query=qk, qdraw=qi, lam=lam, **mt))
                        # E5 (k = 500 only; s4R4 and bench; G0, G2)
                        if k != 500 or qk not in ('s4R4', 'bench'):
                            continue
                        zt, size = edit_target(z, Ucat, center)
                        edits = {'none': [z], 'cat': [zt],
                                 'shuf': [edit_matched(z, U, center, size) for U in Ushuf],
                                 'rand': [edit_matched(z, U, center, size) for U in Urand]}
                        for gname in ('G0', 'G2'):
                            G = egal[gname]
                            for ename, zl in edits.items():
                                ms = [cat_metrics(l2n(ze) @ G.T, cat_test) for ze in zl]
                                agg = {m_: float(np.mean([x[m_] for x in ms])) for m_ in ms[0]}
                                rows5.append(dict(target=B, k=k, draw=draw, gallery=gname, method=meth, edit=ename,
                                                  query=qk, qdraw=qi, edit_size=float(size.mean()), **agg))
            print(f'   k={k} draw {draw} ({time.time() - t0:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    # gate: G0 / G2 zero and rot cells vs Round 16 (same decoder, draws and galleries)
    gmsg = 'Round 16 file not found'
    r16 = os.path.join(N.ENV['results_dir'], 'nb_round16', 'eval', f'r16_s{SEED_B}_t{B:02d}.csv')
    if os.path.exists(r16):
        r = pd.read_csv(r16)
        ref = r[r.gallery.isin(['G0', 'G2']) & r.method.isin(['zero', 'rot'])].groupby(
            ['k', 'draw', 'gallery', 'method', 'rule', 'query', 'qdraw']).top1.mean()
        mm = df[df.gallery.isin(['G0', 'G2']) & df.method.isin(['zero', 'rot'])].groupby(
            ['k', 'draw', 'gallery', 'method', 'rule', 'query', 'qdraw']).top1.mean()
        jx = mm.index.intersection(ref.index)
        gmsg = f'max |diff| vs Round 16 (G0, G2; zero, rot) over {len(jx)} cells: ' \
               f'{float((mm[jx] - ref[jx]).abs().max()) if len(jx) else np.nan:.2e}'
    df.to_csv(out, index=False)
    pd.DataFrame(rows5).to_csv(out.replace('.csv', '_e5.csv'), index=False)
    info = dict(target=B, gate=gmsg, minutes=round((time.time() - t0) / 60, 1), categories=cat_names, erasure_rank=rank,
                n_test_labelled=int((cat_test >= 0).sum()), w_G2=info16['w_G2'], s_G2=info16['s_G2'])
    json.dump(info, open(out.replace('.csv', '_meta.json'), 'w'), indent=1, default=str)
    print(f'[17B] t{B}: {info["minutes"]} min | gate: {gmsg}', flush=True)


# ---------------------------------------------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------------------------------------------
def report():
    M = _m()
    R4m = M['R4m']
    R4m.CONTRASTS.clear()
    pd.set_option('display.width', 250)
    print('ROUND 17: whose rotation, which recipe, what to predict, and within-category ranking (people 2-10)')
    fa = sorted(glob.glob(os.path.join(odir('a'), 'r17a_t*.csv')))
    fb = sorted(f for f in glob.glob(os.path.join(odir('b'), 'r17b_t*.csv')) if not f.endswith('_e5.csv'))
    for f in fa + fb:
        m = json.load(open(f.replace('.csv', '_meta.json')))
        print(f'  {os.path.basename(f)}: {m["minutes"]} min; gates: {m["gate"]}')

    def S(df, **kw):
        x = df
        for k, v in kw.items():
            x = x[x[k] == v]
        return x.groupby('target').top1.mean()
    if fa:
        A = pd.concat(map(pd.read_csv, fa))
        A['fit'] = A['fit'].fillna('')
        T = A[(A.space == 'target') & (A.rule == 'cos')]
        print('\n' + '=' * 100 + '\nE0: does the rotation have to be the person\'s own? (seed 2026)')
        for q in ('s4R4', 'bench'):
            x = T[T['query'] == q]
            x = x[x.method.isin(['zero', 'shift', 'own', 'pooled', 'donor'])]
            print(f'\ntarget decoder, {q}, cos: top-1 % (rows = gallery x method; donor = mean over the 9 other people)')
            print(x.groupby(['target', 'gallery', 'method', 'k']).top1.mean().groupby(['gallery', 'method', 'k']).mean()
                  .unstack('k').round(2).to_string())
        P = A[(A.space == 'pair') & (A.rule == 'cos')]
        for q in ('s4R4', 'bench'):
            x = P[P['query'] == q]
            print(f'\npair decoders (B and j both unseen), {q}, cos: top-1 % (mean over the 9 pair decoders per person)')
            print(x.groupby(['target', 'gallery', 'method', 'k']).top1.mean().groupby(['gallery', 'method', 'k']).mean()
                  .unstack('k').round(2).to_string())
        print('\nE0 PRIMARY (Holm over two)')
        Tb, Pb = T[T['query'] == 's4R4'], P[P['query'] == 's4R4']
        ps = {'H1': R4m.pstats(S(Tb, gallery='G2', method='own', k=500), S(Tb, gallery='G2', method='pooled', k=500),
                               'E0-H1 own - pooled, target decoder, G2, k = 500, s4R4, cos', primary=True),
              'H2': R4m.pstats(S(Pb, gallery='G0D', method='own', k=500), S(Pb, gallery='G0D', method='donor', k=500),
                               'E0-H2 own - donor, pair decoders, G0_D, k = 500, s4R4, cos', primary=True)}
        print('  HOLM:', holm(ps))
        print('  secondary:')
        for gal, Tx in (('G2', Tb), ('G0', Tb)):
            R4m.pstats(S(Tx, gallery=gal, method='own', k=500), S(Tx, gallery=gal, method='donor', k=500),
                       f'own - donor, target decoder, {gal}, k = 500')
            R4m.pstats(S(Tx, gallery=gal, method='donor', k=500), S(Tx, gallery=gal, method='shift', k=500),
                       f'donor - shift (does someone else\'s rotation beat none?), target decoder, {gal}, k = 500')
            R4m.pstats(S(Tx, gallery=gal, method='pooled', k=500), S(Tx, gallery=gal, method='shift', k=500),
                       f'pooled - shift, target decoder, {gal}, k = 500')
            R4m.pstats(S(Tx, gallery=gal, method='shift', k=500), S(Tx, gallery=gal, method='zero', k=500),
                       f'shift - zero (own centring alone), target decoder, {gal}, k = 500')
        R4m.pstats(S(Pb, gallery='G0D', method='donor', k=500), S(Pb, gallery='G0D', method='shift', k=500),
                   'donor - shift, pair decoders, G0_D, k = 500')
        R4m.pstats(S(Pb, gallery='G0D', method='donor_full', k=500), S(Pb, gallery='G0D', method='zero', k=500),
                   'donor_full (j\'s whole map) - zero, pair decoders, G0_D, k = 500')
        R4m.pstats(S(Pb, gallery='G0D', method='own', k=100), S(Pb, gallery='G0D', method='donor', k=100),
                   'own - donor, pair decoders, G0_D, k = 100')
        R4m.pstats(S(Tb, gallery='G2', method='own', k=100), S(Tb, gallery='G2', method='pooled', k=100),
                   'own - pooled, target decoder, G2, k = 100')
        R4m.pstats(S(Pb, gallery='GstarD', method='own', k=500), S(Pb, gallery='GstarD', method='donor', k=500),
                   'own - donor, pair decoders, measured gallery G*_D, k = 500')
        Tbe = T[T['query'] == 'bench']
        R4m.pstats(S(Tbe, gallery='G2', method='own', k=500), S(Tbe, gallery='G2', method='pooled', k=500),
                   'own - pooled, target decoder, G2, k = 500, 80-rep benchmark')
        Tcs = A[(A.space == 'target') & (A.rule == 'csls_batch') & (A['query'] == 's4R4')]
        R4m.pstats(S(Tcs, gallery='G2', method='own', k=500), S(Tcs, gallery='G2', method='pooled', k=500),
                   'own - pooled, target decoder, G2, k = 500, batch CSLS')
        print('\n' + '=' * 100 + '\nE0b: why Round 14 rigid alignment did nothing on G2 and Round 15/16 rotation did')
        x = T[(T['query'] == 's4R4') & T.method.isin(['zero', 'e0b_meas', 'e0b_pred'])]
        print('\nG0 / G2, s4R4, cos, k = 500: top-1 % (rows = gallery x target; columns = fit)')
        x5 = x[x.k == 500].copy()
        x5['target_fit'] = x5.method.str.replace('e0b_', '')
        print(x5.groupby(['target', 'gallery', 'target_fit', 'fit']).top1.mean().groupby(['gallery', 'target_fit', 'fit'])
              .mean().unstack('fit').reindex(columns=[''] + list(FITS)).round(2).to_string())
        print('\nE0b PRIMARY (Holm over two)')
        Tg2 = T[(T['query'] == 's4R4') & (T.gallery == 'G2') & (T.k == 500)]
        meas = Tg2[Tg2.method == 'e0b_meas'].groupby('target').top1.mean()
        pred = Tg2[Tg2.method == 'e0b_pred'].groupby('target').top1.mean()
        ps = {'H1': R4m.pstats(meas, pred, 'E0b-H1 meas - pred (mean over 4 fits), G2, k = 500', primary=True),
              'H2': R4m.pstats(S(Tg2, method='e0b_meas', fit='rotcv'), S(Tg2, method='e0b_meas', fit='rigid'),
                               'E0b-H2 rotcv - rigid, both to measured responses, G2, k = 500', primary=True)}
        print('  HOLM:', holm(ps))
        print('  secondary:')
        for fit in FITS:
            R4m.pstats(S(Tg2, method='e0b_meas', fit=fit), S(Tg2, method='e0b_pred', fit=fit), f'meas - pred, fit {fit}')
        for tf in ('meas', 'pred'):
            R4m.pstats(S(Tg2, method=f'e0b_{tf}', fit='rot1'), S(Tg2, method=f'e0b_{tf}', fit='rigid'),
                       f'{tf}: rot1 - rigid (the scale term, lambda fixed at 1)')
            R4m.pstats(S(Tg2, method=f'e0b_{tf}', fit='rotcv'), S(Tg2, method=f'e0b_{tf}', fit='rot1'),
                       f'{tf}: rotcv - rot1 (CV shrinkage vs lambda 1)')
    if fb:
        Bd = pd.concat(map(pd.read_csv, fb))
        print('\n' + '=' * 100 + '\nE2: what should the gallery predict? (seed 2027)')
        for q in ('s4R4', 'bench'):
            x = Bd[(Bd['query'] == q) & Bd.rule.isin(['cos', 'pearson'])]
            print(f'\n{q}: top-1 % (A = EEG waveform scored by correlation; B = waveform through the decoder; C = '
                  f'embedding; f = clip / g1; star = measured)')
            print(x.groupby(['target', 'gallery', 'method', 'k']).top1.mean().groupby(['gallery', 'method', 'k']).mean()
                  .unstack('k').round(2).to_string())
        print('\nE2 PRIMARY (Holm over two; two-sided)')
        b4 = Bd[(Bd['query'] == 's4R4')]
        bz = b4[(b4.rule == 'cos') & (b4.method == 'zero') & (b4.k == 500)]
        aoff = b4[(b4.rule == 'pearson') & (b4.method == 'off') & (b4.k == 500)]
        ps = {'H1': R4m.pstats(S(bz, gallery='B_clip'), S(bz, gallery='C_clip'),
                               'E2-H1 B_clip - C_clip, zero labels, s4R4, cos', primary=True),
              'H2': R4m.pstats(S(bz, gallery='C_clip'), S(aoff, gallery='A_clip'),
                               'E2-H2 C_clip - A_clip_off, zero labels, s4R4', primary=True)}
        print('  HOLM:', holm(ps))
        print('  secondary:')
        br = b4[(b4.rule == 'cos') & (b4.method == 'rot') & (b4.k == 500)]
        R4m.pstats(S(br, gallery='B_clip'), S(br, gallery='C_clip'), 'B_clip - C_clip, after the k = 500 rotation')
        R4m.pstats(S(bz, gallery='B_g1'), S(bz, gallery='C_g1'), 'B_g1 - C_g1, zero labels')
        R4m.pstats(S(br, gallery='B_g1'), S(br, gallery='C_g1'), 'B_g1 - C_g1, after rotation')
        R4m.pstats(S(bz, gallery='C_g1'), S(aoff, gallery='A_g1'), 'C_g1 - A_g1_off, zero labels')
        R4m.pstats(S(bz, gallery='C_clip'), S(bz, gallery='G0'), 'C_clip - G0 (same target, Round 14 vs Round 8 ridge)')
        R4m.pstats(S(bz, gallery='G2'), S(bz, gallery='C_g1'), 'G2 - C_g1 (the spatial head)')
        R4m.pstats(S(bz, gallery='Bstar'), S(bz, gallery='Gstar'),
                   'Bstar - Gstar (decoder of the mean waveform vs mean of decoder outputs, measured)')
        R4m.pstats(S(aoff, gallery='Astar'), S(aoff, gallery='A_clip'), 'Astar - A_clip_off (waveform headroom)')
        e5f = sorted(glob.glob(os.path.join(odir('b'), 'r17b_t*_e5.csv')))
        if e5f:
            E = pd.concat(map(pd.read_csv, e5f))
            print('\n' + '=' * 100 + '\nE5: does calibration recover information WITHIN categories? (k = 500)')
            for q in ('s4R4', 'bench'):
                x = E[E['query'] == q]
                print(f'\n{q}: per-person means (rows = gallery x method x edit)')
                print(x.groupby(['target', 'gallery', 'method', 'edit'])[
                    ['top1', 'within_win', 'between_win', 'between_margin', 'cat_acc']].mean()
                    .groupby(['gallery', 'method', 'edit']).mean().round(3).to_string())

            def e(gal, meth, edit, col, q='s4R4'):
                x = E[(E.gallery == gal) & (E.method == meth) & (E.edit == edit) & (E['query'] == q)]
                return x.groupby('target')[col].mean()
            print('\nE5 PRIMARY (Holm over two)')
            ps = {'H1': R4m.pstats(e('G2', 'rot', 'none', 'within_win'), e('G2', 'zero', 'none', 'within_win'),
                                   'E5-H1 rot - zero, within-category win %, G2, no edit', primary=True),
                  'H2': R4m.pstats(e('G2', 'rot', 'none', 'between_margin') * 100,
                                   e('G2', 'zero', 'none', 'between_margin') * 100,
                                   'E5-H2 rot - zero, between-category margin (x100), G2, no edit', primary=True)}
            print('  HOLM:', holm(ps))
            print('  secondary:')
            R4m.pstats(e('G2', 'rot', 'none', 'between_win'), e('G2', 'zero', 'none', 'between_win'),
                       'rot - zero, between-category win %, G2')
            R4m.pstats(e('G2', 'rot', 'none', 'cat_acc'), e('G2', 'zero', 'none', 'cat_acc'),
                       'rot - zero, category accuracy %, G2')
            for meth in ('zero', 'rot'):
                for col in ('within_win', 'between_win', 'top1'):
                    R4m.pstats(e('G2', meth, 'shuf', col), e('G2', meth, 'cat', col),
                               f'{meth}: category-erasure excess over size-matched shuffled, {col}, G2')
            for col in ('within_win', 'between_win'):
                ex_rot = e('G2', 'rot', 'shuf', col) - e('G2', 'rot', 'cat', col)
                ex_zero = e('G2', 'zero', 'shuf', col) - e('G2', 'zero', 'cat', col)
                R4m.pstats(ex_rot, ex_zero, f'erasure excess, rot - zero, {col} (does calibration change reliance?)')
            R4m.pstats(e('G2', 'rot', 'none', 'within_win', 'bench'), e('G2', 'zero', 'none', 'within_win', 'bench'),
                       'rot - zero, within-category win %, G2, 80-rep benchmark')
            R4m.pstats(e('G0', 'rot', 'none', 'within_win'), e('G0', 'zero', 'none', 'within_win'),
                       'rot - zero, within-category win %, G0')
    pd.DataFrame(R4m.CONTRASTS).to_csv(os.path.join(odir(), 'contrasts_per_person.csv'), index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('cmd', choices=['selftest', 'check', 'a', 'b', 'report'])
    p.add_argument('--config')
    p.add_argument('--targets', type=int, nargs='+', default=TEST)
    p.add_argument('--reps_dir', default='/content/nb_reps')
    a = p.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if selftest() else 1)
    from eegalign import nb as N
    N.setup(a.config)
    N.ENV.setdefault('reps_dir', a.reps_dir)
    if a.cmd == 'check':
        sys.exit(0 if check_inputs(a.targets) else 1)
    if a.cmd == 'report':
        report()
    elif a.cmd == 'a':
        for t in a.targets:
            run_a(t)
    else:
        for t in a.targets:
            run_b(t)


if __name__ == '__main__':
    main()
