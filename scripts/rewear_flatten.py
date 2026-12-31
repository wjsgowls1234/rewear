# REWEAR 3D → 패턴: 영상에서 복원한 '옷만 있는 3D'(garment_<옷>_rest_<키>cm.obj)를 솔기선으로 잘라 평면으로 펼치기
#   템플릿에 치수를 넣는 대신 스캔한 옷의 모양을 펼쳐서 패턴 조각을 만듦
#   자르는 선 (상의): 앞·뒤 옆선(몸 앞뒤 가운데 면) · 진동(소매 달린 선, 겨드랑이→어깨) · 소매 밑선(겨드랑이→소매 끝, 소매는 한 장)
#                     앞트임이 있으면(패턴·Qwen 판단) 앞 중심선도 자름
#   펼치기: LSCM으로 시작 → ARAP(길이를 최대한 그대로)로 다듬기
#   결과: <scan>/flat/  pattern_sheet.png (조각 · 치수 · 10cm 눈금), pattern.json (조각 외곽 cm), pattern_cm.dxf, report.json (길이 오차 · 둘레 비교)
# usage: python rewear_flatten.py <scan dir> [garment slug, 예: t-shirt] [--open]
import os, sys, json, glob, argparse
import numpy as np, trimesh, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


# ---------------- 자르기 · 펼치기 ----------------
def cut(V, F, X, col, snap=0.15):
    """X[:, col]의 0 등고선을 따라 메쉬 자르기 (등고선 위에 점을 새로 넣어 삼각형을 나눔)."""
    g = X[:, col].copy(); E = trimesh.Trimesh(V, F, process=False).edges_unique
    for _ in range(2):
        ga, gb = g[E[:, 0]], g[E[:, 1]]; c = ga * gb < 0
        tp = np.where(c, ga / np.where(c, ga - gb, 1), 0.5)
        g[E[c & (tp < snap), 0]] = 0; g[E[c & (tp > 1 - snap), 1]] = 0
    X = X.copy(); X[:, col] = g
    sg = np.sign(g); V2 = list(V); X2 = list(X); cache = {}; F2 = []
    def ep(a, b):
        key = (min(a, b), max(a, b))
        if key not in cache:
            t_ = g[a] / (g[a] - g[b]); V2.append(V[a] + t_ * (V[b] - V[a])); xr = X[a] + t_ * (X[b] - X[a]); xr[col] = 0.0
            X2.append(xr); cache[key] = len(V2) - 1
        return cache[key]
    for f in F:
        s_ = sg[f]
        if not ((s_ > 0).any() and (s_ < 0).any()): F2.append(f); continue
        if (s_ == 0).sum() == 1:
            r = int(np.where(s_ == 0)[0][0]); z, p, q = f[r], f[(r + 1) % 3], f[(r + 2) % 3]
            x = ep(p, q); F2 += [[z, p, x], [z, x, q]]
        else:
            for r in range(3):
                if s_[r] != s_[(r + 1) % 3] and s_[r] != s_[(r + 2) % 3]: break
            i, j, k = f[r], f[(r + 1) % 3], f[(r + 2) % 3]
            x, y = ep(i, j), ep(i, k); F2 += [[i, x, y], [x, j, k], [x, k, y]]
    return np.array(V2), np.array(F2), np.array(X2)


def local_frames(P, T):
    e1 = P[T[:, 1]] - P[T[:, 0]]; e2 = P[T[:, 2]] - P[T[:, 0]]
    ax = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12); nn = np.cross(e1, e2); nn /= np.linalg.norm(nn, axis=1, keepdims=True) + 1e-12; ay = np.cross(nn, ax)
    Xl = np.zeros((len(T), 3, 2)); Xl[:, 1] = np.stack([(e1 * ax).sum(1), (e1 * ay).sum(1)], 1); Xl[:, 2] = np.stack([(e2 * ax).sum(1), (e2 * ay).sum(1)], 1)
    return Xl


def lscm(P, T):
    n = len(P); Xl = local_frames(P, T)
    A2 = 0.5 * np.abs(Xl[:, 1, 0] * Xl[:, 2, 1] - Xl[:, 2, 0] * Xl[:, 1, 1]); sq = np.sqrt(2 * A2) + 1e-12
    rows, cols, wr, wi = [], [], [], []
    for j in range(3):
        a, b = (j + 1) % 3, (j + 2) % 3
        w = (Xl[:, b] - Xl[:, a]); rows.append(np.arange(len(T))); cols.append(T[:, j]); wr.append(w[:, 0] / sq); wi.append(w[:, 1] / sq)
    rows, cols, wr, wi = map(np.concatenate, (rows, cols, wr, wi))
    Mr = sp.coo_matrix((wr, (rows, cols)), shape=(len(T), n)).tocsc(); Mi = sp.coo_matrix((wi, (rows, cols)), shape=(len(T), n)).tocsc()
    A = sp.bmat([[Mr, -Mi], [Mi, Mr]]).tocsc()
    d = np.linalg.norm(P - P.mean(0), axis=1); p0 = int(np.argmax(d)); p1 = int(np.argmax(np.linalg.norm(P - P[p0], axis=1)))
    fixed = np.array([p0, p1, p0 + n, p1 + n]); vals = np.array([0.0, np.linalg.norm(P[p1] - P[p0]), 0.0, 0.0])
    free = np.setdiff1d(np.arange(2 * n), fixed)
    rhs = -A[:, fixed] @ vals; Af = A[:, free]
    sol = spla.spsolve((Af.T @ Af).tocsc(), Af.T @ rhs)
    U = np.zeros(2 * n); U[free] = sol; U[fixed] = vals
    return np.stack([U[:n], U[n:]], 1)


def signed_area(U, T):
    tr = U[T]; return 0.5 * np.cross(tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0])


def arap(P, T, U, iters=150):
    n = len(P); Xl = local_frames(P, T); cotw = []
    for k in range(3):
        i, j, o = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        a, b = P[i] - P[o], P[j] - P[o]; cotw.append(0.5 * (a * b).sum(1) / (np.linalg.norm(np.cross(a, b), axis=1) + 1e-12))
    cotw = [np.clip(c, 1e-4, 1e4) for c in cotw]
    I = np.concatenate([T[:, k] for k in range(3)] + [T[:, (k + 1) % 3] for k in range(3)])
    J = np.concatenate([T[:, (k + 1) % 3] for k in range(3)] + [T[:, k] for k in range(3)])
    W = np.concatenate(cotw + cotw)
    Lw = sp.coo_matrix((W, (I, J)), shape=(n, n)).tocsr(); L = (sp.diags(np.asarray(Lw.sum(1)).ravel()) - Lw).tolil()
    L.rows[0] = [0]; L.data[0] = [1.0]; solve = spla.factorized(L.tocsc())
    for _ in range(iters):
        Sm = np.zeros((len(T), 2, 2))
        for k in range(3):
            i, j = k, (k + 1) % 3
            Sm += cotw[k][:, None, None] * np.einsum('ni,nj->nij', Xl[:, i] - Xl[:, j], U[T[:, i]] - U[T[:, j]])
        Uu, _, Vt = np.linalg.svd(Sm); R = np.einsum('nij,njk->nki', Uu, Vt)
        bad = np.linalg.det(R) < 0; Vt[bad, 1] *= -1; R = np.einsum('nij,njk->nki', Uu, Vt)
        b = np.zeros((n, 2))
        for k in range(3):
            i, j = T[:, k], T[:, (k + 1) % 3]
            r = cotw[k][:, None] * np.einsum('nij,nj->ni', R, Xl[:, (k + 1) % 3] - Xl[:, k])
            np.add.at(b, j, r); np.add.at(b, i, -r)
        b[0] = U[0]; U = np.stack([solve(b[:, 0]), solve(b[:, 1])], 1)
    return U


def boundary_loops(T, n):
    tm = trimesh.Trimesh(np.zeros((n, 3)), T, process=False)
    e = tm.edges[trimesh.grouping.group_rows(tm.edges_sorted, require_count=1)]
    nxt = {a: b for a, b in e}; loops, seen = [], set()
    for st in nxt:
        if st in seen: continue
        lp = [st]; seen.add(st); c = nxt[st]
        while c != st and c not in seen and c in nxt: lp.append(c); seen.add(c); c = nxt[c]
        loops.append(np.array(lp))
    return sorted(loops, key=len, reverse=True)


# ---------------- 옷 3D → 솔기 자르기 ----------------
def slices(V, lo, hi, step=1.0):
    ys = np.arange(lo, hi, step); out = []
    for y in ys:
        s = V[np.abs(V[:, 1] - y) < step * 0.75]
        out.append((y, s))
    return out


def analyse(V):
    """A자 자세의 상의: 겨드랑이 높이 · 몸통 가운데(x) · 좌우 몸통 반폭 · 앞뒤 가운데 면(z)."""
    y0, y1 = V[:, 1].min(), V[:, 1].max(); H = y1 - y0
    S = slices(V, y0 + 0.5, y1, 1.0)
    ext = np.array([(y, s[:, 0].min(), s[:, 0].max()) if len(s) else (y, np.nan, np.nan) for y, s in S])
    low = ext[ext[:, 0] < y0 + 0.3 * H]; w0 = np.nanmedian(low[:, 2] - low[:, 1]); cx = np.nanmedian((low[:, 1] + low[:, 2]) / 2)
    ua = y1
    for y, a, b in ext:
        if y > y0 + 0.2 * H and (b - a) > w0 * 1.15: ua = y; break
    below = ext[(ext[:, 0] < ua - 1) & (ext[:, 0] > ua - 8)]
    aL = cx - np.nanmedian(below[:, 1]); aR = np.nanmedian(below[:, 2]) - cx
    return dict(y0=y0, y1=y1, ua=float(ua), cx=float(cx), aL=float(aL), aR=float(aR), w0=float(w0))


def mesh_loops(V, F):
    tm = trimesh.Trimesh(V, F, process=False); b = trimesh.grouping.group_rows(tm.edges_sorted, require_count=1)
    import networkx as nx
    G = nx.Graph(); G.add_edges_from(tm.edges_sorted[b]); return [np.array(list(c)) for c in nx.connected_components(G)]


def classify_loops(V, F, A):
    """열린 둘레 → 진짜 입구(목둘레 · 밑단 · 소매 끝)와 영상에서 못 봐서 생긴 구멍."""
    H = A['y1'] - A['y0']; aw = (A['aL'] + A['aR']) / 2; L = mesh_loops(V, F); keep, holes = {}, []
    info = [(l, V[l].mean(0), len(l)) for l in L]
    hem = [t for t in info if t[1][1] < A['y0'] + 0.2 * H]
    if hem: keep['밑단'] = max(hem, key=lambda t: t[2])[0]
    neck = [t for t in info if t[1][1] > A['y1'] - 0.3 * H and abs(t[1][0] - A['cx']) < 0.6 * aw]
    if neck: keep['목둘레'] = max(neck, key=lambda t: t[2])[0]
    for side, sg in (('오른', 1), ('왼', -1)):
        c = [t for t in info if sg * (t[1][0] - A['cx']) > aw + 3]
        if c: keep[f'{side} 소매 끝'] = max(c, key=lambda t: sg * (t[1][0] - A['cx']))[0]
    holes = [l for l in L if not any(np.array_equal(l, v) for v in keep.values())]
    return keep, holes


def fill_holes(V, F, holes):
    """구멍을 둘레 순서대로 이어 가운데 점으로 부채꼴 삼각형 채우기 (뒤의 다듬기에서 펴짐)."""
    tm = trimesh.Trimesh(V, F, process=False)
    e = tm.edges[trimesh.grouping.group_rows(tm.edges_sorted, require_count=1)]; nxt = {a: b for a, b in e}
    V = list(V); F = list(F); n = 0
    for h in holes:
        hs = set(h.tolist()); st = h[0]; lp = [st]; c = nxt.get(st)
        while c is not None and c != st and c in hs and len(lp) <= len(h): lp.append(c); c = nxt.get(c)
        if len(lp) < 3: continue
        ci = len(V); V.append(np.mean([V[i] for i in lp], 0))
        for a, b in zip(lp, lp[1:] + lp[:1]): F.append([b, a, ci])        # 둘레 방향 반대로 = 바깥 면과 같은 방향
        n += 1
    return np.array(V), np.array(F), n


def symmetrize(V, F, cx):
    """왼쪽·오른쪽 평균: 각 점과 '반대쪽 거울 위치에서 가장 가까운 표면 점'을 반씩 섞기"""
    tm = trimesh.Trimesh(V, F, process=False)
    M = V.copy(); M[:, 0] = 2 * cx - M[:, 0]
    q, _, _ = trimesh.proximity.closest_point(tm, M)
    q[:, 0] = 2 * cx - q[:, 0]
    return 0.5 * (V + q)


def clean_mesh(V, F, A, max_edge=1.2):
    keep, holes = classify_loops(V, F, A)
    V, F, nh = fill_holes(V, F, holes)
    V, F = trimesh.remesh.subdivide_to_size(V, F, max_edge=max_edge)
    tm = trimesh.Trimesh(V, F, process=True); tm.remove_unreferenced_vertices()
    trimesh.smoothing.filter_taubin(tm, lamb=0.5, nu=-0.53, iterations=12)
    V, F = np.asarray(tm.vertices), np.asarray(tm.faces)
    V = symmetrize(V, F, A['cx'])
    tm = trimesh.Trimesh(V, F, process=False); trimesh.smoothing.filter_taubin(tm, lamb=0.5, nu=-0.53, iterations=6)
    return np.asarray(tm.vertices), np.asarray(tm.faces), dict(openings=sorted(keep), holes_filled=nh, vertices=len(V))


def plan_fields(V, A, front_open=False, tilt=2.5):
    """자를 선 = 각 스칼라 장의 0 등고선. 양수 = 소매(오른쪽/왼쪽) · 앞판."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    t = np.clip((y - A['ua']) / max(A['y1'] - A['ua'], 1e-6), 0, 1)
    gR = (x - A['cx']) - (A['aR'] + 0.6 + tilt * t)                       # 진동: 겨드랑이에서 어깨로 조금 바깥으로
    gL = (A['cx'] - x) - (A['aL'] + 0.6 + tilt * t)
    torso = (np.abs(x - A['cx']) < min(A['aL'], A['aR']))
    yb = np.linspace(A['y0'], A['y1'], 31); yc = (yb[:-1] + yb[1:]) / 2; zc = []
    for a, b in zip(yb[:-1], yb[1:]):
        s = z[torso & (y >= a) & (y < b)]; zc.append((s.max() + s.min()) / 2 if len(s) > 3 else np.nan)
    zc = np.array(zc); ok = ~np.isnan(zc)
    gF = z - np.interp(y, yc[ok], zc[ok])                                 # 앞(+) / 뒤(-) — 옆선
    # 어깨선: 겨드랑이 위에서는 x 구간마다 가장 높은 점(어깨 마루)의 z를 기준으로 → 어깨 솔기가 어깨 꼭대기를 지남
    top = y > A['ua']
    if top.sum() > 20:
        xb = np.linspace(x[top].min(), x[top].max(), 25); xc_ = (xb[:-1] + xb[1:]) / 2; zr = []
        for a_, b_ in zip(xb[:-1], xb[1:]):
            m_ = top & (x >= a_) & (x < b_); zr.append(z[m_][np.argmax(y[m_])] if m_.sum() > 2 else np.nan)
        zr = np.array(zr); okr = ~np.isnan(zr)
        if okr.sum() > 3:
            w = np.clip((y - A['ua']) / 6.0, 0, 1)
            gF = (1 - w) * gF + w * (z - np.interp(x, xc_[okr], zr[okr]))
    gC = x - A['cx']                                                       # 앞 중심 (앞트임일 때만)
    gS = np.full(len(V), 50.0)                                             # 소매 자체의 앞(+)/뒤(-): 소매 점들의 x 구간별 가운데 z (소매 밑선을 찾을 때만)
    for g_ in (gR, gL):
        m = g_ > 0
        if m.sum() < 10: continue
        xb = np.linspace(x[m].min(), x[m].max(), 9); xc = (xb[:-1] + xb[1:]) / 2
        zc2 = np.array([(z[m & (x >= a) & (x < b)].max() + z[m & (x >= a) & (x < b)].min()) / 2 if (m & (x >= a) & (x < b)).sum() > 3 else np.nan for a, b in zip(xb[:-1], xb[1:])]); ok2 = ~np.isnan(zc2)
        gS[m] = z[m] - np.interp(x[m], xc[ok2], zc2[ok2])
    return np.c_[gR, gL, gF, gC, gS]


def segment(V, F, A, front_open=False):
    X = plan_fields(V, A, front_open)
    for col in (0, 1, 2, 4) + ((3,) if front_open else ()):
        V, F, X = cut(V, F, X, col)
    fc = X[F].mean(1)
    sl_R, sl_L = fc[:, 0] > 0, fc[:, 1] > 0; torso = ~sl_R & ~sl_L
    P = {'앞판': torso & (fc[:, 2] > 0), '뒷판': torso & (fc[:, 2] < 0), '오른 소매': sl_R, '왼 소매': sl_L}
    if front_open:
        P['앞판 오른쪽'] = P['앞판'] & (fc[:, 3] > 0); P['앞판 왼쪽'] = P['앞판'] & (fc[:, 3] <= 0); del P['앞판']
    return V, F, X, P


def extract(V, F, X, sel):
    fid = np.where(sel)[0]
    if not len(fid): return None
    used = np.unique(F[fid]); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    P, T, Xp = V[used].copy(), remap[F[fid]], X[used].copy()
    parts = trimesh.Trimesh(P, T, process=False).split(only_watertight=False)
    big = max(parts, key=lambda p: len(p.faces)); idx = cKDTree(P).query(big.vertices)[1]
    return P[idx], np.asarray(big.faces), Xp[idx]


def unzip_sleeve(P, T, Xp, eps=1e-9):
    """소매(통)는 밑선(겨드랑이→소매 끝)만 열어 한 장으로: 앞뒤 경계(0 등고선) 중 소매 축보다 아래쪽 점을 둘로 나눔"""
    z0 = np.where(np.abs(Xp[:, 4]) < eps)[0]
    if len(z0) < 3: return P, T, Xp
    # 소매 축 높이: 소매 점들의 x 구간별 평균 y
    xb = np.linspace(P[:, 0].min(), P[:, 0].max(), 12); xc = (xb[:-1] + xb[1:]) / 2
    ym = np.array([P[(P[:, 0] >= a) & (P[:, 0] < b), 1].mean() if ((P[:, 0] >= a) & (P[:, 0] < b)).any() else np.nan for a, b in zip(xb[:-1], xb[1:])]); ok = ~np.isnan(ym)
    axis_y = np.interp(P[:, 0], xc[ok], ym[ok])
    seam = set(z0[P[z0, 1] < axis_y[z0]].tolist())
    if len(seam) < 2: return P, T, Xp
    front = Xp[T, 4].mean(1) > 0; dup = {}; P2 = list(P); T2 = T.copy(); X2 = list(Xp)
    for fi in np.where(front)[0]:
        for k in range(3):
            a = T[fi, k]
            if a in seam:
                if a not in dup: dup[a] = len(P2); P2.append(P[a]); X2.append(Xp[a])
                T2[fi, k] = dup[a]
    return np.array(P2), T2, np.array(X2)


def procrustes_to(U, ref):
    """펼친 조각을 3D에서 본 모양(정면 투영)과 같은 방향으로 회전 (위가 위, 옷 오른쪽이 오른쪽)."""
    a, b = U - U.mean(0), ref - ref.mean(0)
    for flip in (False, True):
        aa = a * [-1, 1] if flip else a
        M = aa.T @ b; u, _, vt = np.linalg.svd(M); R = u @ vt
        if np.linalg.det(R) > 0: break
    return aa @ R + ref.mean(0)


def smooth_outline(U, outer, fixed_mask, iters=30):
    """조각 외곽을 매끄럽게 (솔기가 만나는 모서리 점은 고정)."""
    Q = U[outer].copy(); fx = fixed_mask[outer]
    for _ in range(iters):
        Qn = 0.5 * Q + 0.25 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0)); Q[~fx] = Qn[~fx]
    U = U.copy(); U[outer] = Q; return U


def flatten_piece(P, T):
    U = lscm(P, T)
    if signed_area(U, T).sum() < 0: U[:, 0] *= -1
    U = arap(P, T, U)
    if signed_area(U, T).sum() < 0: U[:, 0] *= -1
    tm = trimesh.Trimesh(P, T, process=False); E = tm.edges_unique
    er = (np.linalg.norm(U[E[:, 0]] - U[E[:, 1]], axis=1) / (np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) + 1e-9) - 1) * 100
    ar = (signed_area(U, T) / (tm.area_faces + 1e-12) - 1) * 100
    return U, er, ar


def run(scan, g, front_open=None):
    objs = sorted(glob.glob(os.path.join(scan, f'garment_{g}_rest_*cm.obj')))
    if not objs: raise SystemExit(f'옷 3D 없음: {scan}/garment_{g}_rest_*cm.obj')
    m = trimesh.load(objs[0], process=False); V0, F0 = np.asarray(m.vertices, float), np.asarray(m.faces)
    if front_open is None:                                               # 앞트임: 영상에서 추정한 패턴(vgc)이나 Qwen 판단에서
        front_open = False
        for p in (os.path.join(scan, 'pattern', 'gcqwen.json'), os.path.join(scan, 'pattern', 'vlm.json')):
            try:
                d = json.load(open(p, encoding='utf-8'))
                sh = ((d.get('modes') or {}).get(d.get('use')) or {}).get('shape') or {}
                a = d.get('attributes') or {}
                if sh.get('open') or str(a.get('opening', 'none')) not in ('none', '', 'None'): front_open = True
            except (OSError, ValueError): pass
    A = analyse(V0)
    V0, F0, cinfo = clean_mesh(V0, F0, A); print('3D 다듬기:', cinfo, flush=True)
    A = analyse(V0)
    V, F, X, panels = segment(V0, F0, A, front_open)
    out = os.path.join(scan, 'flat'); os.makedirs(out, exist_ok=True)
    pieces, report = {}, dict(source=os.path.basename(objs[0]), garment=g, front_open=front_open, analysis=A, clean=cinfo, pieces={})
    for name, sel in panels.items():
        ex = extract(V, F, X, sel)
        if ex is None or len(ex[1]) < 30: continue
        P, T, Xp = ex
        if '소매' in name:
            P, T, Xp = unzip_sleeve(P, T, Xp)
            parts = trimesh.Trimesh(P, T, process=False).split(only_watertight=False); big = max(parts, key=lambda q: len(q.faces))
            if len(big.faces) < len(T):                                        # 밑선이 끝까지 갈라 두 쪽이 되면 큰 쪽만 (드묾)
                keep_f = np.zeros(len(T), bool); fc_ = P[T].mean(1); keep_f[cKDTree(fc_).query(big.triangles_center)[1]] = True
                used = np.unique(T[keep_f]); rm = -np.ones(len(P), int); rm[used] = np.arange(len(used)); P, T, Xp = P[used], rm[T[keep_f]], Xp[used]
            used = np.unique(T); rm = -np.ones(len(P), int); rm[used] = np.arange(len(used)); P, T, Xp = P[used], rm[T], Xp[used]
        U, er, ar = flatten_piece(P, T)
        ref = P[:, [0, 1]] * ([-1, 1] if name == '뒷판' else [1, 1])          # 뒷판은 뒤에서 본 모양으로
        U = procrustes_to(U, ref)
        loops = boundary_loops(T, len(P)); outer = loops[0]
        # 외곽 점 이름: 진동(소매선) · 옆선/어깨선 · 앞 중심 · 원래 입구(목둘레·밑단·소매 끝)
        Xo = Xp
        lab = np.where(np.abs(Xo[:, 0]) < 1e-6, 1, 0) + np.where(np.abs(Xo[:, 1]) < 1e-6, 1, 0)
        lab = np.where(lab > 0, 'armhole', np.where(np.abs(Xo[:, 2]) < 1e-6, 'side', np.where(np.abs(Xo[:, 3]) < 1e-6, 'cf', 'edge')))
        lo = lab[outer]; corner = np.zeros(len(P), bool); corner[outer[lo != np.roll(lo, 1)]] = True; corner[outer[lo != np.roll(lo, -1)]] = True
        U = smooth_outline(U, outer, corner)
        seams = {}
        for k2 in ('armhole', 'side', 'cf', 'edge'):
            idx = np.where(lo == k2)[0]
            if len(idx): seams[k2] = round(float(sum(np.linalg.norm(U[outer[i]] - U[outer[(i + 1) % len(outer)]]) for i in idx if lo[(i + 1) % len(outer)] == k2)), 1)
        L3 = float(np.linalg.norm(np.diff(P[np.r_[outer, outer[:1]]], axis=0), axis=1).sum()); L2 = float(np.linalg.norm(np.diff(U[np.r_[outer, outer[:1]]], axis=0), axis=1).sum())
        bb = U[outer].max(0) - U[outer].min(0)
        pieces[name] = dict(U=U, T=T, outer=outer, holes=loops[1:], lab=lo)
        report['pieces'][name] = dict(faces=int(len(T)), width_cm=round(float(bb[0]), 1), height_cm=round(float(bb[1]), 1), outline_3d_cm=round(L3, 1), outline_flat_cm=round(L2, 1),
                                      edge_err_mean_pct=round(float(np.abs(er).mean()), 2), edge_err_p95_pct=round(float(np.percentile(np.abs(er), 95)), 2),
                                      area_err_pct=round(float((signed_area(U, T).sum() / trimesh.Trimesh(P, T, process=False).area - 1) * 100), 2), holes=len(loops) - 1, seams_cm=seams)
        print(f"{name}: {bb[0]:.1f} x {bb[1]:.1f} cm · 외곽 3D {L3:.1f} / 평면 {L2:.1f} cm · 길이 오차 평균 {np.abs(er).mean():.1f}% (95% {np.percentile(np.abs(er), 95):.1f}%) · 구멍 {len(loops) - 1}", flush=True)
    sl = [k for k in ('오른 소매', '왼 소매') if k in pieces]                 # 3D를 좌우 대칭으로 다듬었으니 소매는 더 잘 펴진 쪽을 거울로 두 장
    if len(sl) == 2:
        good, bad = sorted(sl, key=lambda k: report['pieces'][k]['edge_err_mean_pct'])
        if report['pieces'][bad]['edge_err_mean_pct'] > 1.5 * report['pieces'][good]['edge_err_mean_pct'] + 0.5:
            v = pieces[good]; U = v['U'].copy(); U[:, 0] = -U[:, 0]; T = v['T'][:, ::-1].copy()
            pieces[bad] = dict(v, U=U, T=T, outer=v['outer'][::-1].copy(), lab=v['lab'][::-1].copy())
            report['pieces'][bad] = dict(report['pieces'][good], mirrored_from=good); print(f'{bad}: {good}를 좌우 반전해 사용', flush=True)
    sm = lambda k, s: report['pieces'].get(k, {}).get('seams_cm', {}).get(s, 0)
    fr = [k for k in report['pieces'] if k.startswith('앞판')]
    report['seam_check'] = dict(armhole_body=round(sum(sm(k, 'armhole') for k in fr + ['뒷판']) / 2, 1), sleeve_cap=round((sm('오른 소매', 'armhole') + sm('왼 소매', 'armhole')) / 2, 1),
                                side_front=round(sum(sm(k, 'side') for k in fr), 1), side_back=round(sm('뒷판', 'side'), 1))
    print('솔기 길이 맞춤 (진동 몸판 한쪽 · 소매산 / 옆선·어깨선 앞 · 뒤):', report['seam_check'], flush=True)
    # 둘레 비교: 겨드랑이 아래 3cm · 밑단 위 2cm에서 3D 단면 길이 vs 앞판+뒷판 펼친 폭
    tm0 = trimesh.Trimesh(V0, F0, process=False)
    for lab, y in (('가슴(겨드랑이 아래 3cm)', A['ua'] - 3), ('밑단 위 2cm', A['y0'] + 2)):
        sec = tm0.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
        report.setdefault('girth', {})[lab] = round(float(sec.length), 1) if sec is not None else None
    json.dump(report, open(os.path.join(out, 'report.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    json.dump({k: dict(outline=np.round(v['U'][v['outer']], 2).tolist(), holes=[np.round(v['U'][h], 2).tolist() for h in v['holes'] if len(h) > 5]) for k, v in pieces.items()},
              open(os.path.join(out, 'pattern.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    draw(pieces, report, os.path.join(out, 'pattern_sheet.png'))
    try:
        import ezdxf
        doc = ezdxf.new(); doc.units = ezdxf.units.CM; msp = doc.modelspace(); ox = 0.0
        for k, v in pieces.items():
            Uo = v['U'] - v['U'][v['outer']].min(0) + [ox, 0]; ox += float(np.ptp(v['U'][v['outer'], 0])) + 8
            msp.add_lwpolyline([tuple(p) for p in Uo[v['outer']]], close=True, dxfattribs={'layer': f'{k}_SEW'})
        doc.saveas(os.path.join(out, 'pattern_cm.dxf'))
    except Exception as ex: print('DXF 건너뜀:', ex)
    print('FLAT_DONE', out, flush=True)
    return report


def draw(pieces, report, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ('NanumGothic', 'Noto Sans CJK KR', 'Malgun Gothic', 'AppleGothic'):
        if any(f in x.name for x in font_manager.fontManager.ttflist): plt.rcParams['font.family'] = f; break
    plt.rcParams['axes.unicode_minus'] = False
    order = [k for k in ('오른 소매', '앞판', '앞판 오른쪽', '앞판 왼쪽', '뒷판', '왼 소매') if k in pieces]
    fig, ax = plt.subplots(figsize=(4 + 3.2 * len(order), 7)); ox = 0.0
    for k in order:
        v = pieces[k]; U = v['U'] - v['U'][v['outer']].min(0) + [ox, 0]; ox += float(np.ptp(v['U'][v['outer'], 0])) + 6
        ax.tripcolor(U[:, 0], U[:, 1], v['T'], facecolors=np.zeros(len(v['T'])), cmap='Greys', alpha=0.08, edgecolors='none')
        ol = U[np.r_[v['outer'], v['outer'][:1]]]; ax.plot(*ol.T, 'k', lw=1.4)
        r = report['pieces'][k]; c = U[v['outer']].mean(0)
        ax.text(*c, f"{k}\n{r['width_cm']} × {r['height_cm']} cm\n길이 오차 {r['edge_err_mean_pct']}%", ha='center', va='center', fontsize=9)
    ax.plot([0, 10], [-3, -3], 'r', lw=2); ax.text(0, -2.2, '10cm', color='r', fontsize=8)
    gi = report.get('girth', {}); A = report['analysis']
    ax.set_title(f"스캔한 옷 3D를 펼친 패턴 ({report['garment']}{' · 앞트임' if report['front_open'] else ''}) · 3D 둘레: " + ' · '.join(f'{a} {b}cm' for a, b in gi.items()), fontsize=10)
    ax.set_aspect('equal'); ax.grid(True, lw=0.3, alpha=0.5); ax.set_xlabel('cm'); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('scan'); ap.add_argument('garment', nargs='?'); ap.add_argument('--open', action='store_true'); a = ap.parse_args()
    g = a.garment
    if not g:
        c = sorted(glob.glob(os.path.join(a.scan, 'garment_*_rest_*cm.obj'))); c = [os.path.basename(x)[8:].rsplit('_rest_', 1)[0] for x in c]
        g = next((x for x in c if x not in ('pants', 'skirt')), c[0] if c else None)
    run(a.scan, g, True if a.open else None)
