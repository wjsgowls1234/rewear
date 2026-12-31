# REWEAR 겉면 메쉬에서 솔기 자리 찾기 + 매끄러운 선으로 자르기
#   솔기 자리 = 메쉬 모양만으로 결정 (가우시안 이름표는 경계가 고르지 않음)
#     상의: 앞에서 본 그림에서 몸통과 팔 사이 틈이 끝나는 높이 = 겨드랑이 → 그 위는 세로선(드롭 숄더)으로 소매/몸판
#           가운데 폭이 확 줄어드는 높이 = 목 → 그 위 가운데 = 후드 (가운데 세로선으로 왼/오른쪽)
#           소매 끝에서 소매단 높이(잰 치수)만큼 = 소매단 · 밑단 밴드 2cm 이상이면 밑단
#     하의: 두 다리 사이 틈이 끝나는 높이 = 밑위 · 가운데 세로선 = 앞/뒤 중심 솔기 · 맨 위 띠 = 허리밴드
#     앞/뒤(옆선): 앞에서 본 칸마다 (가장 앞 + 가장 뒤)/2 깊이 → 메쉬 위에서 20번 부드럽게
#   자르기: 각 솔기를 '값이 0인 등고선'으로 만들고, 그 선을 따라 삼각형 가운데를 자름 → 조각 테두리가 반듯함
import numpy as np, trimesh, scipy.sparse as sp


def _runs(row):
    r, s = [], None
    for i, v in enumerate(row):
        if v and s is None: s = i
        if not v and s is not None: r.append((s, i - 1)); s = None
    if s is not None: r.append((s, len(row) - 1))
    return r


def _grid(P, cell):
    x0, y0 = P[:, 0].min(), P[:, 1].min()
    ix = ((P[:, 0] - x0) / cell).astype(int); iy = ((P[:, 1] - y0) / cell).astype(int)
    G = np.zeros((iy.max() + 1, ix.max() + 1), bool); G[iy, ix] = True
    return G, x0, y0


def _fill_rows(G, k=1):
    # 작은 구멍(1~2칸) 메우기: 앞에서 본 그림의 빈틈이 겨드랑이 틈으로 오해되지 않게
    H = G.copy()
    for i in range(G.shape[0]):
        rr = _runs(G[i])
        for (a, b), (c, d) in zip(rr[:-1], rr[1:]):
            if c - b - 1 <= k: H[i, b + 1:c] = True
    return H


def vadj(F, n):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e) * 2), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); A.data[:] = 1
    return sp.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A


def smooth(f, A, it):
    for _ in range(it): f = 0.5 * f + 0.5 * (A @ f)
    return f


def fb_field(V, F, cell=2.0, it=20):
    # 앞(+)/뒤(-): 앞에서 본 칸마다 가운데 깊이와의 차이 → 메쉬 위에서 부드럽게
    ix = np.floor(V[:, 0] / cell).astype(int); iy = np.floor(V[:, 1] / cell).astype(int)
    key = ix * 100003 + iy; uq, inv = np.unique(key, return_inverse=True)
    zmax = np.full(len(uq), -1e9); zmin = np.full(len(uq), 1e9)
    np.maximum.at(zmax, inv, V[:, 2]); np.minimum.at(zmin, inv, V[:, 2])
    one = (zmax - zmin) < 0.8 * cell                                              # 한 겹뿐인 칸(옆 윤곽): 이웃 칸 평균
    mid = (zmax + zmin) / 2; zc = np.where(one, np.nan, mid)[inv]
    A = vadj(F, len(V)); known = ~np.isnan(zc); z = np.where(known, zc, np.nanmedian(zc) if known.any() else 0)
    for _ in range(60):                                                           # 모르는 칸은 아는 칸에서 번지게
        z2 = A @ z; z = np.where(known, zc, z2)
    return smooth(V[:, 2] - z, A, it)


def landmarks_top(V, MS, log=print, cell=1.0):
    G, x0, y0 = _grid(V, cell); G = _fill_rows(G, 1); H = G.shape[0]
    xs = lambda j: x0 + (j + 0.5) * cell; ys = lambda i: y0 + (i + 0.5) * cell
    cxs = []
    for i in range(int(H * 0.3), int(H * 0.7)):
        rr = _runs(G[i])
        if rr: a, b = max(rr, key=lambda t: t[1] - t[0]); cxs.append((a + b) / 2)
    cj = int(round(np.median(cxs))) if cxs else G.shape[1] // 2
    tor = {}; gapR, gapL = [], []
    for i in range(H):
        rr = _runs(G[i]); hit = [t for t in rr if t[0] - 1 <= cj <= t[1] + 1]
        if not hit: continue
        a, b = hit[0]; tor[i] = (a, b)
        if any(t[0] > b + 1 and t[1] - t[0] >= 2 for t in rr): gapR.append(i)
        if any(t[1] < a - 1 and t[1] - t[0] >= 2 for t in rr): gapL.append(i)
    rows = sorted(tor); ybi = rows[0]
    def underarm(g):
        g = sorted(i for i in g if i >= ybi)
        if not g: return None
        top = g[0]
        for i in g[1:]:
            if i - top <= 3: top = i
            else: break
        return top
    uR, uL = underarm(gapR), underarm(gapL)
    w_med = np.median([tor[i][1] - tor[i][0] for i in rows])
    if uR is None or uL is None:                                                  # 소매가 몸판 옆에 붙어 틈이 안 보이면(반팔 티 · 팔 벌린 자세) 폭이 확 넓어지는 줄 = 겨드랑이
        lo = [i for i in rows if ys(i) < ys(ybi) + 0.45 * (ys(rows[-1]) - ys(ybi))]
        w0 = np.median([tor[i][1] - tor[i][0] for i in lo]) if lo else w_med
        for i in rows:
            if i in lo[:3]: continue
            if tor[i][1] - tor[i][0] > 1.18 * w0:
                if uR is None: uR = max(ybi, i - 1)
                if uL is None: uL = max(ybi, i - 1)
                log(f'  겨드랑이: 틈 대신 폭이 넓어지는 높이로 (밑단 위 {ys(i) - ys(ybi):.0f}cm · 아래 몸판 폭 {w0 * cell:.0f}cm)'); break
    def edge(u, side):
        if u is None: return cj + side * 0.35 * w_med, ys(int(H * 0.6))
        js = [tor[i][1] if side > 0 else tor[i][0] for i in range(max(ybi, u - 5), u + 1) if i in tor]
        return float(np.median(js)) + side * 0.5, ys(u)
    eR, yuR = edge(uR, 1); eL, yuL = edge(uL, -1)
    xR, xL = xs(eR), xs(eL); cx = xs(cj)
    up = [i for i in rows if ys(i) > max(yuR, yuL) + 3]
    wmax = max([tor[i][1] - tor[i][0] for i in up], default=0); neck = None
    for i in up:
        if tor[i][1] - tor[i][0] < 0.6 * wmax: neck = i; break
    hood_on = bool((MS.get('hood') or {}).get('present', False)) and neck is not None
    L = dict(cx=cx, xR=xR, xL=xL, yuR=yuR, yuL=yuL, ybot=ys(ybi) - cell / 2, ytop=V[:, 1].max(), hood=hood_on, found_underarm=uR is not None and uL is not None)
    if neck is not None:
        L['yn'] = ys(neck); hw = [tor[i][1] - tor[i][0] for i in up if neck <= i <= neck + 6]   # 후드 밑동(목 바로 위)이 가장 넓음
        L['hw'] = (max(hw) if hw else tor[neck][1] - tor[neck][0]) * cell / 2 + 1.0
    log(f"  솔기 자리: 겨드랑이 밑단 위 {L['yuL'] - L['ybot']:.0f} / {L['yuR'] - L['ybot']:.0f}cm · 몸판 폭 {xR - xL:.0f}cm"
        + (f" · 목 밑단 위 {L['yn'] - L['ybot']:.0f}cm · 후드 폭 {2 * L['hw']:.0f}cm" if hood_on else '') + ('' if L['found_underarm'] else ' (겨드랑이 틈을 못 찾아 추정)'))
    return L


def landmarks_bottom(V, MS, log=print, cell=1.0):
    G, x0, y0 = _grid(V, cell); G = _fill_rows(G, 1); H = G.shape[0]
    xs = lambda j: x0 + (j + 0.5) * cell; ys = lambda i: y0 + (i + 0.5) * cell
    two = [i for i in range(H) if len([t for t in _runs(G[i]) if t[1] - t[0] >= 3]) >= 2]
    L = dict(ytop=V[:, 1].max(), ybot=V[:, 1].min())
    if two:
        top = two[0]
        for i in two[1:]:
            if i - top <= 3: top = i
            else: break
        rr = sorted(sorted([t for t in _runs(G[top]) if t[1] - t[0] >= 3], key=lambda t: t[1] - t[0])[-2:])
        L['yc'] = ys(top); L['gx'] = xs((rr[0][1] + rr[1][0]) / 2)
    else:
        L['yc'] = np.percentile(V[:, 1], 60); L['gx'] = float(np.median(V[:, 0])); log('  두 다리 사이 틈 없음: 가운데 세로선 사용')
    log(f"  솔기 자리: 밑위 = 허리에서 {L['ytop'] - L['yc']:.0f}cm 아래 · 가운데선 x {L['gx']:.1f}")
    return L


def cut(V, F, X, col, snap=0.15):
    # X[:, col] = 0 인 등고선을 따라 삼각형 자르기 (새 점은 선 위에, 0으로 맞춤)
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


def _hull_perim(Q):
    from scipy.spatial import ConvexHull
    if len(Q) < 8: return 0.0
    try: return float(ConvexHull(Q).area)
    except Exception: return 0.0


def hem_band_3d(V, body, ybot, log=print):
    """밑단 시보리를 3D 둘레로 — 몸판 아래 끝(1~3cm 위) 둘레가 그 위(6~14cm)보다 6% 넘게 좁으면 그 좁은 띠(2~10cm)가 시보리
       (바지 속에 넣어 입어 뭉친 밑단은 오히려 넓어져서 시보리에서 제외) · 단면 점이 적은 맨 끝 줄도 제외"""
    ys = np.arange(ybot + 1.0, ybot + 20, 1.0); g = np.zeros(len(ys)); cnt = np.zeros(len(ys), int)
    for i, y in enumerate(ys):
        k = body & (np.abs(V[:, 1] - y) < 0.6); cnt[i] = k.sum(); g[i] = _hull_perim(V[k][:, [0, 2]]) if cnt[i] >= 20 else 0.0
    up = g[8:16]
    if (up > 0).sum() < 4: return 0.0, None
    gm = float(np.median(up[up > 0]))
    ok = (g >= 0.6 * gm) & (g < 0.94 * gm)                                      # 시보리 줄: 위보다 6~40% 좁음 (너덜한 맨 끝 조각은 0.6 아래라 제외)
    i0 = next((i for i in range(len(g)) if g[i] >= 0.6 * gm), None)            # 아래에서 처음 제대로 된 단면
    if i0 is None: return 0.0, None
    n = 0
    while i0 + n < len(g) and ok[i0 + n]: n += 1
    gb = float(np.median(g[i0:i0 + max(n, 1)]))
    if n < 2: return 0.0, (gb, gm)                                              # 좁은 줄이 2cm 넘게 이어져야 시보리
    hb = float(ys[i0 + n] - ybot)
    return (hb if 2.0 <= hb <= 10.0 else 0.0), (gb, gm)


def cuff_3d(V, arm, tt, tip, cen, ax):
    """소매단을 3D 둘레로 — 소매 끝에서 거꾸로, 반지름이 소매 중간(끝에서 6~15cm)의 85%보다 작은 구간 (2~12cm · 소매 길이의 35% 이하)
       단면이 1cm 칸마다 빠짐없이 있어야 하고(빈칸 있으면 판단 안 함), 좁아진 뒤 바로 위는 다시 중간 굵기여야 함 (계단 모양)"""
    r = V - cen; r = np.linalg.norm(r - np.outer(r @ ax, ax), axis=1)
    rad = {}
    for t in np.arange(tip - 20, tip + 0.01, 1.0):
        k = arm & (np.abs(tt - t) < 0.6)
        if k.sum() >= 12: rad[round(float(t), 1)] = float(np.median(r[k]))
    ts = sorted(rad)
    if len(ts) < 16 or any(b - a > 1.01 for a, b in zip(ts, ts[1:])): return None   # 판단 못 함
    mid = [rad[t] for t in ts if tip - 15 <= t <= tip - 6]
    rm = float(np.median(mid)); zone = []
    for t in reversed(ts):
        if rad[t] < 0.85 * rm: zone.append(t)
        else: break
    if len(zone) < 2: return 0.0
    ch = tip - zone[-1] + 0.5; above = [rad[t] for t in ts if zone[-1] - 3 <= t < zone[-1]]
    slen = tip - float(tt[arm].min())
    if not (2.0 <= ch <= 12.0) or ch > 0.35 * slen or not above or min(above) < 0.92 * rm: return 0.0
    return ch


def fields_top(V, F, L, MS, nb=None, log=print):
    # 열: 0 앞뒤 · 1 오른팔 경계(+x쪽) · 2 왼팔 경계 · 3 후드 · 4 가운데 · 5 오른 소매단 · 6 왼 소매단 · 7 밑단
    # nb = 점마다 가까운 부위 이름 8개 → 진동(소매/몸판 경계) · 후드를 부위 경계로 결정
    #        소매단 · 밑단 시보리 높이는 3D 둘레로 결정
    n = len(V); big = 1e3; A = vadj(F, n)
    g_fb = fb_field(V, F)
    g_aR = V[:, 0] - L['xR']; g_aL = L['xL'] - V[:, 0]
    if L.get('hood'): g_hd = np.minimum(V[:, 1] - L['yn'], L['hw'] - np.abs(V[:, 0] - L['cx']))
    else: g_hd = -np.ones(n) * big
    if nb is not None:
        p_sl = np.isin(nb, ('sleeve', 'cuff')).mean(1); p_hd = (nb == 'hood').mean(1)
        yu = min(L['yuR'], L['yuL'])
        for nm, sg in (('aR', 1), ('aL', -1)):                                    # 진동: 그쪽(+x / −x) 소매 표 비율을 부드럽게 → 0.5 등고선
            side = sg * (V[:, 0] - L['cx']) > 0.12 * (L['xR'] - L['xL'])
            f = smooth(np.where(side, p_sl, 0.0), A, 25) - 0.5
            if (f > 0).sum() >= 50 and (side & (p_sl > 0.5)).sum() >= 50:
                if nm == 'aR': g_aR = f
                else: g_aL = f
                log(f'  진동({"+x" if sg > 0 else "−x"}쪽): 소매 부위 경계로 (소매 점 {(f > 0).sum():,}개)')
            else: log(f'  진동({"+x" if sg > 0 else "−x"}쪽): 소매 부위가 적음: 세로 평면으로 자름')
        if (p_hd > 0.5).sum() >= 50:                                              # 후드: 후드 표 비율 0.5 등고선 (목보다 위만)
            g_hd = np.where(V[:, 1] > yu, smooth(p_hd, A, 25) - 0.5, -big); log(f'  후드: 후드 부위 경계로 (후드 점 {(g_hd > 0).sum():,}개)')
    g_cx = V[:, 0] - L['cx']
    sl = MS.get('sleeves') or {}; cuffs = []; seams = []
    for side, g_a, sg in (('L', g_aR, 1), ('R', g_aL, -1)):                        # 이름: +x쪽 = L
        arm = g_a > 0
        if arm.sum() < 20: cuffs.append(-np.ones(n) * big); seams += [np.ones(n) * big, -np.ones(n)]; continue
        P_ = V[arm]; ctr = P_.mean(0); ax = np.linalg.svd(P_ - ctr, full_matrices=False)[2][0]
        if ax[0] * sg < 0: ax = -ax
        tt = (V - ctr) @ ax; tip = tt[arm].max()
        # 소매 밑선: 소매 축에서 '몸 쪽 아래' 방향(d)으로 난 선 · w = 0 이면서 d 쪽(rd > 0)인 곳을 엶
        bins = np.linspace(tt[arm].min(), tip + 1e-6, 13); bi = np.clip(np.digitize(tt, bins) - 1, 0, 11)
        cen = np.array([V[arm & (bi == q)].mean(0) if (arm & (bi == q)).any() else ctr for q in range(12)])
        cen = np.array([np.mean(cen[max(0, q - 1):q + 2], 0) for q in range(12)])[bi]          # 이웃 구간과 평균 (부드럽게)
        d = np.array([-sg, -1.0, 0.0]); d = d - (d @ ax) * ax; d /= np.linalg.norm(d); e = np.cross(ax, d)
        r = V - cen; seams += [np.where(arm, r @ e, big), np.where(arm, r @ d, -1.0)]
        ch_ms = float(MS.get('cuff_height') or (sl.get(side) or {}).get('cuff_height') or 0)   # 좌우 평균 (한쪽 치수가 튀어도 같게)
        ch3 = cuff_3d(V, arm, tt, tip, cen, ax); ch = ch3 if ch3 is not None else (ch_ms if nb is None else 0.0)   # 3D 둘레로 판단되면 그게 우선 (없다는 판단 포함)
        log(f'  소매단({side}): ' + (f'3D 둘레로 {ch3:.1f}cm' if ch3 else ('3D 둘레로 없음 (소매 끝이 좁아지지 않음)' if ch3 is not None else (f'치수 값 {ch_ms:.1f}cm (3D로 판단 못 함)' if nb is None else '없음 (3D로 판단 못 함)'))))
        MS.setdefault('_cuff3d', {})[side] = round(ch, 1)
        cuffs.append(np.where(arm, tt - (tip - ch), -big) if ch >= 2.0 else -np.ones(n) * big)
    hb_ms = float(MS.get('hem_band') or 0)
    body = (g_aR <= 0) & (g_aL <= 0) & (g_hd <= 0)
    hb3, gg = hem_band_3d(V, body, L['ybot'], log)
    hb = hb3 if (gg is not None or nb is not None) else hb_ms                   # 3D 둘레로 판단되면 그게 우선 (없다는 판단 포함) · 넣어 입어 뭉친 밑단은 시보리 아님
    log('  밑단 시보리: ' + (f'3D 둘레로 {hb3:.1f}cm (맨 아래 둘레 {gg[0]:.0f} / 위 {gg[1]:.0f}cm)' if hb3 else ((f'없음 (맨 아래 둘레 {gg[0]:.0f} / 위 {gg[1]:.0f}cm · 좁아지지 않음)' if gg else '없음') if hb == 0 else f'치수 값 {hb:.1f}cm')))
    MS['_hem3d'] = round(hb, 1)
    g_hem = (L['ybot'] + hb) - V[:, 1] if hb >= 2.0 else -np.ones(n) * big
    # 열 8 · 9 = 왼(+x) 소매 밑선 w · rd, 10 · 11 = 오른 소매 밑선
    return np.c_[g_fb, g_aR, g_aL, g_hd, g_cx, cuffs[0], cuffs[1], g_hem, seams[0], seams[1], seams[2], seams[3]], (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)


def label_top(Xc):
    fr = Xc[:, 0] >= 0; aR = Xc[:, 1] > 0; aL = Xc[:, 2] > 0; hd = Xc[:, 3] > 0; cR = Xc[:, 5] > 0; cL = Xc[:, 6] > 0; hm = Xc[:, 7] > 0
    lab = np.where(fr, 'front', 'back').astype(object)
    lab[hm] = np.where(fr[hm], 'hem_f', 'hem_b')
    lab[hd] = np.where(Xc[hd, 4] >= 0, 'hood_L', 'hood_R')
    for side, a, c in (('L', aR, cR), ('R', aL, cL)):
        lab[a] = f'sleeve_{side}'                                                   # 소매 · 소매단은 한 장 (밑선만 엶)
        m = a & c; lab[m] = f'cuff_{side}'
    return lab


def fields_bottom(V, F, L, MS, wbh, hem=None):
    g_fb = fb_field(V, F); g_lr = V[:, 0] - L['gx']; g_wb = V[:, 1] - (L['ytop'] - wbh)
    hem = hem or {}; yl = hem.get('L', -1e3); yr = hem.get('R', -1e3)
    g_hm = np.where(V[:, 0] >= L['gx'], yl, yr) - V[:, 1]                        # 0보다 크면 단선 아래 (제외)
    return np.c_[g_fb, g_lr, g_wb, g_hm], (0, 1, 2, 3)


def label_bottom(Xc):
    fr = Xc[:, 0] >= 0; lf = Xc[:, 1] >= 0; wb = Xc[:, 2] > 0; hm = Xc[:, 3] > 0
    lab = np.where(lf, np.where(fr, 'leg_L_f', 'leg_L_b'), np.where(fr, 'leg_R_f', 'leg_R_b')).astype(object)
    lab[wb] = np.where(fr[wb], 'waistband_f', 'waistband_b')
    lab[hm & ~wb] = ''
    return lab


def _bedges(T):
    e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
    return u, inv.reshape(3, -1).T, cnt


def clean_piece(P, T, max_hole_frac=0.35):
    # 조각 다듬기: ① 꼭짓점 하나로만 붙은 조각 · 삐죽 나온 삼각형 잘라내기 ② 안쪽 작은 구멍(메쉬 결함)은 부채꼴로 메우기
    #  (원래 옷 구멍 = 가장 긴 바깥 테두리는 그대로)
    for _ in range(12):
        u, fe, cnt = _bedges(T); bd = cnt[fe] == 1; nb = bd.sum(1)
        be = u[cnt == 1]; deg = np.bincount(be.ravel(), minlength=len(P))
        bad = nb >= 2                                                              # 두 변 이상이 테두리 = 삐죽한 귀
        bow = np.where(deg > 2)[0]                                                 # 테두리가 한 점에서 X자로 만나는 곳
        if len(bow): bad |= np.isin(T, bow).any(1) & (nb >= 1)
        if not bad.any(): break
        T = T[~bad]
        if len(T) < 10: break
        tm = trimesh.Trimesh(P, T, process=False)
        comps = trimesh.graph.connected_components(tm.face_adjacency, nodes=np.arange(len(T)), min_len=1)
        T = T[max(comps, key=lambda c: tm.area_faces[c].sum())]
    used = np.unique(T); rm = -np.ones(len(P), int); rm[used] = np.arange(len(used)); P, T = P[used], rm[T]
    # 구멍 메우기: 테두리 고리 중 가장 긴 것(바깥) 빼고, 둘레가 바깥의 35% 이하인 것
    u, fe, cnt = _bedges(T); be = u[cnt == 1]
    comps = trimesh.graph.connected_components(be)
    def plen(c):
        e = be[np.isin(be[:, 0], c)]; return np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1).sum()
    if len(comps) > 1:
        lens = [plen(c) for c in comps]; outer = int(np.argmax(lens)); newT = [T]; P = list(P)
        for k, c in enumerate(comps):
            if k == outer or lens[k] > max_hole_frac * lens[outer]: continue
            # 순서대로 돌기 (방향은 기존 삼각형과 맞게)
            e = be[np.isin(be[:, 0], c) | np.isin(be[:, 1], c)]
            nxt = {}
            for f in T[np.isin(T, c).any(1)]:
                for a_, b_ in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                    key = tuple(sorted((a_, b_)))
                    if any((key == tuple(x)) for x in e): nxt[b_] = a_                # 구멍 쪽은 반대 방향
            if len(nxt) < 3: continue
            st = next(iter(nxt)); lp = [st]; cur = nxt[st]
            while cur != st and cur in nxt and len(lp) <= len(nxt): lp.append(cur); cur = nxt[cur]
            if cur != st: continue
            ci = len(P); P.append(np.mean([P[i] for i in lp], 0))
            newT.append(np.array([[lp[i], lp[(i + 1) % len(lp)], ci] for i in range(len(lp))]))
        P = np.asarray(P); T = np.vstack(newT)
    return P, T


def loops_directed(T):
    # 테두리 고리: 테두리 변(삼각형 하나에만 속한 변)을 한 번씩만 따라감 (면 방향이 섞여 있어도, X자 꼭짓점이 있어도 끊기지 않게) · 긴 것부터
    e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True); be = u[cnt == 1]
    nb = {}
    for a, b in be: nb.setdefault(int(a), []).append(int(b)); nb.setdefault(int(b), []).append(int(a))
    used = set(); loops = []
    for a0, b0 in be:
        a0, b0 = int(a0), int(b0)
        if (min(a0, b0), max(a0, b0)) in used: continue
        lp = [a0]; used.add((min(a0, b0), max(a0, b0))); prev, cur = a0, b0
        while cur != a0:
            lp.append(cur); nx = [b for b in nb[cur] if (min(cur, b), max(cur, b)) not in used]
            if not nx: break
            nx.sort(key=lambda b: b == a0)                                         # 시작점으로 돌아가는 건 마지막에
            used.add((min(cur, nx[0]), max(cur, nx[0]))); prev, cur = cur, nx[0]
        loops.append(np.array(lp))
    return sorted(loops, key=len, reverse=True)


def hem_cut_bottom(V, F, vcol, L, log=print):
    # 바짓단 아래 막힌 곳 · 신발 · 발목(살색) 잘라내기 → 다리마다 수평 단선
    #   다리 맨 아래 14cm 안에서 (위아래를 보는 면) 또는 (바지 색과 많이 다른 면)을 찾고, 그 높이의 90%까지 자름
    NF = trimesh.Trimesh(V, F, process=False).face_normals; C = V[F].mean(1)
    col = vcol[F].mean(1) if vcol is not None else None
    left = C[:, 0] >= L['gx']; cuts = {}
    if col is not None:
        mid = (C[:, 1] > L['yc'] - 25) & (C[:, 1] < L['yc'])
        ref = np.median(col[mid], 0) if mid.sum() > 20 else np.median(col, 0)
        dcol = np.linalg.norm(col - ref, axis=1); thr = max(0.12, np.percentile(dcol[mid], 95) * 1.5) if mid.sum() > 20 else 0.15
    for side, lg in (('L', left), ('R', ~left)):
        if lg.sum() < 50: continue
        yb = C[lg, 1].min(); low = lg & (C[:, 1] < yb + 14)
        bad = low & (np.abs(NF[:, 1]) > 0.75) & (C[:, 1] < yb + 5)                  # 맨 아래 막힌 뚜껑
        if col is not None: bad |= low & (dcol > thr)                               # 신발 · 살색
        cuts[side] = float(np.percentile(C[bad, 1], 90)) if bad.sum() >= 5 else yb
        log(f"  바짓단({'왼' if side == 'L' else '오른'} 다리): 맨 아래에서 {cuts[side] - yb:.1f}cm 자름 (막힌 곳 · 다른 색 {int(bad.sum())}면)")
    return cuts


def unzip_underarm(P, T, Xp, cw, cr, eps=1e-9):
    # 소매(통)를 밑선 한 줄만 열어 한 장으로: 밑선 등고선(w = 0) 위 · 몸 쪽 아래(rd > 0)인 점을 둘로 나눔
    seam = set(np.where((np.abs(Xp[:, cw]) < eps) & (Xp[:, cr] > 0))[0].tolist())
    if len(seam) < 2: return P, T, Xp, 0
    side = Xp[T, cw].mean(1) > 0; dup = {}; P2 = list(P); X2 = list(Xp); T2 = T.copy()
    for fi in np.where(side)[0]:
        for k in range(3):
            a = T[fi, k]
            if a in seam:
                if a not in dup: dup[a] = len(P2); P2.append(P[a]); X2.append(Xp[a])
                T2[fi, k] = dup[a]
    return np.array(P2), T2, np.array(X2), len(dup)
