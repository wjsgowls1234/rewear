# 3단계(고친 방식). 부위 지도를 '그 장면 자세의 몸'을 거쳐 3D 옷으로 옮기기
#   rewear_parts_3d.py는 굳은 3D 옷을 장면마다 돌려 맞추기 때문에, 팔이 움직이면 소매가 몸판으로 잘못 찍혔다.
#   ① 장면마다 SAM 3D Body 몸을 영상에 투영해, 옷 픽셀의 부위 표를 그 자리의 몸 점에 준다 (자세가 바뀌어도 몸 점 번호는 같다).
#   ② 3D 옷을 정면 장면의 몸에 맞춘 뒤, 옷 점마다 가장 가까운 몸 점의 부위를 받는다.
#   ③ 옷으로 덮인 적이 없는 몸 점(손, 발)에 붙은 옷 점은 'skin'으로 둔다.
# usage: python rewear_parts_body.py <W> <garment> <D>
#   → <D>/parts/mesh_parts.npz (V = mv_sam3d.glb 꼭짓점 · part · prob · legend) · mesh_parts.json · mesh_parts.png (4방향 그림)
import os, sys, json, base64, time
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
sys.path.insert(0, '/content'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rewear_s3o_merge as MG

COL = {'background': (255, 255, 255), 'body': (200, 200, 200), 'logo': (230, 70, 70), 'applique': (70, 150, 230), 'drawstring': (245, 200, 50),
       'pocket': (110, 200, 90), 'cuff': (200, 90, 220), 'hem': (60, 200, 200), 'hood': (240, 140, 60), 'sleeve': (150, 110, 70),
       'waistband': (90, 90, 200), 'leg': (120, 120, 120), 'collar': (230, 120, 160), 'zipper': (40, 40, 40), 'skin': (20, 20, 20)}
SMALL = ('pocket', 'logo', 'cuff', 'hem', 'drawstring', 'applique', 'zipper', 'collar')


def log(*a): print(*a, flush=True)


def load_glb(p):
    s = trimesh.load(p, process=False)
    m = (s.to_geometry() if hasattr(s, 'to_geometry') else s.dump(concatenate=True)) if isinstance(s, trimesh.Scene) else s
    return trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=False)


def pix_map(X, Fb, fo, IH, IW, h2, w2, reach, ns=150000, seed=0):
    """몸(카메라 좌표 m)을 부위 그림 해상도(h2 × w2)로 투영 → 픽셀마다 몸 꼭짓점 번호 · 몸에서 떨어진 거리(픽셀)
       제일 앞(카메라에 가까운) 점이 이겨요 · 몸 밖 픽셀은 reach 픽셀 안의 가장 가까운 몸 테두리 점"""
    rng = np.random.default_rng(seed); fi = rng.integers(0, len(Fb), ns); b = rng.dirichlet((1, 1, 1), ns); vt = Fb[fi][np.arange(ns), b.argmax(1)]
    P = (X[Fb[fi]] * b[:, :, None]).sum(1); sx, sy = w2 / IW, h2 / IH
    u = ((fo * P[:, 0] / P[:, 2] + IW / 2) * sx).astype(int); v = ((fo * P[:, 1] / P[:, 2] + IH / 2) * sy).astype(int)
    ok = (u >= 0) & (u < w2) & (v >= 0) & (v < h2) & (P[:, 2] > 0); o = np.argsort(-P[ok, 2])
    mp = np.full((h2, w2), -1, np.int32); mp[v[ok][o], u[ok][o]] = vt[ok][o]
    if (mp >= 0).sum() == 0: return mp, np.full((h2, w2), 1e9, np.float32)
    dist, lab = cv2.distanceTransformWithLabels((mp < 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(mp >= 0); src = np.full(lab.max() + 1, -1, np.int32); src[lab[ys, xs]] = mp[ys, xs]
    near = src[lab]; near[dist > reach] = -1
    return near, dist.astype(np.float32)


def splat(P, u, v, shape, close=5):
    m = np.zeros(shape, np.uint8); ok = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0]); m[v[ok], u[ok]] = 1
    return cv2.morphologyEx(cv2.dilate(m, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((close, close), np.uint8)).astype(bool)


def to_cam(Q, s, t):
    """물체 좌표(y 위 · +z가 카메라 쪽) → 카메라 좌표(y 아래 · z 멀어지는 쪽)"""
    return np.c_[Q[:, 0] * s + t[0], -Q[:, 1] * s + t[1], -Q[:, 2] * s + t[2]]


def fit_front(Pd, mask, fo, IH, IW, z0, ds=4):
    """정면 장면 마스크에 3D 옷 실루엣을 맞춰요: 각도(돌림 ±30 · 숙임 ±10) × 크기(마스크 높이 ±4%) × 좌우(±2cm) → 겹침(IoU) 최대
       위치는 위 끝 · 좌우 가운데를 마스크에 맞춰요 · 깊이는 z0(정면 몸통 깊이)"""
    sh = (IH // ds, IW // ds); mk = cv2.resize(mask.astype(np.uint8), (sh[1], sh[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    ys, xs = np.where(mask); my0, my1, mcx = ys.min(), ys.max(), (xs.min() + xs.max()) / 2
    c0 = (Pd.max(0) + Pd.min(0)) / 2; best = None

    def proj(Q, s, t):
        X = to_cam(Q, s, t); return fo * X[:, 0] / X[:, 2] + IW / 2, fo * X[:, 1] / X[:, 2] + IH / 2

    for yaw in range(-10, 11, 5):                                                # 3D 옷의 앞(+z)은 정면 장면 카메라를 봐요 · 팔 모양이 달라 겹침이 낮아도 크게 돌리지 않게
        for pitch in (-5, 0, 5):
            R = MG.rot(yaw, pitch); Q = (Pd - c0) @ R.T; s = (my1 - my0) * z0 / fo / max(np.ptp(Q[:, 1]), 1e-6); t = np.array([0.0, 0.0, z0])
            for sc in (0.96, 1.0, 1.04):
                ss = s; tt = t.copy()
                for _ in range(3):                                                # 원근 때문에 몇 번 고쳐 맞춤 (높이 → 위 끝 · 가운데)
                    u, v = proj(Q, ss, tt); ss *= (my1 - my0) * sc / max(np.ptp(v), 1e-6)
                    u, v = proj(Q, ss, tt); tt = tt + [(mcx - (u.min() + u.max()) / 2) * z0 / fo, (my0 - v.min()) * z0 / fo, 0]
                for dx in (-0.02, -0.01, 0.0, 0.01, 0.02):
                    t2 = tt + [dx, 0, 0]; u, v = proj(Q, ss, t2)
                    sil = splat(None, (u / ds).astype(int), (v / ds).astype(int), sh)
                    iou = (sil & mk).sum() / max((sil | mk).sum(), 1)
                    if best is None or iou > best[0]: best = (iou, yaw, pitch, ss, t2)
    iou, yaw, pitch, s, t = best
    return dict(iou=float(iou), yaw=yaw, pitch=pitch, s=float(s), t=[float(x) for x in t], c0=c0.tolist())


def _R(ax, deg):
    a = np.radians(deg); ax = np.asarray(ax, float) / np.linalg.norm(ax); K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def fit_arms(X, Fb, PART, Gc):
    """3D 옷은 여러 장면을 합쳐 만들어서 팔 자세가 정면 장면 몸과 달라요 → 몸 팔(어깨에서 통째로, 다음 팔꿈치에서 아래팔)을 돌려
       옷 점이 몸에 가장 가까워지게 (소매 = 몸통에서 떨어진 옷 → 팔이 그 안으로 들어가야 거리가 줄어요)"""
    X = X.copy(); out = []; tg = cKDTree(Gc)
    tor = X[PART == 0]; tc = tor.mean(0)

    def cost(Xn):
        return float(np.mean(np.minimum(cKDTree(Xn).query(Gc)[0], 0.15)))
    base = cost(X)
    for pid, nm in ((1, '오른팔'), (2, '왼팔')):
        A = np.where(PART == pid)[0]
        if len(A) < 50: continue
        d0 = np.linalg.norm(X[A] - tc, axis=1); sh = X[A][d0 <= np.percentile(d0, 5)].mean(0)            # 어깨 = 몸통 가운데에서 가장 가까운 팔 끝
        L_ = np.linalg.norm(X[A] - sh, axis=1); el = X[A][np.abs(L_ - 0.45 * L_.max()) < 0.03].mean(0)  # 팔꿈치 = 팔 길이의 45%쯤
        ax1 = np.cross(el - sh, [0, 0, 1.0]); ax1 = ax1 if np.linalg.norm(ax1) > 1e-6 else np.array([1.0, 0, 0])   # 옆으로 벌리기 (화면 안)
        best = (cost(X), 0, 0, 0)
        for a1 in range(-60, 61, 5):                                              # 어깨: 벌림 · 앞뒤
            for a2 in range(-40, 41, 10):
                R = _R([0, 0, 1.0], a1) @ _R(ax1, a2); Xn = X.copy(); Xn[A] = (X[A] - sh) @ R.T + sh; c = cost(Xn)
                if c < best[0]: best = (c, a1, a2, 0)
        c, a1, a2, _ = best; R = _R([0, 0, 1.0], a1) @ _R(ax1, a2); X[A] = (X[A] - sh) @ R.T + sh; el = (el - sh) @ R.T + sh
        F_ = A[np.linalg.norm(X[A] - sh, axis=1) > np.linalg.norm(el - sh)]      # 아래팔
        b3 = (c, 0, 0)
        for b1 in range(-50, 51, 10):
            for b2 in range(-50, 51, 10):
                R2 = _R([0, 0, 1.0], b1) @ _R(np.cross(el - sh, [0, 0, 1.0]) + 1e-9, b2); Xn = X.copy(); Xn[F_] = (X[F_] - el) @ R2.T + el; cc = cost(Xn)
                if cc < b3[0]: b3 = (cc, b1, b2)
        R2 = _R([0, 0, 1.0], b3[1]) @ _R(np.cross(el - sh, [0, 0, 1.0]) + 1e-9, b3[2]); X[F_] = (X[F_] - el) @ R2.T + el
        out.append(f'{nm} 어깨 {a1:+d}°/{a2:+d}° · 팔꿈치 {b3[1]:+d}°/{b3[2]:+d}°')
    return X, ' · '.join(out) + f' (옷→몸 거리 {100 * base:.1f} → {100 * cost(X):.1f}cm)'


def main():
    W, g, D = sys.argv[1:4]; t0 = time.time(); out = f'{D}/parts'; os.makedirs(out, exist_ok=True)
    Z = np.load(f'{W}/body_all/posed_vertices.npz'); BV, BFR, FO = Z['verts'].astype(float), [int(x) for x in Z['frames']], Z['focal']
    Fb = Z['faces'].astype(np.int64); IH, IW = [int(q) for q in Z['img_hw']]; bi = {k: i for i, k in enumerate(BFR)}
    t = open(f'{W}/editor/editor_data.js', encoding='utf-8').read(); E, _ = json.JSONDecoder().raw_decode(t[t.index('{'):])
    PART = np.frombuffer(base64.b64decode(E['part']), np.uint8)
    if len(PART) != BV.shape[1]: raise SystemExit(f'몸 꼭짓점 수가 달라요 (부위 표 {len(PART)} · 장면 몸 {BV.shape[1]})')
    L = np.load(f'{out}/parts_{g}.npz'); LAB, LEG = L['labels'], [str(x) for x in L['legend']]; h2, w2 = LAB.shape[1:]
    LEG2 = LEG + ['skin']; NL = len(LEG2); SK = NL - 1
    J = json.load(open(f'{D}/frame_yaws.json')) if os.path.exists(f'{D}/frame_yaws.json') else {}
    frames = [k for k in range(len(LAB)) if k in bi and LAB[k].any()]
    if not frames: raise SystemExit('부위 그림이 있는 장면 중 몸 결과가 있는 장면이 없어요')
    kf = int(J.get('front', frames[0])); kf = kf if kf in bi else frames[0]
    nb = BV.shape[1]; votes = np.zeros((nb, NL), np.float32); seen = np.zeros(nb, np.float32); cover = np.zeros(nb, np.float32)
    log(f'  장면 {len(frames)}개 ({" · ".join(f"f{k}" for k in frames)}) · 부위 {", ".join(LEG[1:])} · 정면 f{kf}')
    # ① 장면마다 옷 픽셀 → 그 자세의 몸 점에 표
    for k in frames:
        X = BV[bi[k]]; Nb = trimesh.Trimesh(X, Fb, process=False).vertex_normals; face = np.clip((Nb * -(X / np.linalg.norm(X, axis=1, keepdims=True))).sum(1), 0, 1)
        Lk = LAB[k]; gh = np.ptp(np.where(Lk.any(1))[0]) if Lk.any() else h2; reach = max(4.0, 0.15 * gh)
        mp, dist = pix_map(X, Fb, FO[bi[k]], IH, IW, h2, w2, reach)
        ys, xs = np.where(mp >= 0); j = mp[ys, xs]; lab = Lk[ys, xs]; dd = dist[ys, xs]
        w = (0.2 + face[j]) * np.exp(-dd / max(2.0, 0.05 * gh))
        inside = dd == 0; np.add.at(seen, j[inside], w[inside])                  # 몸이 보인 곳 (옷이든 살이든)
        g_ = lab > 0; np.add.at(cover, j[inside & g_], w[inside & g_])           # 그중 옷으로 덮였던 곳
        np.add.at(votes, (j[g_], lab[g_].astype(int)), w[g_])
        log(f'  f{k}: 옷 픽셀 {int(g_.sum()):,} → 몸 점 {len(np.unique(j[g_])):,}개에 표')
    A = MG.avg_matrix(Fb, nb); has = votes.sum(1) > 0; P = np.zeros_like(votes); P[has] = votes[has] / votes[has].sum(1, keepdims=True)
    for _ in range(30):                                                           # 표 없는 몸 점은 이웃을 따라가요
        Pn = A @ P; fill = ~has & (Pn.sum(1) > 0); P[fill] = Pn[fill] / Pn[fill].sum(1, keepdims=True)
        has = has | fill
    for _ in range(2): P = 0.5 * P + 0.5 * (A @ P)
    covr = np.where(seen > 0, cover / np.maximum(seen, 1e-9), 1.0)
    for _ in range(3): covr = 0.5 * covr + 0.5 * (A @ covr)
    skin_b = (seen > 0.5) & (covr < 0.15)                                       # 보였는데 옷으로 거의 안 덮인 몸 점 = 살 (손 · 목 · 발)
    log(f'  몸 점 {nb:,} 중 표 받은 것 {int((votes.sum(1) > 0).sum()):,} · 살로 본 것 {int(skin_b.sum()):,}')
    # ② 3D 옷을 정면 장면 몸에 맞추기
    mp_ = f'{D}/mv_sam3d.glb' if os.path.exists(f'{D}/mv_sam3d.glb') else f'{D}/mv_sam3d_raw.glb'
    m = load_glb(mp_); Vg = np.asarray(m.vertices, float); Ng = np.asarray(m.vertex_normals, float); n = len(Vg)
    Pd, _, _ = MG.dense(trimesh.Trimesh(Vg, m.faces, vertex_colors=np.full((n, 4), 180, np.uint8), process=False), 60000, 1)
    FR = MG.Frames(W, g); _, mk = FR.get(kf)
    if mk.shape != (IH, IW): mk = cv2.resize(mk.astype(np.uint8), (IW, IH), interpolation=cv2.INTER_NEAREST).astype(bool)
    Xf = BV[bi[kf]]; z0 = float(np.median(Xf[PART == 0][:, 2]))
    fit = fit_front(Pd, mk, float(FO[bi[kf]]), IH, IW, z0)
    R = MG.rot(fit['yaw'], fit['pitch']); c0 = np.array(fit['c0']); Gc = to_cam((Vg - c0) @ R.T, fit['s'], np.array(fit['t']))
    Nc = (Ng @ R.T) * [1, -1, -1]
    T = Xf[PART == 0]; tg = cKDTree(Gc); tz = 0.0; bestd = 1e9                  # 깊이(z)는 실루엣으로 안 정해져서: 몸통 몸 점이 옷 겉면에 가장 가깝게 (옷이 몸을 감싸게)
    for dz in np.arange(-0.15, 0.151, 0.01):
        d_ = float(np.median(cKDTree(Gc + [0, 0, dz]).query(T)[0]))
        if d_ < bestd: bestd, tz = d_, float(dz)
    Gc[:, 2] += tz                                                                # (예전엔 보정값을 재기만 하고 안 옮겼어요)
    Xf, armlog = fit_arms(Xf, Fb, PART, Gc) if os.environ.get('REWEAR_ARMFIT') == '1' else (Xf, '끔 (시험에서 오히려 나빠짐 · REWEAR_ARMFIT=1로 켜요)')
    log(f'  정면 f{kf}에 맞춤: 겹침 {fit["iou"]:.2f} · 돌림 {fit["yaw"]}° · 숙임 {fit["pitch"]}° · 깊이 보정 {100 * tz:.1f}cm'); log('  팔 맞춤: ' + armlog)
    # ③ 옷 점 → 가까운 몸 점 (법선이 같은 쪽을 보는 것 우선)
    BN = trimesh.Trimesh(Xf, Fb, process=False).vertex_normals; d8, j8 = cKDTree(Xf).query(Gc, k=8)
    agree = (Nc[:, None, :] * BN[j8]).sum(2); score = d8 * (1.6 - 0.6 * np.clip(agree, -1, 1)); pick = score.argmin(1)
    vid = j8[np.arange(n), pick]; dv = d8[np.arange(n), pick]
    Pg = P[vid].copy()
    Ag = MG.avg_matrix(np.asarray(m.faces), n)
    for _ in range(3): Pg = 0.5 * Pg + 0.5 * (Ag @ Pg)
    top = Pg.max(1); part = Pg.argmax(1)
    sm = [i for i, nm in enumerate(LEG2) if nm in SMALL]
    if sm:
        bs = Pg[:, sm]; bi_ = bs.argmax(1); bv = bs[np.arange(n), bi_]; win = bv >= 0.35 * top; part[win] = np.array(sm)[bi_[win]]
    skin = skin_b[vid] & (dv < 0.03); part[skin] = SK
    part[(Pg.sum(1) == 0)] = 0
    for _ in range(2):                                                            # 이웃 다수결 한 번 (점 하나짜리 튐 정리)
        oh = np.eye(NL, dtype=np.float32)[part]; nbv = Ag @ oh; flip = (nbv.max(1) > 0.75) & (nbv.argmax(1) != part) & ~np.isin(part, sm); part[flip] = nbv.argmax(1)[flip]
    cnt = {LEG2[i]: int((part == i).sum()) for i in range(NL) if (part == i).any()}
    log(f'  옷 점 {n:,} → ' + ' · '.join(f'{k} {v:,}' for k, v in sorted(cnt.items(), key=lambda x: -x[1])) + f' · 몸까지 거리 중앙값 {100 * np.median(dv):.1f}cm')
    np.savez_compressed(f'{out}/mesh_parts.npz', V=Vg.astype(np.float32), part=part.astype(np.uint8), prob=Pg.astype(np.float16), legend=np.array(LEG2), vid=vid.astype(np.int32), dist=dv.astype(np.float32), mesh=os.path.basename(mp_))
    json.dump(dict(garment=g, mesh=os.path.basename(mp_), legend=LEG2, frames=frames, front=kf, fit=fit, tz=tz, counts=cnt, median_dist_cm=float(100 * np.median(dv)), how='body'), open(f'{out}/mesh_parts.json', 'w'), ensure_ascii=False, indent=1)
    # 그림: 앞 · 오른쪽 · 뒤 · 왼쪽
    col = np.array([COL.get(nm, (255, 0, 255)) for nm in LEG2], float)
    mc = trimesh.Trimesh(Vg, m.faces, vertex_colors=np.c_[col[part].astype(np.uint8), np.full(n, 255, np.uint8)], process=False)
    Pp, _, Cp = MG.dense(mc, 150000, 2); tiles = []
    for nm_, yw in (('front', 0), ('right', 90), ('back', 180), ('left', 270)):
        Q_ = Pp @ MG.rot(yw).T; sc_ = 0.9 * 480 / max(np.ptp(Q_[:, 0]), np.ptp(Q_[:, 1])); ce_ = np.array([(Q_[:, 0].max() + Q_[:, 0].min()) / 2, -(Q_[:, 1].max() + Q_[:, 1].min()) / 2])
        _, img, dep, _, _ = MG.render(Pp, Cp, MG.rot(yw), False, size=480, scale=sc_, center=ce_); bg = ~np.isfinite(dep); img[bg] = 255
        im = np.clip(img, 0, 255).astype(np.uint8); cv2.putText(im, f'{g} {nm_}', (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1); tiles.append(im)
    leg = np.full((480, 170, 3), 255, np.uint8)
    for i, nm in enumerate([k for k in cnt]):
        cv2.rectangle(leg, (8, 14 + 24 * i), (26, 30 + 24 * i), tuple(int(c) for c in COL.get(nm, (255, 0, 255))), -1); cv2.putText(leg, nm, (34, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.imwrite(f'{out}/mesh_parts.png', cv2.cvtColor(np.hstack(tiles + [leg]), cv2.COLOR_RGB2BGR))
    log(f'  저장: {out}/mesh_parts.npz · mesh_parts.png · {time.time() - t0:.0f}초')


if __name__ == '__main__':
    main()
