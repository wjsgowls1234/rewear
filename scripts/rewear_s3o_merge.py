# SAM 3D Objects 장면별 3D 옷 → 하나로 합치기 (직접 합치기)
# ★ 기본(--mode pick): 정면 SAM 3D 모양 그대로 + 다른 각도 SAM 3D를 3D끼리 맞춰 부분마다 정면으로 본 3D의 색 하나 (main_pick 참고)
# (--mode project · 실제 영상에서는 더 나빴어요): 영상 장면 전부를 쓰되
#   모양: 정면 3D 하나를 영상 모든 장면의 SAM 3 실루엣에 맞춰 다듬어요 (밖으로 나간 곳은 안으로 · 모자란 윤곽은 밖으로)
#   색: 실제 영상 장면들을 그 3D에 투영 — 부분마다 가장 정면으로 본 장면 하나를 골라 쓰고 경계만 섞어요
#   각도: frame_yaws.json (한 방향으로 돈다고 보고 이음) · 없으면 장면별 SAM 3D 결과로
#   평가: 모양 · 색에 안 쓴 영상 장면들에서 실루엣 겹침(IoU) · 무늬 일치를 장면 하나 그대로 vs 합친 것으로 비교
#   좌표: SAM 3D Objects glb와 같이 y가 위 · +z가 앞 · 높이 1로 맞춰 저장 (실제 cm는 몸에 맞출 때)
# usage: python rewear_s3o_merge.py <scan dir W> <garment> <s3o result dir (f*_glb.glb)> [--faces 200000] [--holdout 6] [--mirror] [--mode pick|project] [--no-shape]
import os, sys, json, glob, time, argparse
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree

IMG = 160            # 실루엣 비교 해상도 (세로 픽셀)


# ---------- 메쉬 읽기 ----------
def load_mesh(p, faces=60000):
    s = trimesh.load(p, process=False)
    m = (s.to_geometry() if hasattr(s, 'to_geometry') else s.dump(concatenate=True)) if isinstance(s, trimesh.Scene) else s
    try: vc = np.asarray(m.visual.to_color().vertex_colors if m.visual.kind == 'texture' else m.visual.vertex_colors)[:, :3]
    except Exception: vc = np.full((len(m.vertices), 3), 180, np.uint8)
    if len(vc) != len(m.vertices): vc = np.full((len(m.vertices), 3), 180, np.uint8)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces)
    if len(F) > faces:
        try:
            import fast_simplification
            V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=1 - faces / len(F))
            vc = vc[cKDTree(V).query(V2)[1]]; V, F = np.asarray(V2, float), np.asarray(F2)
        except Exception as e:
            print('  (점 줄이기 건너뜀:', e, ')')
    return normalize(trimesh.Trimesh(V, F, vertex_colors=np.c_[vc, np.full(len(vc), 255)], process=False))


def normalize(m):
    """가운데로 옮기고 높이(y) 1로"""
    V = np.asarray(m.vertices, float); lo, hi = V.min(0), V.max(0)
    V = (V - (lo + hi) / 2) / max(hi[1] - lo[1], 1e-6)
    m.vertices = V; return m


def vcol(m): return np.asarray(m.visual.vertex_colors)[:, :3].astype(float)


def dense(m, n=120000, seed=0):
    """표면에 고르게 뿌린 점 (위치 · 법선 · 색)"""
    P, fi = trimesh.sample.sample_surface_even(m, n, seed=seed) if hasattr(trimesh.sample, 'sample_surface_even') else trimesh.sample.sample_surface(m, n)
    P = np.asarray(P); fi = np.asarray(fi)
    if len(P) < n // 3: P, fi = trimesh.sample.sample_surface(m, n); P = np.asarray(P); fi = np.asarray(fi)
    N = np.asarray(m.face_normals)[fi]; C = vcol(m)[np.asarray(m.faces)[fi]].mean(1)
    return P, N, C


# ---------- 각도 · 그림 ----------
def rot(yaw, pitch=0.0):
    """y축으로 yaw도 돌리고 x축으로 pitch도 숙임 (물체를 돌리는 행렬)"""
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return Rx @ Ry


def view_dir(yaw, pitch=0.0):
    """그 각도에서 카메라가 있는 방향 (물체 좌표계) — 물체를 R로 돌리고 +z에서 보니까 R^T·z"""
    return rot(yaw, pitch).T @ np.array([0, 0, 1.0])


def render(P, C, R, mirror=False, size=IMG, scale=None, center=None):
    """점들을 R로 돌려 정사영 → (실루엣, 색 그림, 깊이). scale/center를 주면 그 화면 배치로"""
    Q = P @ R.T; x, y, z = Q[:, 0] * (-1 if mirror else 1), -Q[:, 1], Q[:, 2]
    if scale is None:
        h = y.max() - y.min(); scale = (size * 0.9) / max(h, 1e-6); center = np.array([(x.max() + x.min()) / 2, (y.max() + y.min()) / 2])
    u = ((x - center[0]) * scale + size / 2).astype(int); v = ((y - center[1]) * scale + size / 2).astype(int)
    ok = (u >= 0) & (u < size) & (v >= 0) & (v < size); u, v, z, Cc = u[ok], v[ok], z[ok], C[ok]
    o = np.argsort(z)                                     # 먼 것부터 → 가까운 것이 덮어써요
    img = np.zeros((size, size, 3), np.float32); dep = np.full((size, size), -np.inf, np.float32)
    img[v[o], u[o]] = Cc[o]; dep[v[o], u[o]] = z[o]
    sil = np.isfinite(dep).astype(np.uint8)
    k = np.ones((3, 3), np.uint8); sil = cv2.morphologyEx(cv2.dilate(sil, k), cv2.MORPH_CLOSE, k)
    return sil.astype(bool), img, dep, scale, center


def crop_mask(mask, frame, size=IMG):
    """마스크를 옷 높이가 화면의 90%가 되게 잘라 정사각형으로 (영상 색도 같이)"""
    ys, xs = np.where(mask)
    if len(ys) < 50: return None, None
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); h = y1 - y0 + 1; s = (size * 0.9) / h
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    M = np.float32([[s, 0, size / 2 - cx * s], [0, s, size / 2 - cy * s]])
    m2 = cv2.warpAffine(mask.astype(np.uint8), M, (size, size), flags=cv2.INTER_NEAREST).astype(bool)
    f2 = cv2.warpAffine(frame, M, (size, size), flags=cv2.INTER_AREA).astype(np.float32) if frame is not None else None
    return m2, f2


def iou(a, b): return float((a & b).sum()) / max(float((a | b).sum()), 1.0)


def fit_angle(P, C, mask_c, frame_c, yaws=range(0, 360, 10), pitches=(-10, 0, 10), refine=True, mirrors=(False, True)):
    """그 장면의 실루엣 · 색에 가장 잘 맞는 각도 (앞/뒤 · 좌우 뒤집힘까지)"""
    best = None
    lab = cv2.cvtColor(np.clip(frame_c, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float) if frame_c is not None else None

    def score(yaw, pitch, mir):
        sil, img, _, _, _ = render(P, C, rot(yaw, pitch), mir)
        s_iou = iou(sil, mask_c); s_col = 0.0
        if lab is not None:
            both = sil & mask_c
            if both.sum() > 30:
                a = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)[both]; b = lab[both]
                a = (a - a.mean(0)); b = (b - b.mean(0))                       # 밝기 차이는 빼고 무늬(밝고 어두운 배치)만 비교
                s_col = float((a[:, 0] * b[:, 0]).sum() / (np.sqrt((a[:, 0] ** 2).sum() * (b[:, 0] ** 2).sum()) + 1e-6))
        return s_iou + 0.25 * s_col, s_iou, s_col

    for mir in mirrors:
        for yw in yaws:
            for pt in pitches:
                sc = score(yw, pt, mir)
                if best is None or sc[0] > best[0]: best = (*sc, yw, pt, mir)
    if refine:                                                                 # 5도 → 2도 간격으로 다듬기
        for step in (5, 2):
            _, _, _, yw0, pt0, mir = best
            for yw in (yw0 - step, yw0, yw0 + step):
                for pt in (pt0 - step, pt0, pt0 + step):
                    sc = score(yw % 360, pt, mir)
                    if sc[0] > best[0]: best = (*sc, yw % 360, pt, mir)
    total, s_iou, s_col, yw, pt, mir = best
    return dict(yaw=float(yw), pitch=float(pt), mirror=bool(mir), iou=round(s_iou, 4), color=round(s_col, 4), score=round(total, 4))




# ---------- 영상 · 마스크 ----------
class Frames:
    def __init__(self, W, g):
        z = np.load(f'{W}/masks_{g}.npz'); self.M = np.any(np.stack([z[k] for k in z.files]), 0)
        self.cap = cv2.VideoCapture(f'{W}/video.mp4'); self.n = len(self.M)

    def get(self, k):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, fr = self.cap.read()
        if not ok: return None, None
        img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); m = self.M[k].astype(bool)
        if m.shape != img.shape[:2]: m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        return img, m


def avg_matrix(F, n):
    """이웃 평균 행렬 (점마다 이웃 점들의 평균) — 부드럽게 만들 때 빨리 계산하려고"""
    import scipy.sparse as sp
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); e = np.vstack([e, e[:, ::-1]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr(); A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1
    return sp.diags(1.0 / deg) @ A

# ---------- ★ 투영 방식: 모양 하나 + 실제 영상 색 ----------
def angle_scores(P, C, mask_c, frame_c, yaws, pitches=(-8, 0, 8)):
    """각도마다 점수 (거울 안 뒤집음 / 뒤집음) → [2, len(yaws)] 점수와 그때의 숙임"""
    S = np.full((2, len(yaws)), -9.0); PT = np.zeros((2, len(yaws)))
    lab = cv2.cvtColor(np.clip(frame_c, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)[..., 0]
    for mi, mir in enumerate((False, True)):
        for yi, yw in enumerate(yaws):
            for pt in pitches:
                sil, img, _, _, _ = render(P, C, rot(yw, pt), mir)
                s_iou = iou(sil, mask_c); both = sil & mask_c; s_col = 0.0
                if both.sum() > 30:
                    a = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)[..., 0][both]; b = lab[both]
                    a = a - a.mean(); b = b - b.mean(); s_col = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))
                sc = s_iou + 0.35 * s_col
                if sc > S[mi, yi]: S[mi, yi] = sc; PT[mi, yi] = pt
    return S, PT


def smooth_yaws(S_all, yaws, jump=0.004):
    """장면 순서대로 각도가 이어지게 (사람이 돌면서 찍으니까 갑자기 180도 뛰지 않아요) — 비터비"""
    n, Y = len(S_all), len(yaws); step = yaws[1] - yaws[0]
    d = np.abs(np.subtract.outer(np.arange(Y), np.arange(Y))); d = np.minimum(d, Y - d) * step   # 각도 차이 (도)
    cost = jump * d                                                                                  # 많이 뛸수록 벌점
    acc = S_all[0].copy(); back = np.zeros((n, Y), int)
    for t in range(1, n):
        cand = acc[:, None] - cost; back[t] = cand.argmax(0); acc = cand.max(0) + S_all[t]
    path = [int(acc.argmax())]
    for t in range(n - 1, 0, -1): path.append(int(back[t][path[-1]]))
    return path[::-1]



def turn_yaws(S_all, yaws, maxstep=70, back=10):
    """사람이 한 방향으로 돌면서 찍는다고 보고 각도를 이어요 (앞뒤 실루엣이 비슷해도 헷갈리지 않게).
    장면마다 0~maxstep도 앞으로(조금 멈추거나 back도 뒤로 흔들리는 건 허용) · 시계/반시계 둘 다 해 보고 점수 높은 쪽"""
    n, Y = len(S_all), len(yaws); step = yaws[1] - yaws[0]; best = None
    for sgn in (1, -1):
        dd = (sgn * (np.arange(Y)[None, :] - np.arange(Y)[:, None])) % Y * step        # i→j로 갈 때 그 방향으로 돈 각도
        dd = np.where(dd > 180 + 360 - back - 1, dd - 360, dd)                           # 살짝 뒤로(−back도)
        ok = (dd >= -back) & (dd <= maxstep); cost = np.where(ok, 0.002 * np.abs(dd), -1e9)
        acc = S_all[0].copy(); bk = np.zeros((n, Y), int)
        for t in range(1, n):
            cand = acc[:, None] + cost; bk[t] = cand.argmax(0); acc = cand.max(0) + S_all[t]
        if best is None or acc.max() > best[0]:
            path = [int(acc.argmax())]
            for t in range(n - 1, 0, -1): path.append(int(bk[t][path[-1]]))
            best = (acc.max(), path[::-1], sgn)
    return best[1], best[2]

def project_colors(base, FR, priors, mir, size=512, power=6.0, log=print):
    """base(모양)에 실제 영상 장면들의 색을 투영. priors = [(장면, 각도, 숙임)] — 각도는 그 장면의 SAM 3D 결과로 찾은 값(앞/뒤를 헷갈리지 않아요)
    점마다 가장 정면으로 본 장면 위주(power가 클수록 '하나 고르기'에 가까움)"""
    V = np.asarray(base.vertices); F = np.asarray(base.faces); Nv = np.asarray(base.vertex_normals); C0 = vcol(base)
    Pb, Nb, Cb = dense(base, 60000, 7); data = []
    for k, y0, p0 in priors:
        img, m = FR.get(k)
        if img is None or not m.any(): continue
        data.append(dict(k=k, img=img, m=m, y0=y0, p0=p0))
    if not data: raise SystemExit('쓸 장면이 없어요')
    acc = np.zeros((len(V), 3)); wsum = np.zeros(len(V)); best = np.zeros(len(V)); used = []
    lum = []
    for d in data:
        mm = d['m']; lum.append(np.median(d['img'][mm].mean(1)) if mm.any() else np.nan)
    ref_l = np.nanmedian(lum)
    for d, L in zip(data, lum):                                         # 각도를 기준 모양에 맞게 ±20도 안에서 다듬고 색을 가져와요
        pt = d['p0']; mc, fc = crop_mask(d['m'], d['img']); bestsc = None
        for dy in range(-20, 21, 4):
            for dp in (-5, 0, 5):
                sil, _, _, _, _ = render(Pb, Cb, rot(d['y0'] + dy, d['p0'] + dp), bool(mir)); sc = iou(sil, mc)
                if bestsc is None or sc > bestsc[0]: bestsc = (sc, d['y0'] + dy, d['p0'] + dp)
        sc_iou, yw, pt = bestsc
        R = rot(yw, pt); dv = view_dir(yw, pt)
        _, _, _, s_small, ctr = render(Pb, Cb, R, bool(mir))             # 기준 화면 배치 (IMG 크기) → size 크기로 키워요
        sc = s_small * size / IMG
        m2, f2 = crop_mask(d['m'], d['img'], size)
        Q = V @ R.T; x = Q[:, 0] * (-1 if mir else 1); y = -Q[:, 1]; z = Q[:, 2]
        u = ((x - ctr[0]) * sc + size / 2).astype(int); v = ((y - ctr[1]) * sc + size / 2).astype(int)
        ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
        Qp = Pb @ R.T; xp = Qp[:, 0] * (-1 if mir else 1); yp = -Qp[:, 1]
        up = ((xp - ctr[0]) * sc + size / 2).astype(int).clip(0, size - 1); vp = ((yp - ctr[1]) * sc + size / 2).astype(int).clip(0, size - 1)
        zb = np.full((size, size), -np.inf, np.float32); np.maximum.at(zb, (vp, up), Qp[:, 2].astype(np.float32))
        zb = cv2.dilate(zb, np.ones((5, 5), np.uint8))
        inner = cv2.erode(m2.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)   # 마스크 가장자리(배경 섞임)는 빼요
        vis = np.zeros(len(V), bool); uu, vv = u.clip(0, size - 1), v.clip(0, size - 1)
        vis[ok] = (z[ok] >= zb[vv[ok], uu[ok]] - 0.015) & inner[vv[ok], uu[ok]]
        w = np.clip(Nv @ dv, 0, 1) ** 2 * vis * np.clip((sc_iou - 0.5) / 0.3, 0.05, 1.0)
        gain = np.clip(ref_l / L, 0.8, 1.25) if np.isfinite(L) and L > 0 else 1.0       # 장면마다 밝기 차이 맞추기
        col = f2[vv, uu] * gain
        wp = w ** power; acc += wp[:, None] * col; wsum += wp; best = np.maximum(best, w)
        used.append(dict(frame=d['k'], yaw=round(yw % 360, 1), pitch=pt, iou=round(sc_iou, 3), painted=round(float((w > 0.2).mean()), 3)))
        log(f'  장면 {d["k"]}: {yw % 360:.0f}도 · 실루엣 겹침 {sc_iou:.2f} · 이 장면 색이 들어간 점 {(w > 0.2).mean() * 100:.0f}%')
    seen = best > 0.15
    C = np.where(seen[:, None], acc / np.maximum(wsum, 1e-12)[:, None], C0)
    # 3) 색을 이웃 점과 살짝 섞어 장면 경계 · 잡티 줄이기 (2번)
    Am = avg_matrix(F, len(V))
    for _ in range(2): C = 0.5 * C + 0.5 * (Am @ C)
    out = trimesh.Trimesh(V, F, vertex_colors=np.c_[np.clip(C, 0, 255).astype(np.uint8), np.full(len(C), 255, np.uint8)], process=False)
    return out, used, float(seen.mean()), bool(mir)



# ---------- ★ 모양: 영상 모든 장면의 실루엣에 맞춰 다듬기 ----------
def frame_yaws(anchors, frames):
    """SAM 3D를 돌린 장면들의 각도(앞/뒤 확실)를 장면 순서대로 이어서, 그 사이 장면들의 각도를 채워요"""
    A = sorted(anchors); ks = [a[0] for a in A]; ys = [A[0][1]]
    for a in A[1:]:                                                     # 각도를 끊김 없이 이어 붙이기 (359 → 2 를 362로)
        d = (a[1] - ys[-1] + 180) % 360 - 180; ys.append(ys[-1] + d)
    ps = [a[2] for a in A]
    return {k: (float(np.interp(k, ks, ys)) % 360, float(np.interp(k, ks, ps))) for k in frames}


def silhouette_refine(base, FR, yaw_of, mirror=False, iters=12, size=256, step=0.6, log=print):
    """기준 3D를 장면마다 그 각도로 돌려 보고, SAM 3 마스크 밖으로 나간 점은 안으로 · 마스크가 남는 윤곽은 밖으로 조금씩.
    장면 전부의 교정을 모아 한 번에 움직이고, 움직임을 이웃끼리 부드럽게 (울퉁불퉁 방지)"""
    V = np.asarray(base.vertices).copy(); F = np.asarray(base.faces); Am = avg_matrix(F, len(V))
    frames = []
    for k, (yw, pt) in yaw_of.items():
        img, m = FR.get(k)
        if img is None or not m.any(): continue
        mc, _ = crop_mask(m, None, size)
        if mc is None: continue
        dout = cv2.distanceTransform((~mc).astype(np.uint8), cv2.DIST_L2, 3)   # 마스크 밖 픽셀: 마스크까지 거리
        din = cv2.distanceTransform(mc.astype(np.uint8), cv2.DIST_L2, 3)        # 마스크 안 픽셀: 가장자리까지 거리
        frames.append(dict(k=k, yaw=yw, pitch=pt, mc=mc, dout=dout, din=din))
    # 각도 다듬기 (±15도 · 기준 모양 기준)
    Pd, _, Cd = dense(trimesh.Trimesh(V, F, process=False), 30000, 3)
    for f in frames:
        mcs, _ = crop_mask(f['mc'], None, IMG); best = None
        for dy in range(-15, 16, 5):
            for dp in (-5, 0, 5):
                sil, _, _, _, _ = render(Pd, Cd, rot(f['yaw'] + dy, f['pitch'] + dp), mirror); sc = iou(sil, mcs)
                if best is None or sc > best[0]: best = (sc, f['yaw'] + dy, f['pitch'] + dp)
        f['iou0'], f['yaw'], f['pitch'] = best
    log(f'  실루엣 맞추기: 영상 장면 {len(frames)}개 · 시작 겹침 평균 {np.mean([f["iou0"] for f in frames]):.3f}')
    for it in range(iters):
        m = trimesh.Trimesh(V, F, process=False); Nv = np.asarray(m.vertex_normals)
        Pd, _, Cd = dense(m, 30000, it)
        disp = np.zeros_like(V); cnt = np.zeros(len(V)); ious = []
        for f in frames:
            R = rot(f['yaw'], f['pitch']); dv = view_dir(f['yaw'], f['pitch'])
            sil, _, _, sc_small, ctr = render(Pd, Cd, R, mirror, size=size); ious.append(iou(sil, f['mc']))
            Q = V @ R.T; x = Q[:, 0] * (-1 if mirror else 1); y = -Q[:, 1]
            u = np.clip(((x - ctr[0]) * sc_small + size / 2).astype(int), 0, size - 1); v = np.clip(((y - ctr[1]) * sc_small + size / 2).astype(int), 0, size - 1)
            nip = Nv - (Nv @ dv)[:, None] * dv[None]; ln = np.linalg.norm(nip, axis=1); nip = nip / (ln[:, None] + 1e-9)   # 화면에서 바깥쪽 방향 (3D)
            outside = ~f['mc'][v, u]
            band = sil & ~cv2.erode(sil.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)              # 3D 그림자의 테두리
            rim = band[v, u] & (np.abs(Nv @ dv) < 0.35) & (ln > 0.5) & ~outside                               # 테두리에 있는 옆면 점
            amt = np.zeros(len(V))
            amt[outside] = -np.minimum(f['dout'][v[outside], u[outside]], 4.0)                                # 밖이면 안으로 (최대 4픽셀)
            amt[rim] = np.minimum(f['din'][v[rim], u[rim]] - 1.0, 4.0).clip(0, None)                          # 마스크가 더 넓으면 밖으로
            use = amt != 0
            disp[use] += (amt[use] / sc_small)[:, None] * nip[use]; cnt[use] += 1
        disp = np.where(cnt[:, None] > 0, disp / np.maximum(cnt, 1)[:, None], 0)
        for _ in range(6): disp = 0.5 * disp + 0.5 * (Am @ disp)        # 움직임을 이웃끼리 부드럽게
        V = V + step * disp
        m = trimesh.Trimesh(V, F, process=False); trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=2); V = np.asarray(m.vertices).copy()
        if it in (0, iters - 1): log(f'    {it + 1}/{iters}: 실루엣 겹침 평균 {np.mean(ious):.3f}')
    out = base.copy(); out.vertices = V
    return out, frames

def main_project(W, g, R, faces=200000, holdout=6, mirror=False, shape=True, log=print):
    t0 = time.time()
    paths = sorted(glob.glob(f'{R}/f*_glb.glb')) or sorted(glob.glob(f'{R}/f*_mesh.glb'))
    if not paths: raise SystemExit(f'SAM 3D Objects 결과가 없어요 ({R})')
    FR = Frames(W, g)
    # 기준 모양 = 정면에 가까우면서 자기 장면과 실루엣이 가장 잘 맞는 장면 3D
    cands = []
    for p in paths:
        k = int(os.path.basename(p).split('_')[0][1:]); img, m = FR.get(k)
        if img is None: continue
        mesh = load_mesh(p, 60000); P, N, C = dense(mesh, 40000, k); mc, fc = crop_mask(m, img)
        fit = fit_angle(P, C, mc, fc); ang = min(fit['yaw'] % 360, 360 - fit['yaw'] % 360)
        cands.append((fit['iou'] - ang / 180, k, p, fit)); log(f'  후보 f{k}: {fit["yaw"]:.0f}도 · 실루엣 겹침 {fit["iou"]:.2f}')
    _, kb, pb, fb = max(cands); base = load_mesh(pb, faces); base0 = base.copy()
    log(f'  기준 모양: f{kb} ({fb["yaw"]:.0f}도) · 면 {len(base.faces):,}개')
    # 색은 SAM 3D를 돌린 장면들에서 가져와요: 그 장면의 SAM 3D 결과는 보인 쪽 색이 영상과 같아서, 앞/뒤를 헷갈리지 않고 각도를 찾을 수 있어요
    # 좌우 뒤집힘: 옷은 대부분 좌우가 비슷해서 실루엣으로는 구분이 안 돼요 → 폰 뒷카메라 영상은 안 뒤집혀 있으니 기본은 안 뒤집음 (셀카 · 웹캠이면 mirror=True)
    priors = []
    for c in cands:
        f = c[3]
        if f['mirror'] != mirror:                                       # 뒤집힌 쪽으로 맞았으면 안 뒤집힌 쪽으로 다시 맞춰요
            img, m = FR.get(c[1]); mesh = load_mesh(c[2], 60000); P, N, C = dense(mesh, 40000, c[1]); mc, fc = crop_mask(m, img)
            best = None
            for yw in range(0, 360, 10):
                for pt in (-10, 0, 10):
                    sil, _, _, _, _ = render(P, C, rot(yw, pt), mirror); sc = iou(sil, mc)
                    if best is None or sc > best[0]: best = (sc, yw, pt)
            f = dict(f, yaw=float(best[1]), pitch=float(best[2]), mirror=mirror)
            # 앞/뒤 헷갈림 막기: 원래 맞춘 각도와 가까운(±90도) 쪽을 써요
        priors.append((c[1], f['yaw'] % 360, f['pitch']))
    mir = mirror
    area = FR.M.reshape(FR.n, -1).sum(1); okf = [k for k in range(FR.n) if area[k] > 0.45 * area.max()]
    test = [k for k in okf if all(abs(k - c[1]) > 1 for c in cands)]
    test = [test[i] for i in np.linspace(0, len(test) - 1, min(holdout, len(test))).astype(int)] if test else []
    fitf = [k for k in okf if k not in test]                             # 평가용으로 남긴 장면은 모양 · 색에 안 써요
    yaw_of = frame_yaws(priors, fitf)
    fy = f'{R}/frame_yaws.json'                                          # 4-2가 정면 3D로 찾아 둔 장면별 각도(한 방향으로 도는 걸 이어서)가 있으면 그걸 써요
    if os.path.exists(fy):
        J = json.load(open(fy)); est = {int(k): v for k, v in J['yaw'].items()}
        if J.get('front') is not None and os.path.exists(f"{R}/f{J['front']}_glb.glb") and J['front'] != kb:
            kb = J['front']; base = load_mesh(f'{R}/f{kb}_glb.glb', faces); base0 = base.copy(); log(f'  기준 모양을 정면 장면 f{kb}로')
        yaw_of = {k: (est[k], 0.0) for k in fitf if k in est} or yaw_of
    if shape:
        base, fr = silhouette_refine(base, FR, yaw_of, mir, log=log)
        yaw_of = {f['k']: (f['yaw'], f['pitch']) for f in fr}            # 다듬은 각도로
    allp = [(k, y, p) for k, (y, p) in sorted(yaw_of.items())]
    log(f'  색을 가져올 영상 장면 {len(allp)}개 (평가용으로 남긴 장면 {len(test)}개)')
    out, used, seen, mir = project_colors(base, FR, allp, mir, log=lambda *a: None)
    yw = sorted(u['yaw'] for u in used); gaps = np.diff(yw + [yw[0] + 360]); big = float(gaps.max())
    # 평가: 색을 가져오지 않은 장면에서 무늬 일치 (SAM 3D Objects 색 그대로 vs 영상 색 입힌 것)
    Ps, _, Cs = dense(base0, 40000, 1); Pf, _, Cf = dense(out, 40000, 1); ev = []
    for k in test:
        img, m = FR.get(k); mc, fc = crop_mask(m, img)
        if mc is None: continue
        a = fit_angle(Ps, Cs, mc, fc, yaws=range(0, 360, 15), pitches=(0,)); b = fit_angle(Pf, Cf, mc, fc, yaws=range(0, 360, 15), pitches=(0,))
        ev.append(dict(frame=k, single=a['iou'], fused=b['iou'], single_color=a['color'], fused_color=b['color'], yaw=b['yaw']))
        log(f'  평가 장면 {k} ({b["yaw"]:.0f}도): 실루엣 겹침 {a["iou"]:.3f} → {b["iou"]:.3f} · 무늬 일치 {a["color"]:.2f} → {b["color"]:.2f}  (장면 하나 그대로 → 합친 것)')
    out.export(f'{R}/merged.glb')
    info = dict(mode='project', garment=g, ref=kb, ref_yaw=fb['yaw'], mirror=mir, views=used, painted=round(seen, 3), biggest_gap_deg=round(big, 1), eval=ev,
                eval_mean=dict(single=round(float(np.mean([e['single'] for e in ev])), 4), fused=round(float(np.mean([e['fused'] for e in ev])), 4),
                               single_color=round(float(np.mean([e['single_color'] for e in ev])), 3), fused_color=round(float(np.mean([e['fused_color'] for e in ev])), 3)) if ev else None,
                faces=len(out.faces), seconds=round(time.time() - t0, 1))
    json.dump(info, open(f'{R}/merge.json', 'w'), ensure_ascii=False, indent=1)
    log(f'  실제 영상 색이 들어간 점 {seen * 100:.0f}% (나머지는 SAM 3D 색 그대로)' + (f' · ⚠ 각도가 {big:.0f}도 비어 있어요' if big > 100 else ''))
    if ev: e = info['eval_mean']; log(f'  평가 평균 (안 쓴 장면 {len(ev)}개): 실루엣 겹침 {e["single"]:.3f} → {e["fused"]:.3f} · 무늬 일치 {e["single_color"]:.2f} → {e["fused_color"]:.2f}  (장면 하나 그대로 → 합친 것 · 1에 가까울수록 좋아요)')
    log(f'  저장: {R}/merged.glb · merge.json · {time.time() - t0:.0f}초')
    return info

# ---------- ★★ 기본: 3D끼리 맞추고 · 부분마다 정면으로 본 3D의 색 하나 고르기 (모양은 안 건드려요) ----------
# project 방식(영상 실루엣에 모양 맞추기 + 영상 색 투영)이 실제 영상에서 더 나빠진 이유:
#   사람이 돌면서 팔 · 모자 위치가 장면마다 달라요 → 단단한 3D 하나를 모든 장면 실루엣에 맞추면 서로 다른 요구가 부딪혀 쭈글쭈글해지고,
#   각도만 대충 맞춘 채 영상 색을 투영하면 몇 픽셀씩 어긋나 무늬가 번져요.
# 그래서: 모양은 정면 SAM 3D 그대로 · 다른 각도 SAM 3D(그 장면에선 보인 쪽 색이 진짜)를 3D끼리 맞춘 뒤(ICP),
#   기준 3D의 점마다 '그 점을 가장 정면으로 본 3D' 하나의 색만 가져와요 (섞지 않음 · 경계 몇 줄만 부드럽게)
#   합친 게 평가에서 더 나쁘면 정면 하나를 그대로 저장해요 (나빠지는 일은 없게)
def align_mesh(Pk, Ck, Pb, th, mc, fc, mirror=False, inits=range(0, 360, 45)):
    """Pk(다른 장면 SAM 3D 점)를 기준 점들 Pb에 ICP로 맞춰요. 시작 각도 8개로 해 보고,
    맞춘 결과를 그 장면 각도 th(기준 3D 기준)에서 그려 영상 장면(마스크 · 무늬)과 가장 잘 맞는 걸 골라요
    (옷은 앞뒤 모양이 비슷해서 모양만으로 고르면 앞/뒤를 헷갈려요 — 그 3D의 보인 쪽 색은 영상과 같으니 색으로 가려요)"""
    best = None; tree = cKDTree(Pb); R = rot(th)
    lab = cv2.cvtColor(np.clip(fc, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)[..., 0]
    for y0 in inits:
        A0 = np.eye(4); A0[:3, :3] = rot(y0)
        M_, _, _ = trimesh.registration.icp(Pk, Pb, initial=A0, threshold=1e-6, max_iterations=40, reflection=False, translation=True, scale=True)
        Q = trimesh.transform_points(Pk, M_); err = float((np.median(tree.query(Q)[0]) + np.median(cKDTree(Q).query(Pb)[0])) / 2)
        sil, img, _, _, _ = render(Q, Ck, R, mirror); s_iou = iou(sil, mc); both = sil & mc; s_col = 0.0
        if both.sum() > 30:
            x = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(float)[..., 0][both]; y = lab[both]
            x = x - x.mean(); y = y - y.mean(); s_col = float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-6))
        sc = s_iou + 0.5 * s_col - 5 * err
        if best is None or sc > best[0]: best = (sc, M_, err, s_iou, s_col)
    return best


def main_pick(W, g, R, faces=200000, holdout=6, mirror=False, log=print):
    t0 = time.time()
    paths = sorted(glob.glob(f'{R}/f*_glb.glb')) or sorted(glob.glob(f'{R}/f*_mesh.glb'))
    if not paths: raise SystemExit(f'SAM 3D Objects 결과가 없어요 ({R})')
    FR = Frames(W, g); cand = {}
    for p in paths:                                                          # 장면마다 그 SAM 3D가 영상과 맞는 각도 (좌우 뒤집힘은 고정)
        k = int(os.path.basename(p).split('_')[0][1:]); img, m = FR.get(k)
        if img is None: continue
        mc, fc = crop_mask(m, img)
        if mc is None: continue
        mesh = load_mesh(p, 60000); P, N, C = dense(mesh, 40000, k)
        cand[k] = dict(p=p, fit=fit_angle(P, C, mc, fc, mirrors=(mirror,)))
    if not cand: raise SystemExit('쓸 장면이 없어요')
    fy = f'{R}/frame_yaws.json'; J = json.load(open(fy)) if os.path.exists(fy) else {}
    est = {int(k): float(v) for k, v in J.get('yaw', {}).items()}
    kb = J.get('front') if J.get('front') in cand else max(cand, key=lambda k: cand[k]['fit']['iou'] - min(cand[k]['fit']['yaw'] % 360, 360 - cand[k]['fit']['yaw'] % 360) / 180)
    base = load_mesh(cand[kb]['p'], faces); base0 = base.copy(); fb = cand[kb]['fit']
    V = np.asarray(base.vertices); Fc = np.asarray(base.faces); Nv = np.asarray(base.vertex_normals); C0 = vcol(base)
    Pb, Nb, Cb = dense(base, 40000, 11)
    if kb not in est: est[kb] = fb['yaw']
    log(f'  기준 모양: f{kb} (정면 SAM 3D 그대로 · 면 {len(Fc):,}개)')
    # 기준 3D 각도에서 본 장면 k의 각도: frame_yaws.json(한 방향으로 돈 걸 이은 값) · 없으면 기준 3D를 그 장면에 맞춰 찾아요
    yb = est[kb]; views = [dict(k=kb, d=view_dir(yb), P=Pb, N=Nb, C=Cb, err=0.0, yaw=0.0)]
    ths = {}
    for k in sorted(cand):
        if k == kb: continue
        if k in est: ths[k] = est[k]
        else: img, m = FR.get(k); mc, fc = crop_mask(m, img); ths[k] = fit_angle(Pb, Cb, mc, fc, mirrors=(mirror,))['yaw']   # 이 장면에서 기준 3D가 돌아간 각도
    pick = {}                                                                # 60도 구간마다 SAM 3D가 자기 장면과 가장 잘 맞은 것 하나 (최대 5개 · 시간 아끼기)
    for k, th in ths.items():
        sec = int(round(((th - yb) % 360) / 60)) % 6
        if sec == 0: continue                                                # 정면 구간은 기준 3D가 이미 봤어요
        if sec not in pick or cand[k]['fit']['iou'] > cand[pick[sec]]['fit']['iou']: pick[sec] = k
    log('  다른 각도 SAM 3D: ' + ' · '.join(f'f{k} ({(ths[k] - yb) % 360:.0f}도)' for k in sorted(pick.values())))
    for k in sorted(pick.values()):
        img, m = FR.get(k); mc, fc = crop_mask(m, img); th = ths[k]
        mk = load_mesh(cand[k]['p'], 60000); Pk, Nk, Ck = dense(mk, 40000, k)
        sc, M_, err, s_iou, s_col = align_mesh(Pk, Ck, Pb, th, mc, fc, mirror)
        Rl = M_[:3, :3] / np.cbrt(abs(np.linalg.det(M_[:3, :3])))
        ok = err < 0.03 and s_iou > 0.6
        log(f'  f{k}: {(th - yb) % 360:.0f}도 돈 장면 · 3D 맞춤 거리 {err * 100:.1f}% (키 대비) · 그 장면과 실루엣 {s_iou:.2f} · 무늬 {s_col:.2f}' + ('' if ok else ' → 잘 안 맞아서 빼요'))
        if ok: views.append(dict(k=k, d=view_dir(th), P=trimesh.transform_points(Pk, M_), N=Nk @ Rl.T, C=Ck, err=err, yaw=round((th - yb) % 360, 1)))
    # 점마다 점수 = 그 3D 카메라가 이 점을 얼마나 정면으로 봤나 (그 3D에서도 보인 쪽 점이어야 하고, 가까이 있어야 해요)
    S = np.full((len(views), len(V)), -9.0); COL = np.zeros((len(views), len(V), 3))
    S[0] = Nv @ views[0]['d'] + 0.1; COL[0] = C0                              # 기준 3D 자기 색은 조금 우대 (괜히 바꾸지 않게)
    for i, vw in enumerate(views[1:], 1):
        dd, j = cKDTree(vw['P']).query(V)
        good = (dd < 0.02) & ((vw['N'][j] @ vw['d']) > 0.25)
        S[i] = np.where(good, Nv @ vw['d'], -9.0); COL[i] = vw['C'][j]
    # 밝기 맞추기: 기준 3D도 · 그 3D도 정면으로 본 점들끼리 밝기 비율
    for i in range(1, len(views)):
        both = (S[0] > 0.4) & (S[i] > 0.4)
        if both.sum() > 200:
            gn = np.clip(np.median(C0[both].mean(1)) / max(np.median(COL[i][both].mean(1)), 1), 0.75, 1.33); COL[i] *= gn
    win = S.argmax(0); top = S.max(0); win[top < 0.2] = 0                     # 아무도 제대로 못 본 점은 기준 3D(SAM 3D) 색 그대로
    C = COL[win, np.arange(len(V))]
    Am = avg_matrix(Fc, len(V)); onehot = np.eye(len(views))[win]
    seam = (Am @ onehot).max(1) < 0.999                                      # 이웃과 고른 3D가 다른 점 = 경계
    band = (Am @ (Am @ seam.astype(float))) > 0
    for _ in range(3): C = np.where(band[:, None], 0.5 * C + 0.5 * (Am @ C), C)
    out = trimesh.Trimesh(V, Fc, vertex_colors=np.c_[np.clip(C, 0, 255).astype(np.uint8), np.full(len(C), 255, np.uint8)], process=False)
    share = {int(views[i]['k']): round(float((win == i).mean()), 3) for i in range(len(views))}
    log('  부분별로 고른 3D: ' + ' · '.join(f'f{k} {v * 100:.0f}%' for k, v in share.items()))
    # 평가: SAM 3D를 안 돌린 영상 장면들에서 무늬 일치 (정면 하나 그대로 vs 합친 것). 모양은 같으니 실루엣은 거의 같아요
    area = FR.M.reshape(FR.n, -1).sum(1); okf = [k for k in range(FR.n) if area[k] > 0.45 * area.max()]
    test = [k for k in okf if all(abs(k - c) > 1 for c in cand)]
    test = [test[i] for i in np.linspace(0, len(test) - 1, min(holdout, len(test))).astype(int)] if test else []
    Ps, _, Cs = dense(base0, 40000, 1); Pf, _, Cf = dense(out, 40000, 1); ev = []
    for k in test:
        img, m = FR.get(k); mc, fc = crop_mask(m, img)
        if mc is None: continue
        a = fit_angle(Ps, Cs, mc, fc, yaws=range(0, 360, 15), pitches=(0,), mirrors=(mirror,)); b = fit_angle(Pf, Cf, mc, fc, yaws=range(0, 360, 15), pitches=(0,), mirrors=(mirror,))
        ev.append(dict(frame=k, single=a['iou'], fused=b['iou'], single_color=a['color'], fused_color=b['color'], yaw=b['yaw']))
        log(f'  평가 장면 {k} ({b["yaw"]:.0f}도): 무늬 일치 {a["color"]:.2f} → {b["color"]:.2f}  (정면 하나 → 합친 것)')
    em = dict(single=round(float(np.mean([e['single'] for e in ev])), 4), fused=round(float(np.mean([e['fused'] for e in ev])), 4),
              single_color=round(float(np.mean([e['single_color'] for e in ev])), 3), fused_color=round(float(np.mean([e['fused_color'] for e in ev])), 3)) if ev else None
    fallback = bool(em and em['fused_color'] < em['single_color'] - 0.02)
    (base0 if fallback else out).export(f'{R}/merged.glb')
    info = dict(mode='pick', garment=g, ref=kb, ref_yaw=fb['yaw'], mirror=mirror, fallback=fallback, share=share,
                views=[dict(frame=int(v['k']), yaw=v['yaw'], err=round(v['err'], 4)) for v in views],
                eval=ev, eval_mean=em, faces=len(Fc), seconds=round(time.time() - t0, 1))
    json.dump(info, open(f'{R}/merge.json', 'w'), ensure_ascii=False, indent=1)
    if em: log(f'  평가 평균 (안 쓴 장면 {len(ev)}개): 무늬 일치 {em["single_color"]:.2f} → {em["fused_color"]:.2f} · 실루엣 {em["single"]:.3f} → {em["fused"]:.3f}  (정면 하나 → 합친 것)')
    if fallback: log('  ⚠ 합친 게 평가에서 더 나빠서, 정면 SAM 3D 하나를 그대로 merged.glb로 저장했어요')
    log(f'  저장: {R}/merged.glb · merge.json · {time.time() - t0:.0f}초')
    return info


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('W'); ap.add_argument('g'); ap.add_argument('R')
    ap.add_argument('--faces', type=int, default=200000); ap.add_argument('--holdout', type=int, default=6)
    ap.add_argument('--mirror', action='store_true'); ap.add_argument('--no-shape', action='store_true')
    ap.add_argument('--mode', default='pick', choices=['pick', 'project'])   # project = 이전 방식 (실루엣에 모양 맞추기 + 영상 색 투영)
    a = ap.parse_args()
    if a.mode == 'pick': main_pick(a.W, a.g, a.R, a.faces, a.holdout, a.mirror)
    else: main_project(a.W, a.g, a.R, a.faces, a.holdout, a.mirror, not a.no_shape)
