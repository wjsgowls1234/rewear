# 3단계. 장면별 부위 지도를 3D 옷으로 옮기기 (여러 장면 다수결)
#   장면마다 3D 옷을 그 각도로 돌려 실루엣을 겹치고, 그 장면에서 보이는 가우시안 점에 부위 표를 준다.
#   표의 무게 = 그 면을 얼마나 정면으로 봤는지 × 각도 맞춤 점수. 가려진 점은 표를 받지 않는다.
#   표가 없는 점은 이웃을 따라가고, 부위를 덩어리로 나누어 이름을 붙인다 (sleeve_L, pocket_R_front 등).
#   왼쪽과 오른쪽은 입은 사람 기준. 문제: 팔이 장면마다 움직이면 소매 표가 몸판에 찍힌다.
# usage: python rewear_parts_3d.py <W> <garment> <D> [--ply <gaussian ply>] [--min_iou 0.6]
#   → <D>/parts/gs_parts.npz (점마다 part · inst 번호) · gs_parts.json (부위 · 덩어리 목록 · 장면별 각도) · gs_parts_color.ply (부위 색 · 확인용)
import os, sys, json, argparse, time
import numpy as np, cv2, trimesh
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from plyfile import PlyData, PlyElement
sys.path.insert(0, '/content'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rewear_s3o_merge as MG

ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # v_glb = v_ply @ ZUP
S = 512
SIDED = {'sleeve', 'cuff', 'pocket', 'drawstring', 'epaulette', 'lapel', 'logo', 'applique'}   # 왼 / 오른쪽으로 나눌 부위
FB = {'pocket', 'logo', 'applique'}                                                                # 앞 / 뒤도 나눌 부위


def crop_params(mask, size):
    ys, xs = np.where(mask); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max(); s = (size * 0.9) / (y1 - y0 + 1)
    return s, np.array([size / 2 - (x0 + x1) / 2 * s, size / 2 - (y0 + y1) / 2 * s])


def ecc(tpl, img):
    W = np.eye(2, 3, dtype=np.float32)
    try:
        a = cv2.GaussianBlur(tpl.astype(np.float32), (0, 0), 3); b = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 3)
        _, W = cv2.findTransformECC(a, b, W, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), None, 5)
    except cv2.error: pass
    return W


def pattern(P, C, yaw, pitch, mc, fc):
    sil_, img_, _, _, _ = MG.render(P, C, MG.rot(yaw, pitch), False); both = sil_ & mc
    if both.sum() < 50: return -1.0
    a_ = cv2.cvtColor(np.clip(img_, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(float)[both]; b_ = cv2.cvtColor(np.clip(fc, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(float)[both]
    a_ -= a_.mean(); b_ -= b_.mean(); return float((a_ * b_).sum() / (np.sqrt((a_ * a_).sum() * (b_ * b_).sum()) + 1e-6))


_CASC = None


def has_face(img, mk):
    """그 장면에 얼굴(정면)이 보이는지 · 옷보다 위쪽에 있는 얼굴만 (로고 · 무늬를 얼굴로 잘못 보지 않게)"""
    global _CASC
    if _CASC is None:
        import glob as _g
        cands = [getattr(getattr(cv2, 'data', None), 'haarcascades', '') + 'haarcascade_frontalface_default.xml'] + _g.glob('/usr/share/opencv*/haarcascades/haarcascade_frontalface_default.xml') + _g.glob('/content/**/haarcascade_frontalface_default.xml', recursive=False)
        _CASC = next((c for c in (cv2.CascadeClassifier(p) for p in cands if os.path.exists(p)) if not c.empty()), False)
        if _CASC is False: print('  (얼굴 찾기 파일이 없어서 앞/뒤는 무늬로만 판단해요)', flush=True)
    if _CASC is False: return False
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)); H_ = g.shape[0]
    fs = _CASC.detectMultiScale(g, 1.1, 4, minSize=(max(20, H_ // 30),) * 2)
    ys = np.where(mk.any(1))[0]; cy = (ys.min() + ys.max()) / 2 if len(ys) else H_
    return any(y + h / 2 < cy for x, y, w, h in fs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('W'); ap.add_argument('g'); ap.add_argument('D')
    ap.add_argument('--ply', default=''); ap.add_argument('--min_iou', type=float, default=0.6)
    a = ap.parse_args(); out = f'{a.D}/parts'; t0 = time.time()
    Z = np.load(f'{out}/parts_{a.g}.npz'); LAB, LEG = Z['labels'], [str(x) for x in Z['legend']]
    ply = a.ply or next(p for p in (f'{a.D}/mv_sam3d_gs_final.ply', f'{a.D}/mv_sam3d_gs_filled.ply', f'{a.D}/mv_sam3d_gs.ply') if os.path.exists(p))
    v = PlyData.read(ply).elements[0].data; Xg = np.stack([v['x'], v['y'], v['z']], 1).astype(float) @ ZUP; NG = len(Xg)
    mesh_p = f'{a.D}/mv_sam3d_raw.glb' if os.path.exists(f'{a.D}/mv_sam3d_raw.glb') else f'{a.D}/mv_sam3d.glb'
    s_ = trimesh.load(mesh_p, process=False); m = (s_.to_geometry() if hasattr(s_, 'to_geometry') else s_.dump(concatenate=True)) if isinstance(s_, trimesh.Scene) else s_
    try: vc = np.asarray(m.visual.to_color().vertex_colors if m.visual.kind == 'texture' else m.visual.vertex_colors)[:, :3]
    except Exception: vc = np.full((len(m.vertices), 3), 180, np.uint8)
    if len(vc) != len(m.vertices): vc = np.full((len(m.vertices), 3), 180, np.uint8)
    mesh = trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), vertex_colors=np.c_[vc, np.full(len(vc), 255)], process=False)
    Pf, Nf, Cf = MG.dense(mesh, 40000, 3); Pd, Nd, Cd = MG.dense(mesh, 200000, 5)
    NGn = Nd[cKDTree(Pd).query(Xg)[1]]                                          # 가우시안마다 가장 가까운 겉면의 법선
    hgt = np.ptp(Pd[:, 1]); eps = 0.02 * hgt
    print(f'  가우시안 {NG:,}개 ({os.path.basename(ply)}) · 부위 {", ".join(LEG[1:])} · 장면 {len(LAB)}개', flush=True)
    J = json.load(open(f'{a.D}/frame_yaws.json')) if os.path.exists(f'{a.D}/frame_yaws.json') else {}
    lab_front = next((int(k) for k, d in J.get('views_manual', {}).items() if d == 'front'), J.get('front'))
    FR = MG.Frames(a.W, a.g); votes = np.zeros((NG, len(LEG)), np.float32); rep = []; fronts = []
    BY = {int(k): float(v) for k, v in (J.get('yaw') or {}).items()} if J.get('source') == 'body' else {}
    VIEWS = [int(x) for x in J.get('views', []) if int(x) in BY] if BY else []
    SIGN = 1
    if VIEWS:                                                                    # 몸 각도 → 3D 각도: 도는 방향(부호)만 옆 장면들로 정해요
        kf0 = int(J.get('front', VIEWS[0])); tot = {1: 0.0, -1: 0.0}
        for k in VIEWS:
            rel_ = (BY[k] - BY[kf0]) % 360
            if not (30 <= rel_ <= 150 or 210 <= rel_ <= 330): continue
            img, mk = FR.get(k)
            if img is None or mk.sum() < 500: continue
            mc, fc = MG.crop_mask(mk, img)
            for sg in (1, -1):
                ff = MG.fit_angle(Pf, Cf, mc, fc, yaws=[(sg * rel_ + d) % 360 for d in (-10, 0, 10)], pitches=(0,), refine=False, mirrors=(False,))
                tot[sg] += ff['iou'] + pattern(Pf, Cf, ff['yaw'], ff['pitch'], mc, fc)
        SIGN = 1 if tot[1] >= tot[-1] else -1
        print(f'  몸 각도로 장면 {len(VIEWS)}개만 써요 ({" · ".join(f"f{k}" for k in VIEWS)}) · 도는 방향 {"+" if SIGN > 0 else "−"} (맞춤 점수 + {tot[1]:.2f} / − {tot[-1]:.2f})', flush=True)
    FACE = {}
    for k in range(min(len(LAB), FR.n)):                                         # 장면마다 얼굴이 보이는지 먼저 (앞/뒤 판단용)
        img, mk = FR.get(k)
        if img is not None and mk.sum() >= 500: FACE[k] = has_face(img, mk)
    print('  얼굴 보인 장면: ' + (', '.join(str(k) for k, v_ in FACE.items() if v_) or '없음 (앞/뒤는 무늬로만 판단)'), flush=True)
    for k in (VIEWS or range(min(len(LAB), FR.n))):
        img, mk = FR.get(k)
        if img is None or mk.sum() < 500 or k >= len(LAB): continue
        mc, fc = MG.crop_mask(mk, img)
        if VIEWS:                                                                # 몸 각도 ±15도만 · 앞/뒤 뒤집기 판단은 필요 없어요
            base = SIGN * ((BY[k] - BY[kf0]) % 360)
            f = MG.fit_angle(Pf, Cf, mc, fc, yaws=[(base + d) % 360 for d in range(-15, 16, 5)], pitches=(-10, 0, 10), mirrors=(False,))
            flip = False; face = FACE.get(k, False)
            if f['iou'] < a.min_iou: rep.append(dict(frame=k, yaw=f['yaw'], iou=f['iou'], used=False)); print(f'  장면 {k}: 겹침이 약해서 건너뜀 ({f["iou"]:.2f})', flush=True); continue
        else: f = MG.fit_angle(Pf, Cf, mc, fc, yaws=range(0, 360, 10), pitches=(-10, 0, 10), mirrors=(False,))
        if not VIEWS: p1, p2 = pattern(Pf, Cf, f['yaw'], f['pitch'], mc, fc), pattern(Pf, Cf, (f['yaw'] + 180) % 360, f['pitch'], mc, fc)
        flip = (p2 > p1 + 0.03) if not VIEWS else False
        if flip: f = dict(f, yaw=(f['yaw'] + 180) % 360)
        face = FACE.get(k, False); far = any(FACE.values()) and min([abs(k - j) for j, v_ in FACE.items() if v_]) >= 2   # 얼굴 보인 장면에서 2장면 이상 떨어지면 등 쪽일 가능성
        rel = ((f['yaw'] + 180) % 360) - 180                                     # 3D의 앞(+z)은 0도
        if not VIEWS and ((face and abs(rel) > 100) or (not face and far and abs(rel) < 60)): f = dict(f, yaw=(f['yaw'] + 180) % 360); flip = not flip   # 실루엣은 앞뒤가 같아서 얼굴로 앞/뒤를 정해요
        if f['iou'] < a.min_iou: rep.append(dict(frame=k, yaw=f['yaw'], iou=f['iou'], used=False)); print(f'  장면 {k}: 각도 맞춤이 약해서 건너뜀 (겹침 {f["iou"]:.2f})', flush=True); continue
        R = MG.rot(f['yaw'], f['pitch'])
        sil, _, dep, scale, center = MG.render(Pd, Cd, R, False, size=S)
        dep = cv2.dilate(np.where(np.isfinite(dep), dep, -1e9).astype(np.float32), np.ones((3, 3), np.uint8))   # 점 사이 빈칸 메움
        mcS, _ = MG.crop_mask(mk, img, S); Wm = ecc(sil, mcS); cs, co = crop_params(mk, S)
        Q = Xg @ R.T; u = (Q[:, 0] - center[0]) * scale + S / 2; w_ = (-Q[:, 1] - center[1]) * scale + S / 2
        ui, vi = np.clip(u.astype(int), 0, S - 1), np.clip(w_.astype(int), 0, S - 1)
        vis = (u >= 0) & (u < S) & (w_ >= 0) & (w_ < S) & (Q[:, 2] >= dep[vi, ui] - eps)
        pc = (Wm @ np.c_[u, w_, np.ones(NG)].T).T; x = ((pc[:, 0] - co[0]) / cs); y = ((pc[:, 1] - co[1]) / cs)
        Lk = LAB[k]; sx, sy = Lk.shape[1] / mk.shape[1], Lk.shape[0] / mk.shape[0]
        xi, yi = (x * sx).astype(int), (y * sy).astype(int); inb = vis & (xi >= 0) & (xi < Lk.shape[1]) & (yi >= 0) & (yi < Lk.shape[0])
        lab = np.zeros(NG, np.uint8); lab[inb] = Lk[yi[inb], xi[inb]]
        facing = np.clip(NGn @ MG.view_dir(f['yaw'], f['pitch']), 0, 1); wgt = facing * f['iou']
        ok = inb & (lab > 0); np.add.at(votes, (np.where(ok)[0], lab[ok]), wgt[ok])
        rep.append(dict(frame=k, yaw=f['yaw'], pitch=f['pitch'], iou=f['iou'], flip=bool(flip), face=bool(face), visible=int(vis.sum()), voted=int(ok.sum()), used=True))
        print(f'  장면 {k}: 각도 {f["yaw"]:.0f}도 · 겹침 {f["iou"]:.2f}' + (' · 얼굴 보임' if face else '') + (' · 앞/뒤 뒤집음' if flip else '') + f' · 표 받은 점 {ok.sum():,}', flush=True)
    # 점마다 다수결 → 표 없는 점은 이웃을 따라가고 → 이웃끼리 한 번 다듬기
    has = votes.sum(1) > 0; part = np.where(has, votes.argmax(1), 0).astype(np.uint8)
    SMALL = [i for i, nm in enumerate(LEG) if nm in ('pocket', 'logo', 'cuff', 'hem', 'drawstring', 'applique', 'zipper')]
    if SMALL:                                                                    # 작은 부위는 한두 장면에서만 보여서 다수결에 묻혀요 → 1등의 35% 이상이면 그 부위
        top = votes.max(1); sv = votes[:, SMALL]; bi = sv.argmax(1); bv = sv[np.arange(NG), bi]
        take = has & (bv > 0) & (bv >= 0.35 * top); part[take] = np.array(SMALL, np.uint8)[bi[take]]
        print('  작은 부위 지킴: ' + ' · '.join(f'{LEG[s_]} {int((part == s_).sum()):,}점' for s_ in SMALL), flush=True)
    tree = cKDTree(Xg)
    if (~has).any() and has.any():
        _, nn = cKDTree(Xg[has]).query(Xg[~has]); part[~has] = part[has][nn]
    _, nb = tree.query(Xg, k=10)
    cnt = np.zeros((NG, len(LEG)), np.int32)
    for j in range(nb.shape[1]): np.add.at(cnt, (np.arange(NG), part[nb[:, j]]), 1)
    sm = part.copy(); part = cnt.argmax(1).astype(np.uint8)
    if SMALL:
        keep = np.isin(sm, SMALL) & (cnt[np.arange(NG), sm] >= 3); part[keep] = sm[keep]   # 작은 부위는 이웃 3개 이상이 같으면 지켜요
    part[part == 0] = 1                                                          # 옷 점인데 배경으로 남은 건 몸판으로
    # 왼쪽 / 오른쪽 · 앞 / 뒤: 정면 장면의 카메라 방향 = 옷의 앞
    fronts = [0.0]                                                              # MV-SAM3D 3D는 앞이 +z (5번 셀 그림의 front = 0도)
    fdir = MG.view_dir(fronts[0], 0); fdir[1] = 0; fdir /= np.linalg.norm(fdir) + 1e-9
    left = -np.cross(fdir, [0, 1.0, 0]); cen = (Xg.min(0) + Xg.max(0)) / 2
    sp = float(np.median(tree.query(Xg[::max(1, NG // 20000)], k=2)[0][:, 1]))
    inst = np.zeros(NG, np.uint16); INST = [dict(id=0, name='body', part='body', count=int((part == 1).sum()))]
    for li, nm in enumerate(LEG):
        if li < 2: continue
        idx = np.where(part == li)[0]
        if len(idx) < 30: continue
        if nm in SIDED:                                                          # 덩어리로 나눠서 (왼 · 오른 소매처럼)
            pairs = cKDTree(Xg[idx]).query_pairs(3.0 * sp, output_type='ndarray')
            g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(idx), len(idx))) if len(pairs) else coo_matrix((len(idx), len(idx)))
            nc, cl = connected_components(g, directed=False); sizes = np.bincount(cl, minlength=nc)
            big = np.where(sizes >= max(30, 0.05 * len(idx)))[0]
            if len(big) == 0: big = np.array([sizes.argmax()])
            small_ = ~np.isin(cl, big)
            if small_.any():                                                     # 작은 조각은 가까운 큰 덩어리로
                bi = np.where(~small_)[0]; _, nn = cKDTree(Xg[idx[bi]]).query(Xg[idx[small_]]); cl[small_] = cl[bi][nn]
            groups = [idx[cl == c] for c in big]
        else: groups = [idx]
        names = {}
        for gi in groups:
            c = Xg[gi].mean(0); sd = float((c - cen) @ left); fb = float((c - cen) @ fdir)
            tag = nm + ((('_L' if sd > 0.04 * hgt else '_R' if sd < -0.04 * hgt else '_C')) if nm in SIDED else '') + ((('_front' if fb >= 0 else '_back')) if nm in FB else '')
            names[tag] = names.get(tag, 0) + 1; tag = tag if names[tag] == 1 else f'{tag}{names[tag]}'
            iid = len(INST); inst[gi] = iid
            INST.append(dict(id=iid, name=tag, part=nm, count=int(len(gi)), centroid=[round(float(t), 4) for t in c @ ZUP.T], side=round(sd / hgt, 3), front=round(fb / hgt, 3)))
    np.savez_compressed(f'{out}/gs_parts.npz', part=part, inst=inst, legend=np.array(LEG), inst_names=np.array([i['name'] for i in INST]))
    json.dump(dict(garment=a.g, ply=ply, n_gaussians=int(NG), legend=LEG, instances=INST, front_yaw=float(fronts[0]),
                   coords='점 순서 = ply 순서 · centroid는 ply 좌표(z가 위)', frames=rep), open(f'{out}/gs_parts.json', 'w'), ensure_ascii=False, indent=1)
    # 확인용: 덩어리마다 색을 칠한 ply (왼쪽은 밝게 · 오른쪽은 어둡게)
    PAL = np.array([(0, 0, 0), (200, 200, 200), (230, 80, 80), (80, 160, 240), (250, 200, 40), (120, 210, 90), (200, 90, 220), (60, 200, 200), (240, 140, 60), (150, 110, 70), (255, 120, 180), (90, 90, 230), (180, 230, 120), (70, 70, 70), (230, 230, 120), (120, 60, 160)], float) / 255
    col = PAL[part % len(PAL)].copy()
    for it in INST[1:]:
        if '_R' in it['name']: col[inst == it['id']] *= 0.6
    v2 = v.copy(); dc = (col - 0.5) / 0.28209479
    for i in range(3): v2[f'f_dc_{i}'] = dc[:, i]
    for nm_ in [n for n in v2.dtype.names if n.startswith('f_rest_')]: v2[nm_] = 0
    PlyData([PlyElement.describe(v2, 'vertex')]).write(f'{out}/gs_parts_color.ply')
    man = J.get('views_manual', {}); yaw_of = {r['frame']: r['yaw'] for r in rep if r.get('used')}
    EXP = dict(front=0, right=90, back=180, left=270)                            # 4-3에서 사람이 고른 방향과 맞춘 각도 비교 (차이 ±30도 안이면 OK)
    if man: print('  각도 점검 (기대 → 맞춘 각도): ' + ' · '.join(f'f{k}({d}) {EXP[d]} → {yaw_of[int(k)]:.0f}도' + (' ✓' if abs(((yaw_of[int(k)] - EXP[d]) + 180) % 360 - 180) <= 30 else ' ✗') for k, d in man.items() if int(k) in yaw_of and d in EXP), flush=True)
    used = sum(r.get('used', False) for r in rep)
    print(f'  장면 {used}/{len(rep)}개로 투표 · 표 받은 점 {has.mean():.0%} · {time.time() - t0:.0f}초', flush=True)
    print('  덩어리: ' + ', '.join(f'{i["name"]} {i["count"]:,}' for i in INST), flush=True)
    print(f'  저장: {out}/gs_parts.npz · gs_parts.json · gs_parts_color.ply', flush=True)


if __name__ == '__main__':
    main()
