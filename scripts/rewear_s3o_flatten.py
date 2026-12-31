# REWEAR 스캔한 옷 그대로의 패턴 (조각마다 vid = s3o_cut.npz 꼭짓점 번호도 저장): SAM3D 메쉬 → 겉면 한 겹 → 솔기 자르기 → 펼치기 → 정리본
#   ① 겉면 한 겹 (rewear_s3o_shell.py): SAM3D 메쉬는 천 두께가 있는 닫힌 껍데기 → 안쪽 면을 걷어내고 겉면만 · 2만 면 정리
#   ② 솔기 자리 (rewear_s3o_seg.py): 겨드랑이 · 목 · 밑위를 메쉬 모양으로 찾고, 앞/뒤는 칸마다 가운데 깊이 → 부드럽게
#      각 솔기를 등고선으로 만들어 삼각형 가운데를 자름 → 조각 테두리가 반듯함
#   ③ 펼치기: LSCM → ARAP (rewear_flatten.py) · 원래 구멍 가장자리(목 · 밑단 · 소매 끝)만 40번 다듬기
#   ④ 정리본 (rewear_s3o_clean.py): 좌우 같은 조각은 좌우 평균 · 잔굴곡 지우기 · 시접 1cm → s3o_compare.png · DXF
#   색: 가우시안 색을 조각에 칠함 (로고 · 주머니 자리) · 결과: <D>/flat/s3o_pattern.json · s3o_pattern.png · s3o_compare.png · outer_layer.glb
# usage: python rewear_s3o_flatten.py <scan dir W> <garment> [--D 옷 폴더] [--faces 20000] [--photo_scan 폴더(rewear_flatten.py 있는 곳)]
import os, sys, json, argparse, time
import numpy as np, trimesh
from scipy.spatial import cKDTree
try: from plyfile import PlyData
except Exception: PlyData = None

ZUP = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
TORSO = ('body', 'pocket', 'logo', 'drawstring', 'applique', 'zipper')
KO = {'front': '앞판', 'back': '뒷판', 'sleeve_L': '왼 소매', 'sleeve_R': '오른 소매', 'sleeve_L_f': '왼 소매 앞', 'sleeve_L_b': '왼 소매 뒤', 'sleeve_R_f': '오른 소매 앞', 'sleeve_R_b': '오른 소매 뒤',
      'cuff_L': '왼 소매단', 'cuff_R': '오른 소매단', 'hood_L': '후드 왼쪽', 'hood_R': '후드 오른쪽', 'hem_f': '밑단 앞', 'hem_b': '밑단 뒤', 'hem': '밑단 밴드',
      'leg_L_f': '왼 다리 앞', 'leg_L_b': '왼 다리 뒤', 'leg_R_f': '오른 다리 앞', 'leg_R_b': '오른 다리 뒤', 'waistband_f': '허리밴드 앞', 'waistband_b': '허리밴드 뒤',
      'cuff_L_f': '왼 소매단 앞', 'cuff_L_b': '왼 소매단 뒤', 'cuff_R_f': '오른 소매단 앞', 'cuff_R_b': '오른 소매단 뒤'}


def log(*a): print(*a, flush=True)


def load_mesh(D):
    mp = next((p for p in (f'{D}/mv_sam3d.glb', f'{D}/mv_sam3d_raw.glb') if os.path.exists(p)), None)
    if mp is None: raise SystemExit('SAM3D 메쉬(mv_sam3d.glb) 없음')
    s_ = trimesh.load(mp, process=False); m = (s_.to_geometry() if hasattr(s_, 'to_geometry') else s_.dump(concatenate=True)) if isinstance(s_, trimesh.Scene) else s_
    vc = None                                                                 # 메쉬에 구운 색 (가우시안이 없을 때 · 바짓단 신발 찾기)
    try:
        if m.visual.kind == 'vertex': vc = (np.asarray(m.visual.vertex_colors)[:, :3] / 255.0, np.asarray(m.vertices, float).copy())
        elif m.visual.kind == 'texture': c_ = m.visual.to_color().vertex_colors; vc = (np.asarray(c_)[:, :3] / 255.0, np.asarray(m.vertices, float).copy())
    except Exception: vc = None
    return trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=True), os.path.basename(mp), vc


def gaussian_colors(D, log):
    # 가우시안 색 (있으면): 조각에 칠해서 로고 · 주머니 자리가 보이게
    try:
        PJ = json.load(open(f'{D}/parts/gs_parts.json')); ply = PJ['ply']
    except Exception:
        ply = next((p for p in (f'{D}/mv_sam3d_gs_final.ply', f'{D}/mv_sam3d_gs.ply') if os.path.exists(p)), None)
    if not ply or not os.path.exists(ply): log('  가우시안 없음: 회색으로 칠함'); return None
    v = PlyData.read(ply).elements[0].data; op = 1 / (1 + np.exp(-np.asarray(v['opacity'], float))); k = op > 0.2
    X = (np.stack([np.asarray(v[c], float) for c in 'xyz'], 1) @ ZUP)[k]
    C = np.clip(0.5 + 0.28209479 * np.stack([np.asarray(v[f'f_dc_{i}'], float) for i in range(3)], 1), 0, 1)[k]
    return X, C


def mesh_parts(D, V0, log=print):
    """부위(가우시안마다 이름)를 겉면 점마다 가까운 가우시안 8개의 이름으로 (진동 · 후드 경계를 부위로 자르려고)"""
    mp_ = f'{D}/parts/mesh_parts.npz'                                          # 몸을 거쳐 메시 점에 바로 붙인 부위가 있으면 그걸로
    if os.path.exists(mp_):
        Z_ = np.load(mp_); leg = np.array([str(x) for x in Z_['legend']])
        _, j = cKDTree(Z_['V'].astype(float)).query(V0, k=8); nb = leg[Z_['part'].astype(int)[j]]
        u, c = np.unique(nb[:, 0], return_counts=True); log('  부위를 겉면에 (몸 기준): ' + ' · '.join(f'{a} {b:,}' for a, b in sorted(zip(u, c), key=lambda t: -t[1])))
        return nb
    try:
        PJ = json.load(open(f'{D}/parts/gs_parts.json')); PZ = np.load(f'{D}/parts/gs_parts.npz'); v = PlyData.read(PJ['ply']).elements[0].data
    except Exception as e: log(f'  부위 결과 없음: 모양 규칙으로 자름 ({type(e).__name__})'); return None
    X = np.stack([np.asarray(v[c], float) for c in 'xyz'], 1) @ ZUP; part = PZ['part'].astype(int); leg = np.array([str(x) for x in PJ['legend']])
    if len(X) != len(part): log('  부위 수가 가우시안과 다름: 모양 규칙으로 자름'); return None
    _, j = cKDTree(X).query(V0, k=8); nb = leg[part[j]]
    u, c = np.unique(nb[:, 0], return_counts=True); log('  부위를 겉면에: ' + ' · '.join(f'{a} {b:,}' for a, b in sorted(zip(u, c), key=lambda t: -t[1])))
    return nb


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('W'); ap.add_argument('garment'); ap.add_argument('--D', default=None); ap.add_argument('--faces', type=int, default=20000)
    ap.add_argument('--photo_scan', default=os.path.dirname(os.path.abspath(__file__))); a = ap.parse_args()
    sys.path.insert(0, a.photo_scan); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rewear_flatten as FL, rewear_s3o_shell as SH, rewear_s3o_seg as SG
    def signed_area(U, T):                                                    # numpy 2에서 2D np.cross가 안 돼서 직접
        tr = U[T]; a_, b_ = tr[:, 1] - tr[:, 0], tr[:, 2] - tr[:, 0]; return 0.5 * (a_[:, 0] * b_[:, 1] - a_[:, 1] * b_[:, 0])
    FL.signed_area = signed_area
    t0 = time.time(); W, g = os.path.abspath(a.W), a.garment; D = a.D or f'{W}/sam3d_objects/{g}'; out = f'{D}/flat'; os.makedirs(out, exist_ok=True)
    MS = json.load(open(f'{D}/measure/s3o_measure.json', encoding='utf-8')); kind = MS['kind']; sc = MS['scale']['cm_per_unit']; yaw = np.radians(MS['scale'].get('yaw_deg') or 0)
    m0, mname, mvc = load_mesh(D)
    log(f'  메쉬 {mname} · 면 {len(m0.faces):,} · 닫힌 메쉬 {m0.is_watertight}')
    # 1) 겉면 한 겹 → 2만 면 정리
    sh, thick = SH.single_layer(m0, log=log); fm = SH.finalize(sh, faces=a.faces, log=log)
    loops = SH.boundary_loops(fm)
    log(f'  정리한 겉면: {len(fm.faces):,}면 · 열린 구멍 {len([l for l in loops if len(l) > 15])}개 (큰 것부터 {sorted([len(l) for l in loops], reverse=True)[:5]})')
    fm.export(f'{out}/outer_layer.glb')
    # cm · 좌우 회전 (크기 맞추기와 같은 배율) · 원래 좌표도 보관 (가우시안 색 찾기)
    V0 = np.asarray(fm.vertices, float); F = np.asarray(fm.faces); ctr = V0.mean(0)
    c, s = np.cos(yaw), np.sin(yaw); R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); V = (V0 - ctr) @ R.T * sc
    # 2) 솔기 자리 → 등고선으로 자르기
    Ps = trimesh.Trimesh(V, F, process=False).sample(200000)                  # 앞에서 본 그림은 촘촘한 표면 점으로
    if kind == 'top':
        L = SG.landmarks_top(Ps, MS, log=log); nb = mesh_parts(D, V0, log)
        X, cols = SG.fields_top(V, F, L, MS, nb=nb, log=log)
        if '_cuff3d' in MS or '_hem3d' in MS:                                 # 3D 둘레로 정한 시보리 높이를 정리본 · 편집기에도
            c3 = [v for v in (MS.get('_cuff3d') or {}).values() if v]; MS['cuff_height'] = float(np.mean(c3)) if c3 else 0.0; MS['hem_band'] = MS.get('_hem3d', MS.get('hem_band'))
    else:
        L = SG.landmarks_bottom(Ps, MS, log=log)
        vcol = mvc[0][cKDTree(mvc[1]).query(V0)[1]] if mvc is not None else None
        gc0 = gaussian_colors(D, lambda *a: None)
        if gc0 is not None: vcol = gc0[1][cKDTree(gc0[0]).query(V0, k=4)[1]].mean(1)          # 가우시안 색이 있으면 그걸로
        hem = SG.hem_cut_bottom(V, F, vcol, L, log=log)
        X, cols = SG.fields_bottom(V, F, L, MS, wbh=float(MS.get('waistband_height') or 4.0), hem=hem)
    X = np.c_[X, V0]                                                          # 원래 좌표도 같이 자름 (마지막 3열)
    for col in cols:
        if (X[:, col] > 0).any() and (X[:, col] < 0).any(): V, F, X = SG.cut(V, F, X, col)
    Xc = X[F].mean(1)
    lab = SG.label_top(Xc) if kind == 'top' else SG.label_bottom(Xc)
    gc = gaussian_colors(D, log); col_f = np.full((len(F), 3), 0.8)
    if gc is not None:
        d_, j_ = cKDTree(gc[0]).query(X[F][:, :, -3:].mean(1), k=6); col_f = gc[1][j_].mean(1)
    elif mvc is not None:
        col_f = mvc[0][cKDTree(mvc[1]).query(X[F][:, :, -3:].mean(1))[1]]; log('  색: 메쉬에 구운 색 사용')
    np.savez_compressed(f'{out}/s3o_cut.npz', V=V.astype(np.float32), F=F.astype(np.int32), lab=np.asarray(lab, str), col=col_f.astype(np.float32),
                        L=json.dumps({k: (float(v) if not isinstance(v, bool) else v) for k, v in L.items()}), kind=kind)   # 아바타에 입힐 때 사용
    EPS = 1e-9
    # 3) 조각마다 펼치기 (LSCM → ARAP) · 거친 테두리(원래 구멍 가장자리) 다듬기
    pieces, rep = {}, {}
    for pn in [p for p in ORDER if (lab == p).any()] + [p for p in dict.fromkeys(lab.tolist()) if p and p not in ORDER]:
        fid = np.where(lab == pn)[0]
        if len(fid) < 30: continue
        used = np.unique(F[fid]); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used)); P0, T0 = V[used], rm[F[fid]]
        tm0 = trimesh.Trimesh(P0, T0, process=False)
        comps = trimesh.graph.connected_components(tm0.face_adjacency, nodes=np.arange(len(T0)), min_len=1)
        cf = max(comps, key=lambda c_: tm0.area_faces[c_].sum())
        if tm0.area_faces[cf].sum() < 0.6 * tm0.area: log(f'  {KO.get(pn, pn)}: 여러 덩어리로 나뉨 (제일 큰 것 {tm0.area_faces[cf].sum() / tm0.area * 100:.0f}%)')
        gi = np.unique(T0[cf]); rm2 = -np.ones(len(P0), int); rm2[gi] = np.arange(len(gi))
        P, T, vid = P0[gi], rm2[T0[cf]], used[gi]
        n0 = len(P); P, T = SG.clean_piece(P, T)                                # 삐죽한 곳 잘라내고 안쪽 작은 구멍 메우기
        Xp = np.zeros((len(P), X.shape[1])); m_ = cKDTree(P0[gi]).query(P)[0] < 1e-9
        Xp[m_] = X[vid[cKDTree(P0[gi]).query(P[m_])[1]]]; Xp[~m_] = 1.0           # 메운 점은 자른 선이 아님
        vid = np.where(m_, vid[cKDTree(P0[gi]).query(P)[1]], -1)
        if pn.startswith(('sleeve_', 'cuff_')) and kind == 'top':                # 소매 · 소매단: 밑선만 열어 한 장으로
            P, T, Xp, nd = SG.unzip_underarm(P, T, Xp, *((8, 9) if pn.endswith('_L') else (10, 11)))
            if nd == 0: log(f'  {KO.get(pn, pn)}: 밑선 없음: 통째로 펼침')
            vid = np.r_[vid, -np.ones(len(P) - len(vid), int)]
        big = trimesh.Trimesh(P, T, process=False)
        try: U, er, ar = FL.flatten_piece(P, T)
        except Exception as e: log(f'  {KO.get(pn, pn)} 펼치기 실패: {e}'); continue
        ref = P[:, [0, 1]] * ([-1, 1] if pn.endswith('_b') or pn == 'back' else [1, 1])
        try: U = FL.procrustes_to(U, ref)
        except Exception: pass
        if pn.startswith(('sleeve_', 'cuff_')) and kind == 'top':                # 한 장 소매: 긴 축을 세로로, 몸 쪽(소매산)을 위로
            Uc = U - U.mean(0); ev = np.linalg.svd(Uc, full_matrices=False)[2][0]; ang = np.arctan2(ev[0], ev[1])
            Rr = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]); U = Uc @ Rr.T
            near = np.abs(P[:, 0] - np.median(V[:, 0])) < np.percentile(np.abs(P[:, 0] - np.median(V[:, 0])), 20)
            if U[near, 1].mean() < U[~near, 1].mean(): U = -U
        lp = SG.loops_directed(T); outer = lp[0] if lp else np.arange(0)
        if len(outer) > 8:                                                    # 자른 선 위의 점은 고정, 원래 구멍 가장자리(목 · 밑단 · 소매 끝)만 다듬기
            on_cut = np.zeros(len(P), bool)
            for col in cols: on_cut |= np.abs(Xp[:, col]) < EPS
            U = FL.smooth_outline(U, outer, on_cut, iters=40)
        w, h = (np.ptp(U[outer, 0]), np.ptp(U[outer, 1])) if len(outer) else (np.ptp(U[:, 0]), np.ptp(U[:, 1]))
        holes = max(len(lp) - 1, 0)
        fcol = col_f[fid[cf]][cKDTree(P0[T0[cf]].mean(1)).query(P[T].mean(1))[1]]   # 메운 삼각형도 가까운 면 색으로
        pieces[pn] = dict(U=U, T=T, outer=outer, fc=fcol, vid=vid)
        rep[pn] = dict(name=KO.get(pn, pn), width_cm=round(float(w), 1), height_cm=round(float(h), 1), area_cm2=round(float(big.area), 1),
                       edge_err_mean_pct=round(float(np.mean(np.abs(er))), 1), edge_err_p95_pct=round(float(np.percentile(np.abs(er), 95)), 1),
                       area_err_pct=round(float(abs(np.sum(FL.signed_area(U, T))) / big.area * 100 - 100), 1), holes=int(holes), faces=int(len(T)))
        log(f"  {KO.get(pn, pn)}: {rep[pn]['width_cm']} × {rep[pn]['height_cm']} cm · 길이 오차 평균 {rep[pn]['edge_err_mean_pct']}% (95% {rep[pn]['edge_err_p95_pct']}%)" + (f' · 구멍 {holes}' if holes else ''))
    J = dict(format='rewear-s3o-pattern', version=2, garment=g, kind=kind, units='cm', mesh=mname, cm_per_unit=sc, seconds=round(time.time() - t0, 1),
             method='겉면 한 겹 → 등고선 자르기 → LSCM/ARAP → 테두리 다듬기', landmarks={k: (float(v) if not isinstance(v, bool) else v) for k, v in L.items()},
             pieces={pn: dict(**rep[pn], U=np.round(p['U'], 2).tolist(), T=p['T'].tolist(), outer=p['outer'].tolist(), vid=np.asarray(p['vid']).astype(int).tolist(), color=np.round(p['fc'] * 255).astype(int).tolist())
                     for pn, p in pieces.items()})
    draw(pieces, rep, g, f'{out}/s3o_pattern.png')
    import rewear_s3o_clean as CL                                             # 반듯하게 다시 그린 정리본 + 나란히 비교 그림
    opts = {}
    if kind == 'top':                                                          # 일자 소매: 소매 길이 · 소매 끝 폭은 잰 치수로
        sl = MS.get('sleeves') or {}; ends = [v.get('end_girth') for v in sl.values() if isinstance(v, dict) and v.get('end_girth')]
        ch = float(MS.get('cuff_height') or 0); slen = float(MS.get('sleeve') or 0)
        opts = dict(straight_sleeve=(MS.get('sleeve_style', 'straight') == 'straight'), sleeve_len=(slen - ch) if slen else None,
                    sleeve_bottom=float(np.mean(ends)) if ends else None, cuff_h=ch if ch >= 2 else None)
    clean = CL.clean_all(pieces, opts, log=log)
    for pn, c in clean.items():
        J['pieces'][pn]['clean'] = dict(sew=np.round(c['sew'], 2).tolist(), cut=np.round(c['cut'], 2).tolist(), area_diff_pct=c['area_diff_pct'], perim_diff_pct=c['perim_diff_pct'])
    json.dump(J, open(f'{out}/s3o_pattern.json', 'w', encoding='utf-8'), ensure_ascii=False)
    CL.draw_compare(pieces, clean, rep, ORDER, g, f'{out}/s3o_compare.png')
    dx = CL.write_dxf(clean, f'{out}/s3o_pattern_clean.dxf')
    log('  정리본: ' + ' · '.join(f"{KO.get(k, k)} 넓이 {c['area_diff_pct']:+}%" for k, c in clean.items()))
    log(f'  저장: s3o_compare.png (위 = 그대로 펼친 것, 아래 = 반듯하게 정리)' + (' · s3o_pattern_clean.dxf (CLO 등에서 열기)' if dx else ''))
    log(f'  저장: {out}/s3o_pattern.json · s3o_pattern.png · outer_layer.glb · 조각 {len(pieces)}개 · {J["seconds"]}초')
    return J


ORDER = ['sleeve_R', 'cuff_R', 'front', 'hem_f', 'hood_R', 'hood_L', 'back', 'hem_b', 'cuff_L', 'sleeve_L',
         'waistband_f', 'waistband_b', 'leg_R_f', 'leg_L_f', 'leg_R_b', 'leg_L_b']


def draw(pieces, rep, g, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    keys = [k for k in ORDER if k in pieces] + [k for k in pieces if k not in ORDER]
    fig, ax = plt.subplots(figsize=(max(8, 2.6 * len(keys)), 7)); ox = 0.0
    for k in keys:
        p = pieces[k]; U = p['U'] - p['U'].min(0) + [ox, 0]; ox += float(np.ptp(p['U'][:, 0])) + 6
        ax.add_collection(PolyCollection(U[p['T']], facecolors=p['fc'], edgecolors='none'))
        if len(p['outer']): ol = U[np.r_[p['outer'], p['outer'][:1]]]; ax.plot(*ol.T, 'k', lw=0.9)
        r = rep[k]; cxy = U.mean(0)
        ax.text(cxy[0], U[:, 1].max() + 2, f"{k}\n{r['width_cm']}×{r['height_cm']}cm · err {r['edge_err_mean_pct']}%", ha='center', va='bottom', fontsize=7)
    ax.plot([0, 10], [-4, -4], 'r', lw=2); ax.text(0, -3, '10cm', color='r', fontsize=8)
    ax.set_title(f'{g}: pattern pieces flattened from the scanned 3D (seams = part boundaries)', fontsize=10)
    ax.autoscale(); ax.set_aspect('equal'); ax.grid(True, lw=0.3, alpha=0.5); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close(fig)


if __name__ == '__main__':
    main()
