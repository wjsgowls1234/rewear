# REWEAR 두꺼운 SAM3D 옷 메쉬 → 겉면 한 겹
#   SAM3D 메쉬는 천 두께가 있는 닫힌 껍데기(겉면 + 안쪽 면)라서 그대로 펼치면 안쪽 면이 섞임
#   ① 면마다 안쪽(-법선)으로 광선 → 맞은편 면이 가까이(두께의 3배 안) 마주 보고 있으면 '보통 면'
#   ② 겉/안 가르기: 바깥 쪽 반구로 광선 12개 → 밖으로 빠져나가는 비율이 맞은편 면보다 높으면 겉면 (안쪽 면은 몸통 건너편에 막힘)
#      덩어리 단위로 고르면 소매가 떨어져 나가는 옷이 있어 면마다 판정
#   ③ 이웃 다수결로 튀는 면 정리 · 작은 부스러기 덩어리 버리기
#   ④ 작은 구멍만 메우고(목 · 밑단 · 소매 구멍은 그대로) · 구멍 테두리를 유지하며 2만 면으로 줄임
#   결과: 열린 겉면 메쉬 (목둘레 · 밑단 · 소매단 · 허리 · 바짓단 = 열린 구멍)
import numpy as np, trimesh


def single_layer(m, cut_deg=40.0, log=print):
    import open3d as o3d, scipy.sparse as sp, scipy.sparse.csgraph as cg
    m = trimesh.Trimesh(np.asarray(m.vertices, float), np.asarray(m.faces), process=True); m.merge_vertices(); m.remove_unreferenced_vertices()
    V, F, N, C = m.vertices, m.faces, m.face_normals, m.triangles_center
    scene = o3d.t.geometry.RaycastingScene(); scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(F.astype(np.uint32)))
    hit = scene.cast_rays(o3d.core.Tensor(np.hstack([C - N * 1e-5, -N]).astype(np.float32)))
    t = hit['t_hit'].numpy(); gid = hit['primitive_ids'].numpy().astype(np.int64); ok = np.isfinite(t)
    gid[~ok] = 0; opp = np.zeros(len(F)); opp[ok] = (N[ok] * N[gid[ok]]).sum(1)
    pair = ok & (opp < -0.9)
    if pair.mean() < 0.2:
        log(f'  두께 있는 껍데기가 아님 (맞은편 면 {pair.mean() * 100:.0f}%) → 그대로 사용'); return m, None
    thick = float(np.median(t[pair])); regular = ok & (t < 3 * thick) & (opp < -0.7)
    # 겉/안 가르기: 면마다 법선(+N) 쪽 원뿔로 광선 9개를 '짝 면 너머(두께 4배)'부터 쏨 → 대부분 밖으로 빠져나가면 겉면
    #   맞붙은 짝 면끼리 비교하면 얇은 티셔츠(두께 0.6cm)는 겉 · 안 면이 엇갈려 겉면에 구멍이 생김
    #   그래서 짝 면은 건너뛰고 면이 바라보는 쪽이 바깥인지만 확인 (안쪽 면은 몸통 · 소매 건너편 천에 막힘)
    rng = np.random.default_rng(0); K = 9; esc = np.zeros(len(F)); far = 4.0 * thick
    for k in range(K):
        d = N.copy() if k == 0 else N + 0.35 * rng.normal(size=N.shape); d /= np.linalg.norm(d, axis=1, keepdims=True)
        h = scene.cast_rays(o3d.core.Tensor(np.hstack([C + d * far, d]).astype(np.float32)))['t_hit'].numpy()
        esc += ~np.isfinite(h)
    esc /= K
    outer = esc > 0.5
    adj = m.face_adjacency
    for _ in range(3):                                                                # 이웃 다수결로 튀는 면 정리
        v = np.zeros(len(F)); c_ = np.zeros(len(F))
        np.add.at(v, adj[:, 0], outer[adj[:, 1]]); np.add.at(v, adj[:, 1], outer[adj[:, 0]]); np.add.at(c_, adj[:, 0], 1); np.add.at(c_, adj[:, 1], 1)
        outer = np.where(c_ > 0, (v + 1.5 * outer) / (c_ + 1.5) > 0.5, outer)
    oa, ob = float(esc[outer].mean()), float(esc[~outer].mean()) if (~outer).any() else 0.0
    sub = m.submesh([np.where(outer)[0]], append=True); sub.remove_unreferenced_vertices()
    parts = sub.split(only_watertight=False); big = max(len(p.faces) for p in parts)
    sub = trimesh.util.concatenate([p for p in parts if len(p.faces) > 0.05 * big]) if len(parts) > 1 else parts[0]
    log(f'  겉면 한 겹: 천 두께 {thick:.4f} (단위) · 보통 면 {regular.mean() * 100:.0f}% · 겉면 {len(sub.faces):,}면 (트인 정도 겉 {oa:.2f} / 안 {ob:.2f})')
    return sub, thick


def finalize(m, faces=20000, hole_rel=0.05, log=print):
    import open3d as o3d
    H = float(np.ptp(m.vertices[:, 1]))
    tm = o3d.t.geometry.TriangleMesh(); tm.vertex.positions = o3d.core.Tensor(np.asarray(m.vertices, np.float32)); tm.triangle.indices = o3d.core.Tensor(np.asarray(m.faces, np.int32))
    try: tm = tm.fill_holes(hole_size=hole_rel * H)                                  # 작은 구멍만 (목 · 밑단 · 소매 구멍은 더 큼)
    except Exception as e: log('  작은 구멍 메우기 건너뜀:', e)
    lm = tm.to_legacy()
    if len(lm.triangles) > faces:
        lm = lm.simplify_quadric_decimation(target_number_of_triangles=faces, boundary_weight=100.0)
    lm.remove_degenerate_triangles(); lm.remove_duplicated_triangles(); lm.remove_duplicated_vertices(); lm.remove_non_manifold_edges(); lm.remove_unreferenced_vertices()
    out = trimesh.Trimesh(np.asarray(lm.vertices, float), np.asarray(lm.triangles), process=True)
    trimesh.repair.fix_winding(out)
    el = np.linalg.norm(out.vertices[out.faces] - np.roll(out.vertices[out.faces], 1, axis=1), axis=2).max(1)   # 길게 늘어진 막 삼각형 빼기
    bad = el > 6 * np.median(el)
    if bad.any(): out.update_faces(~bad); out.remove_unreferenced_vertices()
    parts = out.split(only_watertight=False); big = max(len(p.faces) for p in parts)
    out = trimesh.util.concatenate([p for p in parts if len(p.faces) > 0.05 * big]) if len(parts) > 1 else parts[0]
    if len(out.faces) < 0.7 * min(len(m.faces), faces):                         # 정리하다 크게 줄었으면 정리 전 것으로
        log(f'  정리 후 면 수가 너무 적음 ({len(out.faces)}면): 정리 전 겉면 사용'); out = m
    return out


def boundary_loops(m):
    b = trimesh.grouping.group_rows(m.edges_sorted, require_count=1)
    return [np.array(list(c)) for c in trimesh.graph.connected_components(m.edges_sorted[b])]
