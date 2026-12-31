"""바지 바깥면만 남기기 (다리 중심선 기준)
다리가 서로 마주 보는 허벅지 안쪽에서는 광선이 반대쪽 다리에 막혀, 광선 판정이 틀린다.
그래서 바지는 높이마다 다리의 중심선을 구하고, 면이 중심선에서 바깥을 보면 바깥면으로 본다.

- 가랑이 아래는 가운데 틈을 기준으로 두 다리, 위는 한 통으로 중심을 구함
- 법선이 거의 위나 아래를 보는 면(허리 윗단, 밑단 테두리)은 이웃 면의 다수결로 정함
- 바깥 덩어리 중 가장 큰 것만 남김

사용: python rewear_pants_outer.py <바지.glb> <출력.glb>
"""
import sys
import numpy as np, trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

s = trimesh.load(sys.argv[1], process=False)
orig = s.to_geometry() if hasattr(s, 'to_geometry') else s.dump(concatenate=True)
m = orig.copy(); m.merge_vertices(merge_tex=True, merge_norm=True)

# 가랑이 높이: 단면에서 가운데 틈이 사라지는 곳
def gap_at(y, thr=0.01, ax=0):
    seg = trimesh.intersections.mesh_plane(m, [0, 1, 0], [0, y, 0])
    if not len(seg): return None
    xs = np.sort(seg[:, :, ax].ravel()); d = np.diff(xs); i = np.argmax(d)
    return (xs[i] + xs[i + 1]) / 2 if d[i] > thr else None
y0, y1 = float(m.vertices[:, 1].min()), float(m.vertices[:, 1].max())
# 옆으로 90° 돌아간 3D는 두 다리가 앞뒤(z)로 나뉘므로, 판정할 때만 90° 돌려 좌우로 놓는다 (저장하는 바지는 원래 방향)
_yy = y0 + np.arange(0.05, 0.4, 0.05) * (y1 - y0); _n = [sum(gap_at(y, 0.01, ax) is not None for y in _yy) for ax in (0, 2)]
if _n[1] > _n[0]:
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])); print(f'다리가 앞뒤로 나뉨 (틈 x {_n[0]} · z {_n[1]}) → 판정만 90° 돌려서 함')
P = m.vertices; F = m.faces; C = m.triangles_center; N = m.face_normals; nF = len(F)
ys = y0 + np.arange(0.02, 0.6, 0.01) * (y1 - y0); gx = [gap_at(y) for y in ys]
has = np.array([g is not None for g in gx])
if not has.any():                                          # 다리를 붙이고 선 경우: 더 작은 틈으로 다시 찾음
    gx = [gap_at(y, 0.003) for y in ys]; has = np.array([g is not None for g in gx])
if not has.any():                                          # 그래도 없으면 밑단에서 바지 길이의 68%를 가랑이로 봄
    yc = y0 + 0.68 * (y1 - y0); xm = float(np.median(P[:, 0]))
    gx = [xm if y < yc else None for y in ys]; has = np.array([g is not None for g in gx])
    print(f'다리 사이 틈을 못 찾아 바지 길이의 68%를 가랑이로 사용')
y_crotch = ys[np.where(has)[0].max()] + 0.01 * (y1 - y0)
gxs = np.array([g if g is not None else np.nan for g in gx])
gxi = lambda y: np.interp(y, ys[has], gxs[has])
print(f'가랑이 높이(긴 쪽=1) {y_crotch:.2f}')

# 중심선: 높이 구간마다 (다리별) 정점 평균
bins = np.linspace(0, 1, 41); bi = np.clip(np.digitize(C[:, 1], bins) - 1, 0, 39)
leg = np.where(C[:, 1] < y_crotch, np.where(C[:, 0] < gxi(C[:, 1]), 1, 2), 0)
cen = {}
for b in range(40):
    for L in (0, 1, 2):
        mk = (bi == b) & (leg == L)
        if mk.sum() > 10: cen[(b, L)] = C[mk][:, [0, 2]].mean(0)
def center(b, L):
    for db in range(0, 40):
        for bb in (b - db, b + db):
            if (bb, L) in cen: return cen[(bb, L)]
    return np.zeros(2)
cxz = np.array([center(b, L) for b, L in zip(bi, leg)])
rad = C[:, [0, 2]] - cxz; rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
score = np.einsum('ij,ij->i', N[:, [0, 2]], rad)        # +면 바깥을 봄
horiz = np.linalg.norm(N[:, [0, 2]], axis=1)
vote = np.where(horiz > 0.3, np.sign(score), 0.0)

adj = m.face_adjacency
A = coo_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(nF, nF)).tocsr()
deg = np.asarray(A.sum(1)).ravel() + 1
v = vote.copy()
for _ in range(10): v = (A @ v + v) / deg
outer = v > 0
inn = ~outer
ni, li = connected_components(A[inn][:, inn], directed=False)
big = li == np.bincount(li).argmax(); outer[np.where(inn)[0][~big]] = True
n, lab = connected_components(A[outer][:, outer], directed=False)
keep = np.zeros(nF, bool); keep[np.where(outer)[0][lab == np.bincount(lab).argmax()]] = True
print(f'바깥면 {keep.sum():,} / {nF:,} ({keep.mean():.0%}) · 바깥 덩어리 {n}개 중 가장 큰 것')

out = orig.copy(); out.update_faces(keep); out.remove_unreferenced_vertices()
out.export(sys.argv[2])
mm = trimesh.Trimesh(out.vertices, out.faces, process=True)
u, c = np.unique(mm.edges_sorted, axis=0, return_counts=True); be = u[c == 1]
nv = len(mm.vertices)
k, l = connected_components(coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(nv, nv)), directed=False)
bv = np.unique(be.ravel())
loops = sorted([(int((l[bv] == q).sum()), mm.vertices[bv[l[bv] == q]].mean(0).round(3), np.ptp(mm.vertices[bv[l[bv] == q]], 0).round(3)) for q in np.unique(l[bv])], key=lambda t: -t[0])
print('구멍(정점수, 중심, 크기):'); [print(' ', t) for t in loops[:8]]
