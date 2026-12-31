# REWEAR 펼친 조각 → 반듯하게 다시 그린 패턴 (재단용 정리본)
#   펼친 조각 외곽은 스캔 잔주름 · 메쉬 결 때문에 고르지 않음 → 같은 크기 · 같은 모양으로 반듯하게:
#   ① 좌우가 같은 조각(앞판 · 뒷판 · 허리밴드)은 가운데 세로축으로 접어 좌우 평균 (중심에서 각도별 거리 평균)
#   ② 1cm보다 작은 굴곡은 지우고(더글러스-포이커) ③ 모서리(꺾인 곳)는 그대로, 나머지는 부드러운 곡선으로
#   ④ 시접 1cm(밑단 · 소매단 · 바짓단 2cm는 단순화를 위해 1cm로 통일) · 식서(세로) 표시
#   치수 확인: 정리 전/후 넓이 · 둘레 차이 출력 (차이가 크면 정리본 사용 금지)
import numpy as np

SYM = ('front', 'back', 'waistband_f', 'waistband_b', 'hem_f', 'hem_b')


def _radial(poly, c, n=360):
    from shapely.geometry import LineString
    R = max(poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]) * 2; th = np.linspace(0, 2 * np.pi, n, endpoint=False); r = np.zeros(n)
    for k, t in enumerate(th):
        ln = LineString([c, (c[0] + R * np.cos(t), c[1] + R * np.sin(t))]); x = poly.exterior.intersection(ln)
        pts = [x] if x.geom_type == 'Point' else list(getattr(x, 'geoms', []))
        pts = [p for p in pts if p.geom_type == 'Point']
        r[k] = max((np.hypot(p.x - c[0], p.y - c[1]) for p in pts), default=0)
    return th, r


def symmetrize(P):
    from shapely.geometry import Polygon
    poly = Polygon(P).buffer(0)
    if poly.geom_type != 'Polygon': poly = max(poly.geoms, key=lambda g: g.area)
    c = np.array(poly.centroid.coords[0]); th, r = _radial(poly, c)
    n = len(th); rm = r[(np.round((np.pi - th) / (2 * np.pi / n)).astype(int)) % n]   # 세로축 거울 (θ → π-θ)
    ra = (r + rm) / 2
    return np.c_[c[0] + ra * np.cos(th), c[1] + ra * np.sin(th)]


def smooth_keep_corners(P, corner_deg=125, it=3):
    # 차이킨 곡선: 꺾인 모서리(안쪽 각 125도 미만)는 그대로 두고 나머지 변만 둥글게
    for _ in range(it):
        n = len(P); a = np.roll(P, 1, 0) - P; b = np.roll(P, -1, 0) - P
        ang = np.degrees(np.arccos(np.clip((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9), -1, 1)))
        corner = ang < corner_deg; Q = []
        for i in range(n):
            p, q = P[i], P[(i + 1) % n]
            if corner[i]: Q.append(p)
            Q.append(0.75 * p + 0.25 * q); Q.append(0.25 * p + 0.75 * q)
        P = np.array(Q)
    return P


def clean_outline(P, sym=False, tol=1.0, close=1.0):
    from shapely.geometry import Polygon
    if sym: P = symmetrize(P)
    poly = Polygon(P).buffer(0)
    if poly.geom_type != 'Polygon': poly = max(poly.geoms, key=lambda g: g.area)
    poly = poly.buffer(close, join_style=1).buffer(-close, join_style=1)             # 좁은 틈 · 가시 지우기 (주머니 덮개 자국 등)
    if poly.geom_type != 'Polygon': poly = max(poly.geoms, key=lambda g: g.area)
    S = np.array(poly.simplify(tol, preserve_topology=True).exterior.coords)[:-1]
    S = smooth_keep_corners(S, it=2)
    return S


def straight_sleeve(S, length, bottom_w):
    # 일자 소매로 다시 그리기: 소매산(겨드랑이 위)은 펼친 모양 그대로, 그 아래는 겨드랑이 두 점에서 소매 끝 폭까지 곧은 선
    #   (스캔할 때 손목에 쌓인 주름이 펼쳐져서 아래가 부푼 부분을 잰 치수로 보정) · 소매 길이 = 잰 소매 길이 - 소매단 높이
    from shapely.geometry import Polygon, box, LineString
    poly = Polygon(S).buffer(0); x0, y0, x1, y1 = poly.bounds; H = y1 - y0
    ys = np.linspace(y1 - 0.08 * H, y1 - 0.5 * H, 40); wid = []
    for y in ys:
        sec = poly.intersection(LineString([(x0 - 1, y), (x1 + 1, y)])); wid.append(sec.length if not sec.is_empty else 0)
    y_ua = ys[int(np.argmax(wid))]                                               # 소매산 아래 가장 넓은 곳 = 겨드랑이
    sec = poly.intersection(LineString([(x0 - 1, y_ua), (x1 + 1, y_ua)])); xa, xb = sec.bounds[0], sec.bounds[2]; cx = (xa + xb) / 2
    cap = poly.intersection(box(x0 - 1, y_ua, x1 + 1, y1 + 1))
    yb = y1 - length; bw = min(bottom_w, xb - xa)
    body = Polygon([(xa, y_ua), (xb, y_ua), (cx + bw / 2, yb), (cx - bw / 2, yb)])
    out = cap.union(body).buffer(0.3).buffer(-0.3)
    if out.geom_type != 'Polygon': out = max(out.geoms, key=lambda g: g.area)
    return np.array(out.exterior.coords)[:-1], dict(underarm_w=round(xb - xa, 1), bottom_w=round(bw, 1), length=round(length, 1), cap_h=round(y1 - y_ua, 1))


def clean_all(pieces, opts=None, log=print):
    from shapely.geometry import Polygon
    opts = opts or {}; out = {}
    for pn, p in pieces.items():
        if len(p['outer']) < 8: continue
        P = p['U'][p['outer']]
        small = pn.startswith(('cuff', 'waistband', 'hem'))
        try: S = clean_outline(P, sym=pn in SYM, tol=0.5 if small else 1.5, close=0.6 if small else 2.0)
        except Exception: continue
        note = None
        if pn.startswith('sleeve') and opts.get('straight_sleeve') and opts.get('sleeve_len') and opts.get('sleeve_bottom'):
            try:
                S, note = straight_sleeve(S, opts['sleeve_len'], opts['sleeve_bottom'])
                log(f"  {pn} 일자 소매로: 길이 {note['length']}cm (펼친 것 {np.ptp(P[:, 1]):.0f}cm) · 겨드랑이 폭 {note['underarm_w']} → 소매 끝 {note['bottom_w']}cm · 소매산 높이 {note['cap_h']}cm")
            except Exception as e: log(f'  {pn} 일자 소매 실패 (정리본 그대로): {e}')
        if pn.startswith('cuff') and opts.get('sleeve_bottom') and opts.get('cuff_h'):
            w_, h_ = opts['sleeve_bottom'], opts['cuff_h']                                   # 소매단(시보리) = 직사각형 (소매 끝 폭 × 높이)
            S = np.array([[0, 0], [w_, 0], [w_, h_], [0, h_]], float) + P.min(0); note = dict(rect=True)
        a0, a1 = Polygon(P).buffer(0).area, Polygon(S).buffer(0).area
        l0 = Polygon(P).buffer(0).length; l1 = Polygon(S).length
        cut = np.array(Polygon(S).buffer(1.0, join_style=2).exterior.coords)
        out[pn] = dict(sew=S, cut=cut, note=note, area_diff_pct=round((a1 / max(a0, 1e-9) - 1) * 100, 1), perim_diff_pct=round((l1 / max(l0, 1e-9) - 1) * 100, 1),
                       width_cm=round(float(np.ptp(S[:, 0])), 1), height_cm=round(float(np.ptp(S[:, 1])), 1))
    return out


def draw_compare(pieces, clean, rep, order, g, path, KO=None):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    keys = [k for k in order if k in pieces] + [k for k in pieces if k not in order]
    fig, axs = plt.subplots(2, 1, figsize=(max(10, 2.6 * len(keys)), 13))
    for row, ax in enumerate(axs):
        ox = 0.0
        for k in keys:
            p = pieces[k]; mn = p['U'].min(0); U = p['U'] - mn + [ox, 0]; w = float(max(np.ptp(p['U'][:, 0]), (clean[k]['cut'][:, 0].max() - mn[0]) if k in clean else 0))
            if row == 0:
                ax.add_collection(PolyCollection(U[p['T']], facecolors=p['fc'], edgecolors='none'))
                if len(p['outer']): ax.plot(*U[np.r_[p['outer'], p['outer'][:1]]].T, 'k', lw=0.8)
                r = rep[k]; ax.text(U[:, 0].mean(), U[:, 1].max() + 2, f"{k}\n{r['width_cm']}×{r['height_cm']} · err {r['edge_err_mean_pct']}%", ha='center', fontsize=7)
            elif k in clean:
                c = clean[k]; S = c['sew'] - mn + [ox, 0]; C = c['cut'] - mn + [ox, 0]
                ax.fill(*S.T, color=np.clip(np.median(p['fc'], 0) * 0.5 + 0.5, 0, 1), zorder=1)
                ax.plot(*np.vstack([S, S[:1]]).T, 'k', lw=1.4, zorder=3); ax.plot(*np.vstack([C, C[:1]]).T, 'k--', lw=0.7, zorder=2)
                cx_, y0, y1 = S[:, 0].mean(), S[:, 1].min() + 0.2 * np.ptp(S[:, 1]), S[:, 1].max() - 0.2 * np.ptp(S[:, 1])
                ax.annotate('', xy=(cx_, y1), xytext=(cx_, y0), arrowprops=dict(arrowstyle='<|-|>', lw=1))
                ax.text(U[:, 0].mean(), max(S[:, 1].max(), C[:, 1].max()) + 2, f"{k}\n{c['width_cm']}×{c['height_cm']} · area {c['area_diff_pct']:+}%", ha='center', fontsize=7)
            ox += w + 7
        ax.plot([0, 10], [-5, -5], 'r', lw=2); ax.text(0, -4, '10cm', color='r', fontsize=8)
        ax.autoscale(); ax.set_aspect('equal'); ax.grid(True, lw=0.3, alpha=0.4)
        ax.set_title(f'{g}: ' + ('scan 3D flattened as-is (seams = cut lines)' if row == 0 else 'cleaned pattern (symmetric where it should be, small wiggles removed) · solid = sew line, dashed = cut line (1cm SA)'), fontsize=10)
    plt.tight_layout(); plt.savefig(path, dpi=100); plt.close(fig)


def write_dxf(clean, path):
    try: import ezdxf
    except Exception: return False
    doc = ezdxf.new(); doc.units = ezdxf.units.CM; msp = doc.modelspace(); ox = 0.0
    for k, c in clean.items():
        mn = c['cut'].min(0); S = c['sew'] - mn + [ox, 0]; C = c['cut'] - mn + [ox, 0]
        msp.add_lwpolyline([tuple(p) for p in C], close=True, dxfattribs={'layer': f'{k}_CUT'})
        msp.add_lwpolyline([tuple(p) for p in S], close=True, dxfattribs={'layer': f'{k}_SEW'})
        ox += float(np.ptp(C[:, 0])) + 5
    doc.saveas(path); return True
