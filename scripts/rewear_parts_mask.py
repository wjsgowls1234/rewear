# 2단계. 부위 윤곽 따기: Qwen LoRA가 찾은 상자 + SAM 3
#   ① SAM 3에 부위 이름을 넣어 장면마다 마스크를 찾는다.
#      - Fashionpedia에 있는 부위(후드, 소매, 주머니 등): 1단계 LoRA 상자(fp_lora.json)와 겹치는 것만 인정
#      - Fashionpedia에 없는 부위(허리 밴드, 소매 끝단, 밑단, 끈, 로고): 위치 규칙으로 거름
#   ② SAM 3가 못 찾은 띠 부위(허리 밴드, 밑단)는 옷 마스크의 위, 아래 띠로 채운다.
#      --boxfill을 주면 SAM 3가 놓친 작은 부위를 LoRA 상자로 채운다.
#   ③ 장면마다 부위 번호 지도로 저장: parts_<옷>.npz (0 = 옷 아님, 1 = 몸판)
# usage: python rewear_parts_mask.py <W> <garment> <D> [--extra "waistband,cuff,hem,drawstring,logo"] [--maxside 640]
import os, sys, json, argparse, time
import numpy as np, cv2, torch

ap = argparse.ArgumentParser(); ap.add_argument('W'); ap.add_argument('g'); ap.add_argument('D')
ap.add_argument('--extra', default=''); ap.add_argument('--maxside', type=int, default=640); ap.add_argument('--maxobj', type=int, default=8); ap.add_argument('--all', action='store_true'); ap.add_argument('--boxfill', action='store_true')
a = ap.parse_args(); out = f'{a.D}/parts'; os.makedirs(out, exist_ok=True)
BOXFILL = a.boxfill or os.environ.get('REWEAR_BOXFILL') == '1'                 # SAM 3가 못 찾은 장면을 LoRA 네모 칸으로 채울지 (기본 꺼짐)

LOWER = any(w in a.g.lower() for w in ('pants', 'trouser', 'jean', 'short', 'skirt', 'bottom'))
LORA = json.load(open(f'{out}/fp_lora.json'))['frames'] if os.path.exists(f'{out}/fp_lora.json') else {}
lora_parts = sorted({b['name'] for f in LORA.values() for b in f.get('boxes', [])} | {p for f in LORA.values() for p in f.get('parts', [])})
extra = [x.strip() for x in a.extra.split(',') if x.strip()] or (['waistband', 'drawstring', 'hem', 'logo'] if LOWER else ['cuff', 'hem', 'drawstring', 'logo'])
# SAM 3에 줄 이름 (부위 이름 → SAM 3에게 묻는 말)
ASK = {'hood': ['hood'], 'sleeve': ['sleeve'], 'pocket': ['pocket', 'cargo pocket', 'back pocket'], 'collar': ['collar'], 'lapel': ['lapel'],
       'zipper': ['zipper'], 'neckline': ['neckline'], 'waistband': ['elastic waistband'], 'cuff': ['sleeve cuff'], 'hem': ['hem band'],
       'drawstring': ['drawstring cord'], 'logo': ['logo'], 'applique': ['applique patch'], 'buckle': ['buckle'], 'epaulette': ['epaulette']}
PARTS = [p for p in lora_parts if p in ASK and p != 'neckline'] + [p for p in extra if p not in lora_parts]
PRI = ['logo', 'applique', 'buckle', 'zipper', 'drawstring', 'pocket', 'cuff', 'waistband', 'hem', 'collar', 'lapel', 'epaulette', 'hood', 'sleeve']   # 겹치면 앞쪽(작은 부위)이 위
PARTS = sorted(set(PARTS), key=lambda p: PRI.index(p) if p in PRI else 99)
print(f'  부위: {", ".join(PARTS)} · LoRA 네모 칸이 있는 장면 {sorted(int(k) for k in LORA)}', flush=True)

video = f'{a.W}/video.mp4'; cap = cv2.VideoCapture(video); frames = []
while True:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
N = len(frames); H, Wd = frames[0].shape[:2]
z = np.load(f'{a.W}/masks_{a.g}.npz'); G0 = np.any(np.stack([z[k] for k in z.files]), 0)
G = np.stack([cv2.resize(G0[min(i, len(G0) - 1)].astype(np.uint8), (Wd, H), interpolation=cv2.INTER_NEAREST).astype(bool) for i in range(N)])
NALL = N; ORIG = list(range(N)); _J = json.load(open(f'{a.D}/frame_yaws.json')) if os.path.exists(f'{a.D}/frame_yaws.json') else {}
SEL = sorted({int(x) for x in _J.get('views', []) if int(x) < N}) if (_J.get('source') == 'body' and not a.all) else []
if SEL:                                                                          # 고른 장면만: 짧은 장면 묶음을 만들어 SAM 3에 넣어요
    ORIG = SEL; frames = [frames[k] for k in SEL]; G = G[SEL]; N = len(SEL)
    LORA = {str(i): LORA[str(k)] for i, k in enumerate(SEL) if str(k) in LORA}
    sub = f'/content/parts_sub_{a.g}'; os.makedirs(sub, exist_ok=True)
    for f_ in os.listdir(sub): os.remove(os.path.join(sub, f_))
    for i, fr_ in enumerate(frames): cv2.imwrite(f'{sub}/{i:05d}.jpg', fr_, [cv2.IMWRITE_JPEG_QUALITY, 95])
    video = sub; print(f'  몸 각도로 고른 장면 {N}개만 SAM 3에 넣어요: ' + ' · '.join(f'f{k}' for k in SEL), flush=True)
BOX = []                                                                         # 장면마다 옷 상자 (위치 규칙의 기준)
for k in range(N):
    ys, xs = np.where(G[k]); BOX.append((xs.min(), ys.min(), xs.max(), ys.max()) if len(xs) > 500 else None)


def rel(m, k):
    """마스크가 옷 상자 안 어디인지: (가로 중심, 세로 중심, 위끝, 아래끝, 너비 비율, 면적 비율) · 0~1"""
    X0, Y0, X1, Y1 = BOX[k]; ys, xs = np.where(m); gw, gh = max(X1 - X0, 1), max(Y1 - Y0, 1)
    return ((xs.mean() - X0) / gw, (ys.mean() - Y0) / gh, (ys.min() - Y0) / gh, (ys.max() - Y0) / gh, np.ptp(xs) / gw, m.sum() / max(G[k].sum(), 1))


def rule_ok(p, m, k):
    """Fashionpedia에 없는 부위 · 큰 부위의 위치 규칙"""
    cx, cy, top, bot, wr, ar = rel(m, k)
    if p == 'waistband': return top < 0.12 and cy < 0.18 and wr > 0.3 and ar < 0.2
    if p == 'hem': return (bot > 0.9 and cy > 0.8 and ar < 0.25) if LOWER else (bot > 0.85 and cy > 0.75 and wr > 0.25 and ar < 0.2)
    if p == 'cuff': return (not LOWER) and cy > 0.45 and ar < 0.06
    if p == 'drawstring': return (cy < 0.3 if LOWER else cy < 0.6) and ar < 0.05
    if p == 'logo': return ar < 0.06
    if p == 'hood': return cy < 0.5 and ar < 0.5
    if p == 'pocket': return ar < 0.2
    if p == 'sleeve': return ar < 0.45
    return ar < 0.3


def lora_hit(p, m, k):
    """LoRA 네모 칸이 있는 장면이면: 같은 이름 칸과 겹치는지 (None = 그 장면엔 LoRA 판단이 없음)"""
    f = LORA.get(str(k))
    if not f or p not in lora_parts: return None
    bs = [b['box_px'] for b in f.get('boxes', []) if b['name'] == p]
    if not bs: return False
    ys, xs = np.where(m); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    for b in bs:
        ix = max(0, min(x1, b[2]) - max(x0, b[0])) * max(0, min(y1, b[3]) - max(y0, b[1]))
        if ix >= 0.4 * min((x1 - x0 + 1) * (y1 - y0 + 1), max(1, (b[2] - b[0]) * (b[3] - b[1]))): return True
    return False


def clean(m, k):
    """얼룩 정리: 작은 점 조각은 빼고, 작은 구멍은 메워요"""
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); keep = np.zeros(m.shape, bool); lim = max(30, 0.0015 * G[k].sum())
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= lim: keep |= lab == i
    return keep & G[k]


torch.autocast('cuda', dtype=torch.bfloat16).__enter__()
from sam3.model_builder import build_sam3_multiplex_video_predictor
SAM3_DIR = os.environ.get('SAM3_DIR', '/content/sam3'); t0 = time.time()
pred = build_sam3_multiplex_video_predictor(bpe_path=f'{SAM3_DIR}/sam3/assets/bpe_simple_vocab_16e6.txt.gz', use_fa3=False, max_num_objects=a.maxobj)
try: sid = pred.handle_request(dict(type='start_session', resource_path=video, offload_video_to_cpu=True))['session_id']
except Exception as e:                                                           # 사진 폴더를 못 읽으면 짧은 영상으로
    if not SEL: raise
    print(f'  (사진 폴더 대신 짧은 영상으로: {str(e)[:80]})', flush=True); vp = f'{video}.mp4'
    vw = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*'mp4v'), 10, (Wd, H)); [vw.write(f_) for f_ in frames]; vw.release(); video = vp
    sid = pred.handle_request(dict(type='start_session', resource_path=video, offload_video_to_cpu=True))['session_id']
print(f'  SAM 3 준비 {time.time() - t0:.0f}초 · 장면 {N}개 · {Wd}x{H}', flush=True)

s = a.maxside / max(H, Wd); h2, w2 = int(round(H * s)), int(round(Wd * s))
small = lambda m: cv2.resize(m.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST).astype(bool)
found = {p: [None] * N for p in PARTS}; src = {p: [''] * N for p in PARTS}; report = {}
for p in PARTS:
    t1 = time.time(); n_obj = n_keep = 0
    for q in ASK.get(p, [p]):                                                    # 이름 여러 개로 물어서 합쳐요 (예: 주머니 · 카고 주머니 · 뒷주머니)
        pred.handle_request(dict(type='reset_session', session_id=sid))
        pred.handle_request(dict(type='add_prompt', session_id=sid, frame_index=0, text=q))
        per = {}                                                                 # 물체 번호 → {장면: 마스크}
        for resp in pred.handle_stream_request(dict(type='propagate_in_video', session_id=sid)):
            k = resp['frame_index']; o = resp['outputs']
            if BOX[k] is None: continue
            gd = cv2.dilate(G[k].astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
            ids = np.asarray(o.get('out_obj_ids', list(range(len(o['out_binary_masks']))))).tolist()
            for oid, m in zip(ids, o['out_binary_masks']):
                m = np.asarray(m).astype(bool)
                if m.shape != (H, Wd): m = cv2.resize(m.astype(np.uint8), (Wd, H), interpolation=cv2.INTER_NEAREST).astype(bool)
                if m.sum() < 30 or (m & gd).sum() < 0.8 * m.sum(): continue      # 옷 밖(배경 · 몸 · 다른 옷)은 빼요
                per.setdefault(int(oid), {})[k] = m & gd
        for oid, fm in per.items():                                              # 물체마다: 위치 규칙 투표 + LoRA 칸과 한 번이라도 맞으면 인정
            r_ok = np.mean([rule_ok(p, m, k) for k, m in fm.items()])
            hits = {k: lora_hit(p, m, k) for k, m in fm.items()}; hv = [h for h in hits.values() if h is not None]
            ok = bool(any(hv) or (not hv and r_ok >= 0.5)); n_obj += 1; n_keep += int(ok)   # LoRA가 한 번이라도 맞다고 하면 인정 (이상한 장면은 아래에서 장면마다 빼요)
            if not ok:                                                           # 왜 뺐는지 (규칙 · LoRA) 한 줄
                print(f'    - "{q}" 물체 {oid}: 장면 {sorted(fm)[:6]}{"…" if len(fm) > 6 else ""} · 위치 규칙 {r_ok:.0%} · LoRA 칸 {sum(map(bool, hv))}/{len(hv)} → 뺌', flush=True); continue
            for k, m in fm.items():
                if not rule_ok(p, m, k) or hits[k] is False: continue          # 그 장면만 이상하거나, LoRA가 그 장면엔 없다고 본 곳은 빼요
                m = clean(m, k)
                if m.sum() < 30: continue
                found[p][k] = m if found[p][k] is None else (found[p][k] | m); src[p][k] = 'sam3'
    nb = 0
    for kk, f in LORA.items():                                                   # LoRA는 칸을 줬는데 SAM 3가 못 찾은 장면: LoRA 칸 ∩ 옷 마스크로 대신 (그 장면만 · 대략)
        k = int(kk)
        if not BOXFILL or p in ('sleeve', 'hood') or k >= N or BOX[k] is None or found[p][k] is not None: continue   # 소매 · 후드처럼 큰 부위는 네모가 몸판을 덮어서 대신하지 않아요 · 기본은 네모로 안 채워요 (같은 색 주머니가 사각 얼룩이 됐어요)
        bs = [b['box_px'] for b in f.get('boxes', []) if b['name'] == p]
        if not bs: continue
        m = np.zeros((H, Wd), bool)
        for b in bs: m[max(0, b[1]):b[3] + 1, max(0, b[0]):b[2] + 1] = True
        found[p][k] = m & G[k]; src[p][k] = 'lora_box'; nb += 1
    n_fr = sum(x is not None for x in found[p])
    report[p] = dict(objects=int(n_obj), kept=int(n_keep), frames=int(n_fr), lora_box_frames=nb, seconds=round(time.time() - t1))
    print(f'  [{p}] SAM 3 "{" / ".join(ASK.get(p, [p]))}" · 찾은 물체 {n_obj}개 → 인정 {n_keep}개 · 장면 {n_fr}/{N}' + (f' (그중 {nb}장면은 LoRA 칸으로 대신)' if nb else '') + f' · {time.time() - t1:.0f}초', flush=True)
try: pred.handle_request(dict(type='close_session', session_id=sid))
except Exception: pass

# ② 띠 부위 규칙: SAM 3가 못 찾은 장면은 옷 마스크의 위 · 아래 띠로
for p, frac in (('waistband', 0.07), ('hem', 0.05)):
    if p not in found or (p == 'waistband' and not LOWER): continue
    n = 0
    for k in range(N):
        if found[p][k] is not None or BOX[k] is None: continue
        X0, Y0, X1, Y1 = BOX[k]; band = np.zeros((H, Wd), bool); hgt = int(frac * (Y1 - Y0)) + 1
        if p == 'waistband': band[Y0:Y0 + hgt] = True
        else:                                                                    # 밑단: 아래쪽 경계를 따라 (다리 · 몸판 끝마다)
            body = G[k].copy()
            for q in ('sleeve', 'cuff', 'hood'):                                 # 상의: 소매 · 소매단은 빼고 몸판의 아래 끝만
                if q in found and found[q][k] is not None: body &= ~found[q][k]
            by = np.where(body.any(1))[0]; bY0, bY1 = (by.min(), by.max()) if len(by) else (Y0, Y1)
            if LOWER:                                                            # 바지: 다리마다 아래 끝 (아래쪽 18% 안의 끝만 · 가랑이 · 안쪽 옆선은 빼요)
                low = np.zeros((H, Wd), bool); edge = bY1 - 0.18 * (bY1 - bY0)
                for x in range(X0, X1 + 1):
                    ys = np.where(body[:, x])[0]
                    if len(ys) and ys.max() >= edge: low[max(ys.max() - hgt, 0):ys.max() + 1, x] = True
                band = low & body
            else:                                                                # 상의: 몸판 맨 아래 가로 띠 (시보리 밑단은 가로로 둘러요)
                band = body.copy(); band[:int(bY1 - 0.10 * (bY1 - bY0))] = False
        found[p][k] = band & G[k]; src[p][k] = 'rule'; n += 1
    if n: print(f'  [{p}] SAM 3가 못 찾은 {n}장면은 옷 {"위" if p == "waistband" else "아래"} 띠로 채움 (규칙)', flush=True); report[p]['rule_frames'] = int(n)

# ③ 장면마다 부위 번호 지도 (0 옷 아님 · 1 몸판 · 2~ 부위 · 작은 부위가 위)
LEG = ['background', 'body'] + PARTS
L = np.zeros((N, h2, w2), np.uint8)
for k in range(N):
    if BOX[k] is None: continue
    L[k][small(G[k])] = 1
    for i, p in reversed(list(enumerate(PARTS))):                                 # 큰 부위부터 칠하고 작은 부위로 덮어요
        if found[p][k] is not None: L[k][small(found[p][k])] = i + 2
LF = np.zeros((NALL, h2, w2), np.uint8); LF[ORIG] = L                            # 원래 장면 번호 자리에 (안 고른 장면은 0)
SRC = np.full((len(PARTS), NALL), '', dtype=object)
for pi, p in enumerate(PARTS):
    for k in range(N): SRC[pi, ORIG[k]] = src[p][k]
np.savez_compressed(f'{out}/parts_{a.g}.npz', labels=LF, legend=np.array(LEG), source=SRC.astype(str))
cover = {p: round(float(np.mean([(L[k] == i + 2).sum() / max((L[k] > 0).sum(), 1) for k in range(N) if (L[k] > 0).any()])), 4) for i, p in enumerate(PARTS)}
json.dump(dict(garment=a.g, legend=LEG, size=[w2, h2], frames=int(NALL), used_frames=ORIG, lora_frames=sorted(ORIG[int(k)] for k in LORA), report=report, area_share=cover), open(f'{out}/parts_{a.g}.json', 'w'), ensure_ascii=False, indent=1)

# 확인 그림: LoRA 장면(4방향) + 고르게 4장면 · 부위 색칠
PAL = [(0, 0, 0), (200, 200, 200), (230, 80, 80), (80, 160, 240), (250, 200, 40), (120, 210, 90), (200, 90, 220), (60, 200, 200), (240, 140, 60), (150, 110, 70), (255, 120, 180), (90, 90, 230), (180, 230, 120), (70, 70, 70), (230, 230, 120), (120, 60, 160)]
show = sorted({int(k) for k in LORA} | {int(round(x)) for x in np.linspace(0, N - 1, 4)})[:8]
tiles = []
for k in show:
    if BOX[k] is None: continue
    im = cv2.resize(frames[k], (w2, h2)).astype(float); col = np.array([PAL[v % len(PAL)][::-1] for v in range(256)], float)
    lab = L[k]; ov = col[lab]; msk = lab > 1; im[msk] = 0.45 * im[msk] + 0.55 * ov[msk]; im[lab == 1] = 0.75 * im[lab == 1] + 0.25 * 200
    X0, Y0, X1, Y1 = [int(v * s) for v in BOX[k]]; pad = 10
    t = im[max(0, Y0 - pad):Y1 + pad, max(0, X0 - pad):X1 + pad].astype(np.uint8); sc = min(360 / t.shape[0], 260 / t.shape[1]); t = cv2.resize(t, (max(1, int(t.shape[1] * sc)), max(1, int(t.shape[0] * sc))))
    canvas = np.full((390, 260, 3), 255, np.uint8); canvas[:t.shape[0], (260 - t.shape[1]) // 2:(260 - t.shape[1]) // 2 + t.shape[1]] = t
    cv2.putText(canvas, f'f{ORIG[k]}' + (' (LoRA)' if str(k) in LORA else ''), (6, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA); tiles.append(canvas)
if tiles:
    leg = np.full((390, 200, 3), 255, np.uint8)
    for i, nm in enumerate(LEG[1:]):
        c = PAL[(i + 1) % len(PAL)][::-1]; cv2.rectangle(leg, (8, 14 + 24 * i), (26, 30 + 24 * i), c, -1)
        cv2.putText(leg, nm, (34, 28 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    rows = [np.hstack(tiles[i:i + 4] + [np.full((390, 260, 3), 255, np.uint8)] * (4 - len(tiles[i:i + 4]))) for i in range(0, len(tiles), 4)]
    img = np.vstack(rows); img = np.hstack([img, np.vstack([leg] + [np.full((390, 200, 3), 255, np.uint8)] * (len(rows) - 1))])
    cv2.imwrite(f'{out}/parts_{a.g}.png', img)
print('  부위가 옷에서 차지하는 비율(장면 평균): ' + ', '.join(f'{p} {v:.1%}' for p, v in cover.items()), flush=True)
print(f'  저장: {out}/parts_{a.g}.npz · parts_{a.g}.png', flush=True)
print('PARTS_DONE', flush=True)
