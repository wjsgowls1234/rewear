# REWEAR Fashionpedia LoRA 학습 데이터 만들기
# Fashionpedia 학습 사진(train2020)에서 옷 하나씩 잘라(사람이 입은 사진) → 질문 + 정답(JSON) 쌍
#   정답 = 옷 종류(fp_category) · 보이는 부품(fp_parts) · 부품 위치(fp_part_boxes, 잘라 낸 그림 기준 0~1000) · 속성(fp_attributes, 상위 분류별)
#   이름은 전부 Fashionpedia 공식 이름 그대로 (rewear_vlm.py · fashionpedia_eval.py와 같은 이름 → 학습 전후를 같은 잣대로 비교)
#   옷 · 부품 짝짓기는 fashionpedia_eval.py와 같은 규칙 (부품 네모 칸이 옷 칸 안에 70% 이상)
# usage: python fp_ft_prep.py --out <drive dir> [--n 10000] [--per_cat 700] [--img 640] [--work /content/fp_ft] [--dry]
import os, sys, json, random, zipfile, argparse, collections, urllib.request

ANN_URL = 'https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_train2020.json'
IMG_URL = 'https://s3.amazonaws.com/ifashionist-dataset/images/train2020.zip'
PART_SUPERS = {'garment parts', 'closures', 'decorations'}
GARMENT_SUPERS = {'upperbody', 'lowerbody', 'wholebody'}
PROMPT = ('Classify the main garment in the center of this image with the Fashionpedia ontology (official names only). '
          'Answer with one JSON object with keys: fp_category, fp_parts (visible parts), '
          'fp_part_boxes (each part instance as {"name", "box": [x1, y1, x2, y2]} in 0-1000 coordinates of this image), '
          'fp_attributes (attribute names grouped by attribute supercategory).')


def log(*a): print(*a, flush=True)


def fetch(url, path, min_size):
    if os.path.exists(path) and os.path.getsize(path) >= min_size: return path
    log('받는 중 …', url); tmp = path + '.part'; urllib.request.urlretrieve(url, tmp); os.replace(tmp, path); return path


def build(ann, n, per_cat, seed):
    """주석 → 옷 하나씩 (잘라 낼 칸 · 정답). 옷 종류마다 돌아가며 선택 (흔한 종류만 몰리지 않게 · 종류당 최대 per_cat)."""
    cats = {c['id']: c for c in ann['categories']}; atts = {t['id']: t for t in ann['attributes']}
    part_ids = {i for i, c in cats.items() if str(c.get('supercategory', '')).lower() in PART_SUPERS}
    garm_ids = {i for i, c in cats.items() if str(c.get('supercategory', '')).lower() in GARMENT_SUPERS}
    imgs = {i['id']: i for i in ann['images']}; by_img = collections.defaultdict(list)
    for a in ann['annotations']: by_img[a['image_id']].append(a)
    pool = collections.defaultdict(list)
    for iid, al in by_img.items():
        im = imgs[iid]; W, H = im['width'], im['height']
        for a in al:
            if a['category_id'] not in garm_ids: continue
            x, y, w, h = a['bbox']
            if w * h < 0.04 * W * H or min(w, h) < 96: continue
            m = 0.08; X0, Y0 = max(0, x - m * w), max(0, y - m * h); X1, Y1 = min(W, x + w + m * w), min(H, y + h + m * h)   # 잘라 낼 칸 (평가와 같게 8% 여유)
            inside = lambda b: (max(0, min(x + w, b[0] + b[2]) - max(x, b[0])) * max(0, min(y + h, b[1] + b[3]) - max(y, b[1]))) >= 0.7 * max(1, b[2] * b[3])
            boxes = []
            for p in al:
                if p['category_id'] in part_ids and inside(p['bbox']):
                    bx, by, bw, bh = p['bbox']
                    q = [round(1000 * (max(bx, X0) - X0) / (X1 - X0)), round(1000 * (max(by, Y0) - Y0) / (Y1 - Y0)),
                         round(1000 * (min(bx + bw, X1) - X0) / (X1 - X0)), round(1000 * (min(by + bh, Y1) - Y0) / (Y1 - Y0))]
                    if q[2] - q[0] >= 4 and q[3] - q[1] >= 4: boxes.append(dict(name=cats[p['category_id']]['name'], box=q))
            boxes.sort(key=lambda b: (b['name'], b['box'][0], b['box'][1]))
            att = collections.defaultdict(list)
            for t in a.get('attribute_ids') or []:
                if t in atts: att[str(atts[t].get('supercategory'))].append(atts[t]['name'])
            ans = dict(fp_category=cats[a['category_id']]['name'], fp_parts=sorted({b['name'] for b in boxes}), fp_part_boxes=boxes,
                       fp_attributes={k: sorted(v) for k, v in sorted(att.items())})
            pool[ans['fp_category']].append(dict(key=f"{im['file_name']}#{a['id']}", file=im['file_name'], crop=[X0, Y0, X1, Y1], answer=ans))
    rnd = random.Random(seed); out = []
    for c in sorted(pool): rnd.shuffle(pool[c]); pool[c] = pool[c][:per_cat]
    log('옷 종류별 후보: ' + ' · '.join(f'{c} {len(v)}' for c, v in sorted(pool.items())))
    while len(out) < n and any(pool.values()):
        for c in sorted(pool):
            if pool[c] and len(out) < n: out.append(pool[c].pop())
    rnd.shuffle(out); return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--work', default='/content/fp_ft')
    ap.add_argument('--n', type=int, default=10000); ap.add_argument('--per_cat', type=int, default=700); ap.add_argument('--img', type=int, default=640)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--ann', default=None); ap.add_argument('--zip', default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.work, exist_ok=True)
    from PIL import Image, ImageOps
    annp = a.ann or fetch(ANN_URL, f'{a.work}/fp_train2020.json', 10_000_000)
    ann = json.load(open(annp, encoding='utf-8')); log(f"주석: 사진 {len(ann['images']):,} · 표시 {len(ann['annotations']):,}")
    S = build(ann, a.n, a.per_cat, a.seed); log(f'고른 옷: {len(S):,}벌')
    zp = a.zip or fetch(IMG_URL, f'{a.work}/train2020.zip', 100_000_000)
    idir = f'{a.work}/imgs'; os.makedirs(idir, exist_ok=True); rows = []
    with zipfile.ZipFile(zp) as z:
        names = {os.path.basename(m): m for m in z.namelist() if m.lower().endswith(('.jpg', '.jpeg', '.png'))}
        for k, s in enumerate(S):
            if s['file'] not in names: continue
            fn = f"{os.path.splitext(s['file'])[0]}_{s['key'].split('#')[1]}.jpg"
            if not os.path.exists(f'{idir}/{fn}'):
                with z.open(names[s['file']]) as f: im = ImageOps.exif_transpose(Image.open(f)).convert('RGB')
                im = im.crop(tuple(int(round(v)) for v in s['crop'])); im.thumbnail((a.img, a.img)); im.save(f'{idir}/{fn}', quality=90)
            rows.append(dict(image=f'imgs/{fn}', prompt=PROMPT, answer=json.dumps(s['answer'], ensure_ascii=False), key=s['key']))
            if (k + 1) % 1000 == 0: log(f'  잘라 냄 {k + 1:,}/{len(S):,}')
    with open(f'{a.out}/train.jsonl', 'w', encoding='utf-8') as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    zo = f'{a.work}/imgs.zip'
    with zipfile.ZipFile(zo, 'w', zipfile.ZIP_STORED) as z:
        for r in rows: z.write(f"{a.work}/{r['image']}", r['image'])
    import shutil; shutil.copy(zo, f'{a.out}/imgs.zip')
    L = [len(r['answer']) for r in rows]
    json.dump(dict(n=len(rows), prompt=PROMPT, img=a.img, per_cat=a.per_cat, seed=a.seed, source='Fashionpedia train2020 (CC BY 4.0)',
                   answer_chars_median=sorted(L)[len(L) // 2] if L else 0), open(f'{a.out}/info.json', 'w'), ensure_ascii=False, indent=1)
    log(f'저장: {a.out} · 학습 {len(rows):,}개 · 정답 길이 중앙값 {sorted(L)[len(L) // 2] if L else 0}자')


if __name__ == '__main__':
    main()
