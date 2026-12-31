# Fashionpedia 평가: VLM이 Fashionpedia 기준으로 옷 종류·부품·속성을 맞히는 정도를 측정
#   Fashionpedia 검증(val2020) 사진에서 옷 하나씩 잘라(사람이 입은 사진) → rewear_vlm.py와 똑같은 질문·정리(normalize) → 공식 정답과 비교
#   재는 것: 옷 종류 정답률(top-1) · 부품 정밀도/재현율/F1 · 속성 정밀도/재현율/F1 (속성 상위 분류별로도)
#   정답 부품 = 그 옷 네모 칸 안에 70% 이상 들어간 부품 주석 (Fashionpedia는 부품을 따로 표시하므로 근사)
#   결과는 한 장씩 jsonl에 바로 저장 (다시 실행하면 이어서 진행)
# usage: python fashionpedia_eval.py --out <dir> [--n 150] [--model Qwen/Qwen3.5-9B] [--seed 0] [--dry]
#   (venv_vlm에서 실행, GPU · 같은 폴더에 rewear_vlm.py, fashionpedia_ontology.json 필요)
#   --dry: 모델 없이 '정답을 일부러 조금 틀리게 낸 가짜 답'으로 계산만 시험
import sys, os, json, time, random, zipfile, argparse, importlib.util, urllib.request, collections

ANN_URL = 'https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json'
IMG_URL = 'https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip'
HERE = os.path.dirname(os.path.abspath(__file__))
CONTEXT = ('NOTE for this photo: unlike usual, the garment may be WORN by a person and the crop may show other clothes at the edges. '
           'Judge only the main garment in the center of the crop.')


def log(*a): print(*a, flush=True)


def fetch(url, path, min_size):
    if os.path.exists(path) and os.path.getsize(path) >= min_size: return path
    log('받는 중 …', url); urllib.request.urlretrieve(url, path); return path


def samples(ann, onto, n, seed, img_dir, zpath):
    """검증 주석 → 옷 하나씩 (잘라 낼 칸, 정답). 옷 종류별로 고르게 n개."""
    cats = {c['id']: c for c in ann['categories']}; atts = {t['id']: t for t in ann['attributes']}
    garments = set(onto['garments']); part_names = {p['name'] for p in onto['parts']}
    imgs = {i['id']: i for i in ann['images']}
    by_img = collections.defaultdict(list)
    for a in ann['annotations']: by_img[a['image_id']].append(a)
    pool = collections.defaultdict(list)
    for iid, al in by_img.items():
        im = imgs[iid]; W, H = im['width'], im['height']
        for a in al:
            c = cats[a['category_id']]['name']
            if c not in garments: continue
            x, y, w, h = a['bbox']
            if w * h < 0.04 * W * H or min(w, h) < 96: continue                # 너무 작은 옷은 제외
            inside = lambda b: (max(0, min(x + w, b[0] + b[2]) - max(x, b[0])) * max(0, min(y + h, b[1] + b[3]) - max(y, b[1]))) >= 0.7 * max(1, b[2] * b[3])
            parts = sorted({cats[p['category_id']]['name'] for p in al if cats[p['category_id']]['name'] in part_names and inside(p['bbox'])})
            gt_att = collections.defaultdict(list)
            for t in a.get('attribute_ids') or []:
                if t in atts: gt_att[str(atts[t].get('supercategory'))].append(atts[t]['name'])
            pool[c].append(dict(key=f"{im['file_name']}#{a['id']}", file=im['file_name'], box=[x, y, w, h], W=W, H=H, category=c, parts=parts, attributes=dict(gt_att)))
    rnd = random.Random(seed); out = []
    for c in sorted(pool): rnd.shuffle(pool[c])
    while len(out) < n and any(pool.values()):                                 # 종류마다 돌아가며 하나씩 (흔한 종류만 몰리지 않게)
        for c in sorted(pool):
            if pool[c] and len(out) < n: out.append(pool[c].pop())
    need = {s['file'] for s in out}
    have = {f for f in need if os.path.exists(os.path.join(img_dir, f))}
    if need - have:                                                            # 필요한 사진만 zip에서 꺼내기
        with zipfile.ZipFile(zpath) as z:
            names = {os.path.basename(m): m for m in z.namelist() if m.lower().endswith(('.jpg', '.jpeg', '.png'))}
            for f in need - have:
                if f in names:
                    with z.open(names[f]) as src, open(os.path.join(img_dir, f), 'wb') as dst: dst.write(src.read())
    return [s for s in out if os.path.exists(os.path.join(img_dir, s['file']))]


def crop(s, img_dir, tmp):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(os.path.join(img_dir, s['file']))).convert('RGB')
    x, y, w, h = s['box']; m = 0.08
    im.crop((max(0, x - m * w), max(0, y - m * h), min(im.width, x + w + m * w), min(im.height, y + h + m * h))).save(tmp, quality=92)
    return tmp


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=round(p, 3), recall=round(r, 3), f1=round(2 * p * r / (p + r), 3) if p + r else 0.0, tp=tp, fp=fp, fn=fn)


def score(rows):
    ok = [r for r in rows if r.get('pred') is not None]
    cat = sum(r['pred']['category'] == r['gt']['category'] for r in ok)
    per = collections.defaultdict(lambda: [0, 0]); conf = collections.Counter()
    pt = [0, 0, 0]; at = collections.defaultdict(lambda: [0, 0, 0])
    for r in ok:
        g, p = r['gt'], r['pred']
        per[g['category']][1] += 1; per[g['category']][0] += g['category'] == p['category']
        if g['category'] != p['category']: conf[f"{g['category']} → {p['category']}"] += 1
        G, P = set(g['parts']), set(p['parts']); pt[0] += len(G & P); pt[1] += len(P - G); pt[2] += len(G - P)
        for grp in set(g['attributes']) | set(p['attributes']):
            G, P = set(g['attributes'].get(grp, [])), set(p['attributes'].get(grp, [])); a = at[grp]
            a[0] += len(G & P); a[1] += len(P - G); a[2] += len(G - P)
    tot = [sum(v[i] for v in at.values()) for i in range(3)]
    return dict(n=len(rows), answered=len(ok), json_fail=len(rows) - len(ok),
                category_acc=round(cat / max(1, len(ok)), 3), category_per={k: f'{v[0]}/{v[1]}' for k, v in sorted(per.items())},
                category_confusions=conf.most_common(10), parts=prf(*pt), attributes=prf(*tot), attributes_by_group={k: prf(*v) for k, v in sorted(at.items())})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--n', type=int, default=150); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--model', default='Qwen/Qwen3.5-9B'); ap.add_argument('--dry', action='store_true')
    ap.add_argument('--data', default='/content/fp_data'); ap.add_argument('--ontology', default=os.path.join(HERE, 'fashionpedia_ontology.json'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); os.makedirs(a.data, exist_ok=True); img_dir = os.path.join(a.data, 'val'); os.makedirs(img_dir, exist_ok=True)
    spec = importlib.util.spec_from_file_location('rewear_vlm', os.path.join(HERE, 'rewear_vlm.py')); V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
    onto = V.load_onto(a.ontology)
    if not onto: sys.exit(f'Fashionpedia 기준표 없음: {a.ontology} (fashionpedia_ontology.py 먼저 실행)')
    ann = json.load(open(fetch(ANN_URL, os.path.join(a.data, 'fp_val2020.json'), 1_000_000), encoding='utf-8'))
    zpath = os.path.join(a.data, 'val_test2020.zip')
    if not a.dry: fetch(IMG_URL, zpath, 10_000_000)
    S = samples(ann, onto, a.n, a.seed, img_dir, zpath)
    tag = 'dry' if a.dry else a.model.split('/')[-1]
    jl = os.path.join(a.out, f'fp_eval_{tag}_n{a.n}_s{a.seed}.jsonl'); done = {}
    if os.path.exists(jl):
        for line in open(jl, encoding='utf-8'):
            try: r = json.loads(line); done[r['key']] = r
            except ValueError: pass
    log(f'평가: {len(S)}벌 (이미 한 것 {len(done)}) · 모델 {a.model if not a.dry else "가짜 답(--dry)"} · 결과 {jl}')
    ask = None if a.dry else V.load_model(a.model); rnd = random.Random(1); tmp = os.path.join(a.data, 'eval_crop.jpg'); t0 = time.time()
    with open(jl, 'a', encoding='utf-8') as f:
        for k, s in enumerate(S):
            if s['key'] in done: continue
            gt = dict(category=s['category'], parts=s['parts'], attributes=s['attributes'])
            if a.dry:                                                          # 정답을 섞어 만든 가짜 답 (계산 시험용)
                d = dict(fp_category=s['category'] if rnd.random() < 0.7 else rnd.choice(onto['garments']),
                         fp_parts=[p for p in s['parts'] if rnd.random() < 0.8] + ([rnd.choice([p['name'] for p in onto['parts']])] if rnd.random() < 0.3 else []),
                         fp_attributes={g: [n for n in v if rnd.random() < 0.6] for g, v in s['attributes'].items()})
                raw, tries, sec = '', 1, 0.0
            else:
                t1 = time.time(); d, raw, tries = V.judge(ask, crop(s, img_dir, tmp), onto, CONTEXT); sec = round(time.time() - t1, 1)
            r = V.normalize(d, onto) if isinstance(d, dict) else None
            pred = dict(category=r.get('fp_category'), parts=r.get('fp_parts') or [], attributes=r.get('fp_attributes') or {}) if r else None
            row = dict(key=s['key'], file=s['file'], gt=gt, pred=pred, tries=tries, seconds=sec, fixed=(r or {}).get('fixed'), raw=raw[-1500:] if pred is None else '')
            f.write(json.dumps(row, ensure_ascii=False) + '\n'); f.flush(); done[s['key']] = row
            if (k + 1) % 10 == 0 or k + 1 == len(S):
                sc = score(list(done.values())); el = time.time() - t0
                log(f"  {len(done)}/{len(S)} · 옷 종류 {sc['category_acc']:.0%} · 부품 F1 {sc['parts']['f1']:.2f} · 속성 F1 {sc['attributes']['f1']:.2f} · {el / 60:.0f}분")
    rows = [done[s['key']] for s in S if s['key'] in done]; sc = score(rows)
    sc.update(model=a.model if not a.dry else 'dry', seed=a.seed, ontology=onto.get('source'), note='Fashionpedia val2020 · 사람이 입은 사진에서 잘라 냄 (펼친 사진 아님) · 학습 전')
    out = jl.replace('.jsonl', '_summary.json'); json.dump(sc, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    log(f"\n== 결과 ({sc['answered']}/{sc['n']}벌 답함 · JSON 실패 {sc['json_fail']}) ==")
    log(f"옷 종류 정답률: {sc['category_acc']:.1%}")
    log(f"부품: 정밀도 {sc['parts']['precision']:.2f} · 재현율 {sc['parts']['recall']:.2f} · F1 {sc['parts']['f1']:.2f}")
    log(f"속성: 정밀도 {sc['attributes']['precision']:.2f} · 재현율 {sc['attributes']['recall']:.2f} · F1 {sc['attributes']['f1']:.2f}")
    for g, v in sc['attributes_by_group'].items(): log(f"  [{g}] F1 {v['f1']:.2f} (맞힘 {v['tp']} · 잘못 고름 {v['fp']} · 놓침 {v['fn']})")
    log('옷 종류별: ' + ' · '.join(f'{k} {v}' for k, v in sc['category_per'].items()))
    if sc['category_confusions']: log('자주 헷갈린 것: ' + ' · '.join(f'{k} ({n})' for k, n in sc['category_confusions']))
    log(f'저장: {out}')


if __name__ == '__main__':
    main()
