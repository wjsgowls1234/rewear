# 1단계. 영상 장면에서 옷 부위 찾기: Qwen3.5-9B
#   같은 장면을 기본 모델(부위 이름만)과 Fashionpedia LoRA(이름 + 부위 상자)로 보고 나란히 비교한다.
#   모델은 한 번만 불러오고 LoRA를 끼웠다 뺀다. 같은 곳에 rewear_vlm.py, /content/fashionpedia_ontology.json이 있어야 한다.
# usage: python rewear_parts_fp_worker.py <W> <garment> <D> --frames 24,16,12,8 --lora <dir|''> [--modes base,lora] [--white 0]
import os, sys, json, re, time, argparse
import numpy as np, cv2

COLORS = {}


def color(name):
    if name not in COLORS:
        h = (sum(map(ord, name)) * 47) % 180; COLORS[name] = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 200, 230]]]), cv2.COLOR_HSV2BGR)[0, 0])
    return COLORS[name]


def frames_of(W, g):
    z = np.load(f'{W}/masks_{g}.npz'); M = np.any(np.stack([z[k] for k in z.files]), 0)
    return M, cv2.VideoCapture(f'{W}/video.mp4')


def crop_frame(cap, M, k, white=False):
    """Fashionpedia 학습 사진과 같게: 옷 네모 칸 + 8% 여유로 잘라요 (배경은 그대로 · white=1이면 옷 밖을 하얗게)"""
    cap.set(cv2.CAP_PROP_POS_FRAMES, k); ok, fr = cap.read()
    if not ok: return None, None
    img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB); m = M[k].astype(bool)
    if m.shape != img.shape[:2]: m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
    if m.sum() < 100: return None, None
    ys, xs = np.where(m); x, y, w, h = xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1
    X0, Y0 = int(max(0, x - 0.08 * w)), int(max(0, y - 0.08 * h)); X1, Y1 = int(min(img.shape[1], x + w + 0.08 * w)), int(min(img.shape[0], y + h + 0.08 * h))
    c = img[Y0:Y1, X0:X1].copy()
    if white: c[~m[Y0:Y1, X0:X1]] = 255
    return c, [X0, Y0, X1, Y1]


def draw(c, r, title, boxes=True):
    im = cv2.cvtColor(c, cv2.COLOR_RGB2BGR).copy(); h, w = im.shape[:2]; s = 512 / max(h, w); im = cv2.resize(im, (int(w * s), int(h * s))); h, w = im.shape[:2]
    if boxes:
        for b in (r or {}).get('boxes', []):
            x1, y1, x2, y2 = [int(v / 1000 * (w if i % 2 == 0 else h)) for i, v in enumerate(b['box'])]
            cv2.rectangle(im, (x1, y1), (x2, y2), color(b['name']), 2)
            cv2.putText(im, b['name'], (x1 + 2, max(12, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(im, b['name'], (x1 + 2, max(12, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color(b['name']), 1, cv2.LINE_AA)
    t = np.full((512 + 110, 512, 3), 255, np.uint8); t[:h, (512 - w) // 2:(512 - w) // 2 + w] = im
    lines = [title, f"{(r or {}).get('category') or '?'}", 'parts: ' + ', '.join((r or {}).get('parts', []) or ['-'])]
    att = [a for v in ((r or {}).get('attributes') or {}).values() for a in v]
    lines.append('attr: ' + ', '.join(att[:6]) + (' ...' if len(att) > 6 else ''))
    for i, L in enumerate(lines):
        cv2.putText(t, L[:70], (6, 512 + 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45 if i else 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('W'); ap.add_argument('g'); ap.add_argument('D')
    ap.add_argument('--frames', required=True); ap.add_argument('--lora', default=''); ap.add_argument('--modes', default='base,lora')
    ap.add_argument('--base', default='Qwen/Qwen3.5-9B'); ap.add_argument('--white', type=int, default=0); ap.add_argument('--pixels', type=int, default=512 * 512)
    a = ap.parse_args()
    sys.path.insert(0, '/content'); import rewear_vlm as V
    onto = V.load_onto('/content/fashionpedia_ontology.json'); assert onto, 'fashionpedia_ontology.json이 없어요'
    import torch
    from transformers import AutoProcessor
    VL = bool(re.search('qwen3-vl', a.base, re.I))
    if VL: from transformers import Qwen3VLForConditionalGeneration as Model
    else: from transformers import AutoModelForMultimodalLM as Model
    t0 = time.time(); model = Model.from_pretrained(a.base, dtype=torch.bfloat16, device_map='cuda:0').eval(); proc = AutoProcessor.from_pretrained(a.base)
    ip = proc.image_processor                                                    # 그림 크기: LoRA 학습 때와 같게
    for k, v in (('max_pixels', a.pixels), ('min_pixels', 128 * 128)):
        if hasattr(ip, k): setattr(ip, k, v)
    if isinstance(getattr(ip, 'size', None), dict) and 'longest_edge' in ip.size: ip.size = dict(ip.size, longest_edge=a.pixels, shortest_edge=128 * 128)
    modes = [m for m in a.modes.split(',') if m]
    lora_prompt = None
    if 'lora' in modes:
        if not (a.lora and os.path.exists(a.lora)): print(f'  LoRA 폴더가 없어요: {a.lora!r} → 기본 모델만 해요', flush=True); modes = [m for m in modes if m != 'lora']
        else:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.lora).eval()
            info = json.load(open(f'{a.lora}/rewear_info.json')) if os.path.exists(f'{a.lora}/rewear_info.json') else {}
            lora_prompt = info.get('prompt')
            if not lora_prompt: sys.exit('LoRA 폴더에 rewear_info.json(학습 때 질문)이 없어요')
    print(f'  모델 준비 {time.time() - t0:.0f}초 · {a.base}' + (f' + LoRA {os.path.basename(os.path.dirname(a.lora.rstrip("/")))}' if 'lora' in modes else '') + f' · GPU {torch.cuda.memory_allocated() / 1e9:.1f}GB', flush=True)

    def gen(path, prompt, max_new):
        img = {'type': 'image', 'image': path} if VL else {'type': 'image', 'url': path}
        kw = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt')
        if not VL: kw['enable_thinking'] = False
        msgs = [{'role': 'user', 'content': [img, {'type': 'text', 'text': prompt}]}]
        try: inp = proc.apply_chat_template(msgs, **kw)
        except TypeError: kw.pop('enable_thinking', None); inp = proc.apply_chat_template(msgs, **kw)
        inp = inp.to('cuda:0')
        with torch.inference_mode(): o = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
        return V.strip_think(proc.batch_decode(o[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0])

    WORN = (f'NOTE: this is a frame from a video of a person WEARING the {a.g}; it may be seen from the side or back. '
            'Judge only the main garment in the center of the crop.')
    M, cap = frames_of(a.W, a.g); out = f'{a.D}/parts'; os.makedirs(out, exist_ok=True)
    res = {m: {} for m in modes}; tiles = []
    for k in [int(x) for x in a.frames.split(',') if x.strip()]:
        c, box = crop_frame(cap, M, k, bool(a.white))
        if c is None: print(f'  장면 {k}: 옷이 안 보여서 건너뜀', flush=True); continue
        path = f'{out}/fp_crop_f{k}.jpg'; cv2.imwrite(path, cv2.cvtColor(c, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92]); row = []
        for m in modes:
            t1 = time.time()
            if m == 'base':
                ctx = (model.disable_adapter() if 'lora' in modes else None)
                if ctx: ctx.__enter__()
                try: raw = gen(path, V.build_prompt(onto, WORN), 1600)
                finally:
                    if ctx: ctx.__exit__(None, None, None)
            else: raw = gen(path, lora_prompt, 900)
            d = V.extract_json(raw); r = V.normalize(d, onto) if isinstance(d, dict) else None
            boxes = []
            for b in (d.get('fp_part_boxes') or []) if isinstance(d, dict) else []:          # LoRA만 줘요: 부위 네모 칸 (잘라 낸 그림 기준 0~1000)
                try:
                    nm = V.snap(b.get('name'), [p['name'] for p in onto['parts']]); q = [float(v) for v in b.get('box')]
                    if nm and len(q) == 4 and q[2] > q[0] and q[3] > q[1]:
                        q = [max(0, min(1000, v)) for v in q]; X0, Y0, X1, Y1 = box
                        boxes.append(dict(name=nm, box=[round(v) for v in q],
                                          box_px=[round(X0 + q[0] / 1000 * (X1 - X0)), round(Y0 + q[1] / 1000 * (Y1 - Y0)), round(X0 + q[2] / 1000 * (X1 - X0)), round(Y0 + q[3] / 1000 * (Y1 - Y0))]))
                except Exception: pass
            rr = dict(frame=k, crop_px=box, seconds=round(time.time() - t1, 1), ok=r is not None,
                      category=(r or {}).get('fp_category'), parts=(r or {}).get('fp_parts') or [], attributes=(r or {}).get('fp_attributes') or {},
                      boxes=boxes, editor=dict((kk, (r or {}).get(kk)) for kk in ('garmentType', 'structure', 'sleeve', 'opening', 'hood', 'cuff', 'hem', 'length', 'fit', 'pockets')),
                      raw=raw[-1500:] if r is None else '')
            res[m][k] = rr; row.append(draw(c, rr, f'f{k}  ' + ('LoRA (fp_lora_v1)' if m == 'lora' else 'base (rewear_vlm prompt)'), boxes=(m == 'lora')))
            print(f'  장면 {k} · {"LoRA" if m == "lora" else "기본"} · {rr["seconds"]}초 · {rr["category"]} · 부위 {", ".join(rr["parts"]) or "-"}'
                  + (f' · 네모 칸 {len(boxes)}개' if m == 'lora' else '') + ('' if rr['ok'] else ' · ⚠ 답을 못 읽었어요'), flush=True)
        if row: tiles.append(np.hstack(row))
    for m in modes: json.dump(dict(model=a.base, lora=a.lora if m == 'lora' else '', frames=res[m]), open(f'{out}/fp_{m}.json', 'w'), ensure_ascii=False, indent=1)
    if tiles: cv2.imwrite(f'{out}/fp_compare.png', np.vstack(tiles))
    for m in modes:                                                               # 장면을 합친 요약: 부위마다 몇 장면에서 찾았는지
        cnt = {}
        for rr in res[m].values():
            for p in set(rr['parts']): cnt[p] = cnt.get(p, 0) + 1
        print(f'  합친 결과 ({"LoRA" if m == "lora" else "기본"} · 장면 {len(res[m])}개): ' + (', '.join(f'{p} {n}' for p, n in sorted(cnt.items(), key=lambda x: -x[1])) or '-'), flush=True)


if __name__ == '__main__':
    main()
