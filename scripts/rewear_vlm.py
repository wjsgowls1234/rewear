# REWEAR 옷 판단 (VLM: 기본 Qwen3.5-9B · Qwen3-VL-8B/4B도 가능): 펼쳐 놓고 찍은 옷 사진을 분석해 JSON으로 출력
#   분류 기준 = Fashionpedia 공식 기준표: fashionpedia_ontology.json(공식 주석 파일에서 뽑은 옷 27 · 부품 19 · 속성 294의 공식 이름)이 있으면
#     Qwen이 옷 종류(fp_category) · 보이는 부품(fp_parts) · 속성(fp_attributes)을 이 공식 이름 중에서만 선택 (목록에 없는 답은 가장 가까운 공식 이름으로).
#     그다음 편집기 틀 옵션(구조·소매·여밈·후드·주머니·무늬)을 Fashionpedia 답에서 바꿔 채우고, Fashionpedia에 없는 것(시보리 소매끝·밑단, 크기 기준 물건, 색)만 REWEAR 칸으로 질문
#     기준표 파일이 없으면 REWEAR 칸만 사용
#   + sam_prompts: 이 옷에 실제로 보이는 부품 이름(영어) → rewear_photo.py가 SAM 3.1로 위치 추출
#   + occluders / references: 옷 위에 놓인 물건, 크기 기준 물건 (A4·카드 …)
#   칸에 없는 특징은 notes에 기록
# usage: python rewear_vlm.py <photo.jpg> <out.json> [--model Qwen/Qwen3.5-9B]   (venv_vlm에서 실행, GPU)
#   Qwen3.5-9B (2026-02, 기본): 글·이미지 통합 모델 · L4·A100 (bf16 약 19GB) · 최신 transformers(AutoModelForMultimodalLM) · 생각 모드는 끄고 사용
#   Qwen3-VL-8B-Instruct: L4·A100 · Qwen3-VL-4B-Instruct: T4
# 출력 진행 표시: "[1] ..." 줄 = 받은편지함 단계 번호 (rewear_inbox.py PHOTO_STAGES)
import sys, os, re, json, time, argparse, difflib

# ---- 두 층 형식: 고를 수 있는 값 (첫 값 = 모를 때 기본값) ----
ENUMS = {
    'structure': ['top', 'outerwear', 'vest', 'dress', 'jumpsuit', 'trousers', 'shorts', 'skirt'],
    'sleeve': ['long', 'elbow', 'short', 'none'],
    'opening': ['none', 'full_zip', 'half_zip', 'buttons', 'snaps', 'toggles', 'wrap', 'open_front'],
    'neckline': ['crew', 'v_neck', 'scoop', 'shirt_collar', 'rib_collar', 'stand_collar', 'lapel', 'turtleneck', 'square', 'other'],
    'cuff': ['plain', 'rib', 'button', 'elastic', 'none'],
    'hem': ['plain', 'rib', 'elastic', 'drawstring', 'curved'],
    'waist': ['plain', 'elastic', 'drawstring', 'elastic_drawstring', 'button_zip'],   # 바지·치마 허리 마감 (고무줄 허리 → 패턴 밴드를 오그려 붙임)
    'length': ['hip', 'crop', 'waist', 'thigh', 'knee', 'midi', 'ankle', 'floor'],
    'fit': ['regular', 'slim', 'oversized'],
    'pattern': ['solid', 'stripe', 'check', 'dot', 'floral', 'graphic', 'camouflage', 'denim', 'knit_texture', 'other'],
    'reference': ['none', 'a4', 'card', 'ipad_pro_12_9', 'ipad_11', 'other_tablet', 'smartphone', 'ruler', 'aruco_marker', 'other'],   # 크기 기준 물건
}
LOWER = {'trousers', 'shorts', 'skirt'}

PROMPT = """You are a garment technologist. The photo shows ONE garment laid flat (plus maybe other objects).
Judge the garment yourself and answer with ONLY one JSON object, no markdown, using exactly these keys:

{
 "name_en": "common English name, 1-3 words (e.g. varsity jacket, zip-up hoodie, pleated skirt)",
 "name_ko": "흔한 한국어 이름 (예: 과잠, 후드집업, 플리츠 스커트)",
 "structure": one of %(structure)s,
 "sleeve": one of %(sleeve)s   (none for sleeveless or bottoms),
 "opening": one of %(opening)s   (front closure),
 "neckline": one of %(neckline)s,
 "hood": true or false,
 "cuff": one of %(cuff)s   (sleeve ends; none if no sleeves),
 "hem": one of %(hem)s (for trousers/shorts: the leg opening at the ankle; elastic = gathered by an elastic band or cuff),
 "waist": one of %(waist)s (waistband finish of trousers/shorts/skirts; plain for tops),
 "length": one of %(length)s,
 "fit": one of %(fit)s,
 "pockets": [{"type": "welt|patch|kangaroo|flap|side_seam|other", "where": "short English place, e.g. left front"}],
 "decorations": ["short English phrases, e.g. chest letter patch, sleeve embroidery"],
 "material_body": "short English, e.g. wool melton",
 "material_sleeve": "short English or null if same as body",
 "color_body": "short English color name",
 "color_sleeve": "short English color name or null if same as body",
 "pattern": one of %(pattern)s,
 "sam_prompts": ["up to 10 short English noun phrases naming distinct VISIBLE parts of this garment that a segmentation model should outline, e.g. snap buttons, rib collar, rib cuff, rib hem, welt pocket, chest patch, sleeve, hood, zipper"],
 "occluders": ["objects lying ON the garment that are not part of it, e.g. tablet, phone"],
 "references": ["flat objects of known size lying next to or on the garment, e.g. a4 paper, credit card, tablet, smartphone, ruler"],
 "reference": one of %(reference)s   (the main size-reference object; ipad_pro_12_9 = large iPad Pro about 28 x 21 cm, ipad_11 = smaller iPad about 25 x 18 cm; aruco_marker = printed black-and-white square marker),
 "notes": "anything important for re-making this garment that the keys above cannot express",
 "confidence": number 0..1
}
Rules: describe only what is visible; objects on top of the garment are occluders, never garment parts; use null or [] when unsure."""
WORN = os.environ.get('REWEAR_WORN')                                         # 영상 스캔: 입은 사람의 정면 장면 → 그 사람이 입은 옷 하나(상의/하의)만
if WORN: PROMPT = PROMPT.replace('The photo shows ONE garment laid flat (plus maybe other objects).',
                                 f'The photo shows a person WEARING clothes (a frame from a video). Judge ONLY the person\'s {WORN} garment, '
                                 'describing its own construction as if it were taken off and laid flat (ignore the pose, folds and the other garments).')

PROMPT_FP = """
ALSO classify the garment with the Fashionpedia ontology (Jia et al. 2020). Use ONLY these exact official names, copied verbatim:
 "fp_category": one of %(fp_garments)s,
 "fp_parts": [every VISIBLE part from %(fp_parts)s],
 "fp_attributes": {"<attribute group>": [official attribute names from that group that apply]} using these groups:
%(fp_attrs)s
Put fp_category, fp_parts and fp_attributes into the same single JSON object as the keys above."""


# ---------------- Fashionpedia 공식 기준표 ----------------
def load_onto(path):
    try: d = json.load(open(path, encoding='utf-8'))
    except (OSError, ValueError, TypeError): return None
    return d if d.get('garments') and d.get('parts') and d.get('attributes') else None

def _norm(x): return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'\(.*?\)', ' ', str(x).lower())).strip()

def snap(v, pool):
    """모델이 적은 이름 → 공식 이름 (그대로 · 괄호·기호 뺀 형태 · 비슷한 철자 순으로). 못 맞추면 None."""
    if v is None: return None
    s = str(v).strip().lower()
    for o in pool:
        if s == o.lower(): return o
    keep = lambda x: re.sub(r'[^a-z0-9]+', ' ', str(x).lower()).strip()   # 괄호 안 낱말도 살린 형태 ('varsity (jacket)' → 'varsity jacket')
    n = _norm(s); by = {}
    for o in pool: by.setdefault(keep(o), o); by.setdefault(_norm(o), o)
    if keep(s) in by: return by[keep(s)]
    if n in by: return by[n]
    for o in pool:                                        # 'top, t-shirt, sweatshirt'처럼 쉼표로 묶인 공식 이름의 한 조각
        if n and n in [_norm(t) for t in o.split(',')]: return o
    m = difflib.get_close_matches(n, list(by), n=1, cutoff=0.82)
    return by[m[0]] if m else None

FP_STRUCT = [('jumpsuit', 'jumpsuit'), ('dress', 'dress'), ('skirt', 'skirt'), ('shorts', 'shorts'), ('pants', 'trousers'), ('vest', 'vest'),
             ('jacket', 'outerwear'), ('coat', 'outerwear'), ('cardigan', 'outerwear'), ('cape', 'outerwear')]           # 공식 옷 이름에 들어 있는 낱말 → 편집기 구조 (나머지는 top)

def from_fp(r, d, onto):
    """Qwen의 Fashionpedia 답을 공식 이름으로 맞추고, 편집기 칸을 그 답으로 채우기. r: normalize 중인 결과."""
    fixed, used = [], []
    cat = snap(d.get('fp_category'), onto['garments'])
    if d.get('fp_category') and not cat: fixed.append('fp_category')
    part_names = [p['name'] for p in onto['parts']]
    parts = []
    for p in (d.get('fp_parts') or []) if isinstance(d.get('fp_parts'), list) else []:
        q = snap(p, part_names)
        if q and q not in parts: parts.append(q)
        elif not q: fixed.append(f'fp_parts:{str(p)[:20]}')
    attrs = {}
    got = d.get('fp_attributes') if isinstance(d.get('fp_attributes'), dict) else {}
    for g, names in got.items():
        grp = snap(g, list(onto['attributes'])) or next((k for k in onto['attributes'] if snap(str(names[0]) if isinstance(names, list) and names else '', onto['attributes'][k])), None)
        if not grp: fixed.append(f'fp_group:{str(g)[:20]}'); continue
        for nm in names if isinstance(names, list) else [names]:
            q = snap(nm, onto['attributes'][grp])
            if q: attrs.setdefault(grp, []); attrs[grp] += [q] if q not in attrs[grp] else []
            else: fixed.append(f'fp_attr:{str(nm)[:20]}')
    r.update(fp_category=cat, fp_parts=parts, fp_attributes=attrs)
    flat = [n.lower() for v in attrs.values() for n in v]
    has = lambda *ws: any(w in n for n in flat for w in ws)
    if cat:                                                                  # 구조 ← 공식 옷 종류
        c = cat.lower(); r['structure'] = next((st for w, st in FP_STRUCT if w in c), 'top'); used.append('structure')
        if r['structure'] in LOWER: r.update(sleeve='none', cuff='none', hood=False, neckline='other')
    if 'hood' in parts: r['hood'] = True; used.append('hood')                # 부품 ← 공식 부품
    if 'pocket' in parts and not r['pockets']: r['pockets'] = [dict(type='other', where='')]; used.append('pockets')
    if r['structure'] not in LOWER:                                          # 소매 길이 ← 공식 길이 속성 (헷갈리는 'short'는 REWEAR 칸 그대로)
        if has('sleeveless'): r['sleeve'] = 'none'; used.append('sleeve')
        elif has('wrist'): r['sleeve'] = 'long'; used.append('sleeve')
        elif has('three quarter', 'elbow'): r['sleeve'] = 'elbow'; used.append('sleeve')
    if has('zip'): r['opening'] = 'full_zip' if r['opening'] != 'half_zip' else 'half_zip'; used.append('opening')   # 여밈 ← 공식 여밈 속성 (단추·똑딱단추 구분은 REWEAR 칸)
    elif has('no opening'): r['opening'] = 'none'; used.append('opening')
    elif has('breasted') and r['opening'] not in ('buttons', 'snaps', 'toggles'): r['opening'] = 'buttons'; used.append('opening')
    for w, pt in (('plain', 'solid'), ('stripe', 'stripe'), ('check', 'check'), ('plaid', 'check'), ('dot', 'dot'), ('floral', 'floral'), ('camouflage', 'camouflage')):
        if has(w): r['pattern'] = pt; used.append('pattern'); break
    if r['sleeve'] == 'none': r['cuff'] = 'none'
    r['fpUsed'] = sorted(set(used)); r['fixed'] += fixed
    r['sam_prompts'] = (r['sam_prompts'] + [p for p in parts if p not in ('neckline',) and p not in r['sam_prompts']])[:12]   # 공식 부품 이름도 SAM 3.1에 입력


def log(*a): print(*a, flush=True)


def extract_json(text):
    """모델 답에서 JSON 한 덩어리 꺼내기: ```json 울타리·앞뒤 말·끝 쉼표 허용"""
    t = re.sub(r'```(?:json)?', '', text or '').strip()
    i = t.find('{')
    if i < 0: return None
    depth, j, ins, esc = 0, None, False, False
    for k in range(i, len(t)):
        c = t[k]
        if ins:
            if esc: esc = False
            elif c == '\\': esc = True
            elif c == '"': ins = False
            continue
        if c == '"': ins = True
        elif c == '{': depth += 1
        elif c == '}':
            depth -= 1
            if depth == 0: j = k; break
    s = t[i:(j + 1 if j is not None else len(t))]
    for cand in (s, re.sub(r',\s*([}\]])', r'\1', s), re.sub(r',\s*([}\]])', r'\1', s.replace("'", '"'))):
        try: return json.loads(cand)
        except ValueError: pass
    if j is None: return repair(s)                    # 답이 중간에 잘린 경우 (토큰 한도): 마지막으로 끝난 값까지만 사용
    return None


def repair(s):
    """잘린 JSON: 뒤에서부터 쉼표 자리로 잘라 보고, 열린 괄호를 닫아 읽히는 가장 긴 것을 사용"""
    cuts = [m.start() for m in re.finditer(',', s)][::-1][:40]
    for c in cuts:
        part = s[:c]; stack, ins, esc = [], False, False
        for ch in part:
            if ins:
                if esc: esc = False
                elif ch == '\\': esc = True
                elif ch == '"': ins = False
                continue
            if ch == '"': ins = True
            elif ch in '{[': stack.append('}' if ch == '{' else ']')
            elif ch in '}]' and stack: stack.pop()
        if ins: continue
        try: return json.loads(part + ''.join(reversed(stack)))
        except ValueError: continue
    return None


def pick(v, key):                                     # 고를 수 있는 값으로 맞추기 (대소문자·공백·하이픈 차이는 허용)
    opts = ENUMS[key]; s = re.sub(r'[\s\-]+', '_', str(v or '').strip().lower())
    if s in opts: return s, True
    alias = {'a4_paper': 'a4', 'paper': 'a4', 'credit_card': 'card', 'ipad': 'ipad_pro_12_9', 'ipad_pro': 'ipad_pro_12_9', 'tablet': 'other_tablet', 'phone': 'smartphone', 'marker': 'aruco_marker',
             'sleeveless': 'none', '3/4': 'elbow', 'three_quarter': 'elbow', 'zip': 'full_zip', 'zipper': 'full_zip', 'button': 'buttons', 'snap': 'snaps',
             'jacket': 'outerwear', 'coat': 'outerwear', 'outer': 'outerwear', 'pants': 'trousers', 'jeans': 'trousers', 'ribbed': 'rib', 'plain_color': 'solid',
             'collar': 'shirt_collar', 'round': 'crew', 'crewneck': 'crew', 'mock_neck': 'stand_collar', 'loose': 'oversized', 'relaxed': 'oversized', 'tight': 'slim'}
    if alias.get(s) in opts: return alias[s], True
    for o in opts:
        if o in s or s in o and len(s) > 2: return o, True
    return opts[0], False


def phrases(v, n, maxlen=40):                         # 짧은 영어 구 목록 (중복·빈 값·너무 긴 것 빼고)
    out = []
    for x in v if isinstance(v, list) else ([v] if isinstance(v, str) else []):
        s = re.sub(r'\s+', ' ', str(x if not isinstance(x, dict) else ' '.join(str(y) for y in x.values())).strip().lower())[:maxlen]
        if s and s not in ('null', 'none', 'n/a') and s not in out: out.append(s)
    return out[:n]


def normalize(d, onto=None):
    """모델 답 → 믿을 수 있는 형식. 모르는 값은 기본값으로 바꾸고 fixed 목록에 기록"""
    if not isinstance(d, dict): return None
    r, fixed = {}, []
    for k in ENUMS:
        r[k], ok = pick(d.get(k), k)
        if not ok: fixed.append(k)
    r['hood'] = bool(d.get('hood')) if not isinstance(d.get('hood'), str) else d['hood'].strip().lower() in ('true', 'yes', '1')
    if r['structure'] in LOWER: r.update(sleeve='none', cuff='none', hood=False, neckline='other')
    else: r['waist'] = 'plain'
    if r['sleeve'] == 'none': r['cuff'] = 'none'
    r['name_en'] = (phrases(d.get('name_en'), 1) or [r['structure']])[0]
    r['name_ko'] = str(d.get('name_ko') or '').strip()[:20] or None
    r['pockets'] = [dict(type=pick_free(p.get('type'), ['welt', 'patch', 'kangaroo', 'flap', 'side_seam', 'other']), where=str(p.get('where') or '')[:30])
                    for p in (d.get('pockets') or []) if isinstance(p, dict)][:6]
    r['decorations'] = phrases(d.get('decorations'), 6)
    for k in ('material_body', 'material_sleeve', 'color_body', 'color_sleeve'):
        v = d.get(k); r[k] = (str(v).strip().lower()[:30] or None) if v not in (None, '', 'null', 'none') else None
    if r['color_sleeve'] == r['color_body']: r['color_sleeve'] = None
    if r['material_sleeve'] == r['material_body']: r['material_sleeve'] = None
    r['sam_prompts'] = phrases(d.get('sam_prompts'), 10)
    r['occluders'] = phrases(d.get('occluders'), 5)
    r['references'] = phrases(d.get('references'), 3)
    if r['reference'] == 'none' and r['references']: r['reference'] = pick(r['references'][0], 'reference')[0]   # 칸을 비웠어도 목록에 적었으면
    r['notes'] = str(d.get('notes') or '').strip()[:300] or None
    try: r['confidence'] = max(0.0, min(1.0, float(d.get('confidence'))))
    except (TypeError, ValueError): r['confidence'] = None
    r['fixed'] = fixed
    if onto: from_fp(r, d, onto)
    r.update(derive(r))
    return r


def pick_free(v, opts):
    s = re.sub(r'[\s\-]+', '_', str(v or '').strip().lower())
    return s if s in opts else next((o for o in opts if o in s), 'other')


def derive(r):
    """두 층 판단 → 기존 코드가 쓰는 값들.
    garmentType: 영상 스캔(rewear_detect.py)과 같은 이름 + outer · fsType: 편집기 사진 스캔 틀(FS_TYPES) · fashionpedia: 공식 옷 종류 이름
    editorGap: 편집기 틀로는 못 만드는 것 (틀을 늘릴 때 우선순위 근거)"""
    st, sl = r['structure'], r['sleeve']
    if st in ('trousers', 'shorts'): gt = 'pants'
    elif st == 'skirt': gt = 'skirt'
    elif st in ('dress', 'jumpsuit'): gt = 'dress'
    elif r['hood']: gt = 'zip' if r['opening'] in ('full_zip', 'half_zip') else 'hoodie'
    elif st in ('outerwear', 'vest') or r['opening'] in ('full_zip', 'snaps', 'toggles', 'open_front'): gt = 'outer'
    elif r['neckline'] == 'shirt_collar' and r['opening'] == 'buttons': gt = 'shirt'
    elif sl == 'none': gt = 'tank'
    elif sl in ('short', 'elbow'): gt = 'tee'
    else: gt = 'sweat' if r['cuff'] == 'rib' or r['hem'] == 'rib' else 'tee'
    fs = {'pants': 'pants', 'skirt': 'pencil' if r['fit'] == 'slim' else 'flare'}.get(gt) or ('tank' if sl == 'none' else 'tee' if sl in ('short', 'elbow') else 'long')
    gap = []                                          # 편집기 틀(반팔 티 · 긴팔 티·맨투맨 · 민소매 · 치마 · 바지)에 없는 것
    if st in ('outerwear', 'vest') or r['opening'] != 'none': gap.append(f"앞여밈({KO_VAL['opening'].get(r['opening'], '여밈')})")
    if r['neckline'] in ('shirt_collar', 'rib_collar', 'stand_collar', 'lapel', 'turtleneck'): gap.append(KO_VAL['neckline'][r['neckline']])
    if r['hood']: gap.append('후드')
    if r['cuff'] in ('rib', 'button', 'elastic'): gap.append('소매끝 ' + KO_VAL['cuff'][r['cuff']])
    if r['hem'] in ('rib', 'elastic', 'drawstring'): gap.append('밑단 ' + KO_VAL['hem'][r['hem']])
    if r.get('waist') in ('elastic', 'drawstring', 'elastic_drawstring'): gap.append('허리 ' + KO_VAL['waist'][r['waist']])
    if st in ('dress', 'jumpsuit'): gap.append('원피스·점프수트 틀')
    return dict(fashionpedia=r.get('fp_category'), garmentType=gt, fsType=fs, editorGap=gap)


KO_VAL = {                                            # 경고·화면에 보일 한국어
    'opening': {'none': '없음', 'full_zip': '지퍼', 'half_zip': '반지퍼', 'buttons': '단추', 'snaps': '똑딱단추', 'toggles': '떡볶이 단추', 'wrap': '랩', 'open_front': '여밈 없이 열림'},
    'neckline': {'shirt_collar': '셔츠 카라', 'rib_collar': '립 카라', 'stand_collar': '스탠드 카라', 'lapel': '라펠', 'turtleneck': '터틀넥'},
    'cuff': {'rib': '시보리', 'button': '단추 커프스', 'elastic': '고무줄'},
    'hem': {'rib': '시보리', 'elastic': '고무줄', 'drawstring': '스트링'},
    'waist': {'elastic': '고무줄', 'drawstring': '스트링', 'elastic_drawstring': '고무줄+스트링', 'button_zip': '단추·지퍼'},
}


def strip_think(t):                                   # 생각하는 모델이 앞에 붙이는 <think>…</think> 제거 (그 안의 { }가 JSON으로 읽히지 않게)
    t = re.sub(r'<think>.*?</think>', '', t or '', flags=re.S)
    return t.split('</think>')[-1] if '</think>' in t else (t if '<think>' not in t else t.split('<think>')[0])


def build_prompt(onto=None, context=''):
    """Qwen에게 보낼 질문 (REWEAR 칸 + Fashionpedia 공식 이름). context: 평가처럼 사진 상황이 다를 때 덧붙이는 말."""
    prompt = PROMPT % {k: json.dumps(v) for k, v in ENUMS.items()}
    if onto: prompt += PROMPT_FP % dict(fp_garments=json.dumps(onto['garments']), fp_parts=json.dumps([p['name'] for p in onto['parts']]),
                                         fp_attrs='\n'.join(f'   "{g}": {json.dumps(v)}' for g, v in onto['attributes'].items()))
    return prompt + (('\n' + context) if context else '')


def load_model(model_id):
    """모델을 한 번 불러와 ask(사진 경로, 질문, 최대 글자 수) 함수를 반환 (평가처럼 여러 장을 볼 때 다시 불러오지 않게)."""
    import torch
    from transformers import AutoProcessor
    t0 = time.time(); vl = bool(re.search(r'qwen3-vl', model_id, re.I))       # Qwen3-VL(이미지 전용) / Qwen3.5 이후(통합 모델)
    if vl:
        from transformers import Qwen3VLForConditionalGeneration as Model
    else:
        from transformers import AutoModelForMultimodalLM as Model             # Qwen3.5 모델 카드의 방식 (최신 transformers)
    kw = {}
    if os.environ.get('REWEAR_HUB_KERNELS', '0') == '1':                         # HF Hub 커널(causal_conv1d 등) → 빌드 없이 빠른 계산
        try: import kernels; kw['use_kernels'] = True
        except ImportError: pass
    try: model = Model.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto', **kw)
    except Exception as e:
        if not kw: raise
        log(f'  Hub 커널 실패 → 기본 계산으로 ({str(e)[:120]})'); model = Model.from_pretrained(model_id, dtype=torch.bfloat16, device_map='auto')
    proc = AutoProcessor.from_pretrained(model_id)
    log(f'  모델 {model_id} · {time.time() - t0:.0f}초')
    def ask(path, text, max_new=1600):
        img = {'type': 'image', 'image': path} if vl else {'type': 'image', 'url': path}
        msgs = [{'role': 'user', 'content': [img, {'type': 'text', 'text': text}]}]
        kw = dict(tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors='pt')
        if not vl: kw['enable_thinking'] = False                                 # 생각 끄기: 바로 JSON만 (켜면 느리고 형식이 깨지기 쉬움)
        try: inp = proc.apply_chat_template(msgs, **kw)
        except TypeError: kw.pop('enable_thinking', None); inp = proc.apply_chat_template(msgs, **kw)
        inp = inp.to(model.device)
        with torch.inference_mode(): out = model.generate(**inp, max_new_tokens=max_new + (0 if vl else 800), do_sample=False)   # 같은 사진 → 같은 답
        return strip_think(proc.batch_decode([o[len(i):] for i, o in zip(inp['input_ids'], out)], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0])
    return ask


def judge(ask, path, onto=None, context=''):
    """사진 한 장 → (모델 답 dict 또는 None, 원문, 시도 횟수). 형식이 깨지면 한 번 더 질문"""
    prompt = build_prompt(onto, context); max_new = 1600 if onto else 900
    raw = ask(path, prompt, max_new); d = extract_json(raw); tries = 1
    if d is None:
        raw2 = ask(path, prompt + '\n\nYour previous answer was not valid JSON. Output the JSON object only.', max_new); d = extract_json(raw2); raw = raw + '\n---retry---\n' + raw2; tries = 2
    return d, raw, tries


def run(photo, model_id, onto=None, max_side=1280, lower_out=None):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(photo)).convert('RGB'); im.thumbnail((max_side, max_side))   # 긴 변 1280: 부품을 알아볼 만큼, 토큰은 적게
    tmp = os.path.join(os.path.dirname(os.path.abspath(photo)), 'vlm_in.jpg'); im.save(tmp, quality=92)
    t0 = time.time(); ask = load_model(model_id)
    d, raw, tries = judge(ask, tmp, onto)
    low = None
    if lower_out and WORN:                                   # 같은 모델로 하의도 (고무줄 허리 · 발목 고무줄 인식)
        global PROMPT
        keep = PROMPT; PROMPT = PROMPT.replace(f"person\'s {WORN} garment", "person\'s lower-body (trousers, shorts or skirt) garment")
        t1 = time.time(); dl, rawl, tl = judge(ask, tmp, onto); PROMPT = keep
        low = (dl, rawl, tl, round(time.time() - t1, 1))
    try: os.remove(tmp)
    except OSError: pass
    return d, raw, tries, round(time.time() - t0, 1), low


def save(out, model, d, raw, tries, sec, onto):
    r = normalize(d, onto)
    res = dict(ok=r is not None, model=model, tries=tries, seconds=sec, ontology=onto and onto.get('source'), attributes=r, raw=raw[-6000:])
    json.dump(res, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('photo'); ap.add_argument('out'); ap.add_argument('--model', default=os.environ.get('REWEAR_VLM', 'Qwen/Qwen3.5-9B'))
    ap.add_argument('--ontology', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fashionpedia_ontology.json'))
    ap.add_argument('--lower', default=None, help='영상 스캔: 하의 판단을 이 파일에 (고무줄 허리 · 발목 고무줄)')
    a = ap.parse_args(); onto = load_onto(a.ontology)
    log(f"[1] VLM이 옷을 보고 판단하는 중 ({a.model} · 기준표 {'Fashionpedia 공식 ' + str(onto['counts']) if onto else '없음 → REWEAR 칸만'})")
    d, raw, tries, sec, low = run(a.photo, a.model, onto, lower_out=a.lower)
    r = save(a.out, a.model, d, raw, tries, sec, onto)
    keys = ('name_ko', 'name_en', 'fp_category', 'fp_parts', 'fp_attributes', 'fpUsed', 'garmentType', 'fsType', 'opening', 'neckline', 'cuff', 'hem', 'waist', 'reference', 'sam_prompts', 'editorGap', 'fixed')
    if r is None: log('VLM 답을 읽지 못함 (형식이 JSON이 아님): 기존 목록 사용')
    else: log('VLM', json.dumps({k: r.get(k) for k in keys}, ensure_ascii=False))
    if low:
        rl = save(a.lower, a.model, *low, onto)
        log('VLM 하의', json.dumps({k: rl.get(k) for k in ('name_ko', 'name_en', 'structure', 'waist', 'hem', 'fit', 'length', 'material_body')}, ensure_ascii=False) if rl else '읽지 못함')


if __name__ == '__main__':
    main()