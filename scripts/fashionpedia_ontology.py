# Fashionpedia 공식 기준표 받기: 옷 27가지 · 부품 19가지 · 세부 속성 294가지의 공식 이름을 주석 파일에서 추출
#   rewear_vlm.py가 이 파일을 읽어 Qwen이 이 이름 중에서만 고르게 함
#   출처: https://github.com/cvdfoundation/fashionpedia (instances_attributes_val2020.json · CC BY 4.0)
# usage: python fashionpedia_ontology.py <out.json> [--cache /content/fp_val2020.json]
import sys, os, json, urllib.request, collections

URL = 'https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json'
PART_SUPERS = {'garment parts', 'closures', 'decorations'}            # 부품 (그 밖의 상위 분류는 옷·소품)
GARMENT_SUPERS = {'upperbody', 'lowerbody', 'wholebody'}             # 옷 (모자·신발·가방 같은 소품 빼고)


def main():
    a = sys.argv[1:]; out = a[0]
    cache = a[a.index('--cache') + 1] if '--cache' in a else '/content/fp_val2020.json'
    if not os.path.exists(cache) or os.path.getsize(cache) < 1_000_000:
        print('Fashionpedia 공식 주석 파일 받는 중 …', URL, flush=True)
        urllib.request.urlretrieve(URL, cache)
    d = json.load(open(cache, encoding='utf-8'))
    cats, atts = d['categories'], d['attributes']
    parts = [c for c in cats if str(c.get('supercategory', '')).lower() in PART_SUPERS]
    if len(parts) != 19:                                              # 상위 분류 이름이 예상과 다르면 공식 번호 순서로 (0~26 옷, 27~45 부품)
        print('참고: 부품 상위 분류 이름이 예상과 달라 번호로 구분 ·', sorted({c.get('supercategory') for c in cats}))
        parts = [c for c in cats if c['id'] >= 27]
    part_ids = {c['id'] for c in parts}
    main_ = [c for c in cats if c['id'] not in part_ids]
    garments = [c for c in main_ if str(c.get('supercategory', '')).lower() in GARMENT_SUPERS] or main_
    by_super = collections.OrderedDict()
    for t in sorted(atts, key=lambda t: (str(t.get('supercategory')), t['id'])): by_super.setdefault(str(t.get('supercategory')), []).append(t['name'])
    # 실제 주석에서 어떤 옷에 어떤 속성이 붙었는지 (Qwen에게 '이 옷에 어울리는 속성'을 보여 주는 데 사용)
    name_of_cat = {c['id']: c['name'] for c in cats}; name_of_att = {t['id']: t['name'] for t in atts}
    seen = collections.defaultdict(collections.Counter)
    for an in d.get('annotations', []):
        for t in an.get('attribute_ids') or []: seen[name_of_cat.get(an['category_id'])][name_of_att.get(t)] += 1
    onto = dict(source='Fashionpedia (Jia et al., ECCV 2020) · instances_attributes_val2020.json', url='https://fashionpedia.github.io/home/', license='CC BY 4.0',
                counts=dict(main=len(main_), parts=len(parts), attributes=len(atts)),
                main=[dict(id=c['id'], name=c['name'], supercategory=c.get('supercategory')) for c in main_],
                garments=[c['name'] for c in garments],
                parts=[dict(id=c['id'], name=c['name'], supercategory=c.get('supercategory')) for c in parts],
                attributes=by_super,
                attributes_seen={k: [n for n, _ in v.most_common()] for k, v in seen.items() if k})
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(onto, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f"Fashionpedia 기준표 저장: {out}")
    print(f"  옷·소품 {len(main_)}가지 (그중 옷 {len(garments)}) · 부품 {len(parts)}가지 · 속성 {len(atts)}가지 · 속성 상위 분류 {len(by_super)}개")
    print('  옷:', ', '.join(onto['garments']))
    print('  부품:', ', '.join(c['name'] for c in parts))
    for k, v in by_super.items(): print(f'  [{k}] {len(v)}개 · 예: ' + ', '.join(v[:6]))


if __name__ == '__main__':
    main()
