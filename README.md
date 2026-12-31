# REWEAR : 3D 스캔 리폼 시뮬레이션 웹서비스

![스캔한 옷을 화면에서 고치고 실제 옷으로 만들기까지](images/first_view.jpg)

<br>

입은 옷을 회전 영상으로 찍어 3D로 복원하고, 화면에서 고쳐 보며 리폼 결과를 미리 확인하는 웹서비스이다.

패턴이 없는 옷도 어떻게 고칠지 먼저 보고, 어디를 잘라야 하는지 확인할 수 있게 하는 것이 목표다.

옷은 SAM 3와 MV-SAM3D로, 아바타는 SAM 3D Body로 복원했다. 아바타는 표준 자세가 아니라 촬영한 사람의 자세를 그대로 따른다.

**체험하기: https://rewear-capstone.web.app**

샘플 옷으로 바로 고쳐 볼 수 있다.

<img src="images/edit_top.gif" alt="상의의 소매, 기장, 목선을 고치는 화면" width="400">

소매, 기장, 목선을 고치는 화면. 이 화면의 3D 옷은 상용 모델로 만들었다.

<br>

<img src="images/real_garment.jpg" alt="AR 선을 따라 고친 옷" width="700">

(a) 옷 위에 AR로 표시한 자를 선, (b) 선을 따라 자른 청바지, (c) 청바지로 만든 치마

<br>

## 코드와 실행 결과

이 저장소에는 웹서비스를 만들면서 실험한 학습 노트북과 3D 옷 처리 코드가 있다. 웹 편집기는 [rewear-expo](https://github.com/wjsgowls1234/rewear-expo)에 있다.

| 코드 | 넣는 것 | 나오는 것 | 결과 |
|---|---|---|---|
| `1_pattern_dataset`, `2_pattern_lora` | 입은 옷 사진 | 옷 패턴 | 형식에 맞는 답 19/60 → 60/60 |
| `3_parts_lora` | 옷 사진 | 소매, 후드, 주머니 위치 | 부품 F1 0.67 → 0.79 |
| `4_parts_pointnet2` | 3D 옷 | 부위별로 나뉜 3D 옷 | 합성 옷에서 점 정확도 93.6% |
| `rewear_s3o_shell`, `rewear_pants_outer` | 두 겹으로 복원된 3D 옷 | 바깥면만 남긴 3D 옷 | 천이 겹친 부위는 남음 |

<br>

### 사진에서 패턴 추정

`notebooks/2_pattern_lora.ipynb`

<img src="images/pattern_lora_result.jpg" alt="사진에서 추정한 패턴" width="700">

(a) 넣은 사진, (b) 상의 패턴, (c) 바지 패턴. 기장이 길어지고 주머니가 빠지는 등 실제 옷과 다른 부분이 있다.

<br>

### 사진에서 부위 찾기

`notebooks/3_parts_lora.ipynb`

<img src="images/parts_lora_boxes.jpg" alt="후드, 소매, 주머니를 찾은 결과" width="450">

후드, 소매, 주머니를 찾아 이름과 위치를 상자로 알려 준다.

<br>

### 3D 옷을 부위별로 나누기

`notebooks/4_parts_pointnet2.ipynb`

<img src="images/pointnet2_scan_rule.jpg" alt="반집업과 바지를 부위별로 나눈 결과" width="700">

직접 스캔한 반집업과 바지에 적용한 결과. 배와 허벅지를 밴드로 잘못 보는 경우가 있어(a, c), 좁은 부위는 옷 끝에만 있도록 규칙을 더했다(b, d).

<br>

### 바깥면만 남기기

`scripts/rewear_s3o_shell.py`, `scripts/rewear_pants_outer.py`

<img src="images/outer_shell.jpg" alt="바깥면만 남기기 전과 후의 단면" width="700">

옷을 가로로 자른 단면. 빨강이 처리 전, 파랑이 처리 후다. (a), (b) 후드티, (c), (d) 바지

<br>

## 실행

Google Colab에서 실행했다. 경로는 구글 드라이브 `rewear` 폴더 기준이며, 노트북 맨 위 설정 셀에서 바꾼다.

| 노트북 | 필요한 것 |
|:---:|---|
| 1 | 디스크 약 40GB |
| 2 | 1번 결과, A100 |
| 3 | `scripts/` 파일, `fashionpedia_ontology.json`, A100 |
| 4 | GarmentCodeData 한 묶음, A100 또는 L4 |

바지의 바깥면만 남기려면 이렇게 실행한다.

```bash
pip install numpy scipy trimesh
python scripts/rewear_pants_outer.py <바지.glb> <출력.glb>
```

상의의 바깥면 추출과 펼치기는 `python scripts/rewear_s3o_flatten.py <스캔 폴더> <옷 이름>`으로 한 번에 실행한다.

학습된 가중치와 스캔 파일은 용량과 초상권 문제로 포함하지 않았다. 그래서 3D 처리 코드와 노트북 4의 7번 셀부터는 직접 만든 스캔이 있어야 실행된다.

<br>

## 한계

- 셔츠 위에 조끼를 입은 것처럼 겹쳐 입은 옷은 나누지 못하고 한 벌로 인식한다.
- 복원한 옷과 편집기의 치수를 실제 옷과 비교하지 못했다.
- 바로 재단할 수 있는 패턴은 아직 얻지 못했다.
- 주머니, 소매 끝단 같은 좁은 부위는 잘 나뉘지 않는다.

<br>

## 폴더 구조

```
notebooks/
  1_pattern_dataset.ipynb    패턴 추정용 학습 데이터 만들기
  2_pattern_lora.ipynb       패턴 추정 LoRA 학습, 평가
  3_parts_lora.ipynb         부품 인식 LoRA 학습, 평가
  4_parts_pointnet2.ipynb    3D 부위 분할 학습, 평가, 실제 스캔 적용

scripts/
  rewear_s3o_flatten.py      옷을 잘라 펼치는 전체 과정
  rewear_s3o_shell.py        바깥면만 남기기 (광선)
  rewear_pants_outer.py      바지 바깥면만 남기기 (다리 중심선)
  rewear_s3o_seg.py          자를 위치 찾기
  rewear_flatten.py          LSCM, ARAP
  rewear_s3o_clean.py        외곽선 정리, 시접
  fp_ft_prep.py              Fashionpedia 학습 데이터 만들기
  fashionpedia_ontology.py   Fashionpedia 공식 이름 목록 만들기
  fashionpedia_eval.py       부품 인식 평가
  rewear_vlm.py              Qwen 추론

results/                     그래프, 부위별 IoU 표, 학습 로그
images/                      README 그림
```

<br>

## 사용한 데이터와 모델

- [ChatGarmentDataset](https://huggingface.co/datasets/sy000/ChatGarmentDataset) (Bian et al., CVPR 2025)
- [Fashionpedia](https://github.com/cvdfoundation/fashionpedia) (Jia et al., ECCV 2020), CC BY 4.0
- [GarmentCodeData](https://igl.ethz.ch/projects/GarmentCodeData/) (Korosteleva et al., ECCV 2024)
- [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) (Korosteleva and Sorkine-Hornung, ACM TOG 2023)
- LSCM (Lévy et al., SIGGRAPH 2002), ARAP (Liu et al., SGP 2008)
- SAM 3 (Carion et al., 2025), SAM 3D Objects (Chen et al., CVPR 2026), SAM 3D Body (Yang et al., 2026), MV-SAM3D (Li et al., 2026)
- PointNet++ (Qi et al., NIPS 2017)
- Qwen3.5-9B, LoRA (Hu et al., ICLR 2022)
