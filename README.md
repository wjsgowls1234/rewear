# 3D 리폼 웹편집기 REWEAR 에 적용하기 위한 옷 세부 부위 인식 실험

[REWEAR](https://rewear-capstone.web.app)는 입은 옷을 영상으로 찍어 3D로 복원하고, 화면에서 고쳐 보며 리폼 결과를 미리 확인하는 웹 편집기이다.

![스캔한 옷을 화면에서 고치고 실제 옷으로 만들기까지](images/first_view.jpg)

<br>

## 왜 부위 인식이 필요한가

복원한 3D 옷은 소매, 후드, 주머니가 구분되지 않은 한 덩어리이다. 주머니를 떼거나 소매 끝단만 바꾸는 것처럼 부위별로 고치려면, 편집기가 각 부위의 위치를 알아야 한다.

그래서 두 가지 방법을 실험했다.

| 방법 | 순서 |
|---|---|
| A. 사진에서 찾아 3D로 옮기기 | 부위 찾기 (Qwen) → 윤곽 따기 (SAM 3) → 3D 옷으로 옮기기 |
| B. 3D에서 바로 나누기 | 3D 옷의 점마다 부위 분류 (PointNet++) |

<br>

## 방법 A. 사진에서 찾아 3D로 옮기기

### 1. 부위 찾기 (Qwen LoRA)

Qwen3.5-9B를 Fashionpedia 8,000벌로 학습해 옷 사진에서 부위의 이름과 위치를 답하게 했다. 부품 F1은 0.67에서 0.79로 올랐지만, 위치가 상자로만 나온다.

<img src="images/parts_lora_boxes.jpg" alt="후드, 소매, 주머니를 상자로 찾은 결과" width="450">

코드: `notebooks/3_parts_lora.ipynb`, `scripts/rewear_parts_fp_worker.py`

<br>

### 2. 윤곽 따기 (Qwen + SAM 3)

Qwen이 찾은 상자와 겹치는 SAM 3 마스크만 골라 부위의 윤곽을 얻었다. 허리 밴드와 밑단처럼 Fashionpedia에 없는 부위는 옷 안에서의 위치로 정했다.

<img src="images/pocket_qwen_sam3.jpg" alt="카고바지의 주머니, 허리 밴드, 밑단을 찾은 결과" width="700">

노랑이 주머니, 초록이 허리 밴드, 보라가 밑단, 파랑이 끈이다. (a), (b)는 주머니가 모양대로 나왔고, 옆에서 본 (c), (d)는 SAM 3가 놓쳐 상자 모양으로 남았다.

코드: `scripts/rewear_parts_mask.py`

<br>

### 3. 3D 옷으로 옮기기

여러 장면의 부위 마스크를 3D 옷에 겹쳐, 점마다 다수결로 부위를 정했다.

<img src="images/parts_to_3d.jpg" alt="부위 마스크를 3D 옷으로 옮긴 결과" width="450">

보라가 후드, 초록이 소매, 분홍이 허리 밴드, 노랑이 밑단이다. 한쪽 소매가 몸판에 붙었고 주머니는 빠졌다. 장면마다 팔이 움직인 것이 원인으로 보여, 사람의 자세를 거쳐 옮기는 방식(`rewear_parts_body.py`)도 만들었다.

코드: `scripts/rewear_parts_3d.py`, `scripts/rewear_parts_body.py`

<br>

## 방법 B. 3D에서 바로 나누기 (PointNet++)

GarmentCodeData의 합성 옷 3,088벌(학습 2,780, 검증 308)로 3D 옷의 점마다 부위를 분류하게 학습했다. 합성 옷에서는 점 정확도가 93.6%였다.

<img src="images/pointnet2_scan_rule.jpg" alt="반집업과 바지를 부위별로 나눈 결과" width="700">

*앞의 테스트 옷과 다른 착장임*

실제 스캔에서는 배와 허벅지를 밴드로 잘못 분류했다(a, c). 좁은 부위는 옷 끝에만 있도록 규칙을 더하자, 반집업은 몸판, 소매, 소매 끝단, 밑단으로 나뉘었지만(b) 바지는 허리와 밑단이 나뉘지 않았다(d).

코드: `notebooks/4_parts_pointnet2.ipynb`

<br>

## 편집기에 적용할 수 있는가

| 방법 | 잘 나온 부위 | 안 된 부위 | 편집기에 쓰기 어려운 점 |
|---|---|---|---|
| A-1. Qwen LoRA | 후드, 소매, 주머니 | 윤곽 | 상자라서 자를 선을 정할 수 없음 |
| A-2. Qwen + SAM 3 | 후드, 소매, 정면의 주머니 | 옆에서 본 주머니 | 사진에서만 나뉘고 3D 위치는 모름 |
| A-3. 3D로 옮기기 | 후드, 한쪽 소매, 허리 밴드 | 다른 쪽 소매, 주머니 | 옷마다 빠지는 부위가 다름 |
| B. PointNet++ + 규칙 | 반집업의 몸판, 소매, 밑단 | 후드, 바지의 허리와 밑단 | 학습에 쓴 합성 옷과 실제 스캔이 다름 |

소매처럼 큰 부위는 나눌 수 있었지만, 주머니처럼 작은 부위는 3D에서 안정적으로 찾지 못했다. 그래서 세부 부위 편집은 아직 REWEAR에 적용하지 못했다.

<br>

## 남은 문제

- 주머니, 소매 끝단, 허리 밴드 같은 좁은 부위의 인식 성능을 높여야 한다.
- 셔츠 위에 조끼를 입은 것처럼 겹쳐 입은 옷은 나누지 못하고 한 벌로 인식한다.
- 실제 옷의 결과는 눈으로만 비교했고, 점수로 측정하지 못했다.

<br>

## 실행

Google Colab에서 실행했다. 경로는 구글 드라이브 `rewear` 폴더 기준이며, 노트북 맨 위 설정 셀에서 바꾼다.

| 하는 일 | 코드 | 필요한 것 |
|---|---|---|
| 부위 찾기 학습 | `3_parts_lora.ipynb` | `scripts/` 파일, `fashionpedia_ontology.json`, A100 |
| 3D 부위 나누기 학습 | `4_parts_pointnet2.ipynb` | GarmentCodeData 한 묶음, A100 또는 L4 |

방법 A는 스캔 결과가 있는 폴더를 지정해 차례로 실행한다. 앞의 두 개는 GPU가 필요하고, 두 번째는 [SAM 3](https://github.com/facebookresearch/sam3)를 먼저 설치해야 한다.

```bash
python scripts/rewear_parts_fp_worker.py <스캔 폴더> <옷 이름> <결과 폴더> --frames 24,16,12,8 --lora <LoRA 폴더>
python scripts/rewear_parts_mask.py <스캔 폴더> <옷 이름> <결과 폴더> --boxfill
python scripts/rewear_parts_3d.py <스캔 폴더> <옷 이름> <결과 폴더>
```

학습된 가중치와 스캔 파일은 용량과 초상권 문제로 포함하지 않았다. 그래서 방법 A의 코드와 노트북 4의 7번 셀부터는 직접 만든 스캔이 있어야 실행된다.

<br>

## 폴더 구조

```
부위 인식
  notebooks/3_parts_lora.ipynb         Qwen LoRA 학습, 평가
  notebooks/4_parts_pointnet2.ipynb    PointNet++ 학습, 평가, 실제 스캔 적용
  scripts/rewear_parts_fp_worker.py    부위 이름과 상자 찾기 (Qwen LoRA)
  scripts/rewear_parts_mask.py         부위 윤곽 따기 (Qwen 상자, SAM 3)
  scripts/rewear_parts_3d.py           부위 마스크를 3D로 옮기기 (여러 장면 다수결)
  scripts/rewear_parts_body.py         부위 마스크를 3D로 옮기기 (사람 자세 이용)
  scripts/rewear_s3o_merge.py          3D 옷을 장면 각도에 맞추는 함수
  scripts/rewear_vlm.py                Qwen 추론
  scripts/fp_ft_prep.py                Fashionpedia 학습 데이터 만들기
  scripts/fashionpedia_ontology.py     Fashionpedia 공식 이름 목록 만들기
  scripts/fashionpedia_eval.py         부품 인식 평가

그 밖에 시도한 코드
  notebooks/1_pattern_dataset.ipynb    패턴 추정용 학습 데이터 만들기
  notebooks/2_pattern_lora.ipynb       사진에서 패턴 추정
  scripts/rewear_s3o_shell.py          3D 옷에서 바깥면만 남기기
  scripts/rewear_pants_outer.py        바지에서 바깥면만 남기기
  scripts/rewear_s3o_flatten.py        3D 옷을 잘라 펼치기
  scripts/rewear_s3o_seg.py            자를 위치 찾기
  scripts/rewear_flatten.py            LSCM, ARAP
  scripts/rewear_s3o_clean.py          외곽선 정리

results/                               그래프, 부위별 IoU 표, 학습 로그
images/                                README 그림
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
