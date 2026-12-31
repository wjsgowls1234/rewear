# REWEAR : 3D 스캔 리폼 시뮬레이션 웹서비스

![스캔한 옷을 화면에서 고치고 실제 옷으로 만들기까지](images/first_view.jpg)

<br>

입은 옷을 회전 영상으로 찍어 3D로 복원하고, 화면에서 고쳐 보며 리폼 결과를 미리 확인하는 웹서비스이다.

패턴이 없는 옷도 어떻게 고칠지 먼저 보고, 어디를 잘라야 하는지 확인할 수 있게 하는 것이 목표다.

옷은 SAM 3와 MV-SAM3D로, 아바타는 SAM 3D Body로 복원했다. 아바타는 표준 자세가 아니라 촬영한 사람의 자세를 그대로 따른다.

**체험하기: https://rewear-capstone.web.app**

샘플 옷으로 바로 고쳐 볼 수 있다.

<img src="images/edit_top.gif" alt="상의의 소매, 기장, 목선을 고치는 화면" width="400">

소매, 기장, 목선을 고치는 화면.

<br>

<img src="images/real_garment.jpg" alt="AR 선을 따라 고친 옷" width="700">

(a) 옷 위에 AR로 표시한 자를 선, (b) 선을 따라 자른 청바지, (c) 청바지로 만든 치마

<br>

## 세부 부위 인식 실험

복원한 3D 옷은 한 덩어리라서 소매만 줄이거나 주머니만 떼려면 부위의 위치를 먼저 알아야 한다. 이 저장소에는 옷의 세부 부위를 찾으려고 시도한 코드를 모았다. 아직 배포한 웹서비스에는 적용하지 못했다.

| 순서 | 코드 | 넣는 것 | 나오는 것 |
|---|---|---|---|
| 1. 부위 찾기 | `3_parts_lora.ipynb`, `rewear_parts_fp_worker.py` | 옷 사진 | 부위 이름과 상자 |
| 2. 윤곽 따기 | `rewear_parts_mask.py` | 1번의 상자, 영상 장면 | 장면별 부위 마스크 |
| 3. 3D로 옮기기 | `rewear_parts_3d.py`, `rewear_parts_body.py` | 2번의 마스크, 3D 옷 | 부위가 표시된 3D 옷 |
| 다른 방법 | `4_parts_pointnet2.ipynb` | 3D 옷 | 부위별로 나뉜 3D 옷 |

<br>

### 1. 사진에서 부위 찾기 (Qwen LoRA)

Qwen3.5-9B를 Fashionpedia 8,000벌로 학습해 부위의 이름과 위치를 답하게 했다. 부품 F1은 0.67에서 0.79로 올랐지만, 위치가 상자로만 나온다.

<img src="images/parts_lora_boxes.jpg" alt="후드, 소매, 주머니를 상자로 찾은 결과" width="450">

<br>

### 2. 윤곽 따기 (Qwen + SAM 3)

Qwen이 찾은 상자와 겹치는 SAM 3 마스크만 골라 부위의 윤곽을 얻었다. 허리 밴드와 밑단처럼 Fashionpedia에 없는 부위는 옷 안에서의 위치로 정했다.

<img src="images/pocket_qwen_sam3.jpg" alt="카고바지의 주머니, 허리 밴드, 밑단을 찾은 결과" width="700">

노랑이 주머니, 초록이 허리 밴드, 보라가 밑단, 파랑이 끈이다. (a), (b)는 주머니가 모양대로 나왔고, 옆에서 본 (c), (d)는 SAM 3가 놓쳐 상자 모양으로 남았다.

<br>

### 3. 3D 옷으로 옮기기

여러 장면의 부위 마스크를 3D 옷에 겹쳐 점마다 다수결로 부위를 정했다.

<img src="images/parts_to_3d.jpg" alt="부위 마스크를 3D 옷으로 옮긴 결과" width="450">

보라가 후드, 초록이 소매, 분홍이 허리 밴드, 노랑이 밑단이다. 후드와 한쪽 소매, 허리 밴드는 나뉘었지만 다른 쪽 소매가 몸판에 붙고 주머니는 빠졌다. 장면마다 팔이 움직인 것이 원인으로 보여, 사람의 자세를 거쳐 옮기는 방식(`rewear_parts_body.py`)도 만들었다.

<br>

### 다른 방법: 3D에서 바로 나누기 (PointNet++)

GarmentCodeData의 합성 옷 3,088벌(학습 2,780, 검증 308)로 3D 옷의 점마다 부위를 분류하게 학습했다. 합성 옷에서는 점 정확도가 93.6%였지만 실제 스캔에서는 떨어졌다.

<img src="images/pointnet2_scan_rule.jpg" alt="반집업과 바지를 부위별로 나눈 결과" width="700">

*앞의 테스트 옷과 다른 착장임*

배와 허벅지를 밴드로 잘못 보는 경우가 있어(a, c), 좁은 부위는 옷 끝에만 있도록 규칙을 더했다(b, d).

<br>

## 그 밖의 코드

| 코드 | 하는 일 |
|---|---|
| `1_pattern_dataset.ipynb`, `2_pattern_lora.ipynb` | 옷 사진에서 패턴 추정 |
| `rewear_s3o_shell.py`, `rewear_pants_outer.py` | 두 겹으로 복원된 옷에서 바깥면만 남기기 |
| `rewear_s3o_flatten.py` | 3D 옷을 잘라 펼치기 |

<br>

## 실행

Google Colab에서 실행했다. 경로는 구글 드라이브 `rewear` 폴더 기준이며, 노트북 맨 위 설정 셀에서 바꾼다.

| 노트북 | 필요한 것 |
|:---:|---|
| 1 | 디스크 약 40GB |
| 2 | 1번 결과, A100 |
| 3 | `scripts/` 파일, `fashionpedia_ontology.json`, A100 |
| 4 | GarmentCodeData 한 묶음, A100 또는 L4 |

부위 인식은 스캔 결과가 있는 폴더를 지정해 차례로 실행한다. 1번과 2번은 GPU가 필요하고, 2번은 [SAM 3](https://github.com/facebookresearch/sam3)를 먼저 설치해야 한다.

```bash
python scripts/rewear_parts_fp_worker.py <스캔 폴더> <옷 이름> <결과 폴더> --frames 24,16,12,8 --lora <LoRA 폴더>
python scripts/rewear_parts_mask.py <스캔 폴더> <옷 이름> <결과 폴더> --boxfill
python scripts/rewear_parts_3d.py <스캔 폴더> <옷 이름> <결과 폴더>
```

바지의 바깥면만 남기려면 이렇게 실행한다.

```bash
pip install numpy scipy trimesh
python scripts/rewear_pants_outer.py <바지.glb> <출력.glb>
```

상의의 바깥면 추출과 펼치기는 `python scripts/rewear_s3o_flatten.py <스캔 폴더> <옷 이름>`으로 한 번에 실행한다.

학습된 가중치와 스캔 파일은 용량과 초상권 문제로 포함하지 않았다. 그래서 부위 인식 코드, 3D 처리 코드와 노트북 4의 7번 셀부터는 직접 만든 스캔이 있어야 실행된다.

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
  rewear_parts_fp_worker.py  부위 이름과 상자 찾기 (Qwen LoRA)
  rewear_parts_mask.py       부위 윤곽 따기 (Qwen 상자, SAM 3)
  rewear_parts_3d.py         부위 마스크를 3D로 옮기기 (여러 장면 다수결)
  rewear_parts_body.py       부위 마스크를 3D로 옮기기 (사람 자세 이용)
  rewear_s3o_merge.py        3D 옷을 장면 각도에 맞추는 함수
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
