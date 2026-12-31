# 3D 옷의 세부 부위 분류 실험

[REWEAR](https://rewear-capstone.web.app)는 입은 옷을 영상으로 찍어 3D로 복원하고, 화면에서 고쳐 보며 리폼 결과를 미리 확인하는 웹 편집기이다.

![스캔한 옷을 화면에서 고치고 실제 옷으로 만들기까지](images/first_view.jpg)

*3D 옷은 영상에서 SAM 3로 상하의를 분리해 MV-SAM3D로 복원. 아바타는 SAM 3D Body로 추출

<br>

## 왜 부위 인식이 필요한가

복원한 3D 옷은 소매, 후드, 주머니가 구분되지 않은 한 덩어리이다. 주머니를 떼거나 소매 끝단만 바꾸는 것처럼 부위별로 고치려면, 편집기가 각 부위의 위치를 알아야 한다.

<br>

## 두 가지 가설과 방법

여기서 부위를 나눈다는 것은 옷을 자르는 것이 아니라, 3D 옷의 점마다 어느 부위인지 표시하는 것이다. 부위 정답이 표시된 실제 옷의 3D 데이터를 구하기 어려워서, 실제 옷의 3D 정답 없이도 할 수 있는 두 가지 방법을 시도했다.

| | 방법 A. 사진에서 찾아 3D로 옮기기 | 방법 B. 3D에서 바로 나누기 |
|---|---|---|
| **가&#8288;설** | 사진에서는 부위를 잘 찾는 모델이 이미 있으니, 그 결과를 3D로 옮기면 3D 학습 없이도 부위를 알 수 있을 것이다. | 가상 옷의 3D 모양으로 부위를 배우면, 스캔한 옷도 사진 없이 모양만으로 부위를 나눌 수 있을 것이다. |
| **순&#8288;서** | 부위 찾기 (Qwen) → 윤곽 따기 (SAM 3) → 3D 옷으로 옮기기 | 3D 옷의 점마다 부위 분류 (PointNet++) |

<br>

## 방법 A. 사진에서 찾아 3D로 옮기기

Qwen과 SAM 3는 사진만 볼 수 있는 모델이다. 그래서 3D 복원에 쓴 영상 장면에서 먼저 부위를 찾고, 그 결과를 3D 옷에 옮겼다.

![영상 장면에서 Qwen으로 부위를 찾고 SAM 3로 윤곽을 딴 과정](images/parts_steps.jpg)

영상 장면에서 Qwen이 부위를 상자로 찾고, SAM 3가 그 윤곽을 딴다. 아래는 이렇게 여러 장면에서 얻은 결과를 같은 옷의 3D에 옮긴 것이다.

![Qwen과 SAM 3로 찾은 부위를 3D 옷에 옮긴 결과](images/parts_3d.gif)

청록이 후드, 주황이 소매, 분홍이 소매 끝단, 노랑이 주머니, 초록이 허리 밴드, 보라가 밑단, 파랑이 끈이다. 후드, 양쪽 소매, 허리 밴드는 대체로 나뉘었다. 카고바지의 주머니는 일부만 칠해졌고, 후드티의 앞주머니와 밑단은 찾지 못했다.

| 순서 | 하는 일 | 코드 |
|---|---|---|
| 1. 부위 찾기 | Fashionpedia 8,000벌로 학습한 Qwen3.5-9B가 영상 장면에서 부위의 이름과 상자를 찾는다. 학습 후 부품 F1이 0.67에서 0.79로 올랐다. | `notebooks/3_parts_lora.ipynb`<br>`scripts/rewear_parts_fp_worker.py` |
| 2. 윤곽 따기 | 상자와 겹치는 SAM 3 마스크를 골라 부위의 윤곽을 얻는다. SAM 3가 주머니를 놓친 장면은 Qwen이 찾은 상자로 채우고, 밑단은 옷 안에서의 위치로 정한다. | `scripts/rewear_parts_mask.py` |
| 3. 3D로 옮기기 | 여러 장면의 마스크를 3D 옷에 겹쳐, 점마다 다수결로 부위를 정한다. | `scripts/rewear_parts_3d.py` |

원본 사진: [`samples/A_photo`](samples/A_photo)

같은 방법이라도 스캔마다 결과가 달랐다. 다른 스캔에서는 한쪽 소매가 몸판에 붙고 주머니가 모두 빠졌다. 그래서 사람의 자세를 거쳐 옮기는 방식(`scripts/rewear_parts_body.py`)도 만들었다.

<br>

## 방법 B. 3D에서 바로 나누기 (PointNet++)

GarmentCodeData의 가상 옷 3,088벌(학습 2,780, 검증 308)로 3D 옷의 점마다 부위를 분류하게 학습했다. 가상 옷에서는 점 정확도가 93.6%였다.

![시험에 쓴 플리스와 바지를 입고 촬영한 장면](images/pointnet2_source.jpg)

*앞의 테스트 옷과 다른 착장임*

이 옷을 영상으로 찍어 3D로 복원한 뒤, 사진 없이 3D만 넣어 부위를 나눴다.

![PointNet++로 3D 옷을 바로 나눈 결과](images/pointnet2_3d.gif)

색은 방법 A와 같고, 회색은 몸판과 다리이다. 모델은 플리스의 허리 뒤쪽과 바지의 허벅지까지 밴드로 잘못 분류했다. 그래서 부위가 있을 수 있는 위치를 정해 결과를 보정했다.

- 허리 밴드, 밑단, 소매 끝단은 옷의 끝에서 8cm, 깃은 위쪽 끝에서 10cm 안에만 있을 수 있다.
- 이 범위를 벗어난 점은 주변 점의 부위로 바꾼다.

보정하자 잘못 칠해진 곳은 사라졌고, 플리스는 소매와 소매 끝단이 나뉘었다. 하지만 모델이 찾지 못한 부위까지 살릴 수는 없어서, 플리스의 앞쪽 밑단은 거의 빠졌고 바지는 허리와 밑단이 나뉘지 않았다.

코드: `notebooks/4_parts_pointnet2.ipynb`<br>원본 사진: [`samples/B_photo`](samples/B_photo)<br>복원한 3D 옷: [`samples/B_3d`](samples/B_3d)

<br>

## 결과: 아직 편집기에 적용하지 못했다

| 방법 | 잘 나온 부위 | 안 된 부위 |
|---|---|---|
| A. Qwen + SAM 3 → 3D | 후드, 소매, 허리 밴드 | 주머니, 후드티 밑단 |
| B. PointNet++ + 위치 보정 | 플리스의 소매, 소매 끝단 | 플리스의 앞쪽 밑단, 바지의 허리와 밑단 |

- **방법 A:** 후드와 소매처럼 큰 부위는 가설대로 옮겨졌다. 하지만 주머니처럼 작은 부위는 사진에서 찾아도 3D로 옮기면서 많이 빠졌다.
- **방법 B:** 가상 옷에서는 부위를 잘 나눴지만, 실제 스캔에서는 그만큼 되지 않았다. 옷의 자세와 모양이 가상 옷과 달랐고, 바지는 몸에 맞춘 위치도 어긋나 있었다.

부위를 떼거나 바꾸려면 경계가 정확해야 하는데, 두 방법 모두 경계가 고르지 않고 옷마다 결과가 달랐다. 셔츠 위에 조끼를 입은 것처럼 겹쳐 입은 옷은 한 벌로 인식했다. 복원한 3D 옷을 실제 옷처럼 부위별로 나누는 것은 아직 풀지 못한 문제이다.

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

시험에 쓴 옷의 원본 사진과 방법 B에 넣은 3D 옷은 `samples`에 넣었다. 학습된 가중치와 스캔 폴더 전체(영상, 옷 마스크, 몸 모델)는 용량과 초상권 문제로 포함하지 않았다. 그래서 방법 A의 코드와 노트북 4의 7번 셀부터는 직접 만든 스캔이 있어야 실행된다.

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

samples/                               시험에 쓴 원본
  A_photo/                             Qwen에 넣은 영상 장면 (후드티, 카고바지)
  B_photo/                             촬영 영상의 장면 (플리스, 바지)
  B_3d/                                위 영상을 복원해 PointNet++에 넣은 3D 옷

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
