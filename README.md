
# 3D 옷의 세부 부위 분류 실험

[REWEAR](https://rewear-capstone.web.app)는 입은 옷을 영상으로 찍어 3D로 복원하고, 화면에서 고쳐 보며 리폼 결과를 미리 확인하는 웹 편집기이다.

![스캔한 옷을 화면에서 고치고 실제 옷으로 만들기까지](images/first_view.jpg)

복원한 3D 옷은 소매, 후드, 주머니 등 세부 부위가 구분되지 않은 한 덩어리이다. 주머니를 떼거나 소매 끝단만 바꾸는 것처럼 부위별로 고치려면, 편집기가 각 부위의 위치를 알아야 한다. 이 저장소는 그 부위를 찾아 본 실험 코드이다.

<br>

## 사진에서 부위를 찾아 3D로 옮기기 (Qwen + SAM 3)

사진에서는 부위를 잘 찾는 모델이 이미 있다. 그래서 3D 복원에 쓴 영상 장면에서 먼저 부위를 찾고, 그 결과를 3D 옷에 옮겼다. 3D 옷은 영상에서 SAM 3로 상의와 하의를 분리한 뒤 MV-SAM3D로 복원했다.

![영상 장면에서 Qwen으로 부위를 찾고 SAM 3로 윤곽을 딴 과정](images/parts_steps.jpg)

1. **부위 찾기:** Fashionpedia 8,000벌로 학습한 Qwen3.5-9B가 부위의 이름과 상자를 찾는다. 학습 후 부품 F1이 0.67에서 0.79로 올랐다.
2. **윤곽 따기:** 상자와 겹치는 SAM 3 마스크로 부위의 윤곽을 얻는다. SAM 3가 놓친 주머니는 Qwen의 상자로 채우고, 밑단은 옷 안에서의 위치로 정했다.
3. **3D로 옮기기:** 여러 장면의 결과를 3D 옷에 겹쳐, 점마다 다수결로 부위를 정한다.

![Qwen과 SAM 3로 찾은 부위를 3D 옷에 옮긴 결과](images/parts_3d.gif)

*청록 후드, 주황 소매, 분홍 소매 끝단, 노랑 주머니, 초록 허리 밴드, 보라 밑단, 파랑 끈*

후드, 양쪽 소매, 허리 밴드는 대체로 나뉘었다. 카고바지의 주머니는 일부만 칠해졌고, 후드티의 앞주머니와 밑단은 찾지 못했다. 다른 스캔에서는 한쪽 소매가 몸판에 붙고 주머니가 모두 빠지는 등 옷마다 결과가 달랐다.

부위를 떼거나 바꾸려면 경계가 정확해야 하는데, 아직 경계가 고르지 않아 편집기에는 적용하지 못했다.

<br>

## 함께 시도한 방법 (PointNet++)

사진 없이 3D 모양만으로 부위를 나눌 수 있는지 보려고, GarmentCodeData의 가상 옷 3,088벌로 PointNet++를 학습했다.

**가상 옷:** 학습에 쓰지 않은 옷에서 부위 평균 IoU는 65%였다. 몸판과 소매는 86% 이상이었지만, 허리 밴드는 48%로 낮았다.

![가상 옷의 정답과 PointNet++ 결과](images/pointnet2_virtual.png)

**직접 스캔한 옷:** 소매와 몸판은 대체로 나뉘었다. 하지만 바지는 허리 밴드가 엉덩이까지 번지고, 앞쪽 일부를 상의 몸판으로 잘못 분류했다. 스캔한 옷은 정답이 없어 눈으로만 확인했다.

![스캔한 옷을 PointNet++로 나눈 결과](images/pointnet2_3d.gif)

*회색 몸판, 주황 소매, 분홍 소매 끝단, 초록 허리 밴드, 하늘 바지와 치마, 청록 후드, 남색 깃*

<br>

## 실행

Google Colab에서 실행했다. 경로는 구글 드라이브 `rewear` 폴더 기준이며, 노트북 맨 위 설정 셀에서 바꾼다.

| 하는 일 | 코드 | 필요한 것 |
|---|---|---|
| 부위 찾기 학습 | `notebooks/3_parts_lora.ipynb` | `scripts/` 파일, `fashionpedia_ontology.json`, A100 |
| PointNet++ 학습 | `notebooks/4_parts_pointnet2.ipynb` | GarmentCodeData 한 묶음, A100 또는 L4 |

부위를 찾아 3D로 옮기는 코드는 스캔 폴더를 지정해 차례로 실행한다. 앞의 두 개는 GPU가 필요하고, 두 번째는 [SAM 3](https://github.com/facebookresearch/sam3)를 먼저 설치해야 한다.

```bash
python scripts/rewear_parts_fp_worker.py <스캔 폴더> <옷 이름> <결과 폴더> --frames 24,16,12,8 --lora <LoRA 폴더>
python scripts/rewear_parts_mask.py <스캔 폴더> <옷 이름> <결과 폴더> --boxfill
python scripts/rewear_parts_3d.py <스캔 폴더> <옷 이름> <결과 폴더>
```

학습된 가중치와 스캔 폴더 전체는 용량과 초상권 문제로 포함하지 않았다. 그래서 위 코드와 노트북 4의 7번 셀부터는 직접 만든 스캔이 있어야 실행된다.

<br>

## 폴더 구조

```
notebooks/   3 부위 찾기 학습, 4 PointNet++ 학습 (1, 2는 사진에서 패턴을 추정해 본 실험)
scripts/     rewear_parts_*    부위 찾기, 윤곽 따기, 3D로 옮기기
             fashionpedia_*    Fashionpedia 부위 이름 목록, 평가
             그 밖             3D 옷 정리, 펼치기 등 함께 시도한 코드
samples/     Qwen에 넣은 영상 장면
results/     학습 로그, 그래프
```

<br>

## 사용한 데이터와 모델

- [Fashionpedia](https://github.com/cvdfoundation/fashionpedia) (Jia et al., ECCV 2020), CC BY 4.0
- [GarmentCodeData](https://igl.ethz.ch/projects/GarmentCodeData/) (Korosteleva et al., ECCV 2024), [GarmentCode](https://github.com/maria-korosteleva/GarmentCode) (Korosteleva and Sorkine-Hornung, ACM TOG 2023)
- [ChatGarmentDataset](https://huggingface.co/datasets/sy000/ChatGarmentDataset) (Bian et al., CVPR 2025)
- Qwen3.5-9B, LoRA (Hu et al., ICLR 2022), PointNet++ (Qi et al., NIPS 2017)
- SAM 3 (Carion et al., 2025), SAM 3D Objects (Chen et al., CVPR 2026), SAM 3D Body (Yang et al., 2026), MV-SAM3D (Li et al., 2026)
- LSCM (Lévy et al., SIGGRAPH 2002), ARAP (Liu et al., SGP 2008)
