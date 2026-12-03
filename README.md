---
title: FaceGuard
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# FaceGuard 🛡️ — 딥페이크 방지 사진 보호 도구

SNS에 사진을 올리기 전에 얼굴 부분에 **사람 눈에는 거의 보이지 않는 보호 노이즈**를 넣어,
AI가 그 얼굴을 학습하거나 딥페이크로 합성하기 어렵게 만드는 무료 오픈소스 도구입니다.

> ⚠️ 본인 사진 또는 동의를 받은 사진에만 사용하세요.
> 이 도구는 위험을 **낮추는** 것이지 완벽하게 막아 주지는 않습니다.

## 원리

딥페이크·얼굴 합성 도구 대부분은 "이 얼굴이 누구인지"를 숫자(임베딩)로 바꾸는 얼굴 인식 모델을 씁니다.
FaceGuard는 픽셀을 아주 조금씩(기본 최대 8/255) 바꿔서 이 모델들이 사진 속 얼굴을
**다른 사람으로 인식하게** 만듭니다(적대적 섭동, Fawkes 계열 방식).

- 서로 다른 데이터로 학습된 얼굴 인식 모델 2개를 동시에 속여서 다른 모델에도 통하도록 합니다.
- 리사이즈·화질 저하·얼굴 위치 변화를 섞어 학습해 SNS 업로드 후에도 효과가 남도록 합니다.
- 얼굴 주변만 수정하고 배경은 건드리지 않습니다. EXIF(위치 등) 메타데이터도 제거됩니다.

## 한계 (꼭 읽어 주세요)

- **이미 인터넷에 올라간 원본 사진은 보호할 수 없습니다.** 새로 올리는 사진부터 적용하세요.
- 새로운 AI 모델이나 강한 노이즈 제거 기법에는 효과가 약할 수 있습니다.
- 결과 화면의 "유사도"는 보호에 사용한 모델 기준이라 실제보다 낙관적일 수 있습니다.
- JPG로 다시 저장하거나 필터·보정을 입히면 효과가 줄어듭니다. **PNG 그대로 올리세요.**

## 설치

Python 3.10 ~ 3.12 가 필요합니다.

```bash
git clone https://github.com/<계정>/faceguard.git
cd faceguard
python -m venv .venv
# Windows: .venv\Scripts\activate   /   Mac·Linux: source .venv/bin/activate
pip install -r requirements.txt
```

처음 실행할 때 얼굴 인식 모델 가중치(약 200MB)를 자동으로 내려받습니다.

## 사용법

### 웹 화면 (추천)

```bash
python app.py
```

브라우저에서 http://127.0.0.1:7860 을 열고 사진을 올린 뒤 **보호하기**를 누르세요.
사진은 내 컴퓨터 안에서만 처리되고 어디에도 전송되지 않습니다.

### 명령줄 (여러 장 한꺼번에)

```bash
python -m faceguard 사진1.jpg 사진폴더/ -s medium -o protected
```

| 강도 | 최대 변화량 | 특징 |
|---|---|---|
| `low` | 4/255 | 티가 거의 안 남, 보호 약함 |
| `medium` | 8/255 | 기본값, 균형 |
| `high` | 12/255 | 보호 강함, 피부에 미세한 결이 보일 수 있음 |

GPU(NVIDIA CUDA, Apple M 시리즈)가 있으면 자동으로 사용합니다. CPU만 있으면 사진 한 장에 1~수 분 걸릴 수 있습니다.

## 무료 배포 방법

1. **GitHub**: 이 폴더를 공개 저장소로 올리고 Releases에 버전을 등록합니다.
2. **Hugging Face Spaces** (설치 없이 웹에서 쓰게 하기): Spaces에서 새 Space를 Gradio로 만들고
   이 폴더 파일을 올리면 README 상단 설정대로 `app.py`가 자동 실행됩니다.
   무료 CPU에서는 느리므로 강도를 `low`~`medium`으로 안내하는 것을 권장합니다.
   이 경우 사진이 Space 서버에서 처리되므로, 저장하지 않는다는 점을 안내문에 밝혀 주세요.

## 라이선스

- FaceGuard 코드: MIT
- [facenet-pytorch](https://github.com/timesler/facenet-pytorch): MIT
- 사전학습 가중치는 VGGFace2 / CASIA-WebFace 데이터셋으로 학습되었으며, 이 데이터셋들은 **비상업적 연구 용도** 조건이 있습니다.
  무료·비영리 배포에는 문제가 적지만, 유료화하려면 가중치를 교체해야 합니다.

## 참고한 연구

- Shan et al., *Fawkes: Protecting Privacy against Unauthorized Deep Learning Models*, USENIX Security 2020
- Salman et al., *Raising the Cost of Malicious AI-Powered Image Editing (PhotoGuard)*, ICML 2023
