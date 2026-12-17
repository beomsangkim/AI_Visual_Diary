# AI Visual Diary

[English](#english) | [한국어](#한국어)

<a id="english"></a>

You write a diary entry. The app reads how you felt and paints a picture of your day in that mood.

This was my capstone project at UTS (31243 AI/Analytics Capstone Project B, Autumn 2023). In 2026 I came back to it and built an upgraded version with current models. The original is in the repository root and the upgrade is in [`v2/`](v2/README.md).

## Why a diary

In 2023, ChatGPT and DALL·E 2 had just arrived, and a lot of people were uneasy about AI. In my survey, most of the fear was about losing jobs.

The project tested one idea. People warm up to things they keep meeting (the mere-exposure effect), and trust in technology grows with experience ("cybertrust"). A diary is personal, so seeing your own day turned into a picture should be an emotional experience, and that might make AI feel a little more familiar.

## v1: the capstone (2023)

`main.py`, `static/`

1. A DistilBERT model reads the diary as positive or negative. I fine-tuned it on the IMDB movie review dataset (F1 0.885). I also tried RoBERTa, which scored higher in evaluation (F1 0.931) but misread negative diaries in real use, so I kept DistilBERT.
2. You choose landscape or portrait. Together with the sentiment that makes four classes, and I fine-tuned Stable Diffusion 1.5 on them with DreamBooth, 10 images per class.
3. The class token goes into the prompt, weighted by the sentiment score, and the model paints a 512px image.
4. It ran as a Flask app on a Google Cloud VM with a T4 GPU. An image took about 10 seconds.

The hardest part was bias. Base Stable Diffusion drew women in 85% of negative portraits and drew no one with darker skin. I picked training images balanced for gender and skin tone, which brought negative portraits down to 55% women.

8 people tried it and filled in a survey. 6 said it made AI feel at least moderately more familiar, and 7 said it gave them a moderate or strong emotional experience. The sample is small, but the answers went the way the hypothesis predicted.

Some things didn't work well. Binary sentiment is crude: a tiring day that ended well still had to be one or the other. Stable Diffusion read only the first 77 tokens of a long diary. And the training images came down to my own taste.

## v2: the upgrade (2026)

[`v2/`](v2/README.md)

One of the future tasks in my report was "Multi classification: angry, sad, neutral". That became the core of v2.

| | v1 (2023) | v2 (2026) |
|---|---|---|
| Emotion | Positive or negative | 28 emotions grouped into 7 moods: joy, warmth, hope, sadness, anger, anxiety, wonder |
| Mixed days | One label for the whole diary | Up to two moods blended, each as strong as it is in the diary |
| Image model | Stable Diffusion 1.5, 512px, 50 steps | Z-Image Turbo, 1024px, 9 steps |
| Long diaries | Cut after 77 tokens | Reads 512 tokens, and the mood comes first so it isn't cut |
| Mood style | DreamBooth class token | One LoRA per mood, or a written mood description until the LoRAs are trained |
| Page | Bootstrap form | A ruled diary page that takes on the colour of your mood |

How to run v2 and train the mood LoRAs is in [`v2/README.md`](v2/README.md).

## Fixes to v1

v1 stays as I submitted it, apart from three fixes made in 2026:

- The HuggingFace token is read from the `HF_TOKEN` environment variable instead of sitting in the code.
- The sentiment weight now reaches the model. `(token:1.9)` is AUTOMATIC1111 web UI syntax, and diffusers read it as plain text. It now goes through [compel](https://github.com/damian0815/compel).
- Sentiment analysis runs once per diary instead of twice.

---

<a id="한국어"></a>

# AI 비주얼 다이어리

일기를 쓰면 그날의 감정을 읽고, 그 분위기로 하루를 그림으로 그려주는 앱이다.

UTS 졸업 프로젝트(31243 AI/Analytics Capstone Project B, 2023년 1학기)로 만들었고, 2026년에 다시 꺼내 요즘 모델로 업그레이드 버전을 만들었다. 원본은 저장소 루트에, 업그레이드 버전은 [`v2/`](v2/README.md)에 있다.

## 왜 일기였나

2023년은 ChatGPT와 DALL·E 2가 막 나온 때라 AI를 불안하게 보는 사람이 많았다. 내 설문에서도 가장 큰 걱정은 일자리를 잃는 것이었다.

이 프로젝트로 검증하려던 생각은 하나였다. 사람은 자주 접하는 것에 호감을 느끼고(단순 노출 효과), 기술에 대한 신뢰도 경험이 쌓일수록 커진다("사이버 트러스트"). 일기는 아주 개인적인 글이니 내 하루가 그림이 되는 걸 보면 감정적인 경험이 될 것이고, 그러면 AI가 조금 더 친숙해지지 않을까 했다.

## v1: 졸업 프로젝트 (2023)

`main.py`, `static/`

1. DistilBERT가 일기를 긍정과 부정으로 나눈다. IMDB 영화 리뷰 데이터로 파인튜닝했다(F1 0.885). RoBERTa도 써봤는데 평가 점수는 더 높았지만(F1 0.931) 실제 일기에서는 부정 문장을 자주 틀려서 DistilBERT를 남겼다.
2. 사용자가 풍경이나 인물을 고르면 감정과 합쳐 클래스가 4개가 된다. Stable Diffusion 1.5를 이 4개 클래스로 DreamBooth 파인튜닝했고, 클래스마다 이미지는 10장이었다.
3. 클래스 토큰에 감정 점수만큼 가중치를 줘서 프롬프트에 넣고 512px 그림을 그린다.
4. Google Cloud VM(T4 GPU)에서 Flask로 돌렸다. 그림 한 장에 10초 정도 걸렸다.

가장 어려웠던 건 편향이었다. 기본 Stable Diffusion은 부정적인 인물화의 85%를 여성으로 그렸고, 어두운 피부색의 사람은 그리지 않았다. 성별과 피부색의 균형을 맞춰 학습 이미지를 골랐더니 부정적인 인물화의 여성 비율이 55%로 내려갔다.

8명이 써보고 설문에 답했다. 6명은 AI가 적어도 어느 정도 더 친숙해졌다고 했고, 7명은 보통 이상의 감정적인 경험을 했다고 답했다. 표본은 작지만 답은 가설이 예상한 쪽으로 나왔다.

아쉬운 점도 있었다. 긍정과 부정 둘로만 나누는 건 너무 거칠어서, 피곤했지만 끝이 좋았던 날도 둘 중 하나가 돼야 했다. Stable Diffusion은 긴 일기의 앞 77토큰만 읽었다. 학습 이미지도 결국 내 취향으로 골랐다.

## v2: 업그레이드 (2026)

[`v2/`](v2/README.md)

레포트의 향후 과제 중 하나가 "Multi classification: angry, sad, neutral"이었는데, 이게 v2의 핵심이 됐다.

| | v1 (2023) | v2 (2026) |
|---|---|---|
| 감정 | 긍정 또는 부정 | 감정 28가지를 7개로 묶음: joy, warmth, hope, sadness, anger, anxiety, wonder |
| 감정이 섞인 날 | 일기 전체에 라벨 하나 | 감정 최대 2개를 일기에 드러난 만큼 섞음 |
| 이미지 모델 | Stable Diffusion 1.5, 512px, 50스텝 | Z-Image Turbo, 1024px, 9스텝 |
| 긴 일기 | 77토큰 뒤로는 잘림 | 512토큰까지 읽고, 감정을 맨 앞에 둬서 잘리지 않음 |
| 감정 스타일 | DreamBooth 클래스 토큰 | 감정마다 LoRA 하나, 학습 전에는 감정을 문장으로 묘사 |
| 화면 | Bootstrap 폼 | 줄 그어진 일기장, 감정에 따라 화면 색이 바뀜 |

v2 실행 방법과 감정 LoRA 학습 방법은 [`v2/README.md`](v2/README.md)에 있다.

## v1 수정 사항

v1은 제출한 그대로 두고, 2026년에 세 가지만 고쳤다.

- HuggingFace 토큰을 코드에 적지 않고 `HF_TOKEN` 환경변수에서 읽는다.
- 감정 가중치가 이제 실제로 모델에 들어간다. `(token:1.9)`는 AUTOMATIC1111 웹 UI 문법이라 diffusers는 그냥 텍스트로 읽었다. 지금은 [compel](https://github.com/damian0815/compel)을 거친다.
- 일기 하나에 두 번 돌던 감정분석을 한 번으로 줄였다.
