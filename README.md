# Hearts2Hearts 〈FOCUS〉 안무 분류

MediaPipe Pose의 3D 좌표로 팔 올리기(reach), 양손을 허리에 둔 골반 이동(waist), 무릎을 굽혀 낮추기(low)를 구분한다. 영상은 포함하지 않는다.

## 재현
Python 3.11, macOS arm64 CPU에서 실행했다. 저장소 루트에서 아래 순서로 실행한다.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python p1_2.py
python p2.py
python p3.py
python p4.py
```

p1_2는 data/*.npz의 raw[60,33,4]에서 xyz 및 신뢰도(visibility × pose score)를 읽고 cache에 보정 전후 데이터를 만든다. 0.5 미만 중 양끝에 관측값이 있는 15프레임 이하 구간을 선형 보간하고 연속된 유효 구간에 5점 2차 Savitzky–Golay 필터를 적용한다. 긴 결측은 원래 추정값을 유지한다. p2는 영상별 분할과 창 수를 검사하고 p3는 같은 함수를 불러 학습한다. p4는 best.pt로 혼동 행렬(행은 정답, 열은 예측, reach/waist/low 순)과 test_predictions.csv를 생성한다. 재학습을 생략하려면 p1_2 다음에 바로 p4를 실행한다.

## 실험
30프레임, 이동 5프레임. 학습 210창, 검증 42창, 테스트 35창. 수업 MLP 128→64→3, ReLU, Adam 0.001, batch 16, 30 epochs, seed 42. history.csv의 클래스별 열은 검증 재현율이다. 최고 검증 정확도의 최초 epoch를 사용한다. 동률이면 먼저 실행한 입력을 우선한다.
전신 원본과 보정 전신은 각각 27/42, 보정 후 골반 중심 12관절(코드명 arm)은 32/42로 7 epoch에서 선택했다. 테스트 21/35, 행렬 [[5,0,2],[5,2,7],[0,0,14]]. 한 무대의 중첩 창이므로 독립 표본 35개로 볼 수 없다. 다른 멤버의 가림과 동작 전환이 섞이며 자동 인물 추적은 하지 않는다.

## 데모
p4.py 다음에 아래 명령을 실행한다. 원본이 없으면 첫 칸에 7개 창의 정오표를 표시하고 나머지 세 칸에서 관절을 재생한다. 출력은 ../FOCUS_keypoints.mp4다. 초록은 정답, 빨강은 오답, 밑줄은 현재 창이다. 제출본과 같은 화면을 만들려면 M COUNTDOWN 주은 직캠(29.97fps)을 ../focus/jwYZ-scRQ5U.mp4에 둔다.

```sh
python demo.py
```

원본이 있으면 ../FOCUS.mp4에 원본, 원시 33관절, 보정된 33관절, 골반 기준 12관절을 나란히 표시한다. 정상 속도와 0.2배속을 차례로 저장한다. 가장 가까운 1초 창의 예측을 표시하며 양끝은 첫 창과 마지막 창을 유지한다. 오프라인 판독이다.

프로그램은 2초 구간 5개를 각각 1배속 2초와 0.2배속 10초로 재생한다. 1분 데모의 고유 구간은 총 10초다. 예측은 최종 모델 하나의 결과이며 세 관절 화면은 입력 처리 단계를 보여 준다.

## 검증
python audit.py로 원본 ID와 멤버 중복, 키포인트 크기, 클래스별 파일 수, 손목 2차 차분 RMS, 테스트 혼동 행렬을 검사한다. 데이터가 바뀐 경우 제출 결과와 대조하는 검사도 함께 갱신해야 한다.

## 출처와 구간
labels.csv의 각 숫자는 원본 기준 중심 시각(초)이다. 중심 1초 전부터 60프레임을 사용했다. 팔이 머리 위로 올라가는 순간, 양손을 허리에 대고 골반을 움직이는 구간, 몸을 낮추는 자세를 육안으로 지정했다. 전환부도 중심 동작의 라벨을 상속한다.

- train · KBS Music Bank 2025-10-24 · [Carmen](https://www.youtube.com/watch?v=68fnqaalOws)
- train · KBS Music Bank 2025-10-24 · [Jiwoo](https://www.youtube.com/watch?v=PG4aCfWdL1w)
- train · KBS Music Bank 2025-10-24 · [Ian](https://www.youtube.com/watch?v=aeEHoJdr9r0)
- train · KBS Music Bank 2025-10-24 · [Yeon](https://www.youtube.com/watch?v=lk4jZStQjp4)
- train · KBS Music Bank 2025-10-24 · [Yuha](https://www.youtube.com/watch?v=vyDj9LB1A_U)
- val · KBS Music Bank 2025-10-24 · [Stella](https://www.youtube.com/watch?v=slP5gScVogg)
- test · M COUNTDOWN 2025-10-23 · [Juun](https://www.youtube.com/watch?v=jwYZ-scRQ5U)

선택 사항인 p1.py는 원시 좌표를 다시 추출한다. 원본 7편을 ../focus/영상ID.mp4로 준비하고 별도 Python 3.11 환경에 numpy==1.26.4, opencv-contrib-python==4.11.0.86, ai-edge-litert==2.5.0을 설치한다. mediapipe 0.10.21 배포본의 mediapipe/modules/pose_landmark/pose_landmark_full.tflite를 ../pose_landmark_full.tflite에 복사한 뒤 python p1.py를 실행한다. 세로 프레임 좌우에 검은 여백을 넣고 256×256으로 변환해 단일 인물 랜드마크 모델에 입력한다. 원본 인코딩에 따라 좌표가 달라질 수 있어 제출 결과는 포함된 NPZ를 기준으로 한다.

## 평가 범위
직접 촬영본을 확보하지 못했고 군무와 카메라 이동에 따른 가림을 평가하기 위해 다른 방송의 직캠을 선택했다. 같은 그룹이어서 배경 인물은 겹칠 수 있다. 첫 추론 후 주은의 149초 후보를 확인해 회전 구간으로 판단하고 제외했다. 모델 선택 기준은 동일하게 유지했다. 수정 전 잠정 결과는 28/42, 최종 결과는 21/35다. 테스트 결과는 사전 고정된 전체 공연의 성능으로 해석하지 않는다.

| 데모 시간 | 원본 중심 시각 | 동작 | 정답 창 |
|---|---:|---|---:|
| 00:00–00:12 | 98초 | 팔 올리기 | 5/7 |
| 00:12–00:24 | 164초 | 골반 이동 | 0/7 |
| 00:24–00:36 | 166초 | 골반 이동 | 2/7 |
| 00:36–00:48 | 50초 | 낮은 자세 | 7/7 |
| 00:48–01:00 | 170초 | 낮은 자세 | 7/7 |
