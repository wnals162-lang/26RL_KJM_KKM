# 방법과 실험 조건

## 순차 전력 제어 문제

매 슬롯 채널과 과거 PF 처리량으로 UE 선택·ZF를 정한 뒤 관측을 만들고, 일곱 섹터의 공유 정책이 전력을 정한다. 실제 rate로 PF 이력이 갱신되어 다음 UE 선택에 영향을 준다. 각 섹터는 41개의 전력 중 하나를 선택하며 총 전력은 네 스트림에 균등 분배한다. 하드 최소 전력이나 자동 복귀 동작은 적용하지 않았다.

지역 관측은 현재 채널·상위 6개 간섭 특성, 자기 PF 이력·과거 SINR·전력과 마스크, 이웃의 과거 서비스·전력 및 sector-ID를 포함한다. 따라서 정보 교환이 전혀 없는 설정은 아니다. MAPPO 중앙 critic은 학습할 때 전역 상태를 사용한다. 실행 actor에 중앙 critic의 입력을 주지 않는다. GRU는 이력을 기억한다.

관측은 고정 스케일로 변환한다. 이득은 잡음 기준 dB/40 후 [-5,5] clip, PF 이력은 log1p/3, SINR는 log2(1+SINR)/10, 전력은 /10, UE ID는 /(UE수−1), 서비스 비율은 [0,2] clip 후 /2를 쓴다. TEST 자료로 스케일을 학습하지 않는다.

## 보상

PF SE EMA의 alpha는 0.01, 초기값은 0.1 bit/s/Hz다. raw 팀 보상은 UE 평균 log-PF 이력의 증분에서 다음 항을 뺀다.

- 섹터 서비스 부족: `0.1 * mean(max(0, 0.9 - sector_ratio)**2)`
- UE 서비스 부족: `0.05 * mean(max(0, 0.8 - ue_ratio)**2)`
- 전력: `0.002 * mean((P / 10)**2)`
- 전력 변화: `0.01 * mean(((P - P_prev) / 10)**2)`

비율의 기준은 별도 all-10W greedy-PF 경로의 인과적 EMA다. TRAIN 3에피소드의 무작위 정책에서 raw 보상 절댓값 95백분위를 계산해 고정된 공통 배율로 쓴다. 모든 섹터에 같은 팀 보상을 준다. 3 Mbps는 진단 항목이며 보장된 하드 QoS 조건이나 선택 gate가 아니다. p05와 EE를 직접 최대화하는 보상으로 설명하면 안 된다.

## 학습 설정

| 항목 | DQN / DDQN | MAPPO-GRU 두 설정 |
|---|---|---|
| 공유 신경망 | MLP 128×128 | MLP 128×128, GRU 64 |
| gamma | 0.99 | 0.99 |
| 학습률 | 3e-4 | actor 3e-4 / critic 1e-3 |
| optimizer | Adam | 분리된 Adam |
| batch | 128 | minibatch 128 |
| 이력 | replay 100k agent transitions | rollout 256, sequence 32 |
| 업데이트 | learning starts 2000, 매 4슬롯, target 매 500 | epochs 4, GAE 0.95, clip 0.2 |
| 탐색 | epsilon 1→0.05, 56k까지 감소 | entropy 0.01→0.001 |
| 추가 설정 | DDQN만 online 선택/target 평가 | PopArt, Huber critic, grad cap 0.5, 선형 LR 끝 0.1배 |

BC는 TRAIN 10에피소드×1000슬롯에서 Coordinate 교사의 행동을 저장한다. Coordinate는 고정 PF/ZF 상태에서 전체 네트워크의 PF 기준을 보고 전력을 순차 탐색한다. 전역 CSI를 쓰는 오프라인 교사이며 비교군 TEST로 추가하지 않았다. 같은 시범 캐시를 BC seed 3개가 공유한다. actor만 epochs 10, LR 3e-4, sequence 64, batch 128, grad cap 0.5로 학습한다. seed당 800 optimizer updates이며 critic은 해당 seed의 no-BC 초기 critic과 동일하게 시작했다. BC의 자료·탐색·학습 비용은 80k RL 예산 밖이다.

TRAIN 채널 seed 221001~221020, VAL 602001~602010, TEST 603001~603005를 분리했다. 후보 0/20k/40k/60k/80k를 전체 VAL PF utility로 선택하고 파일·모델·소스 해시를 잠근다. TEST는 이후 생성하며 재선택하지 않는다. BC의 0은 BC 직후다. 나머지 0은 무학습 초기 정책이다. 별도 파라미터 탐색을 하지 않은 고정 preset 비교다.

## 해석 범위

UMi의 LOS 확률·경로손실·음영과 소자 패턴은 3GPP 요소를 사용한다. 빠른 페이딩은 8클러스터×4레이의 축약 협대역 모델이다. BS 높이 10m, UE 높이 1.5m, ISD 200m, 최소거리 10m, 속도 3km/h, 잡음지수 7dB다. 에피소드 안 위치는 고정하고 위상 Doppler를 반영한다. 전체 SCM이나 상용 NR 시스템, 실망 검증을 구현한 것은 아니다.

Q 방법의 MLP와 MAPPO의 GRU·중앙 critic은 구조와 학습 정보가 다르다. 결과를 순수 알고리즘 하나의 효과로 단정하지 않는다. no-BC MAPPO가 초기 모델로 선택된 것은 해당 학습 설정의 실패 기록이다. BC군도 모든 UE·섹터의 개선이나 QoS를 보장하지 않는다. 세 seed 및 하나의 고정 TEST 묶음에 조건부인 결과다.
