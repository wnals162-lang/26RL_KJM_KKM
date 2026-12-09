# 실행 방법

## 1. 노트북 열기

Python 3.12 64비트 커널로 `RL_Power_Control.ipynb`를 엽니다. JupyterLab이나 VS Code의 노트북 실행 환경을 사용합니다.

Jupyter가 아직 없다면 Python 3.12 설치 후 PowerShell에서 한 번 실행합니다.

```powershell
py -3.12 -m pip install "jupyterlab>=4,<5" "ipykernel>=6,<8"
py -3.12 -m jupyterlab
```

## 2. 패키지 설치와 모델 목록 확인

노트북의 첫 코드 셀을 실행합니다. `requirements.txt`와 설치된 버전을 비교하고, 필요한 패키지만 현재 커널의 Python에 설치합니다. 별도 Windows 설치 파일은 필요하지 않습니다.

실제로 패키지를 설치했다면 커널을 재시작한 뒤 위에서부터 다시 실행합니다. 이미 필요한 버전이 있으면 설치를 건너뜁니다.

기본 `RUN_NEW_EXPERIMENT = False`에서는 포함된 모델 목록과 실험 계획을 확인하고 새 학습은 시작하지 않습니다. 기존 실험의 결과표·PNG와 노트북 저장 출력은 포함하지 않습니다. 최초 패키지 설치에는 인터넷 연결이 필요합니다.

## 3. 새 학습 실행

노트북의 실행 설정 셀을 다음과 같이 바꾸고 이후 셀을 실행합니다.

```python
RUN_NEW_EXPERIMENT = True
PROFILE = "pilot"
WORKERS = 2
RUN_NAME = "notebook_pilot"
```

- `pilot`: 방법별·seed별 80,000 물리 슬롯
- `full`: 별도의 160,000 물리 슬롯 설정
- `smoke`: 작은 데이터와 짧은 학습으로 전체 흐름을 점검하는 설정
- `WORKERS`: 1·2·3 중에서 선택

설정이나 코드를 바꿔 새로 실행할 때는 `RUN_NAME`도 새 이름으로 바꿉니다. 학습은 현재 노트북 커널의 Python을 별도 프로세스로 사용합니다. 실행 설정 셀에서 같은 실행을 수행하는 PowerShell 명령도 확인할 수 있습니다.

## 4. 터미널에서 실행

노트북과 같은 Python 환경의 터미널을 사용합니다. 아래 `python`은 노트북에서 출력한 현재 Python과 같은 환경이어야 합니다. 다른 환경이면 노트북에 표시된 전체 Python 경로로 바꿉니다.

```powershell
python run_experiment.py check
python run_experiment.py plan --profile pilot
python run_experiment.py smoke --out results/smoke --workers 1
python run_experiment.py all --profile pilot --out results/pilot --workers 2
```

`check`는 실행 환경, `plan`은 실험 예산을 확인합니다. `smoke`는 기능 점검이며 전체 성능 실험이 아닙니다.

단계를 나누어 실행할 때는 같은 `--profile`과 `--out`을 사용합니다.

```powershell
python run_experiment.py prepare --profile pilot --out results/my_run
python run_experiment.py train --profile pilot --out results/my_run --workers 2
python run_experiment.py test --profile pilot --out results/my_run --workers 2
python run_experiment.py report --out results/my_run
```

완료된 작업은 검증 후 재사용합니다. 중단된 단일 학습 작업은 처음부터 다시 시작합니다. 설정이나 소스를 바꾸면 새로운 `--out` 경로를 지정합니다.

## 5. 출력 확인

노트북의 `RUN_NAME` 또는 터미널의 `--out`으로 지정한 결과 폴더에서 확인합니다.

- `FINAL_REPORT.md`: 생성된 보고서
- `completion.json`: TEST 완료 여부
- `cases/`: 방법·seed별 체크포인트와 학습 기록
- `figures/`: 생성된 그래프
- `test_seed.csv`, `test_group.csv`: TEST 결과표

추론 모델과 목록은 `trained_models/`에 있습니다. 학습·TEST 결과와 그림은 새 실행 후 지정한 결과 폴더에 생성됩니다.
