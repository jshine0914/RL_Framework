# Project: MountainCar Tabular RL 실험



본 프로젝트는 MountainCar-v0 환경에서

- Q-learning(sparse reward)

- Q-learning(Potential-based reward shaping)

- SARSA(Potential-based reward shaping)

총 3가지 알고리즘을 비교 실험하고, 추가로 learning rate 민감도 분석을 수행했다.

## 필요한 라이브러리 설치

pip install gymnasium[classic-control]

pip install numpy matplotlib

pip install pygame

## 알고리즘 실험 실행 (main_new.py)

3가지 알고리즘을 비교 실험하는 코드이다.

코드 실행 방법:

python main_new.py

결과는 results/run_xxx/ 폴더에 저장되며
- return_curves.png (학습 곡선)
- summary.md (성능 요약 표)
- Q-table 저장 (.npy)

이 3가지 종류의 파일이 생성된다.

## Learning Rate 민감도 실험 (main_new_lr.py)

Potential 기반 Q-learning에서 learning rate를 변경하며 성능을 비교한다.

코드 실행 방법:

python main_new_lr.py

결과는 results/lr_run_xxx/alpha_sensitivity.png 로 저장된다.

## 학습된 Q-table을 이용한 에이전트 시각화 (run_visualize.py)

코드 실행 방법:

python run_visualize.py

Q-path를 원하는 Q-table 파일로 수정하여 사용한다.

Q_path = "results/run_002/Q_QL_sparse_seed1.npy"


## 강화학습 프로젝트 ppt 자료


docs 폴더 안에 RL_MountainCar_Project.pptx 파일이 저장되어 있다.




