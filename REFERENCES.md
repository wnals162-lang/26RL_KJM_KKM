# 참고문헌과 구현 범위

각 방법을 이 프로젝트의 전력 제어 환경에 직접 구현했다. 아래 논문의 수치 재현이나 새로운 범용 알고리즘을 주장하지 않는다.

- Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015. [DOI](https://doi.org/10.1038/nature14236). Replay와 target network.
- van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, AAAI, 2016. [원문](https://arxiv.org/abs/1509.06461). 행동 선택/평가 분리.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. [원문](https://arxiv.org/abs/1707.06347). PPO clipped objective.
- Yu et al., *The Surprising Effectiveness of PPO in Cooperative, Multi-Agent Games*, NeurIPS Datasets and Benchmarks, 2022. [원문](https://arxiv.org/abs/2103.01955). 협력 PPO와 중앙 학습.
- Nasir and Guo, *Multi-Agent Deep Reinforcement Learning for Dynamic Power Allocation in Wireless Networks*. [원문](https://arxiv.org/abs/1808.00490). 지역·이웃 정보를 쓰는 전력 제어 배경.
- Henderson et al., *Deep Reinforcement Learning that Matters*, AAAI, 2018. [원문](https://arxiv.org/abs/1709.06560). Seed 변동과 실험 조건 보고.
- 3GPP TR 38.901 v17.0.0, 2022-04. [ETSI 원문](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/17.00.00_60/tr_138901v170000p.pdf). Tables 7.3-1, 7.4.1-1, 7.4.2-1의 요소만 사용; 전체 SCM 구현은 아님.

BC는 Coordinate 교사 행동에 대한 지도 모방학습이다. DAgger나 최적해 증명이 아니다. 구체적인 설정과 사용 범위는 [방법](METHOD.md)을 따른다.
