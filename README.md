OpenGL 기반의 3D 미로 환경에서 별도의 딥러닝 프레임워크(PyTorch, TensorFlow 등) 없이 순수 C++로 DQN(Deep Q-Network) 및 신경망 오차역전파 엔진을 직접 구현하여 에이전트를 학습시키는 강화학습 프로젝트입니다.

---

# Key Features

* **Reinforcement Learning Core**:
  * **DQN (Deep Q-Network)** & **Double DQN** 기법 적용
  * **Experience Replay Buffer** 구축을 통한 sample inefficiency 및 correlation 해소
* **3D Interactive Environment**:
  * OpenGL & Phong Shading 기반의 미로 시각화
  * Ray-casting을 이용한 에이전트 센서 입력(8-dim State Vector) 구성
 
* **State & Action Design**
  * **State Vector**:
    * Normalized Agent Position ($x, z$)
    * Normalized Direction Vector to Goal ($dx, dz$)
    * 4-Direction Ray-casting Wall Distances
  * **Action**:
    * `0`: Forward
    * `1`: Turn Left (90°)
    * `2`: Turn Right (90°) (수정가능)

# Troubleshooting

C++로 역전파 및 강화학습 알고리즘을 구축하면서 발생했던 안정성 문제들과 이를 해결한 과정입니다.

### 1. Loss Divergence (Loss 발산 및 Gradient Explosion)
* **문제**: 학습 초기 Loss가 무한대로 발산하며 Q-Value가 파괴됨.
* **원인**: 
  1. 역전파 연산 시 Weight Gradient($g_w = \text{grad} \times x$)가 입력값 스케일과 결합하며 거대해짐.
  2. Target Network가 주기적으로 업데이트되지 않아 TD Target($y = r + \gamma \max Q$)이 표류함.
* **해결**:
  * **Gradient Clipping (Max Norm = 1.0)** 기법을 Adam Optimizer 업데이트 루프 직전에 추가.
  * 주기적 Target Network Sync 연동 및 TD-Error 범위 제한.

### 2. Q-Value Collapse & Loss Flatline (Loss 갇힘 현상)
* **문제**: Loss가 정확히 `0.3333` 근처에서 미동도 하지 않고 에이전트가 동작을 멈춤.
* **원인**:
  1. Forward-Backward Pass 간 Layer `input` 상태의 동기화 오차로 인해 ReLU 계층에서 Gradient가 0으로 고사함 (Dying ReLU).
  2. 모델이 학습을 포기하고 모든 Action에 동일한 Constant Q-value를 반환하게 됨.
* **해결**:
  * `ReLU` 대신 음수 영역 기울기를 보장하는 **Leaky ReLU**로 활성화 함수 전환.
  * 역전파 수행 직전 **Single Sample Forward Pass를 재실행**하여 내부 레이어 메모리 상태를 완벽 동기화하는 구조로 리팩토링.

사용 IDE : visual studio 2022

<img width="800" height="450" alt="2026-07-3023-42-02-ezgif com-video-to-gif-converter" src="https://github.com/user-attachments/assets/209d1578-646f-4543-8d3a-d8ca1cfc8720" />
