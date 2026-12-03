# Fast-Simlingo-R1

**Physical AI 기반 설명 가능한 자율주행 Vision-Language-Action(VLA) 파운데이션 모델**

Fast-Simlingo-R1은 한양대학교에서 [SimLingo](https://github.com/RenzKa/simlingo)(CVPR 2025)를 기반으로 효율적인 주행 궤적 생성, 언어-행동 정렬, Long-tail 주행 시나리오 강인성 확보를 목표로 개발하는 연구 프로젝트입니다. 2026년 NIPA 첨단 GPU 활용 지원 사업의 연구 방향에 따라 VLA 자율주행 파운데이션 모델을 개발하고 Closed-loop 시뮬레이션 및 Sim2Real 검증을 추진합니다.

> **개발 현황:** 현재 저장소에는 Diffusion Action Expert와 오프라인 GRPO 후학습 코드가 구현되어 있습니다. Flow Matching, 교사 모델 기반 보상, 대규모 학습, Closed-loop 목표 성능 및 실차 검증은 향후 연구 과제이며, 현재 코드에서 검증된 성과가 아닙니다.

## 연구 목표

- **설명 가능한 자율주행:** 카메라 영상, 차량 상태, 내비게이션 정보, 언어 명령을 활용해 주행 상황을 이해하고 적절한 궤적을 생성합니다.
- **효율적인 행동 생성:** 기존 Waypoint 회귀 헤드를 생성형 Action Expert로 대체하고, 반복적 Diffusion 대비 추론 지연을 줄이기 위한 Conditional Flow Matching을 연구합니다.
- **Long-tail 강인성 향상:** Group Relative Policy Optimization(GRPO)을 적용하고 지도학습 정책과의 편차를 제한하여 주행 정책을 개선합니다.
- **Closed-loop 검증:** CARLA/Bench2Drive 환경에서 주행 성능과 추론 지연을 평가하고, 통제된 환경에서 Sim2Real 검증을 추진합니다.

## 모델 아키텍처

```mermaid
flowchart LR
    I[전방 카메라 영상] --> V[SimLingo VLM]
    S[차량 속도 및 내비게이션] --> V
    P[언어 프롬프트] --> V
    V --> L[언어 응답]
    V --> Q[Action Query Hidden States]
    Z[Gaussian Noise] --> A[Diffusion Action Expert]
    Q --> A
    A --> R[경로 Waypoint 20개]
    A --> W[속도 Waypoint 10개]
    R --> C[기존 CARLA 제어기]
    W --> C
```

기본 백본은 Qwen2-0.5B 언어 모델과 InternViT-300M 이미지 인코더로 구성된 **InternVL2-1B**입니다. Action Expert는 VLM에서 생성된 Action Query Hidden States를 조건으로 사용하며, 정규화된 경로 및 속도 Waypoint 변위를 공동으로 복원합니다. 기본 구성은 양방향 Transformer Block 2개, Cosine Schedule을 적용한 Velocity-Prediction Diffusion, 10-step DDIM Sampling입니다. 복원된 변위를 누적하여 기존 SimLingo 제어기 및 평가 인터페이스와 호환되는 미터 단위 좌표를 생성합니다.

### 모델 구성

| 모델 | 설명 | 구현 현황 |
|---|---|---|
| SimLingo Baseline | 기존 VLM 및 Waypoint 회귀 헤드 | 비교 실험 및 Warm-start 지원 |
| Fast-Simlingo | Diffusion Action Expert를 결합한 SimLingo | 지도학습 및 추론 구현 |
| Fast-Simlingo-R1 | GRPO로 Action Policy를 후학습한 Fast-Simlingo | 오프라인 후학습 및 추론 구현 |
| Flow Matching 확장 | Conditional Flow Matching 및 Denoising Step Ablation | 연구 예정 |

## GRPO 후학습

Fast-Simlingo-R1은 지도학습된 Fast-Simlingo 체크포인트로 학습 대상 Action Expert와 동결된 Reference Action Expert를 초기화합니다. 이 단계에서는 VLM 및 Action Query를 동결합니다.

1. 각 주행 컨텍스트에서 확률적 Diffusion Rollout을 통해 후보 궤적 4개를 생성합니다.
2. 경로 및 속도 Waypoint의 정답 대비 거리 오차 `-(ADE + 0.5 × FDE)`를 평균하여 보상을 산출합니다.
3. 동일 컨텍스트의 후보 그룹 내 보상을 정규화하여 상대적 Advantage를 계산합니다.
4. Gaussian Reverse Transition의 Clipped Likelihood-Ratio 목적함수와 동결된 Reference Policy에 대한 KL Penalty를 사용해 정책을 최적화합니다.
5. Rollout 그룹당 On-policy 업데이트를 1회 수행합니다. 추론 시에는 샘플링된 초기 노이즈를 조건으로 기존 DDIM Sampler를 사용합니다.

현재 구현은 **오프라인 궤적 기반 보상 Baseline**입니다. 아직 대규모 언어 모델을 보상 평가자로 사용하거나 최적화 과정에서 Closed-loop Rollout을 수집하지 않습니다. 향후 교사 모델 기반 보상, 언어-행동 일관성 및 Long-tail 주행 시나리오에 대한 연구를 진행할 예정입니다.

## 시작하기

### 실행 환경

기존 SimLingo 개발 환경은 Linux, CARLA 0.9.15, PyTorch 2.2.0 및 CUDA GPU를 기준으로 합니다. 다중 GPU 학습에는 기본적으로 PyTorch Lightning과 DeepSpeed를 사용합니다.

```bash
git clone https://github.com/ailab-hanyang/Fast-Simlingo-R1.git
cd Fast-Simlingo-R1

conda env create -f environment.yaml
conda activate simlingo

# 실행 환경에 맞는 CUDA 호환 빌드 설치
pip install torch==2.2.0
pip install flash-attn==2.7.0.post2

export PYTHONPATH="$PWD:$PYTHONPATH"
```

CARLA 평가를 위해 [CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15) 및 추가 맵을 설치하거나 `setup_carla.sh`를 사용합니다. 시뮬레이터 설치 경로를 `CARLA_ROOT`에 지정하고 CARLA Python API를 `PYTHONPATH`에 추가합니다.

### 데이터셋 및 사전학습 가중치

- [SimLingo 데이터셋](https://huggingface.co/datasets/RenzKa/simlingo): 주행 궤적, VQA, 주행 설명(Commentary), Dreamer 어노테이션.
- [기존 SimLingo 체크포인트](https://huggingface.co/RenzKa/simlingo): Baseline 평가 및 지도학습 Warm-start에 사용.

데이터셋을 `database/simlingo`에 압축 해제하고 기존 데이터로더의 구조에 맞춰 `database/bucketsv2_simlingo`에 Bucket 메타데이터(`buckets_paths.pkl`)를 준비합니다. 다른 저장소 상대 경로를 사용할 경우 `data_module.base_dataset.data_path`, `data_module.base_dataset.bucket_path`를 변경합니다. 학습 데이터셋과 모델 가중치는 저장소에 포함되어 있지 않습니다.

## 모델 학습

아래 예시는 Hydra 설정 오버라이드를 사용합니다. 체크포인트 예시 경로를 실제 파일 또는 디렉터리 경로로 변경해야 합니다. 추론 시 모델 설정 복원을 위해 각 학습 실행 디렉터리의 `.hydra/config.yaml`을 유지합니다.

### 1. SimLingo Baseline 학습 (선택)

기존 회귀 헤드 기반 Baseline을 학습합니다. 기존 SimLingo 체크포인트가 있다면 생략할 수 있습니다.

```bash
python -m simlingo_training.train \
  experiment=simlingo_seed1 \
  model.use_diffusion_action_expert=false \
  gpus=8 name=simlingo_baseline
```

### 2. Fast-Simlingo: Action Expert 지도학습

기존 SimLingo 체크포인트의 호환 가능한 VLM 및 Action Query 파라미터를 복원하고 새로운 Diffusion Head를 초기화합니다.

```bash
python -m simlingo_training.train \
  experiment=simlingo_seed1 \
  model.use_diffusion_action_expert=true \
  model.diffusion_steps=10 \
  checkpoint=/path/to/simlingo/pytorch_model.pt \
  gpus=8 name=fast_simlingo
```

지도학습 목적함수는 언어 Cross-Entropy Loss와 경로 및 속도 Diffusion Velocity-Prediction Loss로 구성됩니다. `checkpoint`를 생략하면 설정된 사전학습 VLM으로 초기화합니다. SLURM 실행 템플릿은 `train_simlingo_seed1.sh`를 참고합니다.

### 3. Fast-Simlingo-R1: GRPO 후학습

학습된 Fast-Simlingo Diffusion 체크포인트가 필요합니다. 기존 회귀 헤드 기반 SimLingo 체크포인트만으로는 GRPO를 시작할 수 없습니다.

```bash
python -m simlingo_training.train \
  experiment=simlingo_grpo \
  checkpoint=/path/to/fast_simlingo/checkpoints/epoch=013.ckpt \
  gpus=8 name=fast_simlingo_r1
```

| GRPO 하이퍼파라미터 | 기본값 |
|---|---:|
| Group Size | 4 |
| Learning Rate | 1e-5 |
| Stochastic DDIM Eta | 0.5 |
| 최소 Transition 표준편차 | 0.05 |
| Policy Clipping Epsilon | 0.2 |
| Reference KL 계수 | 0.01 |
| 학습 Epoch | 5 |

`model.grpo_group_size`, `model.lr`, `model.grpo_eta`, `model.grpo_min_std`, `model.grpo_clip_eps`, `model.grpo_kl_beta`, `max_epochs` 설정으로 기본값을 변경할 수 있습니다. 목적함수와 Rollout 구현은 `simlingo_training/models/grpo.py`에 있습니다.

중단된 학습을 재개하려면 해당 실험 설정과 함께 `resume=true resume_path=/path/to/checkpoints/last.ckpt`를 사용합니다.

## 모델 평가

### 오프라인 추론

```bash
python -m simlingo_training.eval \
  experiment=simlingo_grpo \
  checkpoint=/path/to/fast_simlingo_r1/checkpoints/epoch=004.ckpt \
  eval_mode=Dreaming gpus=1 data_module.batch_size=4
```

`QA`, `commentary`, `Dreaming` 모드를 지원합니다. 저장된 Hydra 설정을 통해 모델 구조를 복원하며 PyTorch 가중치, Lightning 체크포인트, DeepSpeed ZeRO 디렉터리를 지원합니다. 생성된 원본 주행 궤적, 정답 궤적, 언어 응답은 학습 실행 디렉터리의 `predictions/`에 저장됩니다.

### CARLA Closed-loop 평가

1. `start_eval_simlingo.py`에서 체크포인트, CARLA 설치 경로, Route 파일, 저장소 경로 및 SLURM 설정을 지정합니다.
2. 설정된 SLURM 환경에서 `python start_eval_simlingo.py`를 실행합니다.
3. 평가 완료 후 `Bench2Drive/tools/merge_route_json.py`를 사용하여 Route별 평가 결과를 통합합니다.

기존 `team_code/agent_simlingo.py`는 체크포인트 복원과 Diffusion Waypoint 인터페이스를 지원합니다. 모델 간 성능 비교에는 일관된 CARLA/Bench2Drive 공식 평가 프로토콜과 시뮬레이터 설정을 사용합니다.

### 연구 성과 목표

아래 수치는 **사업수행계획서에 명시된 비교 기준 및 목표치**이며, Fast-Simlingo-R1의 실측 성능이 아닙니다.

| CARLA Closed-loop 평가 지표 | SimLingo 비교 기준 | 연구 목표 |
|---|---:|---:|
| Driving Score | 85.07 | ≥ 87.0 |
| Success Rate (%) | 67.27 | ≥ 70.0 |
| Efficiency | 259.23 | ≥ 250 |
| Comfort | 33.67 | ≥ 33 |

추가 평가 지표는 주행 궤적 ADE/FDE, 추론 지연, FPS, 시나리오별 성공률 및 Long-tail 강인성입니다. 통제된 환경에서 평시 주행 시나리오 10종과 Edge-case 시나리오 5종을 대상으로 Sim2Real 검증을 계획하며, 주행 성공률, 운전자 개입 횟수, 횡·종방향 Jerk 및 추론 시간을 평가 지표로 활용합니다.

## 연구 로드맵

- [x] SimLingo 호환 Conditional Diffusion Action Expert 구현
- [x] Waypoint 지도학습 및 DDIM 추론 구현
- [x] 동결된 SFT Reference와 KL 정규화를 적용한 오프라인 GRPO 구현
- [x] 학습·오프라인 평가·CARLA 추론 체크포인트 연동
- [ ] Conditional Flow Matching Action Expert 및 Denoising Step Ablation
- [ ] 교사 모델 보상 및 Reward Function Ablation
- [ ] 대규모 백본 Fine-tuning 및 벤치마크 성능 검증
- [ ] 학습된 Fast-Simlingo 및 Fast-Simlingo-R1 체크포인트 공개
- [ ] 통제된 환경에서 Sim2Real 검증 및 시연

## 저장소 구조

```text
Fast-Simlingo-R1/
├── simlingo_training/
│   ├── models/
│   │   ├── action_expert.py         # Conditional Diffusion Action Expert
│   │   ├── grpo.py                  # 확률적 Rollout 및 GRPO 목적함수
│   │   ├── checkpoint.py           # 체크포인트 로더 및 SFT Warm-start
│   │   └── driving.py              # VLM, 학습 및 추론 통합
│   ├── config/experiment/          # Baseline, SFT, GRPO 실험 설정
│   ├── dataloader/                  # 주행 및 언어 데이터로더
│   ├── train.py                    # 학습 진입점
│   └── eval.py                     # 오프라인 추론 진입점
├── simlingo_base_training/          # 기존 SimLingo-Base 학습
├── team_code/                      # CARLA Agent 및 제어기
├── Bench2Drive/                    # Closed-loop 벤치마크
├── dataset_generation/             # 기존 데이터 생성 도구
├── tests/                          # Diffusion 및 GRPO 통합 테스트
└── start_eval_simlingo.py            # SLURM Closed-loop 평가 실행기
```

CPU 환경에서 경량 통합 테스트를 실행할 수 있습니다.

```bash
python -m unittest discover -s tests -v
```

합성 컨텍스트 기반 학습, SFT-to-GRPO 체크포인트 복원, Gradient 업데이트 및 고정된 난수 시드 기반 Sampling을 검증합니다. 전체 GPU 학습 또는 시뮬레이터 검증을 대체하지는 않습니다.

## 참고 연구 및 감사의 글

본 연구는 기존 SimLingo 구현 및 [CARLA Garage](https://github.com/autonomousvision/carla_garage), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive)를 기반으로 개발되었습니다. 원저자와 오픈소스 연구 커뮤니티에 감사드립니다.

- Renz et al., [SimLingo: Vision-Only Closed-Loop Autonomous Driving with Language-Action Alignment](https://arxiv.org/abs/2503.09594), CVPR 2025.
- [π0.5: A Vision-Language-Action Model with Open-World Generalization](https://arxiv.org/abs/2504.16054), 2025.
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300), 2024 (GRPO).
- Wang et al., [Alpamayo-R1: Bridging Reasoning and Action Prediction for Generalizable Autonomous Driving in the Long Tail](https://arxiv.org/abs/2511.00088), 2025.
- Jia et al., [Bench2Drive: Towards Multi-Ability Benchmarking of Closed-Loop End-To-End Autonomous Driving](https://arxiv.org/abs/2406.03877), NeurIPS 2024.

## 라이선스

저장소 코드는 [Apache License 2.0](LICENSE)에 따라 배포되며, 포함된 외부 구성 요소에는 각각의 라이선스가 적용됩니다. 기존 SimLingo 데이터셋에는 별도의 [비상업적 데이터셋 라이선스](LICENCE_Dataset)가 적용됩니다. 사전학습 가중치 및 외부 의존성은 각각의 이용 조건을 따릅니다.

**연구 목적으로만 사용 가능합니다.** 본 저장소는 실험적 자율주행 연구 플랫폼으로, 검증 또는 인증된 자율주행 시스템이 아닙니다. 모델 출력이 실제 도로에서의 안전한 주행을 보장하지 않습니다.
