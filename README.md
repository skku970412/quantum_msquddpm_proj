# QuDDPM · 양자 상태를 잘 복원하는 모델이 생성도 잘할까?

잡음이 섞인 입력에서 원래 상태를 되찾는 **복원**과, 새로운 표본을 뽑아 목표 분포를 재현하는 **생성**을 나눠 평가했습니다. 6큐비트 시뮬레이션에서 복원 fidelity가 가장 높은 모델과 생성 분포의 차이가 가장 작은 모델은 서로 달랐습니다.

[실험 보고서](results_readme_twohour/report.md) · [결과 CSV](results_readme_twohour/summary_table.csv) · [실험 설정](results_readme_twohour/run_config.json) · [결과 검증 코드](verify_results.py)

## 1. 실험 설계

512개 상태로 구성된 데이터셋을 사용해 10단계 잡음, 깊이 2, 은닉 차원 96으로 모델을 학습했습니다. 각 설정을 400에포크씩 시드 0, 1, 2로 반복했습니다.

| 질문 | 지표 | 읽는 법 |
| --- | --- | --- |
| 원본 상태를 얼마나 잘 되찾는가? | 복원 fidelity | 같은 입력에 대응하는 원본과 비교하며 높을수록 좋습니다. |
| 생성한 표본이 목표 집합과 얼마나 비슷한가? | MMD와 Wasserstein 거리 | 두 표본 분포를 비교하며 낮을수록 좋습니다. |
| 단계별로 모델을 따로 두는 비용은 얼마인가? | 학습 파라미터 수와 실행 시간 | 같은 잡음 단계 수에서 모델 구성을 바꾸어 비교합니다. |

무작위 유니터리 변환과 탈분극 채널은 같은 단계 수에서도 상태를 다르게 훼손합니다. 비교 실험에서는 `match_corruption`을 켜서 잡음 강도를 맞췄습니다. 외부 잡음에서 바로 표본을 만드는 `cnr`에는 원본을 복원하는 단계가 없습니다.

## 2. 복원과 생성 결과

| 모델 | 복원 fidelity ↑ | 생성 MMD ↓ | 생성 Wasserstein ↓ |
| --- | ---: | ---: | ---: |
| `quddpm_baseline` | **0.2144** | 0.8850 | 0.8649 |
| `msquddpm` | 0.1772 | 0.7416 | 0.8145 |
| `t_msquddpm` | 0.1653 | 0.5769 | 0.8096 |
| `independent_step_quddpm` | 0.1784 | 0.7695 | 0.8213 |
| `cnr` | 해당 없음 | **0.0664** | **0.6421** |

`t_msquddpm`은 `msquddpm`보다 복원 fidelity가 낮았지만 두 생성 거리도 함께 낮아졌습니다. 따라서 복원 성능만으로 생성 모델을 고르면 이 차이를 놓칠 수 있습니다.

![모델별 생성 분포 비교](results_readme_twohour/generation_quality_comparison.png)

## 3. 모델을 공유할 때의 비용

매 단계에 독립적인 파라미터를 두면 8,012,960개가 필요했습니다. 시간 정보를 공유하는 `t_msquddpm`의 파라미터는 801,264개로 약 90% 적었습니다. 두 모델의 실행 시간은 각각 707.85초와 51.58초였습니다.

<details>
<summary>실행 시간, 추정 깊이, 최근접 fidelity까지 포함한 전체 표</summary>

| 모델 | Reconstruction Fidelity ↑ | Generation MMD ↓ | Generation Wasserstein ↓ | Nearest Fidelity ↑ | Params ↓ | Total Depth ↓ | Runtime sec ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnr` | N/A | 0.0664 | 0.6421 | 0.4918 | 12,912 | 34 | 51.90 |
| `independent_step_quddpm` | 0.1784 | 0.7695 | 0.8213 | 0.9041 | 8,012,960 | 340 | 707.85 |
| `msquddpm` | 0.1772 | 0.7416 | 0.8145 | 0.8799 | 801,800 | 340 | 51.33 |
| `quddpm_baseline` | 0.2144 | 0.8850 | 0.8649 | 0.6631 | 801,800 | 680 | 66.06 |
| `t_msquddpm` | 0.1653 | 0.5769 | 0.8096 | 0.6452 | 801,264 | 340 | 51.58 |

</details>

[파라미터 효율](results_readme_twohour/parameter_efficiency.png) · [자원과 품질의 관계](results_readme_twohour/total_resource_tradeoff.png) · [모델 크기별 품질](results_readme_twohour/quality_vs_params.png) · [파라미터 감소율](results_readme_twohour/parameter_reduction_vs_quality.png)

## 4. 재현 절차

저장소 루트에서 새 Python 환경을 준비합니다. 아래 첫 실행은 작은 입력으로 결과 파일 생성과 검증 경로를 확인합니다.

```sh
python -m pip install -r requirements.txt
python main.py --preset smoke --results-dir results_smoke
python verify_results.py --results-dir results_smoke
```

대표 실험은 Linux, Python 3.12.3, CUDA 12.9, NVIDIA A100 80GB 한 장에서 실행했습니다. 기존 수치를 보존하려면 출력 위치를 새로 지정하세요.

```sh
python main.py --preset twohour_readme --results-dir results_local
python verify_results.py --results-dir results_local
```

<details>
<summary>모델 선택과 잡음 강도 보정 실험</summary>

### mini benchmark

```bash
python main.py --preset mini --models msquddpm t_msquddpm cnr --results-dir results_mini
python verify_results.py --results-dir results_mini
```

### match corruption smoke

```bash
python main.py --preset smoke --models quddpm_baseline msquddpm --match-corruption --results-dir results_match_smoke
python verify_results.py --results-dir results_match_smoke
```

### parameter efficiency benchmark

```bash
python main.py --preset mini --models independent_step_quddpm t_msquddpm msquddpm --results-dir results_param_eff
python verify_results.py --results-dir results_param_eff
```

### ancilla toy smoke

```bash
python main.py --preset smoke --models ancilla_toy --results-dir results_ancilla_smoke
python verify_results.py --results-dir results_ancilla_smoke
```

</details>

## 5. 구현과 해석 범위

[데이터 생성](src/quddpm_lite/datasets.py) → [잡음 적용](src/quddpm_lite/noise.py) → [모델 학습](src/quddpm_lite/train.py) → [지표 계산](src/quddpm_lite/metrics.py) → [보고서 생성](src/quddpm_lite/report.py)

PyTorch로 계산한 소규모 모의실험입니다. 보고된 깊이는 모델 구조에서 추정했으며, 실제 양자 장치에서 게이트를 배치하고 실행한 비용은 측정하지 않았습니다. 특히 `cnr`은 생성 전용이므로 복원 모델과 비교할 때 평가 항목을 맞춰야 합니다.

<details>
<summary>모델별 수식과 지표 정의</summary>

### Overall Pipeline

```text
quantum state ensemble 생성
→ forward process 적용
→ denoising model 또는 one-step generator 학습
→ reconstruction / generation metric 분리 평가
→ resource metric 기록
→ fairness check 및 parameter-efficiency 분석
→ report 생성
```

### Data Representation

프로젝트는 작은 qubit 수의 statevector 및 density matrix를 사용한다. 주요 실험에서는 density matrix 기반 forward process와 pure-state target ensemble을 함께 다룬다. 지원되는 prior mode는 다음과 같다.

| prior mode | 설명 |
|---|---|
| `random_pure` | random complex Gaussian state를 normalize하여 prior state 생성 |
| `maximally_mixed_jitter` | maximally mixed state와 random pure component를 소량 혼합 |
| `depolarized_random` | random pure state를 강하게 depolarize하여 prior로 사용 |

### Forward process

본 프로젝트는 두 가지 forward corruption을 지원한다.

| forward type | 사용 모델 | 의미 |
|---|---|---|
| `random_unitary` | `quddpm_baseline` | random-unitary scrambling baseline |
| `depolarizing` | `msquddpm`, `t_msquddpm`, `independent_step_quddpm` | noise-channel forward surrogate |
| `cnr_none` | `cnr` | one-step generator comparator이므로 forward corruption 없음 |

Depolarizing schedule은 두 가지를 지원한다.

**Single-beta mode**

```text
rho_t = (1 - beta_t) rho_0 + beta_t I / d
```

**Cumulative mode**

```text
alpha_bar_t = Π_s≤t (1 - beta_s)
rho_t = alpha_bar_t rho_0 + (1 - alpha_bar_t) I / d
```

### Match corruption

`--match-corruption` 옵션은 random-unitary baseline의 final target-noisy fidelity를 기준으로 depolarizing schedule을 보정한다. 이는 두 forward process가 물리적으로 같다는 의미가 아니라, finite benchmark에서 noise severity를 operational하게 맞추기 위한 calibration이다.

기록되는 주요 컬럼은 다음과 같다.

- `match_corruption_enabled`
- `target_corruption_fidelity`
- `actual_forward_fidelity_mean`
- `corruption_match_error_abs`
- `calibrated_beta_end`
- `calibrated_alpha_bar_final`
- `corruption_match_method`

### Models

| 모델 | 역할 | 핵심 해석 |
|---|---|---|
| `quddpm_baseline` | random-unitary baseline denoiser | explicit unitary scrambling baseline |
| `msquddpm` | depolarizing forward denoiser | noise-channel forward surrogate |
| `t_msquddpm` | temporal-sharing denoiser | parameter sharing 기반 변형 |
| `cnr` | one-step generator comparator | latent noise에서 직접 generated ensemble 생성 |
| `independent_step_quddpm` | step-wise independent baseline | parameter growth reference |
| `ancilla_toy` | post-selection concept demo | data+ancilla PQC와 measurement idea 확인 |

### Metrics

**Reconstruction metric**

- `reconstruction_fidelity`
- `reconstruction_pure_state_fidelity`
- `reconstruction_mmd`
- `reconstruction_wasserstein`

**Generation metric**

- `generation_mmd`
- `generation_wasserstein`
- `generation_nearest_fidelity_mean`
- `generation_prior_mode`
- `generation_sampling_mode`

**Resource metric**

- `trainable_parameters`
- `denoiser_depth_per_step`
- `total_reverse_depth`
- `forward_unitary_depth`
- `channel_application_count`
- `total_estimated_depth`
- `total_estimated_two_qubit_gate_count`
- `runtime_sec`

**Post-selection metric**

- `success_probability_mean`
- `success_probability_std`
- `post_selection_required`
- `ancilla_qubits`

</details>

## 참고 문헌

- Ho et al., Denoising Diffusion Probabilistic Models.
- Zhang et al., Generative quantum machine learning via denoising diffusion probabilistic models.
- Kwun et al., Mixed-State Quantum Denoising Diffusion Probabilistic Model.
- Zhang and Chen, Parameter-efficient Quantum Denoising Diffusion Probabilistic Models with temporal encoding.
- Wang and Wu, Generation via Classical Noise Reuploading.
