---
type: design
version: "0.9"
status: planned
date: 2026-11-29
---
# 설계: DeltaProduct식 여러 번 쓰기

이 문서는 실제 글 언어 모델 손실에서 기존 층(Gated DeltaNet, 아래 GDN)을 확실히 이기기 위한 쓰기 쪽 설계다. 지금까지 우리 층은 같은 기억을 여러 번 읽는 쪽만 늘렸다. 이 설계는 두 가지를 같은 조건에서 견준다. 하나는 token마다 기억에 두 번 쓰는 Gated DeltaProduct(arXiv 2502.10297)를 그대로 넣는 행이다. 다른 하나는 여러 번 읽은 값을 키로 한 번 더 쓰는 우리 행이다. 숫자는 모두 cs103의 기록 파일, 로그, fla 소스 파일을 읽기만 해서 얻었다. 이 문서를 쓰면서 새로 돌린 계산은 없다.

**요약.**
1. Gated DeltaProduct는 token 하나마다 델타 규칙 쓰기를 n_h번 하고, 그 뒤에 한 번 읽는다. 논문의 파라미터를 맞춘 비교에서 이득은 Wiki perplexity로 단어당 −0.005 ~ −0.035 nats이다(한 경우는 +0.004). LAMBADA에서는 이득이 더 크다. GDN과 Gated DeltaProduct를 직접 견준 줄은 파라미터를 맞추지 않은 한 줄(+16%)뿐이고, 그 차이는 단어당 −0.033 nats이다.
2. 우리 규모(1억 파라미터, 2.5억 token, 섞은 구조)에서 −0.02 nats의 "확실한 이득"이 나올 가능성은 낮다. 작은 이득은 나올 수 있다.
3. fla 0.6.0에는 층(`fla.layers.GatedDeltaProduct`)과 kernel(`fla.ops.gated_delta_product.chunk_gated_delta_product`, backward 포함)이 모두 있다. kernel은 쓰기마다 키를 따로 받는다. 그래서 새 kernel 없이 우리 키(여러 번 읽은 값)를 두 번째 쓰기에 넣을 수 있다.
4. 노트북 0.9_A에는 이 층을 쓰는 길이 이미 있다(`HAVE_GDP` 검사, 자체 시험, `GDPMix`, `--gdp_layers`, `--gdp_householder`). 다만 0.9_A의 행은 이 길을 쓰지 않는다. 없는 것은 세 가지다. β 범위 스위치가 없고, MLP 폭으로 파라미터를 맞추는 행이 없고, 우리 읽기와 합친 쓰기가 없다.
5. 행은 다섯 개다. 판정 행은 `gdp2`(GDN 층 9개 모두 두 번 쓰기, MLP 폭 1,664로 파라미터 +0.08%)와 `pw`(plain 층에 두 번째 쓰기를 더한 층, 키는 두 번 읽은 값)이다. 기준 행은 `gdn`이다. 몫을 가르는 행은 `plain`과 `gdp1n`(한 번 쓰기, 음의 고유값 허용)이다.
6. 예산은 실행마다 2.5억 token(953 step)이다. 오늘 붐비는 카드에서 실행당 속도는 초당 3만~3만 9천 token인데, 이 속도에서도 가장 느린 행이 3시간 안에 끝난다.
7. 판정은 같은 seed끼리 짝지은 최종 검증 손실 차이로 한다. 검증 조각은 학습에 쓰지 않은 앞 400만 token이다. 규칙은 0.9 기간의 것을 그대로 쓴다(−0.02 nats, seed를 합친 95% 구간 위 끝 < 0, seed 셋 모두 음수).
8. 용량: `gdp2`는 이미 쟀다. 쌍 64개 두 번 건너기에서 91.1%이고 기존 층은 84.8%이다. 다만 seed 하나에서는 기존 층보다 낮았다. `pw`의 용량은 새로 잰다.

## 1. 왜 쓰기 쪽인가

**기존 층.** GDN은 token마다 키 k̂_t(정규화), 값 v_t, 쓰기 세기 β_t ∈ (0, 1), 잊기 α_t ∈ (0, 1)로 기억 행렬 S(K×V, head마다 128×128)를 고친다. 식은 S_t = (I − β_t k̂_t k̂_tᵀ) α_t S_{t−1} + β_t k̂_t v_tᵀ이다. 출력은 질문 q̂_t로 한 번 읽은 o0_t = S_tᵀ q̂_t / √D이다. 키·값·질문은 각자의 투영 뒤에 짧은 합성곱(최근 4 token)과 silu를 거친다.

**지금의 우리 층(`plain`).** 2번과 6번 층에서 같은 S를 거듭 읽는다. y는 q̂에서 시작해 y ← unit(y + S y)를 n번 되풀이하므로 y_n = unit((I + S)^n q̂)이다. 출력은 o = o0 + σ(g_h)·|o0|·y이다. n은 학습 때 step마다 2·4·8번 가운데 하나를 뽑고, 시험 때는 8번이다.

**지금까지의 결과.** 이 층은 실제 글에서 기존 층을 이기지 못했다. 묶은 코드를 쓴 판(0.7_B)은 6억 token에서 0.006~0.014 nats 나빴다. `plain`(0.8_J)과 gdn의 짝지은 차이는 286 step에서 +0.019, 572 step에서 +0.004 nats로 0에 다가가지만, 0 아래로 확실히 넘어가지는 않는다. gate도 0.88에서 0.73~0.76으로 스스로 닫히고 있다. (I + S)^n q̂는 거듭제곱법이라서, n이 크면 질문과 무관하게 S의 가장 큰 고유 방향으로 모인다.

**쓰기 쪽으로 가는 까닭.** 읽기는 쓰인 것만 꺼낼 수 있다. 기억이 무엇을 담는지는 쓰기의 전이 행렬 (I − β k̂ k̂ᵀ)이 정한다. DeltaProduct는 이 전이를 token마다 여러 개의 곱으로 넓힌 방법이다. 문헌에서 GDN을 가장 직접 고친 방법이고, 언어 모델 이득도 보고되어 있다. 그래서 두 갈래를 함께 본다. (가) 문헌의 방법을 그대로 넣는다(`gdp2`). (나) 우리가 여러 번 읽은 값이 쓰기를 이끌게 한다(`pw`).

## 2. 논문: Gated DeltaProduct (Siems 외, arXiv 2502.10297, HTML 본문과 부록 표를 확인)

**방법.** token i마다 안쪽 걸음 j = 1..n_h를 밟는다. 식은 H_{i,j} = (I − β_{i,j} k_{i,j} k_{i,j}ᵀ) H_{i,j−1} + β_{i,j} k_{i,j} v_{i,j}ᵀ이다. 키는 k_{i,j} = ψ(W_j x_i)/‖ψ(W_j x_i)‖₂(ψ = SiLU), 값은 v_{i,j} = V_j x_i, 세기는 β_{i,j} = φ(U_j x_i)이고 W_j, V_j, U_j는 걸음마다 따로 둔다. φ가 sigmoid이면 β ∈ [0, 1]이다. φ가 2·sigmoid이면 β ∈ [0, 2]이고, 전이 행렬의 고유값이 [−1, 1]까지 내려간다. Gated 판은 잊기 g_i ∈ [0, 1](스칼라, Mamba 2식)를 token마다 한 번 곱한다: A(x_i) = g_i ∏_j (I − β_{i,j} k_{i,j} k_{i,j}ᵀ). 읽기는 n_h번의 쓰기가 끝난 뒤에 한 번 한다.

**학습 설정.** FineWeb으로 학습했다. 규모는 213M에 19B token, 392M에 35B token, 805M에 55B token이다(표 3, 4). 문맥은 4,096 token이고, 표 5만 2,048이다. 학습률은 3e-4, batch는 524,288 token, AdamW(weight decay 0.01), cosine 감소, 512 step warmup이다. 파라미터는 세 방식으로 맞췄다. 표 3은 head 차원을, 표 4는 head 수를, 표 6은 hidden 크기와 head 수를 바꿨다. 처리량 그림(1.3B)은 SwiGLU 폭을 줄여 맞췄다.

**숫자.** Wiki perplexity는 단어당 값이다. nats는 ln(DeltaProduct / 비교 대상)으로, 음수면 DeltaProduct가 낫다.

| 표 | 규모, token | 비교 | Wiki ppl | 차이 (nats/단어) | LAMBADA ppl |
|---|---|---|---|---|---|
| 3 (head 차원으로 맞춤) | 213M, 19B | DeltaNet → DeltaProduct₂ | 32.39 → 31.46 | −0.029 | 107.41 → 78.98 |
| 3 | 392M, 35B | 같음 | 25.50 → 24.82 | −0.027 | 40.32 → 34.31 |
| 3 | 805M, 55B | 같음 | 20.81 → 20.54 | −0.013 | 20.57 → 19.56 |
| 4 (head 수로 맞춤) | 213M, 19B | 같음 | 31.96 → 30.87 | −0.035 | 85.36 → 89.23 |
| 4 | 392M, 35B | 같음 | 24.86 → 24.97 | +0.004 | 39.10 → 35.68 |
| 4 | 805M, 55B | 같음 | 20.60 → 20.26 | −0.017 | 21.18 → 17.41 |
| 5 (2,048 문맥, 맞춤) | 392M, 35B | DeltaNet(head 12) → DeltaProduct₂ | 26.57 → 26.43 | −0.005 | 36.76 → 30.66 |
| 5 (맞추지 않음) | 340M → 393M, 35B | Gated DeltaNet → Gated DeltaProduct₂ | 25.97 → 25.12 | −0.033 | 33.57 → 30.03 |

DeltaNet과 DeltaProduct 줄은 모두 고유값 [−1, 1] 판이다. 표 5의 마지막 줄은 Gated DeltaProduct가 파라미터를 16% 더 쓴다.

**비용.** 논문은 순환 부분의 학습 비용이 n_h에 비례해 늘어난다고 적는다. 최적화한 Triton kernel의 forward가 DeltaNet kernel보다 20% 빠르다는 말이 있지만, 이것은 kernel끼리의 비교다. 모델 전체의 token/s는 그림(1.3B)에만 있고 본문에 숫자가 없다.

**이 프로젝트에 주는 뜻(우리 분석).** 우리 tokenizer(Llama 2 tokenizer, 어휘 32,000)는 영어 단어 하나를 약 1.3~1.4 token으로 나눈다(추정). 그래서 단어당 차이에 약 0.75를 곱하면 token당 차이가 된다. 이렇게 보면 파라미터를 맞춘 이득은 token당 −0.003 ~ −0.026, 가운데 값은 약 −0.012 nats이다. 우리 조건은 이보다 불리하다. 학습량이 논문의 가장 작은 설정의 1/76이고, 섞은 구조의 어텐션 세 층이 1,024 token 문맥 전체를 보면서 먼 기억을 맡는다. 그래서 `gdp2`는 작은 이득이 최선일 가능성이 크다. 이득이 가장 크게 보이는 곳은 평균 손실보다 LAMBADA 같은 회상 쪽이다. 그래서 회상 과제 bits per byte(0.9_B의 측정)를 같은 모델로 함께 본다.

## 3. fla와 노트북에 이미 있는 것

### 3.1 fla 0.6.0 (cs103 `.venv`, 소스 파일만 읽음; import도 GPU도 쓰지 않음)

- **층.** `fla.layers.GatedDeltaProduct(hidden_size, expand_v=2, head_dim=256, num_heads=6, num_v_heads=None, mode='chunk', use_output_gate=True, use_short_conv=True, conv_size=4, conv_bias=False, layer_idx=None, norm_eps=1e-5, use_forget_gate=True, allow_neg_eigval=True, num_householder=2)`이고, forward는 (o, None, cache)를 돌려준다. `k_proj`, `v_proj`, `k_conv1d`, `v_conv1d`는 폭이 num_householder배이고, `b_proj`는 출력이 heads × num_householder이다. `q_proj`, `a_proj`, `A_log`, `dt_bias`, `g_proj`, `o_norm`, `o_proj`는 GDN과 같다. β는 sigmoid(b)이고, `allow_neg_eigval`이면 여기에 2를 곱한다. 잊기는 g = −exp(A_log)·softplus(a + dt_bias)이고, token마다 첫 쓰기 앞에 한 번 곱한다. grad가 있으면 chunk kernel을 쓴다. grad 없이 평가하면서 길이가 64 이하이면 fused_recurrent로 바뀐다.
- **kernel.** `fla.ops.gated_delta_product.chunk_gated_delta_product(q, k, v, g, beta, num_householder, scale=None, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, cu_seqlens=None, cu_seqlens_cpu=None, cp_context=None)`. 모양은 q가 [B, T, H, K], k가 [B, T·n, H, K], v가 [B, T·n, H, V], beta가 [B, T·n, H]이다. 순서는 (t, j)이고 자리 번호는 t·n + j이다. g는 [B, T, H]의 log 잊기이다. q가 float32이면 assert로 멈춘다(bf16을 쓴다). 돌려주는 o는 [B, T, H, V]로, token t의 쓰기가 모두 끝난 뒤의 읽기이다. backward가 있다. 참조 구현 `fla.ops.gated_delta_product.naive.naive_recurrent_gated_delta_product(q, k, v, g, beta, scale, ..., num_householder)`도 있다. 이 함수는 q, k를 안에서 정규화하지 않는다.
- **이 설계에 중요한 점.** kernel은 쓰기마다 키를 따로 받는다. 그래서 두 번째 키 자리에 우리 y를 넣으면 kernel을 새로 만들지 않아도 된다.

### 3.2 노트북 0.9_A의 6~10번 칸 (12, 14번 칸 포함)

- **6번 칸.** 설명 문단에 위 층의 서명이 적혀 있다. `GDP_NEED`(인자 11개)로 서명을 확인하고, 그 결과를 `HAVE_GDP`와 `GDP_ERROR`에 둔다. `fla_selftest(gdp=True)`의 (10)번 시험은 두 가지를 본다. 첫째, num_householder 1이고 allow_neg_eigval이 꺼진 층에 GDN의 가중치를 이름 그대로(strict) 넣으면 출력이 GDN과 같다(상대 오차 < 2e-2). 둘째, 모델이 쓰는 `GDPMix`(두 번 쓰기)가 forward와 backward에서 유한하고, 모든 파라미터에 gradient가 간다.
- **7번 칸.** `GDPMix`는 GDN 층과 같은 배선이다(expand_v 1, head 128, 짧은 합성곱 4, 출력 gate, eps 1e-5). allow_neg_eigval은 라이브러리 기본값(True, β ∈ (0, 2))으로 고정되어 있다. 평가 때도 chunk kernel을 쓰도록 층을 training 상태로 부른다. `LM(gdp_layers, gdp_householder)`는 바뀐 층을 그 층만의 seed(seed·1000 + 500 + 층)로 만든다. 그래서 나머지 가중치는 같은 seed의 gdn 모델과 같다. 층 배치 글자는 `P`이다. `build_model`은 두 가지를 막는다. gdn 변종에만 쓸 수 있고, `--extra_attn`과 겹치면 안 된다.
- **10번 칸.** 플래그 `--gdp_layers`(쉼표로 적은 GDN 층 번호)와 `--gdp_householder`(기본 2)가 있다. 둘 다 `MODEL_KEYS`에 들어 있다. 실행이나 측정 행이 `--gdp_layers`를 쓰면 자체 시험 (10)을 돈다. init 공정성 검사는 `gdp_layers`를 비운 gdn 모델과 비교한다. 바뀐 층 밖의 가중치는 모두 같아야 한다.
- **12, 14번 칸.** `HAVE_GDP`가 False이면 `skipped_rows`가 그 행을 건너뛰고 이유를 찍는다. 결과 칸에도 이 경우를 처리하는 코드가 있다.
- **없는 것.** β 범위 스위치, MLP 폭으로 파라미터 맞추기, 여러 번 읽기와 합친 쓰기가 없다. kernel을 직접 import하는 코드도 없다.

### 3.3 이 프로젝트의 지난 기록 (cs103 `results/`)

- **0.6_F `gdp2`.** 2·6번 층만 바꿨고, 1.5억 token, 파라미터 117,386,220(gdn보다 +2.07%, 맞추지 않음)이다. 검증 손실은 seed 0이 3.8669(gdn 3.8387, +0.028), seed 1이 3.8721(gdn 3.9200, −0.048)이다. 그 예산에서는 gdn의 seed 셋이 3.84~3.92로 0.08 nats나 흔들려서 결론이 없다.
- **cs103 조용한 카드의 측정(0.6_F, micro-batch 8, 1,024 token).** gdn 0.0617초, `gdp2`(두 층) 0.0649초로 +5.2%이다. micro-batch 16에서는 0.1073초 대 0.1114초로 +3.8%이다.
- **seed 흔들림.** 6억 token 끝의 gdn 세 seed는 3.0669/3.0608/3.0605(0.7_B, 표준편차 0.0036)이다. 0.8_J 학습 중 715 step에서 `plain` − gdn의 seed별 차이는 −0.0026/+0.0079/−0.0011이다. 그래서 seed 짝 차이의 흔들림은 약 0.005로 본다.

## 4. 행

모든 행은 같은 바탕을 쓴다. 12층 섞은 구조로, 3·7·11번 층은 문맥 1,024 token 전체를 보는 softmax 어텐션이다. hidden 768, head 6개 × 128, 어휘 32,000, 입력과 출력 임베딩을 묶는다. 데이터는 FineWeb-Edu `sample/10BT`이고, 사슬 글은 5%이다. 최고 학습률 0.003, warmup 2%, bf16, micro-batch 8, step당 262,144 token이다. seed는 0, 1, 2이다.

| 행 | 내용 | 파라미터 | 묶음 |
|---|---|---|---|
| `gdn` | 기존 층. GDN 층 9개, β ∈ (0, 1) | 115,005,420 | 1 |
| `gdp2` | 판정 행 1. GDN 층 9개(0,1,2,4,5,6,8,9,10)를 모두 Gated DeltaProduct n_h = 2로 바꾼다. β ∈ (0, 2)는 논문과 fla의 기본값이다. 모든 층의 MLP 폭을 2,048에서 1,664로 줄여 파라미터를 맞춘다 | 115,102,188 (+0.084%) | 1 |
| `pw` | 판정 행 2. `plain` 층(2·6번)에 token마다 두 번째 쓰기를 더한다. 키는 두 번 읽은 값, 값은 v_t이다 | 115,014,660 (+0.008%) | 2 |
| `plain` | 몫 가르기. 여러 번 읽기만 있는 지금의 층 | 115,005,432 | 3 |
| `gdp1n` | 몫 가르기. Gated DeltaProduct n_h = 1, β ∈ (0, 2). 곧 음의 고유값을 허용한 GDN이고, 논문의 비교 대상과 같다 | 115,005,420 | 3 |

**`pw` 층이 하는 일.** 2·6번 층에서 token t마다 다음을 한다.
1. 첫 쓰기는 GDN 그대로다. (k̂_t, v_t)를 β1_t = σ(b_t)로 쓴다. 이 한 번 쓴 기억을 S_t라 한다.
2. 읽기는 `plain` 그대로 S_t 위에서 한다. y_t = unit((I + S_t)^n q̂_t)이고, n은 학습 때 2·4·8, 시험 때 8이다.
3. 두 번째 쓰기의 키는 두 번 거듭한 읽기 y⁽²⁾_t = unit((I + S_t)² q̂_t)이다. 값은 v_t이고, 세기는 β2_t = σ(c_h + w_h·x_t)이다. w는 0에서, c는 −2(σ ≈ 0.12)에서 시작한다. 잊기는 token마다 첫 쓰기 앞에서 한 번만 곱한다.
4. 출력은 두 번 쓴 기억을 q̂_t로 한 번 읽은 r_t로 만든다. o_t = r_t + σ(g_h)·|r_t|·y_t이다.

β2가 0이면 이 층은 `plain`과 정확히 같다(자체 시험으로 확인한다). y⁽²⁾_t는 t까지의 token만 쓰고, t의 두 번째 쓰기는 t와 그 뒤의 읽기에만 들어간다. 그래서 인과가 지켜진다.

**키를 8번이 아니라 2번 거듭한 읽기로 두는 까닭.** 8번 거듭한 y는 거듭제곱법이라 질문과 무관한 고유 방향으로 모인다. 그 값을 키로 쓰면 token마다 거의 같은 방향에 덮어써서, 최근 한 칸만 기억하는 꼴이 된다. 2번 거듭한 값(q̂ + 2 S q̂ + S² q̂ 방향)에는 질문과 두 걸음까지의 연결이 남는다.

**c를 −2에서 시작하는 까닭.** −4.6(σ ≈ 0.01)으로 닫은 채 시작하면 가지가 배우지 못할 위험이 있다. 0.9_A v2가 판정 행을 열린 시작으로 바꾼 것과 같은 까닭이다. 반대로 0.5로 열고 시작하면 첫 step부터 평소의 쓰기를 흔든다.

## 5. 고칠 코드 (0.9_A v3 노트북을 복사, 약 30~40분)

0.9_A v3(sha 7adab13e)를 새 이름으로 복사한다. 이름은 main이 정한다. 0번 칸(설명), 2번 칸(`VERSION`, `NOTEBOOK`), 6·7·10·12·14번 칸만 고친다. 데이터(8번 칸)와 평가(9번 칸)는 글자 그대로 둔다.

### 5.1 6번 칸 (fla import와 자체 시험)

`GDP_NEED` 아래의 try 블록을 다음으로 바꾼다.

```python
GDP_OP_NEED = ["q", "k", "v", "g", "beta", "num_householder", "scale", "use_qk_l2norm_in_kernel"]
try:                                                             # --gdp_layers and --write_y: fla's Gated DeltaProduct layer and kernel
    from fla.layers import GatedDeltaProduct
    from fla.ops.gated_delta_product import chunk_gated_delta_product
    from fla.ops.gated_delta_product.naive import naive_recurrent_gated_delta_product   # self-test reference only
    _gdp_miss = [n for n in GDP_NEED if n not in inspect.signature(GatedDeltaProduct.__init__).parameters]
    _gdp_miss += [f"chunk_gated_delta_product.{n}" for n in GDP_OP_NEED
                  if n not in inspect.signature(chunk_gated_delta_product).parameters]
    HAVE_GDP = not _gdp_miss
    GDP_ERROR = f"fla's Gated DeltaProduct lacks {_gdp_miss}" if _gdp_miss else ""
except Exception as e:
    HAVE_GDP, GDP_ERROR = False, f"fla's Gated DeltaProduct is not importable: {e!r}"
```

`def fla_selftest(dev, hops_r=3, tap_w=4, gdp=False, pw=False):`로 바꾼다. 첫 줄은 `if (gdp or pw) and not HAVE_GDP: raise SystemExit(...)`로 둔다. (10)번 시험 뒤, 마지막 print 앞에 (11)번 시험을 넣는다. 그리고 print 끝에 `{pw_txt}`를 붙인다.

```python
    # (11) --write_y only: the two-write read equals fla's naive recurrence on the same inputs; with the second write off the
    #      mixer equals the plain mixer with the same weights; the second write changes the output; outputs before a changed
    #      position do not move (causal); backward is finite and reaches the second write's beta weights
    pw_txt = ""
    if pw:
        torch.manual_seed(3)
        m = GDNMix(hid, H, 128, hops_r=3, identity=True, gate_init=2.0, write_y=True, write_beta_init=0.0, write_hops=2).cuda()
        p = GDNMix(hid, H, 128, hops_r=3, identity=True, gate_init=2.0).cuda()
        p.load_state_dict({n: t for n, t in m.state_dict().items() if n in p.state_dict()})
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref_p = p(x).float()
            m.wr_off = True
            e_off = rel(m(x).float(), ref_p)
            m.wr_off = False
            full = m(x).float()
            q, k, v = m.qkv(x)
            a, b = m.a_proj(x), m.b_proj(x)
            o0 = gdn_op(q, k, v, a, b, m.A_log, m.dt_bias, m.D ** -0.5).float()
            m.hop_read(q, o0, lambda qq, s: gdn_op(qq, k, v, a, b, m.A_log, m.dt_bias, s))
            yw = m.y_write
            o_k = m.write_read(q, k, v, a, b, x)
        bf = lambda t: t.to(torch.bfloat16).float()                  # the values the kernel saw
        b1 = torch.sigmoid(b.float())
        b2 = torch.sigmoid(m.wr_beta_b.float() + F.linear(x.float(), m.wr_beta_w.float()))
        g = -m.A_log.float().exp() * F.softplus(a.float() + m.dt_bias.float())
        il = lambda u, w: torch.stack([u, w], dim=2).flatten(1, 2)
        o_n, _ = naive_recurrent_gated_delta_product(F.normalize(q.float(), dim=-1), F.normalize(il(k.float(), bf(yw)), dim=-1),
                                                     il(v.float(), v.float()), g, bf(il(b1, b2)), m.D ** -0.5, num_householder=2)
        e_k = rel(o_k, o_n.float())
        assert e_off < 2e-2, f"fla self-test: --write_y with the second write off differs from the plain mixer (rel. err {e_off:.3g})"
        assert e_k < 3e-2, f"fla self-test: the two-write kernel differs from fla's naive recurrence (rel. err {e_k:.3g})"
        assert rel(full, ref_p) > 1e-3, "fla self-test: the second write does not change the output"
        t0 = x.shape[1] // 2
        x2 = x.clone()
        x2[:, t0:] += torch.randn_like(x2[:, t0:])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            e_c = float((m(x2).float()[:, :t0] - full[:, :t0]).abs().max())
        assert e_c <= 1e-3 * (1.0 + float(full.abs().max())), f"fla self-test: --write_y is not causal ({e_c:.3g} before {t0})"
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(x)
        out.float().pow(2).mean().backward()
        assert torch.isfinite(out.float()).all() and all(p_.grad is not None and torch.isfinite(p_.grad).all() for p_ in m.parameters()), \
            "fla self-test: --write_y gives non-finite values or misses gradients"
        assert float(m.wr_beta_b.grad.abs().sum()) > 0 and float(m.wr_beta_w.grad.abs().sum()) > 0, \
            "fla self-test: no gradient reaches the second write's beta"
        pw_txt = f", two writes = naive (rel. err {e_k:.1e}), write off = plain ({e_off:.1e}), causal, backward"
```

(`x`는 이 함수 앞쪽의 `torch.randn(2, 200, hid)`이다. `rel`은 같은 함수 안에 이미 정의되어 있다.)

### 5.2 7번 칸 (모델)

**`GDPMix`.** `householder=2` 뒤에 `neg=True`를 넣고, 층을 만들 때 `allow_neg_eigval=bool(neg)`를 넘긴다. 자체 시험은 키워드로 부르므로 그대로 동작한다.

**`GDNMix.__init__`.** 인자 끝에 `write_y=False, write_beta_init=-2.0, write_hops=2`를 더하고, `hop_qout` 블록 뒤에 다음을 넣는다.

```python
        # pw (write_read): a second delta write per token whose key is the read after write_hops applications and whose value is
        # v_t; beta2 = sigmoid(wr_beta_b_h + <wr_beta_w_h, x_t>). Built without the global RNG (zeros, a constant): every shared
        # weight still equals the gdn model's of the same seed. write_y off = the layer above, unchanged
        self.write_y, self.write_hops = bool(write_y), int(write_hops)
        self.wr_off, self.y_write, self.wr_seen = False, None, None      # set_write: wr_off forces beta2 = 0 (the one-write state)
        if self.write_y:
            assert self.gated and not self.part and not zero_hop and self.write_hops >= 1, \
                "--write_y 1: a gated multi-hop layer with every head square (not square0, not --square_heads)"
            if not HAVE_GDP:
                raise SystemExit(f"--write_y 1: {GDP_ERROR}; not starting")
            self.wr_beta_w = nn.Parameter(torch.zeros(n_heads, hidden))
            self.wr_beta_b = nn.Parameter(torch.full((n_heads,), float(write_beta_init)))
            self.wr_beta_w._no_weight_decay = self.wr_beta_b._no_weight_decay = True
```

**`GDNMix.hop_read`.** 쓰기 키를 남긴다. 적용 횟수가 write_hops보다 적으면 마지막 값을 쓴다.

```python
        if n_extra < 0:
            y = unit(q.float())
            self.y_write = y if self.write_y else None
            return y
        ...                                                      # br and the first step as before
        if self.write_y:                                         # pw: the write key = the read after min(write_hops, applications)
            self.y_write = y
        for i in range(n_extra):
            s = op(y if self.hop_fp32 else y.to(q.dtype), 1.0).float()
            y = unit(y + br(s)) if self.identity else unit(br(s))
            if self.write_y and i + 2 <= self.write_hops:        # applications so far = i + 2
                self.y_write = y
```

**새 메서드 `GDNMix.write_read`.**

```python
    def write_read(self, q, k, v, a, b, x):
        """pw: the read q_t of the state with two delta writes per token, (k_t, v_t) with beta1 = sigmoid(b_t) (the normal write),
        then (y_t, v_t) with beta2 = sigmoid(wr_beta_b + <wr_beta_w, x_t>), y_t = y_write from hop_read on the one-write state.
        The decay acts once per token before the first write (fla chunk_gated_delta_product, num_householder 2, keys and query
        L2-normalised in the kernel). Returns [B, T, H, D] float32, equal to o0 up to rounding when beta2 = 0."""
        beta1 = torch.sigmoid(b.float())
        beta2 = torch.sigmoid(self.wr_beta_b.float() + F.linear(x.float(), self.wr_beta_w.float()))   # [B, T, H]
        self.wr_seen = beta2.detach().mean(dim=(0, 1))           # mean beta2 per head over the last batch (run record)
        if self.wr_off:
            beta2 = torch.zeros_like(beta2)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())   # log decay, as fla's GatedDeltaProduct
        il = lambda u, w: torch.stack([u, w], dim=2).flatten(1, 2)                      # [B, T, ...] x 2 -> [B, 2T, ...], index 2t + j
        o, _ = chunk_gated_delta_product(q=q, k=il(k, self.y_write.to(k.dtype)), v=il(v, v), g=g, beta=il(beta1, beta2).to(q.dtype),
                                         num_householder=2, scale=self.D ** -0.5, use_qk_l2norm_in_kernel=True)
        self.y_write = None
        return o.float()
```

**`GDNMix.forward`(`self.part`가 아닌 길).** `y = self.hop_read(...)`와 gate 계산 뒤, `keep = ...` 앞에 다음을 넣는다.

```python
            if self.write_y:                                     # pw: the output reads the two-write state
                o0 = self.write_read(q, k, v, a, b, x)
```

**새 함수 `set_write`(`set_gate` 옆).**

```python
def set_write(model, off=False):
    """pw: off=True forces the second write's beta to 0 in every --write_y layer (the 'write cut' evaluation); set_write(model) restores it."""
    for b in model.blocks:
        if getattr(b.mixer, "write_y", False):
            b.mixer.wr_off = off
```

**`LM`.** 인자에 `gdp_neg=True, write_y=False, write_beta_init=-2.0, write_hops=2`를 더한다. `make()` 안에서 `GDPMix(..., householder=gdp_householder, neg=gdp_neg, layer_idx=i)`로 부르고, `GDNMix(...)` 끝에 `write_y=write_y and is_sq, write_beta_init=write_beta_init, write_hops=write_hops`를 붙인다.

**`build_model`.** `sq_kw`에 `write_y=bool(args.write_y), write_beta_init=args.write_beta_init, write_hops=args.write_hops`를 더한다. 마지막 `LM(...)` 호출에는 `gdp_neg=bool(args.gdp_neg)`를 더한다. `assert not args.write_y or args.variant == "square", "--write_y 1 is for the square variant"`도 넣는다.

### 5.3 10번 칸 (학습)

- **플래그.**
  ```python
  ap.add_argument("--gdp_neg", type=int, default=1, help="--gdp_layers: 1 = beta in (0, 2), eigenvalues down to -1 (fla's default); 0 = beta in (0, 1) as GDN")
  ap.add_argument("--write_y", type=int, default=0, help="square layers: 1 = a second delta write per token keyed by the read after --write_hops applications, value v_t (pw)")
  ap.add_argument("--write_beta_init", type=float, default=-2.0, help="--write_y 1: the second write's starting beta logit (sigmoid(-2) = 0.12)")
  ap.add_argument("--write_hops", type=int, default=2, help="--write_y 1: applications of (I + S) behind the write key (2: unit((I + S)^2 q))")
  ```
- **`MODEL_KEYS`.** `"gdp_neg", "write_y", "write_beta_init", "write_hops"`를 더한다.
- **자체 시험 호출.** `probe_pw = bool(args.probe) and HAVE_GDP and any("--write_y 1" in f for f in json.loads(args.probe_row_flags or "{}").values())`를 둔다. 호출은 `fla_selftest(dev, args.hops_r, args.tap_w, gdp=bool(args.gdp_layers) or probe_gdp, pw=bool(args.write_y) or probe_pw)`로 바꾼다.
- **init 공정성의 기준 모델.** square 변종의 `ref_over`를 `{"variant": "gdn", "square_heads": 0, "write_y": 0}`으로 바꾼다. 이렇게 하지 않으면 기준 gdn 모델을 만들 때 위의 assert에 걸린다. gdp 행의 기준은 `--ffn 1664`를 그대로 가진 gdn이다. 그래서 바뀐 층 밖의 가중치를 비교하는 검사가 그대로 통과한다.
- **실행 기록.** `vl_cut` 블록 뒤에 다음을 넣는다.
  ```python
  vl_wcut = None
  if any(getattr(b.mixer, "write_y", False) for b in model.blocks):   # pw: the same chunks with the second write off (beta2 = 0)
      set_write(model, True)
      vl_wcut = val_loss(model, val, T, args.val_tokens, args.eval_bs, dev)
      set_write(model)
  ```
  `gates_seen` 옆에는 `writes_seen = {i: [round(float(x), 4) for x in b.mixer.wr_seen.float().cpu()] for i, b in enumerate(model.blocks) if getattr(b.mixer, "wr_seen", None) is not None}`를 둔다. 기록 dict에는 `val_loss_wcut=round(vl_wcut, 4) if vl_wcut is not None else None, writes_seen=writes_seen`을 더한다.

### 5.4 12번 칸 (실험)

```python
TRAIN_TOKENS = os.environ.get("NB_TRAIN_TOKENS", "2.5e8")      # 953 steps; the slowest row ends within 3 h at today's shared-card speed
...
DATA_TOKENS = 306_000_000                                       # the existing build fwedu10BT_val4000000_train306000000 on cs103 (no new tokenisation)
assert _tt <= DATA_TOKENS, (TRAIN_TOKENS, DATA_TOKENS)
...
GDP_ALL = f"--variant gdn --gdp_layers {ALL_GDN}"               # every GDN layer of the 12-layer hybrid
ROWS = {
    "gdn":   dict(group=1, seeds=LAUNCH_SEEDS, mem="gdn",   flags="--variant gdn", design={}),
    "gdp2":  dict(group=1, seeds=LAUNCH_SEEDS, mem="gdp2",  flags=f"{GDP_ALL} --gdp_householder 2 --gdp_neg 1 --ffn 1664", design={}),
    "pw":    dict(group=2, seeds=LAUNCH_SEEDS, mem="pw",    flags=f"--variant square {PLAIN} --write_y 1 --write_beta_init -2.0 --write_hops 2",
                  design=dict(tie_kv=0, gate_init=2.0)),
    "plain": dict(group=3, seeds=LAUNCH_SEEDS, mem="plain", flags=f"--variant square {PLAIN}", design=dict(tie_kv=0, gate_init=2.0)),
    "gdp1n": dict(group=3, seeds=LAUNCH_SEEDS, mem="gdp1n", flags=f"{GDP_ALL} --gdp_householder 1 --gdp_neg 1", design={}),
}
PROBE_ROWS = tuple(ROWS)
JUDGED = ("gdp2", "pw")
```

다음도 함께 고친다.
- `assert len(ORDER_ALL) == 5 * len(LAUNCH_SEEDS)`로 바꾼다.
- `skipped_rows`의 조건을 `("--gdp_layers" in ROWS[r]["flags"] or "--write_y 1" in ROWS[r]["flags"]) and not HAVE_GDP`로 바꾼다.
- 주석의 행 이름과 묶음을 고친다(1: gdn·gdp2, 2: pw, 3: plain·gdp1n).
- `DESIGN_FLAGS`의 `--gate_init 2.0`이 `plain`·`pw`의 열린 시작이다. `PLAIN`이 `--tie_kv 0`과 읽기 횟수 뽑기를 넣는다.

### 5.5 14번 칸 (결과)

- **기준 기록.** 0.8_J의 기록을 읽는 부분(기준 tag, `ref_missing`)을 이 노트북의 `gdn` 실행으로 바꾼다.
- **`PAIRS`.**
  ```python
  PAIRS = [("gdp2", "gdn", "판정 1: 두 번 쓰기"), ("pw", "gdn", "판정 2: 읽은 값으로 한 번 더 쓰기"),
           ("pw", "gdp2", "보고: 읽은 값 키 대 투영 키"), ("pw", "plain", "보고: 두 번째 쓰기의 몫"),
           ("gdp2", "gdp1n", "보고: 쓰기 횟수의 몫"), ("gdp1n", "gdn", "보고: 음의 고유값의 몫"), ("plain", "gdn", "보고: 여러 번 읽기의 몫")]
  ```
- **판정.** `verdict`는 `JUDGED`의 두 행마다 `paired_diff(last, r, "gdn")`과 `rule`(0.9_A와 글자 그대로)로 판정을 찍는다.
- **결과 기록.** 한 줄만 쓴다. 기본은 `gdp2`이다. `pw`의 판정이 한 단계 높으면(채택 > 일부 채택 > 기각) `pw`를 쓰고, 기록에 그 행 이름을 적는다.
- **보조 숫자.** `val_loss_wcut`(두 번째 쓰기를 끈 손실), `writes_seen`(β2 평균), `val_loss_cut`(읽기 가지를 끊은 손실)을 표에 더한다.

### 5.6 그림과 노트

후보 노트와 구조 그림을 만든다. 그림은 `scratchpad/diag07/src/kit.py`로 그리고 `dashboard/figs/<버전>.svg`에 둔다. 두 번 쓰기와 y⁽²⁾ 키를 정확한 기호로 적는다. 결과 그림은 14번 칸이 자동으로 그린다. 그 뒤 독립 검증 → smoke·측정 → 실행 순서를 따른다.

## 6. 파라미터 맞추기

- GDN 층 하나를 n_h = 2로 바꾸면 늘어나는 파라미터는 1,190,400개이다. `k_proj`와 `v_proj`가 768×768씩 더해지고(589,824 × 2), `b_proj`가 768×6 = 4,608, 짧은 합성곱 둘이 768×4 = 3,072씩 더해진다. 0.6_F의 `gdp2`(두 층)가 gdn보다 정확히 2,380,800개 많았던 것과 맞는다. 9층이면 10,713,600개(+9.3%)이다.
- MLP 폭을 f로 바꾸면 파라미터가 3 × 768 × 12층 × (2,048 − f) = 27,648 × (2,048 − f)만큼 줄어든다. f = 1,664(128의 배수, 행렬곱에 유리)이면 10,616,832개가 줄어, 차이는 +96,768개(+0.084%)이다. 더 정확히 맞추려면 f = 1,660(−13,824개, −0.012%)도 쓸 수 있다.
- MLP를 줄이는 방식을 고른 까닭은 두 가지다. 첫째, 기억의 크기(head 6개 × 128×128)와 head 수를 GDN과 같게 둔다. 그래서 같은 상태 크기에서 쓰기만 바꾼 비교가 되고, 용량 비교도 깨끗하다. 둘째, 논문도 처리량 비교에서 이 방식을 썼다. head 차원이나 head 수를 줄이는 방식은 기억 크기를 줄인다.
- `gdp2`는 MLP 모양이 달라서 같은 seed라도 MLP 시작값이 gdn과 다르다. seed 짝은 데이터 순서와 나머지 학습 규칙을 맞춘 짝이다.
- `pw`는 층마다 β2 가중치 6×768 + 6개가 늘어 +9,228개(+0.008%)이므로 맞추지 않는다. `gdp1n`은 GDN과 파라미터 모양이 같다(자체 시험 (10)이 이름 그대로 넣어 확인한다).

## 7. 비용 추정 (학습 step, gdn 대비)

| 행 | 추정 | 근거 |
|---|---|---|
| `gdp2` | 1.10~1.15배 | 파라미터를 맞추면 행렬곱 연산량은 거의 같다. 늘어나는 것은 길이 2T의 순환 kernel과 두 배 폭의 짧은 합성곱이다. 0.6_F의 조용한 측정에서 두 층만 바꾸고 맞추지 않았을 때 +5.2%였고, 그 가운데 행렬곱 몫(+2%)을 빼면 층당 약 1.5%이다 |
| `gdp1n` | 약 1.0배 | 쓰기 한 번, kernel만 다르다 |
| `plain` | 약 1.23배 | penguin 측정(0.8_J, micro-batch 8: 0.4153초 대 0.3373초). cs103의 조용한 측정은 아직 없다 |
| `pw` | 약 1.28배 | `plain`에 두 층의 두 번 쓰기 kernel(GDN kernel 약 2번 몫)이 더해진다 |

학습 비용 한계는 1.2배이다. `gdp2`는 안에 들 것으로 보인다. `pw`는 손실에서 이겨도 비용에서 걸릴 수 있다. 그때는 합친 빠른 읽기(0.9_D)가 필요하다. 실행 전 측정 모드에서 다섯 행을 같은 카드에서 잇달아 재어 비율을 확정하고, 그 숫자를 노트에 적는다.

## 8. 예산과 시간

- **예산.** 실행마다 2.5억 token이다. 953 step × 262,144 = 249,823,232 token이고, warmup은 19 step, 학습 중 검증은 59 step마다 한다. 데이터는 cs103에 이미 만들어 둔 `fwedu10BT_val4000000_train306000000`(meta.json 확인: 학습 3억 6백만, 검증 4,626,578 token)을 쓴다. 이 build의 검증 조각은 6억 token build의 검증 조각과 같다. 둘 다 같은 파일 순서의 앞부분 문서이기 때문이다.
- **6억 token을 쓰지 않는 까닭.** 오늘 0.8_J 실행의 속도(실행당 초당 3만 4천~3만 9천 token)로는 실행 하나가 4~5시간 걸린다. 그래서 0.8_J의 gdn 기록을 다시 쓸 수 없고, `gdn`을 이 노트북에서 다시 돌린다.
- **걸리는 시간.** 학습 중 평가 몫을 10%로 잡고, 오늘 붐비는 카드의 속도(gdn 계열 실행당 초당 3만 5천 token)에 7장의 비용 비율을 적용했다.

| 행 | 실행당 속도 (token/s) | 시간 |
|---|---|---|
| `gdn` | 35,000 | 2.2시간 |
| `gdp2` | 31,000 | 2.4시간 |
| `plain` | 28,500 | 2.7시간 |
| `pw` | 27,300 | 2.8시간 |

  카드에서 혼자 돌면 0.6~0.8시간이다.
- **올리는 규칙.** 카드마다 그 카드에서 도는 gdn 계열 실행의 최근 10분 token/s를 r이라 한다. 다음이 성립하는 카드에만 그 행을 올린다: 249.8e6 × 비용 비율 / r × 1.1 ≤ 3시간. 곧 r ≥ 25,400 × 비용 비율이다(`pw`는 r ≥ 32,500, `gdp2`는 r ≥ 28,500). 묶음 1(판정 짝) → 2 → 3 순서로 올린다.
- **메모리.** 실행 하나는 약 11~14 GiB를 쓸 것으로 본다(gdn 11.1 GiB, 평가 batch 8). 측정한 최대 예약의 1.1배를 상한으로 둔다.

## 9. 판정 (2026-11-29, 결과를 보기 전에 정함)

**판정 1.** d₁ = `gdp2` − `gdn`이다. 최종 검증 손실(nats)을 같은 seed, 같은 검증 조각(학습에 쓰지 않은 앞 400만 token, 1,025 token 조각 약 3,900개)끼리 짝짓는다. 구간은 0.9_A와 같은 두 단계 bootstrap 95% 구간이다(seed를 다시 뽑고, 그 안에서 조각을 다시 뽑는다).
- **채택**(확실한 이득): d₁의 seed 평균 ≤ −0.02 nats이고, 구간 위 끝 < 0이고, seed 셋의 d₁이 모두 < 0이다.
- **일부 채택**(작은 이득): 채택은 아니지만 평균 < 0이고 구간 위 끝 < 0이다.
- **기각**: 그 밖.

**판정 2.** d₂ = `pw` − `gdn`이고, 규칙은 판정 1과 같다.

**판정의 조건.**
- 두 판정 모두 그 행과 `gdn`의 seed 0·1·2가 다 끝나기 전에는 내리지 않는다.
- 채택이나 일부 채택이라도 학습 step 비용이 1.2배를 넘으면 "손실 이득, 비용 초과"로 적는다. 한계를 풀었다고 하지 않는다.
- 사슬 과제와 회상 과제의 숫자는 판정에 넣지 않는다.

**보고만 하는 것.** `pw` − `gdp2`(읽은 값 키가 투영 키보다 나은지), `pw` − `plain`(두 번째 쓰기의 몫), `gdp2` − `gdp1n`(쓰기 횟수의 몫), `gdp1n` − `gdn`(β 범위의 몫), `plain` − `gdn`, `val_loss_wcut`, β2 평균, 그리고 학습을 마친 모델로 잰 회상 과제 bits per byte(0.9_B의 측정)를 보고한다.

**검출력.** seed 짝 차이의 흔들림을 약 0.005로 보면, seed 셋으로 구간 위 끝이 0 아래로 내려가려면 평균이 대략 −0.008보다 낮아야 한다.

**해석.** `gdp2`가 이기면 문헌의 방법이 이긴 것이다. 우리 층의 몫은 `pw` − `gdp2`로 보고, 다음 기간의 합친 층으로 본다.

## 10. 용량 확인 (쌍 64개 두 번 건너기 90% 이상, 기존 층보다 높음)

- **`gdp2`는 이미 쟀다(0.7_P 2부).** 시험 방식은 2층, hidden 256, head 64, 12,000 step, 쌍 개수 교육과정(8에서 시작해 검사 0.8 이상이면 두 배, 64까지)이고, 처음 보는 배정으로 시험한다. 검증으로 고른 학습률 3e-3에서 `gdp2`는 seed별 92.1/94.2/86.9%(평균 91.1%), gdn은 88.3/77.4/88.9%(평균 84.8%)이다. seed 짝 차이는 +3.8/+16.8/−2.0점으로 평균 +6.2점이다. 그래서 90% 기준은 평균으로 넘는다. 하지만 seed 2는 90%에도, 기존 층에도 못 미친다. seed 셋의 t 구간은 [−17.7, +30.2]이다(우리 계산). 새 학습 없이 0.8_K 노트북의 용량 판정 함수를 0.7_P의 `gdp2` 기록에 그대로 적용해 공식 판정을 낸다. 판정이 갈리지 않으면 0.8_K 노트북의 `gdp` 변종으로 학습률 2개 × seed 3개 = 6번을 더 돌린다.
- **`pw`는 새로 잰다.** 0.8_K 노트북을 복사해 5.2의 `GDNMix` 변경(β2 가중치, `y_write`, `write_read`)을 옮기고 `pw` 행을 더한다. 학습률 1e-3·3e-3 × seed 0·1·2로 6번 돌린다. gdn은 0.7_P 기록, plain은 0.8_K 기록을 쓴다. 규칙은 0.8_K와 같다: 평균 ≥ 90%, gdn과 같은 seed 짝 차이의 95% 구간 아래 끝 > 0, 한 번 건너기가 gdn보다 3점 넘게 낮지 않다. kernel이 bf16 입력만 받으므로 그 노트북이 bf16 autocast로 학습하는지 확인한다. float32로 학습한다면 이 kernel 호출에서만 q, k, v, β를 bf16으로 바꾼다. 모델이 작아서 어느 카드에나 함께 올릴 수 있으니, 언어 모델 실행과 나란히 돌린다.

## 11. 위험

1. **짧은 학습.** 2.5억 token의 순위가 긴 학습에서 뒤집힐 수 있다(0.8_J에서 `plain` − gdn은 286 → 572 step에 +0.019 → +0.004로 움직였다). 최종 판단은 1.7B 학습이 한다.
2. **어텐션이 먼 기억을 맡는다.** 순환 층의 개선이 평균 손실에 묽게 나타난다.
3. **β 범위가 겹친 원인이다.** `gdp2`는 쓰기 횟수와 β 범위(0~2)를 함께 바꾼다. `gdp1n`이 둘을 가른다.
4. **`pw`의 비용.** 약 1.28배로 1.2배를 넘을 것으로 보인다.
5. **메모리 규칙과 3시간 조건이 부딪친다.** 카드마다 80 GiB를 채우려고 실행을 더 올리면 실행마다 느려진다. 8장의 올리는 규칙이 판정 실행의 시간을 지킨다.
6. **수치.** β가 2까지 가는 bf16 kernel이다. 0.7_D·0.7_P에서 `gdp2`는 NaN 없이 학습했지만, 손실과 gradient 크기를 지켜본다.

## 12. 다음 기간으로 넘길 것

- **`gdp2` 위에 plain 읽기를 얹은 층.** 여러 번 읽기를 두 번 쓴 기억 위에서 한다. 읽기 한 번에 kernel 비용이 2배라서 비용 개선이 먼저 필요하다.
- **잇는 쓰기.** 키는 k̂_t, 값은 여러 번 읽은 값의 값 공간 성분(S y)이다. 두 걸음 사슬을 한 걸음으로 줄여 쓴다.
- **n_h = 3**(논문에서 805M 이득이 가장 컸다), 그리고 `pw`의 키를 1번 또는 3번 거듭한 읽기로 바꾸기.

## 출처

- Siems 외, "DeltaProduct: Improving State-Tracking in Linear RNNs via Householder Products", arXiv 2502.10297. [본문] 방법 절의 식, 부록 C.3.1 학습 설정, 표 3·4·5·6, 비용과 길이 일반화 문단을 HTML에서 확인했다. 처리량 그림(그림 4, 14)의 숫자는 본문에 없다.
- fla(flash-linear-attention) 0.6.0, cs103 `/data/daehan/Square_Attention/.venv`. `fla/layers/gated_deltaproduct.py` 전체, `fla/ops/gated_delta_product/chunk.py`(forward, autograd forward, 공개 함수와 assert), `naive.py`를 읽었다. import는 하지 않았다.
- 노트북 `code/0.9/0.9_A token마다 여닫는 gate와 읽기 사이의 다리.ipynb`(v3)의 6·7·10·12·14번 칸.
- cs103 `results/res_server.jsonl`(0.6_F, 0.7_B, 0.7_P 기록), `results/probe_0.6_F.jsonl`, `probe_0.7_B.jsonl`, `probe_0.8_J.jsonl`, `logs/0.8/0.8_J_tok6e8/*.log`.
