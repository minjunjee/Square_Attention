---
type: design
version: "0.9"
status: ready
---
# 설계: MesaNet식 읽기

작성 2026-11-29 15:52 KST. 결과를 보기 전에 판정 기준까지 정한 설계 문서다. 후보 이름(예: 0.9_J)은 main이 정한다. 확인 정도는 **[본문]**(논문 본문에서 식과 숫자를 확인), **[코드]**(fla 소스에서 확인), **[우리 측정]**, **[어림]**(이 문서의 계산)으로 적는다.

## 요약

- **무엇.** 기존 층(Gated DeltaNet, GDN)의 읽기 o0 = S_t q_t는 그대로 둔다. 같은 q·k·v와 같은 gate(감쇠 γ, 쓰기 세기 β)로 두 상태를 더 쌓는다. 하나는 키×키 2차 모멘트 H_t이고, 다른 하나는 값×키 모멘트 G_t다. 읽을 때 (H_t + Λ) x = q_t를 켤레 기울기법(conjugate gradient, CG) 10번으로 풀고, m_t = G_t x를 출력에 더한다. o_t = o0_t + α_h · m_t / √D이고, α_h는 0에서 시작한다. 그래서 처음에는 GDN과 정확히 같다.
- **근거.** MesaNet(2506.05233)은 모든 층을 이 읽기로 바꿔 GDN보다 검증 perplexity가 낮았다. 145M·15B token에서 SlimPajama 17.12 → 17.02(−0.006 nats)였고, 1B·50B token에서 10.89 → 10.83(−0.006 nats)였다. 회상 과제 묶음은 400M에서 +3.3점, 1B에서 +2.3점이었다 [본문].
- **비용.** 100M 모델의 2·6번 층에 넣으면 학습 step이 GDN의 약 1.13배(범위 1.08~1.21)다. 1B에서 두 층이면 약 1.03배다 [어림]. 새 파라미터는 층마다 774개다.
- **실험.** 100M(12층), 행 `gdn`과 `mesa`, seed 3개, 3억 token(1,144 step), 실행마다 3시간 안. 판정은 최종 검증 손실의 짝 차이 d = mesa − gdn이다. 채택선은 −0.02 nats 이하이고, seed를 합친 95% 구간의 위 끝이 0보다 작고, seed 셋이 모두 음수여야 한다. 용량은 두 번 건너는 MQAR(쌍 64개)로 따로 확인한다.
- **솔직한 사전 기대.** 논문은 모든 층을 바꿔 −0.006 nats를 얻었다. 우리는 12층 가운데 두 층에 더하고, 어텐션 세 층이 이미 먼 기억을 맡는다. 그래서 `mesa` 행이 −0.02 채택선에 닿을 가능성은 낮다. 이 갈래에 여지가 있는지를 같은 실행에서 끝내기 위해, 판정 밖 보조 행 `mesa_all`(GDN 층 9개 모두, 비용 약 1.6배)을 함께 돌릴 것을 권한다.

## 1. 왜 이 읽기인가

지금 층(`plain`)의 여러 번 읽기는 y ← unit(y + S_t y)를 n번 되풀이한다. 0.8_J의 572 step에서 seed를 맞춘 `plain` − `gdn` 평균은 +0.004 nats였다(이득 없음). 이 되풀이는 (I + S_t)의 거듭제곱법이다. 어떤 목적 함수를 푸는 것이 아니고, 횟수를 늘리면 방향이 (I + S_t)의 가장 큰 고유벡터로 쏠려 질문 q의 정보가 씻겨 나간다. 읽은 것이 약하면 반대로 y가 거의 q로 남는다.

MesaNet식 읽기는 목적 함수가 분명하다. 지금까지 본 (키, 값) 짝을 감쇠 가중치로 가장 잘 맞추는 선형 사상을 정규화 최소제곱(능형 회귀)으로 구하고, 그 사상으로 q를 읽는다. CG의 j번째 값은 크릴로프 공간 span{q, Hq, …, H^{j−1}q} 안에서 가장 좋은 근사다. 한 걸음마다 H_t를 한 번 곱하므로 "여러 걸음 읽기"이지만, 걸음이 늘수록 q에 맞는 해 (H_t + Λ)^{-1} q_t로 수렴하고 q를 잊지 않는다. 하는 일은 저장된 키들 사이의 간섭을 지우는 것이다.

이 읽기는 사슬(a → b → c)을 따라가지 않는다. 한 번 읽기를 정확하게 만드는 장치다. 그래서 표현 용량(두 번 건너기)을 지키는지는 따로 확인해야 한다(8절).

GDN의 S_t와 무엇이 다른가. GDN의 델타 규칙은 같은 최소제곱 손실에 token마다 경사 한 걸음을 밟아 S_t를 고친다. 즉 S_t는 그 해의 온라인 근사다. Mesa의 G_t (H_t + Λ)^{-1}은 정확한 해다. 둘을 함께 쓰면 최근 쪽으로 기운 추정(델타 규칙)과 창 전체에서 최적인 추정(능형 회귀)을 섞게 된다. S_t 하나만으로는 이 해를 만들 수 없다. 델타 규칙이 이미 키 간섭을 일부 지운 상태라 거기에 다시 (H + Λ)^{-1}을 걸면 두 번 지우게 된다. 그래서 H_t와 G_t가 둘 다 필요하다.

## 2. MesaNet이 한 것

출처: von Oswald 외, "MesaNet: Sequence Modeling by Locally Optimal Test-Time Training", arXiv 2506.05233 [본문]. fla 0.6.0의 `fla/ops/mesa_net/` [코드].

| 항목 | 내용 |
|---|---|
| 층의 식 | Δe_t = G_t (H_t + Λ)^{-1} q_t, G_t = γ_t G_{t−1} + β_t v_t k_tᵀ, H_t = γ_t H_{t−1} + β_t k_t k_tᵀ (식 7–8) [본문] |
| gate | γ_t = σ(e_t W_γ + b_γ), β_t = σ(e_t W_β + b_β), head마다 숫자 하나. SlimPajama 학습에서는 γ_t ← γ_t·(1 − (1 − 0.9975)·β_t²)로 위를 막았고, 작은 모델의 탐색에서 perplexity가 나아졌다(부록 G.5) [본문] |
| 정규화 Λ | head마다 대각 K개, 시간에 무관, Λ = 0.25 + softplus(λ̃), 시작값 Λ = I. 아래 경계 0.25가 조건수를 묶는다고 본다(부록 G.5) [본문]. fla 층도 `lambda_lower_bound=0.25`, 시작 1.0 [코드] |
| q, k | 짧은 합성곱(창 4) 뒤 SiLU, q와 k만 L2 정규화. 안정화에 결정적이라고 적었다 [본문] |
| CG | 기본 30번 고정. 잔차 기준 ε = 1e-4로 멈추면 평균 약 9번으로 30번과 같은 성능. 10번이면 본문 결과에 충분하다(부록 G.7) [본문]. 걸음이 적으면 손실이 나빠지고 뒤쪽 token에서 더 나빠진다 [본문] |
| CG 구현 (fla 0.6.0) | 시작 x0 = 0, 전처리 없음, 고정 횟수를 kernel 한 번 안에서 돈다, 풀이 상태(x, r, p)는 32비트, token마다 따로 α·β, chunk 64. H_t p는 chunk 시작 상태 h_kk에 감쇠를 곱한 항과 chunk 안의 (p kᵀ ⊙ 감쇠·β) k 항의 합이다 [코드] |
| 역전파 (fla 0.6.0) | 상태를 다시 계산하고, q의 기울기 (H + Λ)^{-1} G_tᵀ dm을 같은 횟수의 CG로 다시 푼다(`chunk_mesa_cg_bwd`). 해가 수렴했다고 가정한 음함수 미분이다 [코드, 본문 부록 D·J] |
| 정밀도 | 논문은 CG 안의 행렬곱만 32비트, 나머지 bf16 [본문]. fla는 q, k를 fp16으로 바꿔 넣는다 [코드] |
| 상태 크기 | 층마다 n_a × n_a 행렬 하나가 더 붙는다. 모델 전체 메모리의 1% 미만 [본문] |
| 연산량 | GLA 류의 약 k배, (Gated) DeltaNet의 약 k − 1배 [본문]. 처리량은 H100에서 "경쟁력 있다", 특히 CG 10번 고정일 때. 본문에 숫자는 없다 [본문] |

결과 [본문]:

| 크기 · token | 지표 | GDN | Mesa | 차이 (nats) |
|---|---|---|---|---|
| 145M · 15B (표 10) | SlimPajama ppl | 17.12 | 17.02 | −0.0059 |
| 145M · 15B (표 10) | 6개 묶음 평균 ppl | 21.56 | 21.47 | −0.0042 |
| 145M · 15B (표 11, 문맥 4K) | 4개 묶음 평균 ppl | 19.41 | 19.25 | −0.0083 |
| 1B · 50B (표 2) | SlimPajama ppl | 10.89 | 10.83 | −0.0055 |
| 1B · 50B (표 2) | 6개 묶음 평균 ppl | 13.87 | 13.79 | −0.0058 |
| 400M · 50B (표 3) | 문맥 회상 묶음 정확도 | 35.96 | 39.30 | +3.3점 |
| 1B · 50B (표 3) | 문맥 회상 묶음 정확도 | 39.54 | 41.79 | +2.3점 |

모델은 Small 14블록·head 6·폭 768, Large 28블록·head 12·폭 1536이고, 키 크기는 모두 128이다. 데이터는 SlimPajama, GPT-2 토크나이저, 문맥 2048이다 [본문].

**뜻.** 손실에서 Mesa가 GDN을 앞선 폭은 0.004~0.008 nats다. 모든 층을 바꿨을 때의 값이다. 큰 차이는 회상 과제에서 난다.

같은 갈래의 다른 연구로 Gated KalmaNet(GKA, Peng 외, arXiv 2511.21016)이 있다. 같은 능형 회귀 읽기를 쓰되, 정규화를 λ_t = a·‖H_t‖_F로 두어 조건수를 (a + 1)/a 이하로 묶고, CG 대신 체비쇼프 반복을 쓴다. CG의 음함수 기울기는 정확한 풀이와 상대 차이가 1 정도로 벌어지는 반면 체비쇼프는 1e-6 안이라고 보고했다(그림 1) [본문 일부]. 2.8B·100B token에서 GDN 대비 평균 정확도 57.00 → 58.89, 회상 과제 FDA 8.26 → 12.89, SWDE 44.28 → 50.95다 [본문 일부]. fla 0.6.0에는 GKA kernel이 없다(이후 판의 `fla/ops/gka`) [코드]. 이 설계는 fla 0.6.0에 있는 MesaNet kernel을 쓰고, GKA의 지적은 9절의 위험과 수치 확인으로 받는다.

## 3. 우리 층에 넣는 식

head 하나, D = 128(키 차원 = 값 차원, expand_v = 1)로 적는다. q_t, k_t, v_t, a_t, b_t는 기존 층이 이미 만드는 값이다(각자의 투영, 짧은 합성곱 4, SiLU). q_t와 k_t는 L2 정규화한다(GDN kernel과 Mesa kernel 모두 안에서 한다).

1. **기존 층의 gate.** g_t = −exp(A_log)·softplus(a_t + dt_bias), γ_t = e^{g_t}, β_t = σ(b_t).
2. **기존 층의 읽기 (그대로).** S_t = γ_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ, o0_t = S_t q_t / √D.
3. **새 상태 둘.** 같은 γ, β를 쓴다. MesaNet의 위 경계만 새 상태에 건다.
   - γ̃_t = γ_t · (1 − 0.0025 β_t²), 로그로는 g̃_t = g_t + log(1 − 0.0025 β_t²)
   - H_t = γ̃_t H_{t−1} + β_t k_t k_tᵀ (D × D, 키×키)
   - G_t = γ̃_t G_{t−1} + β_t v_t k_tᵀ (D × D, 값×키)
   - 둘 다 t의 쓰기를 포함한 뒤 읽는다(GDN과 같다).
4. **정규화.** Λ_h = diag(0.25 + softplus(λ̃_h)), head마다 D개. λ̃의 시작값은 ln(e^{0.75} − 1) ≈ 0.1107이라 처음에 Λ = I다.
5. **읽기.** x_t ≈ (H_t + Λ)^{-1} q_t (CG 10번, x0 = 0), m_t = G_t x_t.
   - 뜻: m_t = W*_t q_t이고, W*_t = argmin_W Σ_{i≤t} ζ_{t,i} β_i ‖W k_i − v_i‖² + Σ_j Λ_jj ‖W e_j‖², ζ_{t,i} = Π_{j=i+1..t} γ̃_j다.
6. **출력.** o_t = o0_t + α_h · m_t / √D. α_h는 head마다 숫자 하나이고 0에서 시작한다. 그 뒤는 기존 층 그대로다(head마다 gate 붙은 RMSNorm, 출력 투영).
   - 1/√D는 o0의 배율(scale D^{-1/2})과 맞추려는 것이다. 그래서 α_h = 1이면 두 읽기가 같은 크기로 섞인다.
   - unit(·)을 쓰지 않는다. q가 어떤 키와도 맞지 않으면 m_t ≈ 0이 되어야 하는데, unit을 씌우면 길이 0 근처에서 기울기가 터진다(0.7_E에서 본 죽은 행 문제).

**처음에 GDN과 같다.** α_h = 0이면 o_t = o0_t이고, 비트 단위로 같다(bf16 → float32 → bf16은 손실이 없다). 새 파라미터 λ̃와 α는 `torch.full`과 `torch.zeros`로 만들어 난수를 쓰지 않는다. 그래서 같은 seed에서 나머지 모든 가중치의 시작값이 `gdn` 모델과 같다. 시작 step의 기울기도 α 하나를 빼면 `gdn`과 같다. α가 0에서 벗어나는 순간부터 Λ와 공유한 q·k·v·gate에 Mesa 쪽 기울기가 들어간다. α의 기울기는 Σ ⟨∂L/∂o, m/√D⟩로 처음부터 0이 아니다.

**새 파라미터.** 층마다 λ̃ H×D = 768개와 α H = 6개, 합 774개다. 두 층이면 1,548개(모델의 0.0013%)다. 둘 다 weight decay를 걸지 않는다.

**상태 메모리.** 추론 때 Mesa 층은 head마다 S 하나에 H, G 둘을 더 든다. 상태가 3배다. 100M에서 32비트로 층마다 sequence 하나당 0.38 MB에서 1.15 MB가 된다. 학습 때는 chunk 시작 상태 h_kk, h_kv([B, H, T/64, D, D], 32비트)를 순전파에서 잠깐 만들고 역전파에서 다시 계산한다. micro-batch 8, 문맥 1,024에서 층마다 약 100 MB이고, 역전파에 남기는 해 x([B, T, H, D], 32비트)는 약 25 MB다 [어림]. 실행 하나의 학습 최대(약 11 GiB, 평가 batch 8)에 견주면 작지만, OOM 규칙대로 띄우기 전에 측정 모드로 잰다.

## 4. CG 단계 수와 정규화

- **학습·시험 모두 k = 10.** MesaNet이 처리량과 성능을 함께 본 값이고, 10번이면 충분하다고 적었다. 30번(논문 기본)은 두 층만 넣어도 약 1.32배라 비용 한도를 넘는다(6절).
- **x0 = 0, 전처리 없음, 32비트 풀이 상태.** fla 0.6.0 kernel이 이렇게 한다. 논문의 순환 알고리즘은 x0 = q / diag(H_{t−1} + Λ)로 시작하지만 chunk kernel은 0에서 시작한다.
- **Λ ≥ 0.25, 시작 Λ = I.** MesaNet 그대로다. H_t의 큰 고유값은 같은 키가 되풀이될 때 커진다. 위 경계 0.9975가 기억 창을 약 400/β² token으로 묶고, 아래 경계 0.25가 조건수를 묶는다.
- **gate를 따로 두지 않는다.** 새 상태는 기존 층의 γ와 β를 그대로 쓴다. 투영이나 gate를 새로 만들지 않으므로 파라미터 수와 시작값의 공정성이 그대로다.
- **역전파.** fla kernel의 음함수 미분(CG를 같은 횟수 한 번 더)을 그대로 쓴다. 해가 덜 수렴했을 때 기울기가 틀릴 수 있다는 GKA의 지적이 있으므로, 띄우기 전에 실제 활성값에서 수치를 확인한다(5.3의 (f)).

## 5. 구현 (빌더용, 약 30분)

### 5.1 어디서 출발하나

`code/0.9/0.9_A token마다 여닫는 gate와 읽기 사이의 다리.ipynb` v3(sha 7adab13e)를 복사한다. 0.9_D, 0.9_G, 0.9_H가 이미 이 판에서 출발했다(평가 batch 8, 최신 런처와 메모리 규칙). 0.9_A의 스위치(`--tok_gate`, `--hop_bridge`, `--hop_qout`)는 모두 끈 채 둔다. 바꾸는 칸은 다음과 같다.

| 칸 | 바꿀 것 |
|---|---|
| 0 | 설명, 행, 판정(이 문서 7절을 옮긴다) |
| 2 | `VERSION`, `NOTEBOOK` |
| 6 (fla) | `chunk_mesa_net` import, `mesa_gates`, `naive_mesa`, `mesa_op`, 자체 점검 (11) |
| 7 (모델) | `GDNMix`의 `mesa_cg` 인자·파라미터·`mesa_read`·forward 한 줄, `LM`의 `mesa_layers`, `build_model`, `set_mesa_cg`, `LAYOUT_CHAR`에 `"mesa": "M"` |
| 10 (학습) | 인자 `--mesa_layers`, `--mesa_cg`; 시작값 공정성 검사의 `ref_over`; `DESIGN_KEYS`에 둘을 더함; `--mesa_layers`가 있으면 자체 점검 (11) |
| 12 (실험) | `TRAIN_TOKENS` 기본 3e8, `EVAL_EVERY` 143, 행 `gdn`·`mesa`·`mesa_all`, `DESIGN`에 `mesa_layers=""`, `mesa_cg=0` |
| 14 (결과) | 판정 d = `mesa` − `gdn`(이 노트북의 `gdn` 행이 기준), 보고 항목 |

### 5.2 코드 줄기

칸 6에 더한다:

```python
try:                                                             # --mesa_layers only: the MesaNet read (2506.05233), fla 0.6.0
    from fla.ops.mesa_net import chunk_mesa_net
    HAVE_MESA, MESA_ERROR = True, ""
except Exception as e:
    HAVE_MESA, MESA_ERROR = False, repr(e)

MESA_GAMMA_BOUND = 0.9975     # 2506.05233 App. G.5: gamma <- gamma * (1 - (1 - b) beta^2), on the Mesa states only
MESA_LAM_MIN = 0.25           # 2506.05233 App. G.5; fla.layers.MesaNet lambda_lower_bound


def mesa_gates(a, b, A_log, dt_bias):
    """The gdn layer's own log-decay and write strength (as naive_gdn), with MesaNet's bound on the decay. [B, T, H] float32."""
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())
    return (g + torch.log1p(-(1.0 - MESA_GAMMA_BOUND) * beta ** 2)).contiguous(), beta.contiguous()


def naive_mesa(q, k, v, g, beta, lamb, n_cg=None):
    """float32 reference, loop over time: H_t = e^g H_{t-1} + beta k k^T, G_t = e^g G_{t-1} + beta k v^T (stored K x V),
    x = (H_t + diag(lamb))^-1 q_t exactly (n_cg None) or by n_cg CG steps from x0 = 0 (as the fla kernel); m_t = x^T G_t."""
    q, k, v = F.normalize(q.float(), dim=-1, eps=1e-6), F.normalize(k.float(), dim=-1, eps=1e-6), v.float()
    B, T, H, K = k.shape
    hkk, hkv = q.new_zeros(B, H, K, K), q.new_zeros(B, H, K, v.shape[-1])
    L = torch.diag_embed(lamb.float())[None]
    out = []
    for t in range(T):
        d = g[:, t].exp()[..., None, None]
        kb = beta[:, t, :, None] * k[:, t]
        hkk = hkk * d + kb[..., :, None] * k[:, t][..., None, :]
        hkv = hkv * d + kb[..., :, None] * v[:, t][..., None, :]
        A, b_ = hkk + L, q[:, t]
        if n_cg is None:
            x = torch.linalg.solve(A, b_[..., None])[..., 0]
        else:
            x, r = torch.zeros_like(b_), b_
            p, rr = r, (r * r).sum(-1, keepdim=True)
            for _ in range(n_cg):
                Ap = torch.einsum("bhij,bhj->bhi", A, p)
                al = rr / ((p * Ap).sum(-1, keepdim=True) + 1e-5)
                x, r = x + al * p, r - al * Ap
                rr2 = (r * r).sum(-1, keepdim=True)
                p, rr = r + rr2 / (rr + 1e-5) * p, rr2
        out.append(torch.einsum("bhk,bhkv->bhv", x, hkv))
    return torch.stack(out, dim=1)


def mesa_op(q, k, v, g, beta, lamb, n_cg):
    """m_t = G_t (H_t + diag(lamb))^-1 q_t at every position (q, k normalised inside). fla kernel on CUDA."""
    if HAVE_MESA and q.is_cuda:
        o, _, _ = chunk_mesa_net(q=q, k=k, v=v, g=g, beta=beta, lamb=lamb, max_CG_iteration=int(n_cg),
                                 use_qk_l2norm_in_kernel=True)
        return o
    return naive_mesa(q, k, v, g, beta, lamb, n_cg)
```

칸 7의 `GDNMix`에 더한다(`__init__`의 인자 `mesa_cg=0`, 끝에 아래 블록):

```python
        self.mesa_cg, self.mesa_n = int(mesa_cg), None           # Mesa read: CG steps (0 = off); mesa_n: test-time override
        if self.mesa_cg:
            assert not tie_kv and not sq_heads, "the Mesa read uses the gdn layer's own q, k, v (--tie_kv 0, no --square_heads)"
            # no RNG use: every other initial weight stays equal to the gdn model's of the same seed
            self.mesa_lam = nn.Parameter(torch.full((n_heads, head_dim), math.log(math.expm1(1.0 - MESA_LAM_MIN))))  # Lambda = 1
            self.mesa_gain = nn.Parameter(torch.zeros(n_heads))  # alpha_h = 0: the layer is the gdn layer at the start
            self.mesa_lam._no_weight_decay = self.mesa_gain._no_weight_decay = True

    def mesa_read(self, q, k, v, a, b):
        g, beta = mesa_gates(a, b, self.A_log, self.dt_bias)
        lamb = MESA_LAM_MIN + F.softplus(self.mesa_lam.float())  # [H, D], >= 0.25
        n = self.mesa_cg if self.mesa_n is None else int(self.mesa_n)
        return mesa_op(q, k, v, g, beta, lamb, n).float()        # [B, T, H, D]
```

`forward`에서 `o_norm` 바로 앞에 한 블록(`if self.gated:` 블록 뒤, 그대로 둔다):

```python
        if self.mesa_cg:                                         # o = o0 (+ hop branch) + alpha_h * G (H + Lambda)^-1 q / sqrt(D)
            m = self.mesa_read(q, k, v, a, b)
            o = (o.float() + self.mesa_gain.float()[None, None, :, None] * m * self.D ** -0.5).to(o.dtype)
```

`forward_heads`(head 일부만 Square)에는 넣지 않고 `__init__`의 assert로 막는다. `LM`에는 `mesa_layers=(), mesa_cg=0`을 받아 `make()`의 GDN 가지에서 `mesa_cg=mesa_cg if i in mesa_layers else 0`을 넘긴다. layout 글자는 Mesa만 있는 층을 `M`으로 한다. `build_model`은 `mesa = square_layers(args.mesa_layers, layers, args.attn_every) if args.mesa_layers else []`(GDN 층만 허락, `all` 지원)를 만들어 gdn·square의 `LM(...)` 호출에 넘기고, transformer 계열과 `--extra_attn`·`--gdp_layers`와 겹치면 멈춘다. 시험 때 CG 횟수를 바꾸는 `set_mesa_cg(model, n=None)`은 모든 Mesa 층의 `mesa_n`을 바꾼다.

칸 10: `--mesa_layers`(기본 "")와 `--mesa_cg`(기본 10)를 더한다. 시작값 공정성 검사의 `ref_over`에 `"mesa_layers": ""`를 넣는다. gdn 변형이면 `{"extra_attn": "", "gdp_layers": "", "mesa_layers": ""}`이고, `--mesa_layers`가 있을 때도 검사를 켠다. 검사는 두 모델에 모두 있는 이름만 비교하므로 `mesa_lam`, `mesa_gain`은 빠지고 나머지 전부가 같아야 통과한다. `model.replaced`는 비어 있다.

### 5.3 자체 점검 (11) — `--mesa_layers`가 있는 실행만, GPU에서

1. **서명.** `chunk_mesa_net`에 q, k, v, g, beta, lamb, max_CG_iteration, use_qk_l2norm_in_kernel이 있다. 없거나 import가 안 되면 그 실행은 이유를 적고 시작하지 않는다.
2. **값.** B 2, T 150(64의 배수가 아님), H 2, D 128, 무작위 q·k·v·a·b. A_log, dt_bias는 점검 (2)와 같다. `mesa_gates`, Λ = 1로 다음을 확인한다.
   - kernel(CG 60번)과 `naive_mesa` 정확 풀이의 상대 최대 오차가 3e-2 이하다(kernel 안에서 q, k가 fp16).
   - kernel(CG 10번)과 `naive_mesa`(CG 10번)의 오차도 3e-2 이하다. 이것으로 시작점 0과 횟수의 규약이 같음을 확인한다.
3. **기울기.** 고정 무작위 가중치 w로 ⟨m, w⟩를 역전파한다. kernel(CG 60번)과 정확 풀이(autograd가 `linalg.solve`를 지남)의 q, k, v, a, b, λ̃ 기울기가 각각 cosine 0.99 이상이고 크기 비가 1 ± 0.05다.
4. **처음 = 기존 층.** `GDNMix(hid, H, 128, mesa_cg=10)`과 `GDNMix(hid, H, 128)`에 같은 가중치를 넣는다(`strict=False`, 빠진 이름은 `mesa_*`뿐이어야 한다). α = 0이면 32비트와 bf16 autocast 모두에서 출력이 같다(상대 1e-6 이하). α = 1이면 출력이 바뀐다. α = 0.5에서 역전파하면 모든 파라미터(`mesa_lam`, `mesa_gain` 포함)가 유한하고 0이 아닌 기울기를 받는다.
5. **인과성.** 마지막 token의 입력을 바꾸면 그 앞 자리의 출력은 바뀌지 않는다(상대 1e-4 이하).
6. **실제 활성값에서의 수치 (측정 모드에서 한 번, 결과 전에 정한 규칙).** seed 0의 `mesa` 모델(시작값)에 실제 학습 글 한 개(T 1,024)를 넣고, 2·6번 층의 q·k·v·a·b를 hook으로 잡는다. CG 10번 kernel과 정확 풀이(`naive_mesa`, B 1)를 견준다. m의 상대 오차가 0.05 이하이고 q·k·v 기울기 cosine이 0.95 이상이면 k = 10으로 학습한다. 아니면 k = 20으로 올리고 비용을 다시 잰다. 이것은 수치 정확도로 정하는 것이고 손실을 보고 고르는 것이 아니다.

### 5.4 kernel을 쓸 수 없을 때의 대안

fla의 Mesa kernel이 이 카드(RTX PRO 6000 Blackwell)에서 컴파일되지 않거나 (2)·(3)을 통과하지 못하면 v2로 간다. CG를 PyTorch로 펼치고, H_t p_t는 `chunk_simple_gla`로 계산한다. `chunk_simple_gla(q=p, k=k̂, v=β·k̂, g=g̃, scale=1)`의 출력이 Σ_i ζ_{t,i} β_i k̂_i (k̂_iᵀ p_t) = H_t p_t이고, 마지막 읽기는 v = β·v로 같은 호출을 한 번 더 한다. 기울기는 autograd가 펼친 걸음을 그대로 지나므로 정확하다. 대신 걸음마다 상태를 다시 만들어 비싸므로 k = 4로 둔다(비용은 fused kernel의 k = 10과 비슷하다 [어림]). `chunk_simple_gla`의 서명은 자체 점검에서 확인한다. 위의 시간 루프(`naive_mesa`)는 점검용이고 학습에는 너무 느리다.

## 6. 비용 어림

**기준 단위 u.** 0.6 사전 측정(2026-11-28, cs103 GPU 7 단독, 문맥 1,024 × micro-batch 8) [우리 측정]:
- 기존 층 모델: 138.6k tok/s
- 반복 없는 같은 코드 층 두 층: 115.6k tok/s
- 같은 층에 기존 층 kernel을 7번 더 부르는 반복 읽기 두 층(14번 더): 93.6k tok/s

kernel 한 번(순전파와 역전파, head 6개, 한 층)이 더하는 시간은 (1/93.6k − 1/115.6k) / 14 = 0.145 μs/token이다. 이것은 기존 층 모델 step의 2.0%이고, 이를 u라 부른다.

**Mesa 층 하나의 비용.** token·head당 연산 수로 어림한다 [어림].
- 기존 층 chunk kernel(WY 표현, 순전파와 역전파): 약 0.56 MFLOP
- Mesa의 고정 몫(두 상태, 출력, 역전파의 재계산과 기울기): 약 0.53 MFLOP
- CG 한 걸음(순전파 0.064 + 역전파 0.064): 약 0.13 MFLOP

그래서 Mesa 층 하나는 (1.0 + 0.23·k)u다. kernel 효율이 다를 수 있어 범위를 0.6~1.6배로 둔다.

| 모델 | Mesa 층 | k | 늘어난 시간 | 학습 step ÷ gdn |
|---|---|---|---|---|
| 100M (12층, head 6) | 2·6번 | 10 | 6.6u = 13% | **1.13** (1.08~1.21) |
| 100M | 2·6번 | 20 | 11.2u = 22% | 1.22 (1.13~1.36) |
| 100M | 2·6번 | 30 | 15.8u = 32% | 1.32 |
| 100M | GDN 9층 모두 | 10 | 29.7u = 59% | 1.59 (1.36~1.95) |
| 1B (24층, 폭 1,792, head 14, GDN 18 + 어텐션 6, 문맥 4,096) | 두 층 | 10 | 6.6u′ | **1.03** (1.02~1.10) |
| 1B | 어텐션 앞 여섯 층 | 10 | 19.8u′ | 1.10 (1.05~1.29) |
| 1B | GDN 18층 모두 | 10 | 59.4u′ | 1.30 (1.14~1.86) |

1B의 u′는 약 0.5%(0.4~0.9%)로 본다. head가 14/6배이고, token당 학습 연산이 약 10배(6.9 GFLOP 대 0.69 GFLOP)이기 때문이다. 큰 행렬곱의 효율이 오르면 u′는 커진다.

**생성 token당.** Mesa 층은 token마다 두 상태 갱신(2D²), CG 행렬-벡터 곱 k번(kD²), 읽기(D²)를 한다. k = 10이면 기존 층 한 층의 약 3배다. 12층 가운데 두 층에만 붙는다.

이 표는 판정용이 아니다. 판정에 쓰는 비용은 0.9_D와 같은 방법으로 잰다(카드 한 장을 측정 프로세스가 혼자 쥔 채 문맥 4,096 × micro-batch 8, 모델 전체 학습 한 step, gdn을 처음과 끝에). 행은 `gdn`, `mesa`(k 10), 보고용 `mesa`(k 20), `mesa_all`이다.

## 7. 미리 정한 실험: 언어 모델 (2026-11-29, 결과를 보기 전에 정함)

**질문.** 기존 층의 두 자리(2·6번)에 MesaNet식 읽기를 더한 층이, 같은 데이터·같은 token·같은 seed에서 기존 층보다 검증 손실이 확실히 낮은가.

**모델.** 12층, 은닉 768, head 6개 × 128, SwiGLU 2048, 어휘 32,000, 입력·출력 임베딩 공유. 0부터 세어 3·7·11번 층은 어텐션(문맥 전체)이고 나머지 9개는 GDN이다(0.8_J·0.9_A와 같다).

**행.**

| 행 | 플래그(0.9_A v3의 FLAGS 위에) | 묶음 | seed | 쓰임 |
|---|---|---|---|---|
| `gdn` | `--variant gdn` | 1 | 0, 1, 2 | 기준 |
| `mesa` | `--variant gdn --mesa_layers 2,6 --mesa_cg 10` | 2 | 0, 1, 2 | **판정 행** |
| `mesa_all` | `--variant gdn --mesa_layers 0,1,2,4,5,6,8,9,10 --mesa_cg 10` | 3 | 0, 1, 2 | 판정 밖 보조. 이 갈래의 위쪽 끝. 자리가 있으면 함께 띄운다 |

`gdn` 행도 이 노트북에서 다시 학습한다. 학습률 일정(warmup 2% 뒤 cosine으로 10%까지)이 전체 step 수에 묶여 있어, 6억 token으로 학습한 0.8_J의 `gdn`은 기준이 될 수 없다.

**데이터와 학습.** 0.9_A v3와 같다.
- FineWeb-Edu `sample/10BT`, 앞 400만 token은 검증용으로 학습에서 뺀다.
- 1,024 token × 256 글 = 262,144 token/step, 학습 token 3e8 → **1,144 step**.
- 최고 학습률 0.003, AdamW(0.9, 0.95, weight decay 0.1), 기울기 자르기 1.0, bf16.
- 사슬 글 섞기 5%(모든 행), 학습 중 검증 143 step마다(8번), 평가 batch 8.
- 모든 행이 같은 글 조각을 같은 순서로 본다.

**시간.** 카드를 혼자 쓰면 gdn 약 36분, mesa 약 41분이다(138.6k tok/s 기준) [어림]. 실제로는 카드마다 여러 실행이 함께 돈다(카드 한 장 합 약 11만 tok/s [우리 측정]). 카드 한 장에 학습 실행이 셋까지면 실행 하나가 약 3.7만 tok/s를 받아 학습 2.3~2.5시간, 학습 뒤 평가까지 2.8시간 안이다. 넷 이상이 한 카드에 몰리면 3시간을 넘으므로 배치를 그렇게 짠다.

**메모리.** 측정 모드(`NB_MODE=probe`)로 세 모델의 최대 예약 메모리를 먼저 잰다. 상한은 측정 최대 × 1.1이다. 기대값은 gdn과 거의 같고(+0.3 GiB 안) [어림], 5.3의 (f) 수치 확인도 이 모드에서 한다.

**주 지표.** 학습을 마친 마지막 가중치(best checkpoint로 고르지 않음)의 최종 검증 손실이다. 학습에 쓰지 않은 검증 조각(1,025 token씩 약 3,900개, 앞 400만 token) 전체의 평균이다. 행이나 설정을 고르는 데 검증을 쓰지 않으므로 이 조각은 시험 데이터 구실을 한다.

**판정.** d_s = 같은 seed s, 같은 조각끼리 (`mesa` − `gdn`) 손실의 평균(nats)이다. seed마다의 구간은 조각을 2,000번 다시 뽑아 구한다. seed를 합친 구간은 seed를 다시 뽑고 그 안에서 조각을 다시 뽑기를 2,000번 해서 구한다(0.8_J와 같은 방법).
- **채택**: d̄ ≤ −0.02, 합친 95% 구간의 위 끝 < 0, d_0, d_1, d_2 모두 < 0, 그리고 잰 비용 ≤ 1.2배.
- **일부 채택**: 채택은 아니지만 d̄ < 0이고 합친 95% 구간의 위 끝 < 0이고, 잰 비용 ≤ 1.2배.
- **기각**: 그 밖. 손실 조건을 채워도 잰 비용이 1.2배를 넘으면 "비용 초과"로 적고 채택하지 않는다.
- 판정 행의 실행 6개가 모두 끝나기 전에는 판정하지 않는다.

**보고만 하는 것.**
1. `mesa_all` − `gdn`(같은 방법)
2. 학습 중 143 step마다의 d
3. 자리별 손실: 다음 token이 앞서 나온 두 token 짝을 잇는 자리, 두 번 건너는 자리
4. 층·head별 α_h의 학습 곡선. 0 근처에 머물면 가지를 쓰지 않은 것이다
5. 시험 때 CG 30번(`set_mesa_cg(model, 30)`)으로 다시 잰 검증 손실
6. 검증 조각 뒤쪽 절반(학습 중 검증에 쓰지 않은 200만~400만 token)만의 d
7. 학습 뒤 MQAR 정답률

**사전 기대 (결과 전에 적음).** MesaNet은 모든 층을 바꿔 GDN보다 0.004~0.008 nats 낮았다. 이 실험의 `mesa`는 9개 GDN 층 가운데 둘에만 더하고, 어텐션 세 층이 문맥 전체를 본다. 그래서 d̄는 −0.001~−0.005 근처로 예상하고, 채택 가능성은 낮다. seed 셋으로는 0.005보다 작은 차이를 가르기 어렵다.

**접는 규칙 (결과 전에 정함).** `mesa_all`의 d̄가 −0.01보다 크거나 합친 구간의 위 끝이 0 이상이면, 이 규모에서 능형 회귀 읽기를 언어 모델 손실의 수단으로 쓰는 것을 접는다. 그 경우 이 읽기는 회상 벤치마크(0.9_B식 정답 bits per byte)에서만 본다. MesaNet의 큰 차이도 거기서 났다.

**결과에 따라 다음.**
- 채택: `mesa`(2·6번, k 10)를 1B 계획의 우리 층 후보로 넘긴다. 1B 두 층 비용은 약 1.03배다.
- 일부 채택: 0.9의 가장 나은 행과 합친 후보를 다음 기간에 넣는다. 회상 벤치마크 bpb로 확인한다.
- 기각이고 `mesa_all`도 접는 규칙에 걸림: 접는다.
- 기각이지만 `mesa_all`이 −0.01 아래: 층 수를 늘리는 대신 비용을 줄이는 쪽(head 절반, 어텐션 앞 층만, k 4 + GKA식 정규화)을 다음 기간 후보로 둔다.

## 8. 용량 확인: 두 번 건너는 MQAR (결과를 보기 전에 정함)

이 읽기는 사슬을 따라가지 않으므로 용량을 지키는지 따로 본다. 과제와 학습 설정은 0.8_K와 글자 그대로 같다. 노트북은 `code/0.8/0.8_K 기존 층에 여러 번 읽기만 더한 층의 표현 용량.ipynb`를 복사하고, 5.2의 Mesa 코드를 그 모델 칸에 옮긴다.

**과제와 학습 설정.**
- 2층, hidden 256, head 4개 × 64, 어텐션 없음, 12,000 step.
- 쌍 개수 교육과정: 8에서 시작해 검사 0.8 이상이면 두 배, 64까지.
- 질문의 절반은 두 번 건너기.
- 학습률 1e-3·3e-3 × seed 0·1·2.
- 시험은 학습에 쓰지 않은 고정 난수로 만든 처음 보는 배정.

**행.**

| 행 | 플래그 | 쓰임 |
|---|---|---|
| `mesa` | `--variant gdn --mesa_layers all --mesa_cg 10` | 판정 행. 두 층 모두에 Mesa 읽기 |
| `plain_mesa` | 0.8_K의 `plain` 플래그 + `--mesa_layers all --mesa_cg 10` | 보조. 여러 번 읽기와 Mesa 읽기를 함께. 언어 모델에서 `mesa`가 이기고 용량이 모자랄 때의 다음 층 |
| `gdn` | 0.7_P 2부의 실행 기록 | 기준 |

head 차원 64는 fla Mesa kernel이 받는다(블록 크기가 64로 잡힌다) [코드]. 자체 점검 (11)을 D 64로도 한 번 돌린다.

**판정 (0.8_K와 같은 규칙).** 실행마다 학습률은 검증으로 고르고, CG 횟수는 10으로 고정한다. 다음 셋을 모두 채우면 "용량 유지"다.
1. 처음 보는 배정 쌍 64개의 두 번 건너기 정답률 seed 평균이 90% 이상이다.
2. `gdn`(84.8%)과 같은 seed끼리 짝지은 차이의 95% 구간 아래 끝이 0보다 크다.
3. 한 번 건너기가 `gdn`보다 3점 넘게 낮지 않다.

쌍 128개 결과와 `plain`(97.7%) 대비 차이는 보고만 한다. 언어 모델에서 채택이어도 용량이 유지되지 않으면, 우리 층 후보는 `plain_mesa`의 언어 모델 실험으로 넘어간다(비용을 다시 잰 뒤).

## 9. 위험과 한계

1. **kernel.** fla 0.6.0의 Mesa kernel을 이 repo의 카드에서 돌린 적이 없다. 자체 점검 (11)이 컴파일, 값, 기울기를 잡는다. 실패하면 5.4의 v2로 간다.
2. **덜 수렴한 CG의 기울기.** fla의 역전파는 해가 수렴했다고 가정한다. GKA는 CG의 음함수 기울기가 정확한 풀이와 크게 어긋날 수 있다고 보고했다. 5.3의 (f)가 실제 활성값에서 이를 재고 k를 정한다. 학습이 진행되며 조건수가 나빠질 수 있으므로, 원하면 평가 때마다 Mesa 층 하나의 CG 잔차 ‖(H + Λ)x − q‖ / ‖q‖를 글 하나로 재서 보고한다.
3. **정밀도.** kernel 안에서 q, k가 fp16이다. 정규화된 값이라 범위 문제는 없지만, 점검의 허용 오차를 3e-2로 둔 까닭이다.
4. **효과 크기.** 문헌상 손실 이득이 작다(2절). seed 셋으로는 0.005 미만을 가르지 못한다. `mesa_all`과 접는 규칙이 이 위험을 짧게 끝낸다.
5. **어텐션이 기억을 대신함.** 문맥 전체 어텐션 세 층이 있으면 순환 층의 기억 개선이 가려진다. 짧은 창 어텐션 구조(창 128)에서 같은 비교를 하면 차이가 커질 수 있다. 이 문서의 범위 밖이다.
6. **3억 token.** 0.7_B에서 1억 5천만 token의 이득이 4억 5천만 token 무렵 뒤집힌 적이 있다. 3억 token은 그 사이다. 학습 중 d 곡선으로 기울기를 보고한다.
7. **비용 어림의 불확실성.** 6절 표는 연산 수에서 낸 값이다. 판정은 잰 값으로만 한다.

## 10. 출처

- von Oswald, Scherrer, Kobayashi, Versari, Yang 외, "MesaNet: Sequence Modeling by Locally Optimal Test-Time Training", arXiv 2506.05233. **[본문]** 식 7–8, 알고리즘 1, 부록 C·D·E·G.5·G.6·G.7·J, 표 2·3·10·11. https://arxiv.org/abs/2506.05233
- flash-linear-attention v0.6.0(2026-10-23 배포). `fla/ops/mesa_net/chunk.py`(`chunk_mesa_net` 서명, assert, 역전파 순서), `chunk_cg_solver_fwd.py`(x0 = 0, 고정 횟수, 32비트 풀이 상태), `naive.py`(기준 구현), `fla/layers/mesa_net.py`(Λ 시작 1.0, 아래 경계 0.25). **[코드]** https://github.com/fla-org/flash-linear-attention
- Peng, Chattopadhyay, Zancato, Nunez, Xia, Soatto, "Gated KalmaNet: A Fading Memory Layer Through Test-Time Ridge Regression", arXiv 2511.21016 v2. **[본문 일부]** 식, 그림 1 설명, 표 2. https://arxiv.org/abs/2511.21016
- 우리 측정
  - 0.6 사전 측정: `notes/research_log.csv` 2026-11-28 18:30 줄(tok/s)
  - 카드 한 장 합 처리량: 같은 파일 2026-11-29 14:26 줄
  - 0.8_J의 572 step 차이: 사용자 전달
  - 0.8_K의 용량 숫자: 0.8_K 노트
  - 모델 코드: `code/0.8/0.8_J 기존 층에 여러 번 읽기만 더한 언어 모델.ipynb` 7번 칸(`GDNMix`, `hop_read`)과 6번 칸(`gdn_op`, `naive_gdn`), 정적으로만 읽음
