# MLML 서버 상태와 인수인계

작성: 2026-11-29 22:36 KST (Claude, MLML 준비·운영 담당). 이 문서만 읽고 이어서 할 수 있게 썼다. 규칙의 원본은 `../../../CREDENTIAL/CANREAD/MLML.md`이고, 그 위에 서버의 지침(`/etc/slurm/templates/gpu-agent-guide.md`, `/etc/slurm/skills/mlml-slurm/SKILL.md`, `references/troubleshooting.md`)이 있다. 둘이 다르면 서버의 지침을 따른다. 세 서버의 지침 파일은 md5가 같다.

## 1. 서버와 접속

| 서버 | 주소 | GPU (CUDA가 보는 크기) | CPU / RAM | Slurm partition·node |
|---|---|---|---|---|
| bengio | 143.248.135.34 | RTX A6000 × 8 (47.40 GiB = 50,899,386,368 bytes) | 112 thread / 975 GB | `bengio` |
| lecun | 143.248.135.50 | RTX 3090 × 8 (23.56 GiB = 25,298,141,184 bytes) | 112 / 503 GB | `lecun` |
| hinton | 143.248.135.29 | RTX 3090 × 8 (23.56 GiB) | 256 / 503 GB | `hinton` |

- 접속은 `scripts/mlml.sh <서버> …`로만 한다. 비밀번호는 `sshpass -f ../CREDENTIAL/DONOTREAD/MLML_<서버>`로만 넘긴다. 그 파일은 열람·출력·전송하지 않는다.
- 서버마다 Slurm 클러스터가 따로다. `squeue`는 그 서버만 보이고, 모든 서버의 내 job은 `sq-all -u daehan`으로 본다. mlml.sh가 이것을 쓴다.
- 드라이버는 세 서버 모두 595.71.05라 torch cu130을 쓴다. Slurm 설정: cgroup.conf `ConstrainDevices=yes`, `ConstrainCores=yes`, **`ConstrainRAMSpace=no`**(즉 `--mem`은 강제되지 않는다). gres는 `/dev/nvidia[0-7]`. prolog가 job GPU의 ACL을 열고, epilog는 job이 끝난 뒤 그 GPU를 쥔 프로세스를 강제 종료한다. accounting DB가 없다.
- job 안에서 Slurm이 주는 값은 `CUDA_VISIBLE_DEVICES=0`이다(물리 번호가 아니다: lecun에서 SLURM_JOB_GPUS=4인데도 0). job 안의 nvidia-smi는 job GPU 1장만 보이고 UUID가 torch와 같다(점검 job bengio 3284, lecun 2625). 할당기 밖 GPU 메모리는 CUDA 초기화 뒤 약 0.3 GiB, fla 커널을 불러온 뒤 약 1.15 GiB이다. 그래서 노트북의 `GPU_GB_PER_RUN = 2`(실행 하나당 cap 밖 메모리)를 그대로 둔다.

## 2. 하드 룰과 mlml.sh가 지키는 방법

| 규칙 | mlml.sh의 강제 |
|---|---|
| GPU는 Slurm batch job으로만, 그 서버에서 제출. `srun --pty`, `salloc` 금지. SSH 셸에서 GPU 코드 금지. | GPU는 `nb`, `job`, `gpucheck`(sbatch)로만 쓴다. `run`/`cpu`/`prep`/`setup`은 `CUDA_VISIBLE_DEVICES=`(빈 값)으로 돌고, 명령에 CUDA_VISIBLE_DEVICES, SLURM_CONF, docker, srun, sbatch, salloc, `--pty`, nvidia-smi, 노트북 `--train`(prep의 `--prep_only 1`만 예외)이 있으면 거부한다. |
| job 안에서 CUDA_VISIBLE_DEVICES를 바꾸지 않는다. | 배치 스크립트는 그 값을 읽기만 한다. 노트북 lab 경로도 바꾸지 않고 물려준다(`lab_child_env`가 assert로 확인). |
| 세 서버 합쳐 내 GPU 4장 이하(toy-neo 포함). | `pre_submit`: `sq-all -u daehan`으로 모든 클러스터를 센다. 응답 없는 클러스터가 있거나 오류면 제출하지 않고, job array가 있어도 제출하지 않는다. 지금 수 + 새 수 ≤ 4일 때만 낸다. `post_check`: 제출 1분 뒤 다시 세어 4를 넘거나 읽지 못하면 새 job을 곧바로 `scancel`하고 멈춘다. |
| squeue는 1분에 한 번 이하. | 모든 squeue/sq-all 호출은 `sq_wait`를 거친다(stamp `../.mlml_squeue_stamp`, 60 s). `run`에서 squeue/sq-all을 직접 부르는 것은 막혀 있다(`status`를 쓴다). 대시보드 수집기도 `status`를 2분마다 부르며 같은 stamp를 쓴다. |
| `-t`는 반드시 준다(예상의 약 1.5배, infinite 금지). | `--time`은 필수이고 기본값이 없다. `[D-]HH:MM:SS`만 받는다. |
| `--mem`을 실측에 여유를 두고 적는다. OOM 금지(시스템, GPU 모두). | `--mem` 필수(GPU당 2G~64G). sacct가 없으므로 job마다 `[mem]` 줄을 30초마다 로그에 쓴다(job 프로세스 RSS 합, job cgroup `memory.peak`, job GPU 사용량, 가장 큰 GPU 프로세스). 끝날 때 최대값 줄도 남긴다. `mem <jobid>`로 본다. |
| 한 GPU에 여러 실행이면 (가장 큰 실행 × 개수) ≤ 카드의 80%. | `NB_GPU_LIMIT_GB`를 기본으로 넘긴다: A6000 37.9, 3090 18.8. 더 높은 값은 거부하고, NB_GPU_BUDGET_GB도 거부한다. 노트북 lab 경로는 `min(80% × CUDA total, NB_GPU_LIMIT_GB)`를 쓰고, 실행을 띄울 때마다 `(max cap + 2) × 실행 수 ≤ 한도`를 본다. |
| job 하나 = GPU 하나. | `--gpus 1`만 받는다. `-c`는 기본 8, GPU당 최대 12. |
| scontrol(어떤 형태도; `scontrol show assoc_mgr`는 controller를 죽인다), sacct/sacctmgr/sshare/sprio, mlml-cli 금지. | `run`에서 모두 거부한다. 노드 정보는 파일(`/etc/slurm/*.conf`)과 sinfo로만 본다. |
| 남의 job·프로세스를 건드리지 않는다. scancel은 내 job만. 문제가 생겨도 반응해서 프로세스를 죽이지 않고 main/사용자에게 알린다. | `cancel <jobid>`는 그 서버의 `squeue -u daehan`에 있는 id만 취소한다. `run`에서 kill, scancel, pkill, killall, sudo, apt, systemctl 등은 막혀 있다. |
| 파일은 /work/daehan 아래에만 둔다(/data는 공유 NFS라 금지, /data에서 데이터를 읽지 않음). 큰 파일을 서버 사이나 Mac에서 보내지 않는다. 코드만 보낸다. | `run` 명령에 `/data`가 있으면 거부한다. 캐시는 /work/daehan/tmp, HF_HOME은 /work/daehan/hf_home이다. `nb`/`job`/`prep`은 노트북 하나만 보내고, `sync`는 scripts, CLAUDE.md, README.md만 보낸다. |
| CPU만 쓰는 작업(venv, 데이터)은 Slurm이 아니라 셸에서, `nice -n 10`, core 1/4 이하로. | `cpu`, `prep`, `setup`이 `setsid nohup nice -n 10`, thread = min(nproc/4, 16)로 돈다. |
| Power pressure 점검(MLML.md 규칙 6). | 2026-11-29 사용자 결정: 지침에 방법이 없으므로 지침의 sinfo-all/sq-all 점검으로 대신한다. `pre_submit`이 sinfo-all(세 서버의 GPU 사용)을 보여 주고, node가 drain/down이면 거부하며, `/work`가 95% 이상이거나 여유가 50 GiB 미만이어도 거부한다. |
| 끝낼 때 내 job이 남지 않게 한다(main이 허락한 것은 예외). | 사람이 `status`로 확인한다. |

추가 옵션 `--remote-sha <64자리 sha256>`(nb, job): 로컬 노트북을 올리지 않고, 서버에 이미 있는 사본의 sha256이 정확히 그 값일 때만 그 사본으로 제출한다. 다른 빌더가 로컬 파일을 바꿨는데 서버의 검증된 사본으로 내야 할 때 쓴다. 위 규칙 검사는 모두 그대로 한다.

## 3. 서버에 있는 것 (/work/daehan)

세 서버 모두:
- venv `/work/daehan/Square_Attention/.venv`: Python 3.12.14(uv, `/work/daehan/tools`), torch 2.14.1+cu130, triton 3.8.0, flash-linear-attention 0.6.0, fla-core 0.6.0. 판은 cs103과 같다(`logs/setup_freeze.txt`). hinton은 download.pytorch.org 연결이 자꾸 끊겨 네 번째 시도에서 끝났다. 그래서 setup에 재시도(설치마다 6번)와 `UV_HTTP_TIMEOUT=600`을 넣었다.
- 데이터 `/work/daehan/lm_data/fla-hub__transformer-1.3B-100B/`:
  - `fwedu10BT_val4000000_train612000000/`(6e8 학습용; val.bin sha256 8b833431…, train.bin 64f41eef…, meta.json 551e5353…)
  - `fwedu10BT_val4000000_train306000000/`(3e8 학습용; 612M train.bin의 앞 612,000,000 bytes, train.bin 40275c6b…, meta.json 378717c4…)
  - 모든 sha가 cs103의 같은 build와 같다. 0.9_K의 prepare_data로 셸에서 만들었다. 변환본에서 cs103 DATA_ROOT 줄만 /work로 바꿨다(`mlml.sh prep`이 자동으로 한다). lab 판 노트북은 DATA_ROOT를 스스로 /work/daehan/lm_data로 잡는다.
- 서버마다 /work/daehan은 약 7.7 GB(bengio는 체크포인트까지 더 있음). bengio /work는 12% 사용.

bengio에만 있는 것(`/work/daehan/Square_Attention/`):
- 노트북 사본: `code/0.9/0.9_K …ipynb` = bbe7e880(lab gdn 대조 판), `code/0.9/0.9_J …` = 8729a7e9, `code/0.10/0.10_G …` = ea5f00b4(3295가 쓰는 판; 로컬은 지금 6a93eaef), `code/0.10/0.10_F …` = a0d632c1.
- probe 기록(A6000): `results/probe_0.9_K.jsonl`, `probe_0.9_J.jsonl`, `probe_0.10_G.jsonl`, `probe_0.10_F.jsonl`. 학습 결과 줄은 실행이 끝나면 `results/res_bengio.jsonl`에 쌓인다(lab 판의 RUNS_PATH).
- 멈춘 실행의 체크포인트(`ckpt/0.9/<RUN_DIR>/<run>.run/last.pt`, best.pt). 모두 TERM에 저장했다:
  - 0.9_K_tok6e8: res4_s0 798, res4_tok_s0 793, res4_s1 815, res4_tok_s1 811, res2_all_s0 750, res2_all_s1 748, kry3_s0 297, kry3_s1 296, gdn_s0 1246, gdn_s1 1244
  - 0.9_J_tok6e8: kda_s0 442, kda_s1 440, kda_s2 545, kda_plain_hs2-4-8_s0 433, s1 431, s2 430
- 실행 로그: `logs/0.9/<RUN_DIR>/<run>.log`, `logs/0.10/<RUN_DIR>/<run>.log`. job launcher 로그: `logs/nb_<버전>_<묶음>.out`. 배치 스크립트: `logs/slurm/<job 이름>.sbatch`. 점검 job 로그: `/work/daehan/gpucheck_<id>.out`.

## 4. 도는 job (2026-11-29 22:36 KST 기준, 내 GPU 2/4, 모두 bengio)

| job | 노트북 (bengio 사본 sha256) | 실행 | GPU UUID | 시작 (KST) | -t / 한도 | 설정 | 예상 끝 (KST, 추정) |
|---|---|---|---|---|---|---|---|
| 3295 `sa_0.10_G_s0_rslow2-slow2_hop` | 0.10_G ea5f00b4ee9d5f34d73384ad06643a1ec9e7c497c4d257d3facd3ce82eaf704e | slow2_s0, slow2_hop_hs2-4-8_s0 | GPU-09fedf8e-e5cd-3094-6e5b-7c4aa56c22f3 | 제출 21:56:09, 학습 약 22:01 | 1-06:00:00 / 12월 1일 03:56 무렵 | --probe-first, NB_MICRO_BS=8, NB_PARALLEL=2, NB_MEM_CAP_GB=16.5(필요 11.6), NB_GPU_LIMIT_GB=37.9, --mem 32G, -c 8 | 11월 30일 06:30~07:30 (실행당 21~23k tok/s) |
| 3296 `sa_0.10_F_s1_rdtt-dtt_hop` | 0.10_F a0d632c1f158ff691ee79651aa8c4e4daab1180bdee40901e555fc051339a90d | dtt_s1, dtt_hop_s1 | GPU-29580f1a-7da9-32a6-8b87-30bb11fcc212 | 제출 22:27:54, 학습 약 22:31 | 1-06:00:00 / 12월 1일 04:28 무렵 | 같은 설정(필요 12.2) | 11월 30일 07:00~08:30 (속도 아직 안정 전) |

- 두 job 모두 GPU 사용은 약 21~22 GB(한도 37.9 GiB), 호스트 RSS는 5.7~7.0 GiB이다.
- 0.10_G의 a0d632c1/6a93eaef 판(분석 칸 하나만 더함)은 학습 칸이 ea5f00b4/63ea0d74와 바이트까지 같다고 main이 확인했다. 그래서 새 판으로 낸 행도 3295·3296의 행과 비교할 수 있다.
- 주의: `nb`로 노트북을 다시 올리면 bengio 사본이 바뀐다. 그 뒤 3295·3296이 requeue되면 새 판으로 다시 변환된다. 도는 실행은 이미 변환된 `.py`(`/work/daehan/tmp/nbrun/nb_<버전>_<sha1>.py`)를 쓰므로 바로 영향은 없다. 3295의 판을 그대로 지키려면 0.10_G를 낼 때 `--remote-sha`를 쓰거나, 새 판의 학습 칸이 같음을 확인한다.

## 5. A6000 한 장의 80% 규칙 계산

- 한도: 0.8 × 47.404 GiB = 37.92 → 노트북 lab 한도 `int(80 × total / 2^30) / 100` = 37.92, `NB_GPU_LIMIT_GB=37.9`(mlml.sh 기본) → 37.9.
- 규칙: (cap + 2 GiB) × 실행 수 ≤ 37.9. cap 16.5 → 2 × 18.5 = 37.0 OK, 3개는 안 됨. 3개를 하려면 cap ≤ 10.6이어야 해서 micro-batch 4가 필요하다.
- cap은 그 행의 A6000 probe 최대 reserved × 1.1 이상이어야 학습이 시작된다. 지금까지 잰 mb8 reserved는 10.1~11.4 GiB(필요 11.1~12.5)라 cap 16.5에 들어간다. 실제 최대 사용은 실행당 약 cap + 1.2 GiB이므로 2개면 35.4 GiB 이하다.
- 3090(lecun, hinton): 한도 18.8. (cap + 2) × 2 ≤ 18.8이려면 cap ≤ 7.4라 mb8 실행 두 개는 들어가지 않는다. mb8 한 개(cap 12.5 → 14.5) 또는 mb4 두 개가 맞다. 이때 mb4 실측 7.0~7.7 × 1.1 = 7.7~8.5라 7.4를 넘을 수 있으므로 probe로 확인한다.

## 6. 명령 (Square_Attention repo 루트에서)

- 상태(모든 서버의 내 job, GPU 수, 세 서버 GPU 사용, node, /work, 메모리): `scripts/mlml.sh bengio status`
- 노트북 제출(1 GPU job, 한 노트북, 여러 행·seed):
  ```
  scripts/mlml.sh bengio nb "code/0.10/<노트북>.ipynb" --mem 32G --time 1-06:00:00 [--probe-first] \
    --env "NB_MODE=train NB_MICRO_BS=8 NB_GRAD_CKPT=0 NB_MEM_CAP_GB=16.5 NB_PARALLEL=2 NB_HOST=bengio NB_SEEDS=0,1 NB_ROWS=<행1>,<행2>" \
    [--remote-sha <서버 사본 sha256>]
  ```
  제출 전에 로컬 sha를 확인한다: `shasum -a 256 "<노트북>"`. 그 sha가 점검(자가 점검 OK 또는 독립 검증 PASS)된 것이어야 한다. lab 판(ON_LAB/lab_gpu 칸)이 있는 노트북만 MLML에서 돈다. 그 서버에 A6000 probe 기록이 없는 노트북이면 `--probe-first`를 붙인다. 한 launch의 실행은 NB_ROWS × NB_SEEDS의 모든 조합이다(행마다 다른 seed는 한 job에 못 넣는다).
- 메모리 보기: `scripts/mlml.sh bengio mem <jobid>`
- 로그 보기(읽기만): `scripts/mlml.sh bengio run 'tail -20 logs/nb_<…>.out'`, `scripts/mlml.sh bengio run 'grep "eval step" logs/0.10/0.10_G_tok6e8/<run>.log'`
- 취소(내 job만; 실행은 TERM에 last.pt를 저장): `scripts/mlml.sh bengio cancel <jobid>`
- 결과 가져오기(results/, logs/를 repo의 backup/<서버>/로; results/에는 넣지 않는다): `scripts/mlml.sh bengio nbget "code/0.10/<노트북>.ipynb"`. 작은 파일 하나는 `scripts/mlml.sh bengio pull /work/daehan/Square_Attention/<경로> <로컬 경로>`.
- 데이터 만들기(CPU 셸): `scripts/mlml.sh <서버> prep "<노트북>" '--train --prep_only 1 --data_tokens 612000000 --fw_subset sample/10BT/ --val_tokens 4000000'`
- 5분 GPU 점검: `scripts/mlml.sh <서버> gpucheck`
- 처음 접속할 때의 읽기 전용 명령 목록: `scripts/mlml.sh <서버> first`

## 7. 빈 GPU와 다음에 넣을 것

- bengio A6000 두 장이 빈다(3292와 3289가 쓰던 GPU-86f10aec-a5f5-cf38-e769-995779051fbc, GPU-d642132c-83ff-4b15-6964-7e2b7e4cbbd5). Slurm이 GPU를 고르므로 어느 장에 들어갈지는 정할 수 없다. 남은 자리는 2장이다(내 GPU 2/4).
- 다음 1: **0.10_K clean_810_s0 + clean_810_s1**(8·10번 층의 긴 기억에 정확한 읽기; main이 가장 중요한 새 시험이라 함). 빌더가 sha를 아직 주지 않았다. 점검된 sha를 받으면 한 job으로 낸다(`NB_ROWS=clean_810 NB_SEEDS=0,1`, A6000 기록이 없으면 `--probe-first`). 내가 내지 않고 이 자리를 남겨 둔다.
- 다음 2(풀리지 않은 문제): main이 고른 0.10_D(e009be6e238d2d67ebe0d0d074da33d0d40946f9b1a0a09bbecb7fa8e117d255)의 "gdn_k2_s0 + plain_k2_s1" 한 job은 노트북 구조상 낼 수 없다. NB_SEEDS가 launch의 모든 행에 붙어, NB_ROWS=gdn_k2,plain_k2 NB_SEEDS=0,1은 실행 4개가 된다. main에게 고를 것을 물어야 한다: (a) gdn_k2 s0·s1 한 job, (b) plain_k2 s0·s1 한 job, (c) 두 행 seed 0만, (d) 4개(2개씩 두 차례). cs103 줄과 겹치지 않게 정한다. 아직 내지 않았다.
- 0.10_G fast2_hop_s1과 0.10_G slow2 s1은 cs103 줄로 갔다. bengio에서 내지 않는다.

## 8. 지켜보던 방법과 주기

- 감시 스크립트(Mac, 읽기만): `/private/tmp/claude-501/-Users-daehan-KAIST-courses-2026F-AIC330-llm-Introduction-LLM/d84b88b2-1b7f-4bf6-8733-6e36468acbb1/scratchpad/watch_0.9K_bengio.sh`. 1분마다 bengio에 ssh해 `logs/0.9/*`, `logs/0.10/0.10_*_tok6e8/*.log`, `logs/nb_*.out`을 grep한다. 새 평가 줄마다 같은 step·seed의 cs103 0.8_J gdn/plain(`scratchpad/ref_0.8J.txt`), bengio gdn(0.9_K 3289의 s0·s1, step 1144까지), cs103 0.9_J sg(`scratchpad/ref_sg_only.txt`)와의 차이를 출력한다. 오류(Traceback, OOM, refus, lab guard, failed, CANCELLED 등), 실행 시작·끝, `[mem]` 경고(GPU 36 GiB 이상, 호스트 RSS 24 GiB 이상, 각 job의 마지막 메모리 줄)도 낸다. Monitor 도구로 30분마다 다시 켰다. 이 감시는 내가 멈추면 함께 멈춘다. scratchpad는 지워질 수 있으니 필요하면 다시 만든다.
- 평가는 실행마다 143 step(약 33~37분, GPU당 2개일 때)마다 나온다. main에게는 평가 묶음마다 같은 GPU gdn과의 차이, 중간 규칙(40% 지점인 step 858·1001에서 평균이 −0.004보다 나쁘고 −0.006 아래 seed가 없으면 멈춤 후보; KDA처럼 미리 정한 경우는 그 규칙)과 함께 보냈다.
- 같은 GPU gdn 기준: 0.9_K gdn(3289) s0·s1은 step 1144까지 있다(bengio `logs/0.9/0.9_K_tok6e8/gdn_s*.log`; 1144에서 cs103 0.8_J gdn과 +0.002/+0.001). main 결정으로 그 뒤는 cs103 0.8_J gdn을 기준으로 쓴다.

## 9. 그 밖의 열린 일

- hinton의 5분 GPU 점검 job은 내지 않았다. 같은 3090인 lecun 점검(2625)이 통과했다. hinton에서 GPU job을 처음 낼 때는 `gpucheck`를 먼저 하는 것이 안전하다.
- 내 GPU 수에는 toy-neo의 job도 들어간다(sq-all). 지금은 0개다.
- research_log(`notes/research_log.csv`)에 모든 제출·취소·결과를 한 줄씩 남겼다(kind experiment/result/decision/change/incident, tag MLML·0.9_K·0.9_J·0.10_G·0.10_F).
- mlml.sh 원본(16:1x 이전)은 `scratchpad/mlml.sh.orig`에 있다. 바꾼 것: partition = 서버 이름, sq-all 집계, squeue 1분 간격, -t 필수, sacct 대신 [mem], TERM@600, 셸 차단 목록, NB_GPU_LIMIT_GB 80% 상한, 노트북 하나만 보내기, prep의 DATA_ROOT 줄 바꾸기, Power pressure 대신 sinfo-all/sq-all//work 점검, job마다 launcher 로그, setup 재시도, --remote-sha.
