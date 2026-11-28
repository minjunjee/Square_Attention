# Square_Attention: 상태를 제곱해서 읽는 linear attention

2026년 가을학기 대형언어모델개론 팀 프로젝트. DeltaNet 같은 linear attention은 layer마다 상태 S를 한 번만 읽어서 체인을 k칸 따라가려면 layer가 k개 필요하다. 읽기 전에 S를 r번 제곱하면 layer 하나가 2^r칸을 따라간다는 주장을 검증한다.

## 구조

```
notes/         연구 노트(Obsidian vault로 이 폴더를 연다). HOME.md가 시작점이다
  notes/         연구 노트. Obsidian에서 이 폴더를 vault로 연다. HOME.md가 시작점이다
  HOME.md           목표, 버전 규칙, 지금 버전, 기간 목록
  방법 설명.md      Square Attention이 무엇이고 무엇이 새로운가
  research_log.csv  시간순 연구 기록(아이디어, 실험, 결과, 결정, 사고)
  0.0/              0.0 기간: 기간 노트, 후보 노트, 계획, 실행 기록, 결과와 인사이트, 초안
code/          노트북. 노트북마다 필요한 코드(문제 생성, 모델, 학습, 평가, 분석)를 모두 안에 가진다.
               다른 노트북이나 공유 모듈에 기대지 않으므로, 한 노트북에서 모델을 고쳐도 다른 실험에는 영향이 없다.
  template.ipynb    새 후보의 시작점
  0.0/              0.0의 노트북. 이름 앞은 그 노트북이 주로 다룬 후보이다
jobs/          0.0 기간의 작업 목록과 실행 기록(history/). 0.1부터는 노트북이 자기 실행 설정을 가진다
results/       res_server.jsonl(모든 학습 실행의 숫자), 비용 측정, 체크포인트가 필요한 분석의 기록, figures/
scripts/       cs103.sh(서버 접속, 규칙 강제), nbrun.sh(노트북을 .py로 바꿔 실행), run_pool.sh(작업 목록을 GPU에 나눠 돌림),
               status.sh(진행 상황), note.sh(연구 기록에 한 줄 추가)
```

## 실험 하는 법

노트북 하나가 후보 하나이고, 실행 하나의 단위이다.

1. 출발할 후보의 노트북(처음이면 `code/template.ipynb`)을 `code/A.B/A.B_C 제목.ipynb`로 복사하고, 같은 제목의 노트를 `notes/A.B/`에 만든다. 바꾼 것, 이유, 판정 기준을 결과 전에 적는다.
2. 노트북의 코드 칸과 실행 설정(`TAG`, `FLAGS`, `GRID`)을 고친다.
3. 돌린다. 학습과 무거운 계산은 모두 서버에서 하고, 로컬에서는 편집과 결과 보기만 한다.

```bash
scripts/cs103.sh nb "code/0.1/0.1_K 크기를 spectral norm으로 맞추기.ipynb"     # 실행 전부와 분석을 GPU 6·7에서, 세션이 끊겨도 돈다
scripts/cs103.sh gpus                                                          # GPU 6·7 메모리와 디스크
scripts/cs103.sh nbget "code/0.1/0.1_K 크기를 spectral norm으로 맞추기.ipynb"  # 결과 받기
scripts/penguin.sh ...                                                         # penguin(DGX Spark)도 같은 방식, 메모리 상한 115 GiB
```

학습은 2,000 step마다, 그리고 정지 신호(TERM, INT, HUP)를 받으면 이어 돌릴 상태(`ckpt/<이름>.run/last.pt`)를 저장한다. 같은 명령을 다시 돌리면 거기서 정확히 이어 가고, 끝난 실행은 바로 끝낸다. `best.pt`는 중간 평가에서 가장 나은 모델이고, `--milestone_every N`을 주면 최근 몇 개 사본만 남긴다. 결과 줄에는 그 실행을 만든 노트북과 코드 해시가 남는다.

서버 환경: `/data/daehan/Square_Attention/.venv`(torch 2.14 cu130, triton, flash-linear-attention).

## 상태

실험 0에서 10은 끝났다(2026-11-16, 11-20 KST, 이전 서버 계정). 결론은 `notes/0.0/0.0 초안.md`, 실험별 숫자는 노트북, 보류한 작업과 정할 것은 `notes/0.0/0.0 실행 기록.md` 5절과 7절. 그때의 체크포인트는 이 계정의 서버에 없어서, 저장된 모델이 필요한 분석 칸은 기록된 출력을 보여 준다.
