# EpiSpectra v2 design spec

2027년 1월 1일 (구현 후 정정: 2027년 1월 2일. 바뀐 곳은 “결정 기록”의 “구현 후 정정 기록”에 모았다)

## 요약

EpiSpectra v2는 GWAS summary statistics를 받아 locus마다 세 가지를 내는 command-line 도구이자 Python library다.

1. Fine-mapping 결과. Variant별 posterior inclusion probability(PIP)와 95% credible set이다. GWAS 통계량이 주는 likelihood에, AlphaGenome의 sequence 효과 예측과 관측된 epigenome context로 만든 prior를 곱해서 얻는다.
2. Evidence ledger. 각 variant의 posterior가 GWAS 증거, prior 항목별 기여, locus 정규화 항의 합으로 정확히 분해된 표다.
3. Mechanism card. 유력한 variant마다 통계 증거, 분자 효과, sequence 원인, 관측 context, target gene, 신뢰도 표지를 한 장에 모은 결과물이다(JSON과 Markdown).

| 항목 | v1 | v2 |
| --- | --- | --- |
| 핵심 산출물 | MPRA로 학습한 분류기의 점수 | PIP, evidence ledger, mechanism card |
| AlphaGenome 사용 | Variant마다 live API로 1 Mb 예측 | AlphaGenome Atlas의 precomputed score 조회, 상위 variant만 live API |
| Multi-omics 결합 | 198개 feature를 gradient boosting에 투입 | 역할 분리: likelihood(GWAS), prior(sequence 효과와 context), link(Hi-C 기반 enhancer-gene 연결) |
| 해석 수단 | SHAP | 덧셈으로 분해되는 ledger와 규칙 기반 card |
| Spectral lens (wavelet, DFT, heat kernel) | Core | Core에서 제외. 검증을 통과한 것만 research extra |
| 연산량 | AlphaGenome API 호출만 약 585 thread-hour (v1 batch log 기준) | 사용자 desktop에서 24시간 이내, 목표 6시간 이내 |
| AlphaGenome output으로 model 학습 | 함 (L5) | 하지 않음 |

### 승인 범위

사용자가 2027-01-01에 이 문서를 승인했다. 고정 prior의 local 가중치를 공개 GWAS panel로 추정하는 것이 승인 조건이다. 승인으로 goals와 non-goals, 통계 core, module 경계, 산출물 형식, acceptance 기준이 확정됐다. 승인 다음 단계는 구현 계획(implementation plan) 작성이고, code는 그 뒤에 쓴다. Package의 정확한 version, 함수 이름, file 내부 구조는 승인 대상이 아니며 builder가 정한다.

### 표기

- 사용자 결정: 사용자가 thread에서 직접 정한 것.
- Claude 결정: 사용자가 맡긴 범위 안에서 Claude가 정한 것. 검토하면서 언제든 바꿀 수 있다.
- 미확인: 구현 첫 단계에서 측정하거나 확인해야 하는 사실. 확인 전에는 비관적인 가정으로 설계했다.

배경 조사와 reference 214편은 [EpiSpectra v2 설계 brainstorm](https://claude.ai/artifact/92pxThw621zW1XxtLoMSzj)에 있다. 이 문서는 그 결론 가운데 사용자가 고른 “A+B 혼합”을 만들 수 있는 수준으로 구체화한 것이다.

## Intent와 배경

### 사용자가 원하는 것

사용자가 thread에서 말한 것을 요약하면 다음과 같다.

- AlphaGenome은 의심할 여지 없는 foundation model이다. 다만 왜 그 점수가 나왔는지, 어떤 locus가 얼마나 관여하는지를 연구자에게 알려 주는 "해석"이 약하다.
- EpiSpectra는 AlphaGenome의 경쟁자가 아니라, AlphaGenome output을 통계에 근거해 해석하는 도구여야 한다.
- 성능은 AlphaGenome alone과 비슷하거나 조금 낮아도 된다. 대신 해석을 줘야 한다. AlphaGenome을 보완해서 더 좋아지면 더할 나위 없다.
- 사용자 desktop(Ryzen 3600, RTX 2070 Super 8 GB, RAM 32 GB)에서 24시간을 넘지 않아야 한다. 저자가 미리 계산해 Zenodo에 올리고 사용자는 내려받기만 하는 방식은 괜찮다.
- Multi-omics(GWAS summary statistics, LD, ATAC-seq, histone modification, Hi-C)를 쓰는 것은 좋지만, 올바르게 도입하는 방법인지가 의심스럽다.

### v1에서 확인된 문제

| 문제 | 근거 |
| --- | --- |
| Spectral block이 예측에 기여하지 않는다 | chr8과 chr22 holdout에서 AlphaGenome scalar만 쓴 model의 AUPRC가 0.337이었다. 여기에 DFT block을 더하면 ΔAUPRC −0.010 (95% CI −0.038 \~ +0.014), AGW block을 더하면 −0.022 (−0.039 \~ +0.006)였다. Hi-C graph block만 +0.012 (+0.001 \~ +0.032)로 소폭 이득이었다. 전체 198 feature는 −0.008 (−0.022 \~ +0.016)이었다. 수치는 `v1_block_ablation_chr8_chr22.csv`에 있다. |
| 일부 feature block이 비어 있다 | `gpw__`, `finemap__`, `chromhmm__`, `regulatory__`, `conservation__` feature가 train과 test 모두에서 100% NaN이었다. Fine-mapping 결과가 최종 model에 들어가지 않았다는 뜻이다. |
| 연산이 desktop 예산을 넘는다 | v1 batch log에서 AlphaGenome API 처리율은 worker 수와 무관하게 초당 1.2\~1.6 call이었고 합계 약 585 thread-hour였다. |
| 해석이 사후 설명에 머문다 | SHAP은 분류기의 출력을 설명할 뿐, 어떤 증거가 얼마나 posterior를 움직였는지에 대한 확률적 진술이 아니다. |
| 약관과 충돌할 수 있다 | AlphaGenome Services Additional Terms(2026-11-06)는 output으로 variant effect 예측 model을 학습하는 것을 금지한다. v1의 L5 학습이 여기에 해당할 수 있다. 이것은 Claude의 해석이며 법률 자문이 아니다. |

### v2가 "해석"을 정의하는 방식

v2에서 해석은 세 가지를 뜻한다.

1. 증거의 분해. 한 variant의 posterior가 GWAS 통계량에서 얼마, sequence 효과 예측에서 얼마, 관측 context에서 얼마 나왔는지를 log scale의 덧셈으로 보여 준다. 이 분해는 근사가 아니라 항등식이다.
2. Mechanism 가설의 구조화. 어떤 분자 형질이 어느 세포 유형에서 어느 방향으로 바뀌는지, 그 원인이 되는 sequence motif가 무엇인지, 그 element가 실제로 그 세포 유형에서 활성인지, 어느 gene에 연결되는지를 정해진 항목으로 적는다.
3. 신뢰도 표지. 예측과 관측이 어긋나는 경우, LD 때문에 구분이 안 되는 경우, prior가 posterior를 지배하는 경우를 숨기지 않고 표시한다. 설명할 근거가 없으면 "설명 없음"이라고 적는다.

AlphaGenome alone보다 나아질 수 있는 지점도 여기서 나온다. AlphaGenome은 sequence만 보고 GWAS 통계량과 LD 구조, 해당 형질에 맞는 세포 유형의 관측 신호를 보지 않는다. v2는 이 셋을 확률 model 안에서 합친다.

### 연구자가 card 한 장에서 얻는 답

- 이 locus에서 causal일 가능성이 높은 variant는 무엇이고 확률은 얼마인가.
- 그 확률은 어떤 증거에서 왔는가.
- 이 variant는 무엇을 바꾸는가(어떤 assay, 어떤 세포 유형, 어느 방향).
- 왜 바꾸는가(어떤 motif가 생기거나 깨지는가).
- 그 자리는 해당 세포 유형에서 실제로 활성인가.
- 어느 gene을 통해 작용할 가능성이 높은가.
- 이 결론을 얼마나 믿을 수 있고, 무엇이 약점인가.

## Goals, non-goals, anti-goals

### Goals

| ID | Goal | 확인 방법 |
| --- | --- | --- |
| G1 | GWAS summary statistics 하나로 command 한 번에 PIP, ledger, card까지 나온다 | Reference workload 실행 (아래 “Reference workload”) |
| G2 | 모든 posterior 수치가 ledger로 정확히 재현된다 | Ledger 항의 합과 log posterior의 차이가 1e-9 이하 |
| G3 | 사용자 desktop에서 reference workload가 24시간 이내에 끝난다. 목표는 6시간 이내 | Stage별 실측 시간을 manifest에 기록 |
| G4 | Variant 우선순위 성능이 AlphaGenome alone보다 나쁘지 않다 | TraitGym에서 prior 점수의 AUPRC가 AlphaGenome 단독 점수보다 0.02 넘게 낮지 않음 (비열등성, “Test, 검증, acceptance 기준” 참고) |
| G5 | Prior를 쓴 PIP의 보정(calibration)이 uniform prior보다 나빠지지 않는다 | Simulation과 cohort 간 재현 실패율 |
| G6 | 같은 입력과 같은 config는 같은 결과를 낸다 | Manifest의 입력 hash, version, seed. 재실행 결과 일치 |
| G7 | Core 설치가 가볍다 | GPU, R, deep learning framework 없이 설치와 실행 가능 |
| G8 | AlphaGenome 약관 안에서 동작한다 | AlphaGenome output으로 model을 학습하지 않음. Output을 담은 산출물에 고지 문구 자동 첨부 |

Reference workload (Claude 결정, 잠정): v1의 Workflow B에서 쓰던 SLE 동아시아(EAS) GWAS, GWAS Catalog accession GCST90011866이다. 이 accession의 출처 논문은 아직 확인하지 못했으므로 구현 전에 확인한다. 설계상 상한은 genome-wide significant locus 300개, AlphaGenome 조회 variant 60,000개다.

### Non-goals

- 새로운 variant effect predictor를 학습하지 않는다. AlphaGenome과 경쟁하지 않는다.
- AlphaGenome을 local에서 실행하지 않는다. 1 Mb 입력은 RTX 2070 Super 8 GB에서 돌릴 수 없다.
- 임상 판단이나 진단에 쓰는 도구가 아니다. 연구용이다.
- Genome 전체 variant를 점수화하지 않는다. GWAS locus 안의 후보 variant만 다룬다.
- 여러 ancestry를 함께 쓰는 fine-mapping(SuSiEx, MESuSiE 계열)은 v2.0 범위가 아니다.
- Structural variant, rare variant burden 분석은 다루지 않는다. SNV와 backend가 점수를 주는 짧은 indel만 다룬다.
- eQTL colocalization은 v2.0 core가 아니다. Gene 연결은 enhancer-gene link로 한다.
- Web server, GUI, agent shell(FastMCP, PydanticAI, FastAPI)은 core가 아니다. 선택 설치(extra)로 남긴다.
- MPRA로 분류기를 학습하는 v1 Workflow A는 없앤다. MPRA data는 검증에만 쓴다.
- Spectral lens를 core feature로 쓰지 않는다. Research extra로 두고, 유지 규칙을 통과한 것만 남긴다.
- AlphaGenome 이외의 sequence model(Borzoi, Flashzoi 등)은 v2.0에서 지원하지 않는다. Backend interface만 열어 둔다.

### Anti-goals

동작하더라도 아래 가운데 하나라도 해당하면 실패로 본다.

| ID | Anti-goal | 막는 장치 |
| --- | --- | --- |
| X1 | 숫자가 뒷받침하지 않는 그럴듯한 mechanism 이야기를 쓴다 | Card의 모든 문장은 수치 field와 고정 규칙에서 생성한다. Core에는 자유 서술을 만드는 LLM이 없다. 근거가 없으면 mechanism class를 `unexplained`로 둔다 |
| X2 | Ledger와 posterior가 맞지 않는다 | G2의 항등식 test |
| X3 | Prior가 PIP를 과신하게 만든다 | Prior 범위 상한, `prior_dominated` 표지, uniform prior 결과를 항상 함께 출력 |
| X4 | 같은 증거를 두 번 센다 | Annotation은 분석 대상 GWAS와 독립인 자료로만 만든다. Annotation 수를 작게 유지한다 |
| X5 | Network 상태에 따라 결과가 조용히 달라진다 | 조회 실패는 명시적으로 실패시키거나 `backend_missing`으로 표시한다. 부분 성공을 성공으로 기록하지 않는다 |
| X6 | AlphaGenome 약관을 어긴다 | G8. 고지 문구 없는 output 재배포 금지, credential을 log와 manifest에 남기지 않음 |
| X7 | 24시간, RAM 32 GB를 넘거나 GPU를 요구한다 | 조회 예산 상한, stage별 시간 기록 |
| X8 | 검증 없이 복잡한 요소가 다시 들어온다 | 유지 규칙: 추가 요소는 locus cluster bootstrap으로 구한 이득의 95% CI가 0을 넘을 때만 유지 |

## Constraints

| 분류 | 제약 | 설계에 미치는 영향 |
| --- | --- | --- |
| 연산 (사용자 결정) | Ryzen 3600 (6 core, 12 thread), RAM 32 GB, RTX 2070 Super 8 GB. 한 번 실행이 24시간 이내 | Core는 CPU만 쓴다. Memory 상한은 24 GB로 잡는다. AlphaGenome 조회 수에 상한을 둔다 |
| Precompute (사용자 결정) | 저자가 미리 계산해 Zenodo에 올리고 사용자는 내려받는 방식 허용 | 관측 context, enhancer-gene link, 고정 prior 가중치를 bundle로 배포한다 |
| Platform (Claude 결정) | 사용자 desktop은 Windows이고 project 폴더는 `F:\Claude_cw\EpiSpectra`다 | Core는 native Windows에서 설치되고 실행되어야 한다. Windows wheel이 없는 package(pysam, pyBigWig, crossmap 등)는 core dependency에서 뺀다. R, plink2가 필요한 선택 경로는 WSL2나 Linux에서만 지원한다 |
| AlphaGenome 접근 | Local 실행 불가. API와 Atlas 조회만 가능. Atlas 조회는 live 예측보다 높은 처리율을 허용한다고 공식 문서에 적혀 있으나 수치는 미확인 | 조회 처리율을 구현 첫 단계에서 측정한다. 측정 전에는 v1에서 본 초당 1.5 call을 가정한다 |
| AlphaGenome 약관 | 비상업 전용. 임상 사용 금지. Output으로 variant effect 예측 model 학습 금지. Output 공유는 고지 문구와 함께 가능. Credential 공유 금지 | Prior 가중치의 기본값은 고정 규칙이다. AlphaGenome output은 Zenodo bundle에 넣지 않는다(확인 전까지). API key는 환경 변수로만 받고 어디에도 기록하지 않는다 |
| Data | Genome build는 hg38. 입력 GWAS가 hg19이면 변환한다. EAS처럼 공개 LD reference가 작은 집단이 주 대상이다 | LD를 쓰지 않는 fine-mapping을 기본으로 한다 |
| Project 규칙 (repo의 CLAUDE.md) | uv만 사용. Library 사용 전 Context7로 문서 확인. `docs/`와 `epispectra_data/raw/` 수정 금지. `.env*`, `secrets/**`, ROSMAP methylation 폴더 읽기 금지. chr8과 chr22는 학습과 추정에 쓰지 않음. Cross-validation은 `locus_id` 단위 GroupKFold. AlphaGenome output에 sigmoid 적용 금지 | 이 문서는 repo 밖(Claude Doc)에 둔다. Prior 가중치 추정에서 chr8, chr22를 제외하고 holdout으로 쓴다. v2 문서는 `docs/`가 아닌 새 폴더에 둔다 |
| License | v1 repo는 Apache-2.0으로 공개되어 있고 `pyproject.toml`에는 MIT로 적혀 있다 | 둘 중 하나로 통일해야 한다. 사용자 확인 필요 |

### 미확인 사실과 그동안의 가정

| 미확인 사실 | 설계에서 둔 가정 | 확인 방법 |
| --- | --- | --- |
| Atlas 조회 처리율과 요청당 variant 수 상한 | 초당 1.5 variant | `epispectra doctor`가 시험 조회로 측정 |
| Atlas가 variant별로 돌려주는 field의 정확한 이름과 구조 | AVI score, scorer별 raw score와 quantile score, feature importance, motif 정보가 있다 | Context7와 package source로 확인 후 backend adapter 작성 |
| AVI score를 대량으로 내려받을 수 있는지 | 불가능하다고 가정 | 공식 문서와 DeepMind 문의 |
| Prior 가중치 몇 개를 추정하는 것이 약관의 “model 학습”에 해당하는지 | 해당할 수 있다고 보고 기본값에서 제외 | 사용자가 alphagenome@google.com에 문의 |
| Core dependency 전부가 Windows wheel을 제공하는지 | 제공한다 | Windows CI에서 설치 test |
| Zenodo record 용량 한도 | Bundle을 10 GB 이하로 유지하면 문제없다 | Zenodo 문서 확인 |
| Panel 조건을 만족하는 공개 GWAS의 목록과 license | 조건을 만족하는 GWAS가 10개 이상 있다 | 구현 계획 첫 단계에서 후보를 조사하고 사용자 확인을 받는다 |

### 측정 결과가 가정과 다를 때

구현 첫 단계의 측정이 위 가정과 어긋나면 아래 순서로 대응한다. 어느 것으로도 goals를 지킬 수 없으면 구현을 멈추고 사용자에게 돌아온다.

| 측정 결과 | 대응 |
| --- | --- |
| Atlas에 AVI field가 없거나 쓸 수 없다 | `ag_source: context_max`를 기본으로 바꾼다 |
| Genome-wide quantile score가 없다 | 무작위로 고른 흔한 variant 약 20,000개를 한 번 조회해서 절단점을 정한다. 이 배경 표본은 사용자 local에만 둔다 |
| Motif나 feature importance field가 없다 | Card의 sequence 원인은 local motif scan과 tier 2 결과만으로 채운다 |
| Atlas 조회가 불가능하거나 초당 0.5 variant보다 느리다 | 후보를 live variant scoring으로 조회한다. v1에서 본 처리율(초당 1.2 \~ 1.6)이 이 문서의 비관적 가정과 같으므로 시간 예산은 그대로 성립한다 |
| `alphagenome` package가 native Windows에 설치되지 않는다 | M2만 WSL2에서 돌리는 방법을 문서로 안내한다. 나머지 core는 그대로 native Windows를 지원한다 |
| Panel 조건을 만족하는 GWAS가 10개에 못 미친다 | Panel 추정을 하지 않는다. 사전 지정값으로 둘지 조건을 낮출지 사용자에게 묻는다 |

## Approaches

Brainstorm에서 세 가지 방향을 비교했다.

|  | A. 증거 통합 | B. Mechanism card | C. Spectral 보수 |
| --- | --- | --- | --- |
| 내용 | GWAS likelihood에 AlphaGenome 기반 prior를 곱하는 functionally informed fine-mapping | Variant마다 분자 효과, motif, context, gene을 정리한 보고서 | v1의 wavelet, DFT, heat kernel을 고쳐서 유지 |
| 해석의 형태 | 확률과 그 분해 | 구조화된 서술 | Spectral feature의 중요도 |
| 성능 근거 | PolyFun은 UK Biobank 49개 형질에서 PIP 0.95 초과 variant를 SuSiE 단독보다 약 32% 더 찾았다([Weissbrod 2020](https://doi.org/10.1038/s41588-020-00735-5)). eQTL fine-mapping에서 cohort 간 재현 실패율이 전체 32.8%, PIP 상위 10%에서 21.7%였는데 sequence model 점수 상위 10%에서는 9.0\~13.6%였다([Sweeney 2026](https://doi.org/10.64898/2026.02.04.703796)) | 성능 수치를 바꾸지 않는다. 읽기 쉽게 만든다 | 사용자 data에서 DFT와 AGW block은 이득이 없었다 |
| 약점 | 숫자만으로는 mechanism이 보이지 않는다 | 통계 model 없이 단독으로 쓰면 사후 이야기가 되기 쉽다 | 이득이 확인되지 않았고 연산이 크다 |
| 연산 | 작다 | 조회 수에 비례 | 크다 |

### 선택: A+B 혼합 (사용자 결정, 2027-01-01)

A를 뼈대로, B를 결과물로 한다. 이유는 다음과 같다.

- A와 B는 서로의 약점을 메운다. A의 ledger가 card의 모든 확률 진술에 근거를 주고, B의 card가 ledger의 숫자에 생물학적 내용을 붙인다.
- 사용자가 요구한 "통계에 기반한 해석"에 가장 직접적으로 답한다. 해석이 model 밖의 사후 설명이 아니라 model 안의 항이 된다.
- AlphaGenome output으로 model을 학습하지 않으므로 약관 위험이 가장 작다.
- 무거운 계산이 없어서 24시간 예산 안에 들어온다.

### C에서 남기는 것

Spectral 부분은 core에서 빼고 `research` extra로 옮긴다. 후보는 brainstorm 문서에 정리한 multiscale 분해와 Hi-C graph 위 확산 두 가지다. 어느 것이든 anti-goal X8의 유지 규칙을 통과해야 core로 돌아올 수 있다. v1 ablation에서 유일하게 이득이 보인 Hi-C graph 정보는 v2에서 enhancer-gene link(M4)로 들어간다. rE2G의 link 점수가 Hi-C contact를 이미 쓰기 때문이다([Gschwind 2023](https://doi.org/10.1101/2023.11.09.563812)).

## System 개요와 data flow

### Module과 흐름

```mermaid
flowchart TD
  IN[GWAS summary statistics] --> S1[1. M0 Harmonize]
  S1 --> S2[2. M1 Locus 정의와 Bayes factor]
  S2 --> S3[3. M3 Observed context와 M4 Gene link]
  BUNDLE[(Zenodo bundle)] --> S3
  S3 --> S4[4. M1 Pass 1 posterior와 후보 선정]
  S4 --> S5[5. M2 Atlas 조회: 후보 variant]
  ATLAS[(AlphaGenome Atlas와 API)] --> S5
  S5 --> S6[6. M5 Prior, posterior, ledger]
  S3 --> S6
  S6 --> S7[7. M2 Live 분석: 상위 variant]
  ATLAS --> S7
  S6 --> S8[8. M6 Mechanism card와 보고서]
  S7 --> S8
  S8 --> OUT[PIP, credible set, ledger, card, 요약 보고서]
```

실행 순서는 위 번호와 같다. M1과 M2는 두 번씩 나온다. M1은 먼저 locus와 Bayes factor를 만들고(2), local annotation이 붙은 뒤에 pass 1 posterior와 후보를 계산한다(4). M2는 후보 전체를 Atlas에서 조회하고(5), 최종 PIP가 나온 뒤에 상위 variant만 live로 분석한다(7). M3와 M4는 locus window 안의 모든 variant에 대해 계산한다.

| Module | 하는 일 | 외부 접근 |
| --- | --- | --- |
| M0 Harmonize | Summary statistics를 읽어 hg38, 통일된 allele 표기, 표준 column으로 맞추고 QC한다 | 없음 |
| M1 Fine-map | Locus를 정의하고 variant별 Bayes factor를 계산한다. AlphaGenome 없이 구할 수 있는 annotation만으로 1차 posterior를 내고 후보 variant를 고른다 | 없음 |
| M2 Sequence effect lookup | 후보 variant의 AlphaGenome 점수를 Atlas에서 조회한다. 상위 variant만 live API로 추가 분석한다. Card 대상의 motif 변화는 local에서 scan한다 | AlphaGenome |
| M3 Observed context | Variant 위치의 cCRE, 세포 유형별 관측 신호(ATAC 또는 DNase, histone mark), compartment를 붙인다 | Bundle |
| M4 Gene link | Variant가 놓인 element와 gene의 연결을 붙인다 | Bundle |
| M5 Integrate | Annotation으로 prior를 만들고 posterior, credible set, ledger를 계산한다 | 없음 |
| M6 Mechanism card | 유력 variant마다 card를 만들고 locus 보고서와 전체 요약을 쓴다 | 없음 |
| M7 Validate | Benchmark와 simulation을 돌려 acceptance 기준을 확인한다. 일반 사용자 실행에는 포함되지 않는다 | 공개 benchmark |

### 3단계 tiering

연산 예산을 지키는 핵심은 비싼 계산을 필요한 variant에만 하는 것이다.

| Tier | 대상 | 규모 (reference workload 추정) | 하는 계산 |
| --- | --- | --- | --- |
| 0 | Locus window 안의 모든 variant | 10^5 \~ 10^6 | Bayes factor, bundle에서 오는 annotation (local join) |
| 1 | 후보 variant (1차 posterior 질량의 99.9%를 덮는 집합) | 10^4 \~ 6×10^4 | Atlas 조회, 최종 posterior, ledger |
| 2 | 상위 variant (card 대상 가운데 상위) | 기본 100 | Live API로 in silico mutagenesis와 reference 예측 대 관측 비교 |

### 시간 예산

아래는 추정치이며 구현 후 실측해서 manifest에 남긴다. Atlas 처리율이 미확인이므로 비관적인 값(초당 1.5 variant)과 낙관적인 값(초당 20 variant)을 함께 적는다.

| Stage | 비관 | 낙관 | 근거 |
| --- | --- | --- | --- |
| M0 | 15분 | 5분 | 10^7 행 text를 polars로 읽고 정리 |
| M1 + M3 + M4 | 15분 | 5분 | Local parquet join과 vector 연산 |
| M2 Atlas 조회 | 5.6시간 (30,000 variant), 상한 11.1시간 (60,000 variant) | 25분 \~ 50분 | 조회 수 ÷ 처리율 |
| M2 live (tier 2) | 2시간 | 30분 | Variant 100개, variant당 수십 call |
| M5 + M6 | 10분 | 5분 | 닫힌 형태 계산과 template 출력 |
| 합계 | 약 8시간, 상한 약 14시간 | 약 1.5시간 |  |

조회 수 상한(기본 60,000)은 config로 강제한다. 후보 수가 상한을 넘으면 coverage를 낮추고 그 사실을 결과에 표시한다. 실행은 stage 단위로 저장되고 중단된 곳에서 이어서 돌릴 수 있다. M2 조회 결과는 local cache에 남으므로 같은 variant를 두 번 조회하지 않는다. Atlas에 없는 variant의 live 보충(기본 상한 500개)과 local motif scan은 합쳐서 10분 안쪽으로 추정하며 위 합계를 바꾸지 않는다.

## 통계 core 명세

방법의 계보는 fgwas([Pickrell 2014](https://doi.org/10.1016/j.ajhg.2014.03.004)) (not read in full), PolyFun([Weissbrod 2020](https://doi.org/10.1038/s41588-020-00735-5)), sequence model 점수를 PIP에 결합한 fiPIP([Sweeney 2026](https://doi.org/10.64898/2026.02.04.703796))와 같다. v2가 더하는 것은 posterior를 항목별로 분해한 ledger를 1급 산출물로 삼는 점, 그리고 AlphaGenome 조회 수를 제한하면서 오차 상한을 함께 보고하는 two-pass 구조다.

### 기호

| 기호 | 뜻 |
| --- | --- |
| l | Locus. 서로 겹치지 않는 genome 구간 하나 |
| j, k | Locus 안의 variant |
| beta\_j, SE\_j | Summary statistics의 effect 추정치와 표준오차 |
| z\_j | beta\_j / SE\_j |
| V\_j | SE\_j의 제곱. Effect 추정치의 분산 |
| W | Causal variant의 effect 크기에 대한 prior 분산 |
| BF\_j | Variant j가 causal이라는 가설 대 null 가설의 Bayes factor |
| a\_jm | Variant j의 m번째 annotation 값. 모든 annotation은 0 이상 1 이하 |
| theta\_m | m번째 annotation의 가중치. 단위는 log prior odds |
| s\_j | Prior 점수. theta\_m과 a\_jm의 곱을 m에 대해 더한 값 |
| C\_l | Locus l의 후보 variant 집합 |
| pi\_j, alpha\_j | Variant j의 prior 확률과 posterior 확률 |

### Model 가정

1. Locus 하나에 causal variant가 정확히 하나 있다.
2. 그 causal variant는 summary statistics에 들어 있다.
3. Causal variant의 실제 effect는 평균 0, 분산 W인 정규분포를 따른다.
4. 어느 variant가 causal인지에 대한 prior 확률은 annotation의 log-linear 함수다.

가정 1 덕분에 LD matrix 없이 계산할 수 있다. 공개 LD reference가 작은 집단에서 LD 불일치 때문에 생기는 false positive를 피할 수 있어서 이것을 기본으로 삼았다. 가정 1이 맞지 않는 locus를 위한 선택 경로는 아래 "여러 signal이 있는 locus"에 있다.

### Likelihood

Wakefield의 approximate Bayes factor를 쓴다([Wakefield 2009](https://doi.org/10.1002/gepi.20359)) (not read in full).

```latex
\mathrm{BF}_j = \sqrt{\frac{V_j}{V_j + W}}\;\exp\!\left(\frac{z_j^2}{2}\cdot\frac{W}{V_j + W}\right)
```

- W의 기본값은 case-control 형질(log odds ratio scale)에서 0.04(표준편차 0.2), 정량 형질(형질의 표준편차 단위)에서 0.0225(표준편차 0.15)다. coloc이 쓰는 기본값과 같다([Giambartolomei 2014](https://doi.org/10.1371/journal.pgen.1004383)) (not read in full). Config로 바꿀 수 있다.
- SE가 없고 z, 표본 수 N, allele frequency p\_j만 있으면 V\_j를 아래처럼 근사한다. phi는 case 비율이다.

```latex
V_j \approx \frac{1}{2 N p_j (1 - p_j)} \;\;\text{(quantitative)},\qquad
V_j \approx \frac{1}{2 N \phi (1 - \phi)\, p_j (1 - p_j)} \;\;\text{(case-control)}
```

- 모든 계산은 log scale에서 하고 합은 logsumexp로 구한다. z가 커도 overflow가 나지 않아야 한다.

### Prior

```latex
\pi_j(\theta) = \frac{\exp(s_j)}{\sum_{k \in C_l} \exp(s_k)},\qquad s_j = \sum_{m} \theta_m a_{jm}
```

theta가 모두 0이면 uniform prior다.

### Posterior와 evidence ledger

```latex
\alpha_j = \frac{\pi_j\,\mathrm{BF}_j}{\sum_{k \in C_l} \pi_k\,\mathrm{BF}_k}
```

Prior의 분모는 약분되므로 다음 항등식이 성립한다. 이것이 evidence ledger다.

```latex
\log \alpha_j \;=\; \underbrace{\log \mathrm{BF}_j}_{\text{GWAS evidence}} \;+\; \underbrace{\sum_m \theta_m a_{jm}}_{\text{prior terms}} \;-\; \underbrace{\log Z_l}_{\text{locus normalizer}},\qquad Z_l = \sum_{k \in C_l} \exp\!\left(s_k + \log \mathrm{BF}_k\right)
```

- 첫 항은 GWAS 통계량만의 증거다.
- 둘째 항은 annotation 하나하나의 기여로 나뉜다. AlphaGenome에서 온 것과 관측 context에서 온 것이 따로 보인다.
- 셋째 항은 같은 locus의 모든 variant에 공통이다. 경쟁 variant가 강할수록 커진다.

같은 locus의 두 variant를 비교하면 정규화 항이 사라져서 해석이 가장 쉽다.

```latex
\log\frac{\alpha_j}{\alpha_k} = \left(\log \mathrm{BF}_j - \log \mathrm{BF}_k\right) + \sum_m \theta_m \left(a_{jm} - a_{km}\right)
```

Uniform prior로 구한 posterior를 alpha^0이라 하면 prior가 만든 변화는 다음과 같다.

```latex
\log \alpha_j - \log \alpha^{0}_j = s_j - \log \sum_{k \in C_l} \alpha^{0}_k \exp(s_k)
```

가정 1 아래에서 PIP는 alpha와 같다. 95% credible set은 alpha를 큰 순서로 더해 0.95 이상이 되는 가장 작은 집합이다. Ledger의 단위는 자연로그이고 card에는 log10 값도 함께 적는다. Uniform prior 기준선은 조회가 필요 없으므로 window 전체에서 계산하고(`alpha_uniform`), mode와 무관하게 항상 함께 출력한다. Card, credible set 비교, `prior_dominated` 표지, 검증 V3은 모두 이 window 기준 값을 쓴다. 위 식의 alpha^0은 C\_l 안에서 다시 정규화한 값이고 항등식 검산에만 쓴다. 후보를 local prior로 고르기 때문에 uniform 질량의 일부가 C\_l 밖에 남을 수 있다. 그 크기를 locus마다 `uniform_mass_outside`로 기록한다.

### 후보 집합과 two-pass 계산

Annotation을 두 종류로 나눈다. Local annotation은 bundle과 local file만으로 모든 variant에 대해 계산할 수 있다. Lookup annotation은 AlphaGenome 조회가 필요하다.

1. Pass 1. Locus window의 모든 variant에 대해 local annotation만으로 1차 posterior alpha^(1)을 계산한다. 이때 가중치는 mode와 무관하게 bundle의 고정값을 쓴다.
2. 후보 선정. alpha^(1)을 큰 순서로 더해 `candidate_coverage`(기본 0.999) 이상이 되는 가장 작은 집합을 C\_l로 한다. Locus당 상한(기본 1,000)과 실행 전체 상한(기본 60,000)이 있다. 전체 상한을 넘으면 모든 locus의 coverage를 같은 값으로 낮춰서 맞춘다.
3. Pass 2. C\_l의 variant만 AlphaGenome에서 조회하고, 최종 prior와 posterior를 C\_l 위에서 계산한다.

따라서 최종 posterior는 “causal variant가 C\_l 안에 있다”는 조건 아래의 확률이다. 이 조건이 깨질 확률에는 상한이 있다. Lookup annotation의 가중치를 0 이상으로 제한하고 그 합의 최댓값을 R이라 하면, window 전체로 model을 넓혔을 때 C\_l 밖 variant가 갖는 posterior 질량은 다음을 넘지 않는다.

```latex
P(\text{causal} \notin C_l) \;\le\; \frac{m_{\text{out}}\, e^{R}}{m_{\text{out}}\, e^{R} + (1 - m_{\text{out}})},\qquad m_{\text{out}} = 1 - \sum_{k \in C_l} \alpha^{(1)}_k
```

최악의 경우는 C\_l 밖 variant가 모두 lookup annotation 최댓값을 갖고 C\_l 안 variant가 모두 0을 가질 때다. 기본값(R = log 8, coverage 0.999)에서 이 상한은 0.8%다. Locus마다 이 값을 계산해 `excluded_mass_bound`로 기록하고, 0.05를 넘으면 `coverage_low` 표지를 붙인다. Atlas 처리율이 충분하다고 측정되면 `sequence.scope: all`로 window 전체를 조회해서 이 근사를 없앨 수 있다.

상한을 계산할 때 R에는 실제로 쓰인 lookup 가중치의 합을 넣는다. `eb` mode에서는 local 가중치가 pass 1에서 쓴 고정값과 달라지므로, 수렴한 local 가중치로 window 전체의 posterior(lookup 항 없이)를 다시 계산해서 m\_out을 구한다. Local annotation은 window의 모든 variant에 있으므로 이 계산에는 조회가 필요 없다. `fixed` mode에서는 pass 1의 값과 같다.

### Annotation 기본 집합

| 이름 | 종류 | 정의 | 값 |
| --- | --- | --- | --- |
| `ctx_active` | Local | Variant가 놓인 cCRE가 형질에 맞는 세포 유형 묶음에서 보이는 관측 활성의 quantile. Accessibility(ATAC 또는 DNase)와 H3K27ac 가운데 큰 값. cCRE 밖이면 0 | 0 \~ 1 |
| `e2g_linked` | Local | 그 element가 같은 세포 유형 묶음에서 기준 점수 이상의 enhancer-gene link를 가지면 1 | 0 또는 1 |
| `coding_splice` | Local | Protein-coding exon 안이거나 splice site에서 2 bp 이내이면 1 | 0 또는 1 |
| `ag_impact` | Lookup | AlphaGenome 효과 크기를 0 \~ 1로 옮긴 값. Genome-wide quantile q가 0.9 미만이면 0, 그 위는 (q − 0.9) / 0.1 | 0 \~ 1 |
| `ag_x_ctx` | Lookup | `ag_impact`와 `ctx_active`의 곱. "활성인 자리에서 일어나는 sequence 효과"를 뜻한다 | 0 \~ 1 |

- `ag_impact`의 source는 config로 고른다. `avi`(기본)는 Atlas의 AVI score를 쓴다. `context_max`는 형질에 맞는 세포 유형 묶음의 track에서 quantile score 절댓값의 최댓값을 쓴다.
- Score를 0 \~ 1로 옮기는 변환은 실행마다 달라지면 안 된다. 단조 함수여야 하고, 절단점은 version을 붙여 고정한다. AVI의 정확한 절단점은 Atlas field 정의를 확인한 뒤 정한다(미확인).
- Atlas는 hg38의 가능한 모든 SNV를 담고 있으므로 점수가 없는 경우는 Atlas에 없는 indel과 조회 실패다. 이런 variant는 먼저 live variant scoring으로 보충한다(기본 상한 500개). 그래도 점수가 없으면 lookup 항을 같은 locus에서 조회된 후보들의 중앙값으로 채우고(조회된 후보가 없으면 0) `backend_missing` 표지를 붙인다.
- 다섯 개로 제한한 이유는 anti-goal X4다. 서로 다른 종류의 증거 하나에 annotation 하나를 대응시켰다. 선택 annotation으로 `conservation`(phyloP quantile)을 둘 수 있지만 기본은 꺼 둔다.
- 모든 annotation은 분석 대상 GWAS와 독립인 자료에서 만든다. 세포 유형 묶음을 그 GWAS의 enrichment로 자동 선택한 경우에는 결과에 그 사실을 적는다.

### 가중치 theta의 mode

| Mode | theta의 출처 | 쓰임 |
| --- | --- | --- |
| `uniform` | 0 | 기준선. 조회가 필요 없으므로 항상 window 전체에서 계산한다 |
| `fixed` (기본) | Bundle의 `theta_frozen.json` | 일반 사용 |
| `eb` | 분석 대상 GWAS에서 empirical Bayes로 추정 | Locus가 충분히 많은 GWAS에서 선택 사용 |

제약은 모든 mode에 공통이다. Lookup 가중치는 0 이상이고 `ag_impact`는 log 10 이하, `ag_x_ctx`는 log 2 이하다. 따라서 R은 log 20을 넘지 않는다. Local 가중치의 절댓값은 log 50 이하다.

`eb` mode는 기본적으로 local 가중치만 추정하고 lookup 가중치는 고정값으로 둔다. 따라서 기본 동작에서는 어떤 mode도 AlphaGenome output으로 parameter를 추정하지 않는다(G8). Lookup 가중치까지 추정하려면 `prior.eb_include_lookup: true`를 명시해야 한다. 이 설정은 약관상 허용된다는 것을 사용자가 직접 확인한 경우에만 쓰도록 문서에 적는다.

`theta_frozen`의 local 가중치는 v2.0에서 공개 GWAS panel로 추정한다(사용자 결정, 2027-01-01). 절차는 아래 “Panel 추정”에 있다. Lookup 가중치는 약관 확인 전까지 사전 지정값으로 둔다. 아래 표가 사전 지정값이다. Lookup 가중치에는 이 값을 그대로 쓴다. Local 가중치에는 panel 추정이 끝나기 전의 개발과 test에서 쓰는 초기값으로, 그리고 추정의 시작점 가운데 하나로 쓴다. 추정치가 아니라 보수적으로 잡은 값이다.

| Annotation | 사전 지정 theta | Prior odds 배수 |
| --- | --- | --- |
| `ctx_active` | log 3 = 1.10 | 3 |
| `e2g_linked` | log 1.5 = 0.41 | 1.5 |
| `coding_splice` | log 10 = 2.30 | 10 |
| `ag_impact` | log 4 = 1.39 | 4 |
| `ag_x_ctx` | log 2 = 0.69 | 2 |

이 값에서 non-coding variant가 받을 수 있는 prior odds는 최대 약 36배다. Local 가중치가 panel 추정값으로 바뀌면 이 수치도 달라지므로 다시 계산해 bundle에 적는다. 민감도 분석으로 모든 가중치를 절반과 두 배(상한을 넘으면 상한)로 바꾼 결과를 함께 계산하고, 1위 variant가 바뀌는 locus에 `theta_sensitive` 표지를 붙인다. 가중치를 검증 결과를 보고 고치면 그 검증은 더 이상 독립이 아니다. 그래서 추정, 검증, 최종 holdout에 쓰는 chromosome을 처음부터 나눠 둔다(아래 “Panel 추정”).

### Empirical Bayes 추정

구현 후 정정(2027-01-02, 사용자 확인): 합을 구하는 범위를 후보 집합에서 window 전체로 바꾸고 holdout 규칙을 검정으로 바꿨다. 이유는 이 절에 적었다.

`eb` mode는 local 가중치 theta\_loc(`ctx_active`, `e2g_linked`, `coding_splice`)을 아래 목적함수를 최대화해서 구한다. Panel 추정의 목적함수를 분석 대상 GWAS의 locus에 적용한 것이다.

```latex
\ell(\theta_{\text{loc}}) = \sum_{l \in \mathcal{L}^{\text{est}}} \log \sum_{j \in \mathcal{W}_l} \pi_j(\theta_{\text{loc}})\,\mathrm{BF}_j \;-\; \frac{\lambda}{2}\lVert\theta_{\text{loc}}\rVert_2^2
```

L^est는 chr8과 chr22에 있지 않은 locus의 집합이고, W\_l은 locus l의 window에 있는 모든 variant다. pi\_j는 local annotation만으로 만들고 W\_l 위에서 정규화한다. Lookup 가중치는 추정하지 않고 `theta_frozen`의 값을 쓴다.

Penalty를 뺀 부분을 l\_0이라 하면 gradient와 Hessian은 다음과 같다. 기댓값과 공분산은 locus의 window 안에서 local annotation vector a에 대해 구하고, alpha는 이 prior로 계산한 window 위의 posterior다.

```latex
\nabla \ell_0(\theta_{\text{loc}}) = \sum_l \left( \mathbb{E}_{\alpha}[a] - \mathbb{E}_{\pi}[a] \right),\qquad
\nabla^2 \ell_0(\theta_{\text{loc}}) = \sum_l \left( \mathrm{Cov}_{\alpha}[a] - \mathrm{Cov}_{\pi}[a] \right)
```

Gradient는 “posterior가 보는 annotation 평균”과 “prior가 보는 annotation 평균”의 차이다. Hessian이 두 공분산의 차이이므로 l\_0은 일반적으로 concave가 아니다.

합을 후보 집합 C\_l에서 구하던 처음 정의는 쓰지 않는다. C\_l 위에서 정규화한 prior를 pi^C, window 위에서 정규화한 prior를 pi^W라 하면 locus 항이 다음과 같이 나뉜다.

```latex
\log \sum_{j \in C_l} \pi^{C}_j(\theta)\,\mathrm{BF}_j \;=\; \log \sum_{j \in C_l} \pi^{\mathcal{W}}_j(\theta)\,\mathrm{BF}_j \;-\; \log \sum_{j \in C_l} \pi^{\mathcal{W}}_j(\theta)
```

둘째 항은 prior가 후보 집합에 두는 질량의 log다. 후보는 고정 local prior로 골랐으므로 annotation이 있는 variant가 후보에 더 많이 들어 있다. 그래서 annotation의 가중치를 키우면 둘째 항이 커지고 목적함수는 그만큼 깎인다. 후보 위의 추정은 가중치를 낮은 쪽으로 치우치게 한다. Window 전체에서는 이 항이 0이다.

규칙은 다음과 같다.

- Ridge penalty lambda의 기본값은 1이다. theta에 표준편차 1인 정규 prior를 두는 것과 같다.
- 최적화는 위 제약을 box constraint로 넣은 L-BFGS-B로 하고 시작점은 0이다. `theta_frozen`에서 시작한 결과와 비교해서 objective가 더 높은 쪽을 택하고, 두 해가 다르면 `multiple_optima`를 기록한다.
- 추정에는 chr8과 chr22의 locus를 쓰지 않는다. 남은 locus가 30개 미만이면 EB를 거부하고 `fixed`로 실행한다(`too_few_loci`).
- 불확실성은 locus 단위 bootstrap(200회, seed 고정)의 95% percentile 구간으로 보고한다.
- Holdout 점검. chr8과 chr22의 locus마다 window 위의 log marginal likelihood를 `uniform`(theta\_loc = 0), `fixed`(고정 local 가중치), `eb`(추정값)에 대해 계산한다. 다음 두 조건이 모두 성립할 때만 추정값을 버리고 `fixed`로 되돌린다(`holdout_worse_than_uniform`). 첫째, holdout locus에 대한 단측 paired t-test(유의수준 0.05)에서 `eb`가 `uniform`보다 유의하게 낮다. 둘째, `fixed`의 평균이 `eb`의 평균보다 높다. Holdout locus가 2개 미만이면 검정하지 않고 추정값을 쓴다.
- 처음 규칙(“`eb`가 `uniform`보다 낮으면 `fixed`”)을 버린 이유: 참값이 0에 가까운 경우 `eb`와 `uniform`의 차이는 0 근처에서 부호가 우연히 갈리므로, 부호만 보면 옳은 추정값을 자주 버린다. 그때 대신 쓰게 되는 고정 가중치는 셋 가운데 가장 맞지 않는 값이다. 구현 중의 simulation에서 확인했고 수치는 구현 기록에 있다.
- Holdout locus는 이렇게 추정값과 고정 가중치 사이의 선택에 쓰인다. 따라서 선택된 가중치의 holdout 점수는 독립 검증이 아니다. 이 문장을 `m5_theta.json`과 summary에 그대로 적는다.
- 추정 뒤 실제로 쓸 가중치로 `excluded_mass_bound`를 다시 계산한다. 0.05를 넘는 locus가 전체의 10%를 넘으면 EB 결과를 쓰지 않고 `fixed`로 되돌린다(`coverage_bound`).
- `prior.eb_include_lookup: true`이면 둘째 단계로 lookup 가중치를 추정한다. Lookup 점수는 후보에만 있으므로 후보 집합 위에서, local 가중치를 첫 단계의 추정값에 고정하고 추정한다. 위에서 본 치우침이 이 단계에는 남으므로 결과는 근사이고 그렇게 기록한다. 이 단계의 holdout 점검은 lookup 가중치 0과 비교하며, 그 결과와 무관하게 local 추정값은 유지한다. 이 단계가 추정값을 내면 산출물에 “AlphaGenome output으로 parameter를 추정했다”는 고지를 붙인다.
- 해석상의 주의. Window에서 lookup 항 없이 구한 local 가중치는 주변(marginal) 가중치다. `ctx_active`의 추정값에는 lookup 점수와의 상호작용(`ag_x_ctx`)이 평균적으로 주는 효과가 이미 들어 있다. 여기에 사전 지정 lookup 가중치를 더하면 그 부분을 겹쳐 셀 수 있다. 겹침의 크기는 lookup 가중치의 상한(R은 log 20 이하)으로 제한된다. `ag_x_ctx`를 0으로 둔 민감도 분석은 v2.0에 넣지 않았고 남은 항목에 있다.

### Panel 추정

v2.0에서 panel로 추정한다는 것은 사용자 결정이고, 아래 세부는 Claude 결정이다.

`theta_frozen`의 local 가중치 세 개(`ctx_active`, `e2g_linked`, `coding_splice`)를 공개 GWAS 여러 개에서 추정한다. 위 empirical Bayes의 목적함수를 여러 형질에 걸쳐 합친 것이고, locus 안에서 annotation의 enrichment를 추정하는 fgwas([Pickrell 2014](https://doi.org/10.1016/j.ajhg.2014.03.004)) (not read in full)와 같은 계열이다. 저자가 bundle을 만들 때 한 번 실행해서 결과를 bundle에 싣는다. 일반 사용자의 실행 경로에는 들어가지 않는다.

```latex
\ell_{\text{panel}}(\theta_{\text{loc}}) = \sum_{t \in \mathcal{T}} \; \sum_{l \in \mathcal{L}^{\text{est}}_t} \log \sum_{j \in \mathcal{W}_l} \pi_j(\theta_{\text{loc}})\,\mathrm{BF}_j \;-\; \frac{\lambda}{2}\lVert\theta_{\text{loc}}\rVert_2^2
```

여기서 T는 panel의 형질 집합, L\_t^est는 형질 t의 locus 가운데 추정용 chromosome에 있는 것, W\_l은 locus l의 window에 있는 모든 variant다. pi\_j는 local annotation만으로 만들고 W\_l 위에서 정규화한다.

- AlphaGenome을 쓰지 않는다. Prior에는 local annotation만 들어가고 조회는 한 건도 하지 않는다. 따라서 panel 추정은 AlphaGenome output으로 어떤 parameter도 추정하지 않는다(G8). 합을 후보 집합이 아니라 window 전체에서 구하므로 two-pass 근사도 없다.
- 이렇게 구한 local 가중치는 lookup 항이 없는 model에서의 값이다. 여기에 lookup 항을 더하면 서로 상관된 증거를 일부 겹쳐 셀 수 있다. 겹침의 크기는 lookup 가중치의 상한(R은 log 20 이하)으로 제한되고, 실제 영향은 검증 V1과 V6으로 판정한다.
- Chromosome 분리. 추정에는 홀수 상염색체만 쓴다. 검증에는 chr8과 chr22를 뺀 짝수 상염색체를 쓴다. chr8과 chr22는 최종 holdout으로 남겨, 가중치와 annotation 집합을 확정한 뒤에 한 번만 본다. Project 규칙(chr8과 chr22는 학습과 추정에 쓰지 않는다)과 맞는다.
- 형질 분리. Reference workload와 같은 형질의 GWAS는 panel에 넣지 않는다. 그래서 검증 V6은 reference workload의 모든 locus를 쓸 수 있다. Panel에 들어간 형질의 GWAS를 다른 검증에 쓸 때는 검증용 chromosome의 locus만 쓴다. 양성 대조 locus(V5)의 window는 어느 chromosome에 있든 추정에서 뺀다.
- Panel 조건. 형질 10개 이상(목표 15 \~ 25개), 추정용 chromosome의 locus 합계 1,000개 이상, 세포 유형 묶음 계열 3개 이상이다. 형질마다 추정용 chromosome에 genome-wide significant locus가 20개 이상 있어야 한다. Summary statistics가 공개되어 있고 license가 추정값의 재배포를 막지 않아야 한다. 주 대상이 EAS이므로 EAS GWAS를 포함한다.
- 세포 유형 묶음은 형질마다 문헌 지식으로 미리 정하고 `panel_traits.tsv`에 근거와 함께 적는다. 그 GWAS의 enrichment로 묶음을 고르지 않는다. 같은 data로 묶음을 고르고 가중치까지 추정하면 `ctx_active`의 가중치가 부풀기 때문이다. 미리 정할 근거가 없는 형질은 panel에 넣지 않는다.
- 형질마다 locus는 유의한 순서로 300개까지만 쓴다(M1의 상한). Locus가 많은 형질 하나가 추정을 지배하지 않게 하려는 것이다.
- 최적화는 empirical Bayes와 같다. L-BFGS-B, box constraint, ridge lambda 1을 쓰고 0과 사전 지정값 두 곳에서 시작해 `multiple_optima`를 기록한다.
- 불확실성은 2단계 bootstrap(형질을 뽑고 그 안에서 locus를 뽑는다. 200회, seed 고정)의 95% 구간으로 낸다. 형질을 하나씩 뺀 추정값의 범위, 형질별 추정값, ancestry별 추정값을 함께 보고한다.
- 산출물은 `theta_frozen.json`(local 가중치의 추정값과 구간, 사전 지정 lookup 가중치, 쓴 chromosome, 목적함수 값, code version), `panel_report.md`, `panel_traits.tsv`, 형질별 추정값 표 `per_trait.tsv`다. 모두 bundle에 들어간다.
- Panel의 GWAS 목록은 사용자가 2027-01-02에 확정했다. 조건을 충족한 후보 24행 전부이고(세포 유형 계열 8개, EAS 8행), `design/v2/panel/panel_traits.tsv`에 있다. 형질마다 GWAS Catalog의 harmonised file(GRCh38)이 하나 있으면 그것을 쓴다. 추정의 실제 실행은 bundle build의 한 단계로 남아 있다.

### 여러 signal이 있는 locus

기본 경로는 locus마다 signal 하나를 가정한다. M1의 locus 정의가 lead variant마다 겹치지 않는 구간을 주므로 멀리 떨어진 signal은 서로 다른 locus가 된다. 같은 구간 안의 2차 signal은 다루지 못한다. 이 경우 PIP가 1차 signal에 몰리고 2차 signal은 보고되지 않는다.

선택 경로로 `finemap.method: susie_rss`를 둔다.

- 표본과 잘 맞는 LD matrix가 필요하다. In-sample LD나 같은 집단의 큰 reference가 아니면 쓰지 않는다.
- SuSiE-RSS([Zou 2022](https://doi.org/10.1371/journal.pgen.1010299)) (not read in full)를 prior weight pi\_j(theta)와 함께 실행한다.
- Single effect e마다 ledger가 같은 형태로 성립한다. log alpha\_ej = log BF\_ej + s\_j − log Z\_e이고 PIP\_j = 1 − prod\_e (1 − alpha\_ej)다. BF\_ej는 다른 effect를 뺀 잔차에서 계산한 값이다.
- LD와 z score의 불일치 진단값과 credible set purity(최소 절대 상관)를 함께 보고한다.
- v2.0에서 이 경로는 `susie` extra다. R의 susieR을 v1의 bridge로 호출한다. Core acceptance 기준에는 들어가지 않는다.

### 진단

| 수준 | 항목 |
| --- | --- |
| Locus | Window variant 수, 후보 수, coverage, `excluded_mass_bound`, lead의 z와 p, credible set 크기(uniform 대 prior), `uniform_mass_outside`, prior가 1위 variant를 바꿨는지, W를 0.25배와 4배로 바꿨을 때 1위 variant가 유지되는지, 가중치를 절반과 두 배로 바꿨을 때 1위 variant가 유지되는지 |
| Variant | `prior_dominated`: `alpha_uniform`이 0.05 미만인데 alpha가 0.5 이상인 경우 |
| 실행 전체 | Locus마다 alpha의 합이 1인지(허용 오차 1e-9), credible set 크기 분포, theta 표, EB의 수렴과 holdout 비교 |

### 이 수치가 말하지 않는 것

- PIP는 가정 1\~4가 성립할 때의 확률이다. Causal variant가 summary statistics에 없거나 signal이 둘 이상이면 해석이 달라진다.
- Prior는 “sequence 효과가 크고 해당 세포 유형에서 활성인 자리가 causal일 가능성이 높다”는 가정을 수치로 옮긴 것이다. 형질과 맞지 않는 세포 유형을 고르면 prior가 잘못된 쪽을 민다.
- Ledger는 model 안에서의 분해다. 실험으로 측정한 인과 기여도가 아니다.

## Module 명세

### 공통 규칙

- 모든 stage는 parquet file과 stage 기록(입력 hash, 해당 config, 행 수, 소요 시간, 경고)을 남긴다. 같은 입력과 config면 다시 계산하지 않는다.
- Variant ID는 hg38 기준 `chr:pos:ref:alt`다. pos는 1-based다. Interval은 BED 관례(0-based, half-open)를 따른다.
- GWAS의 effect allele과 AlphaGenome의 ALT allele은 다를 수 있다. `ea_is_alt`를 보관하고, card에서 방향을 말할 때는 항상 형질을 높이는 allele 기준으로 바꿔 적는다.
- AlphaGenome output에는 sigmoid 같은 변환을 하지 않는다(project 규칙). Raw score와 quantile score를 그대로 저장하고, annotation으로 옮긴 값은 별도 column에 둔다.
- 아래 column 목록은 반드시 있어야 하는 것이다. Builder가 column을 더할 수 있다.

### M0 Harmonize

|  | 내용 |
| --- | --- |
| 입력 | Summary statistics(TSV 또는 CSV, gzip 가능. GWAS Catalog 표준 형식이거나 config의 column mapping), genome build, 형질 유형(case-control 또는 quantitative), 표본 수, case 비율, ancestry 표시, hg38 reference sequence |
| 처리 | Column mapping과 type 변환. hg19면 hg38로 좌표 변환. Reference sequence와 대조해 REF와 ALT를 정하고 어느 allele도 REF와 맞지 않는 행은 제외. z가 없으면 beta와 SE로 계산. SE가 없으면 통계 core의 근사로 V를 계산. 중복 variant는 표본 수가 가장 큰 행만 남김 |
| Filter 기본값 | 상염색체만. Minor allele frequency 0.005 이상. Imputation INFO가 있으면 0.8 이상 |
| 출력 | `m0_variants.parquet`: variant\_id, chrom, pos, ref, alt, ea\_is\_alt, eaf, beta, se, z, v, n, flags |
| 기록 | 단계마다 제외된 행 수와 이유 |

Bayes factor는 z의 제곱만 쓰므로 allele 방향이 뒤집혀도 PIP는 달라지지 않는다. 방향은 card의 효과 방향 서술에만 영향을 준다. Strand를 구분할 수 없는 variant(A/T, C/G)이면서 allele frequency가 0.4 \~ 0.6이면 `direction_ambiguous` 표지를 붙인다.

### M1 Fine-map

Locus 정의(Claude 결정):

1. p가 5e-8 미만인 variant를 유의한 순서로 정렬한다.
2. 가장 유의한 variant를 lead로 잡고, 그 앞뒤 500 kb 안의 유의 variant를 그 lead에 흡수시킨다. 남은 것에서 반복한다.
3. 각 lead의 window는 lead 앞뒤 500 kb다. 이웃 lead의 window와 겹치면 두 lead의 중간점에서 자른다. 따라서 locus는 서로 겹치지 않는다.
4. MHC 영역(hg38 chr6의 25 \~ 34 Mb)에 lead가 있는 locus는 기본으로 제외한다.
5. Locus가 300개를 넘으면 유의한 순서로 300개만 분석하고 그 사실을 기록한다.

|  | 내용 |
| --- | --- |
| 입력 | `m0_variants.parquet`, M3와 M4가 만든 local annotation |
| 처리 | Locus 정의. Window의 모든 variant에 대해 log BF 계산. Pass 1 posterior와 후보 선정(통계 core 참고). Uniform prior posterior 계산 |
| 출력 | `m1_loci.parquet`: locus\_id, chrom, start, end, lead\_variant, lead\_z, n\_variants, n\_candidates, coverage, excluded\_mass\_bound, uniform\_mass\_outside, flags |
|  | `m1_variants.parquet`: locus\_id, variant\_id, log\_bf, alpha\_pass1, alpha\_uniform, is\_candidate |

### M2 Sequence effect lookup

Backend는 같은 interface 뒤에 둔다. 나머지 module은 backend가 무엇인지 모른다.

| Backend | 쓰임 | 비고 |
| --- | --- | --- |
| `atlas` (기본) | 후보 variant 전체의 precomputed score 조회 | `alphagenome` package의 `AtlasClient`를 감싼다. Atlas는 AlphaGenome 1의 score다. 정확한 method와 field는 미확인이므로 adapter 하나에 가둔다 |
| `live` | 상위 variant의 추가 분석(tier 2) | `alphagenome` package의 model client |
| `none` | Network 없이 실행 | Lookup annotation은 모두 0, 모든 variant에 `backend_missing`. Card는 통계와 관측 context만으로 만든다 |

조회 동작:

- Batch 크기와 동시 요청 수는 측정한 뒤 정한다. 실패는 지수 backoff로 5회까지 재시도한다. 그래도 실패한 variant는 목록으로 남기고 `backend_missing`으로 처리한다. Atlas에 없는 variant(주로 indel)는 실패로 세지 않고 통계 core의 규칙대로 보충한다. 요청 오류로 끝내 실패한 비율이 5%를 넘으면 stage를 실패로 끝낸다.
- Local cache의 key는 backend, model version, scorer 집합의 hash, variant ID다. Cache에 있으면 조회하지 않는다.
- API key는 환경 변수에서만 읽는다. Log, manifest, cache 어디에도 쓰지 않는다.

Variant마다 저장하는 것(전체 track을 다 저장하면 너무 크므로 제한한다):

1. AVI score와 `ag_impact`.
2. Output type(accessibility, histone mark, TF binding, expression, splicing 등)마다 quantile score 절댓값이 가장 큰 track과 그 부호.
3. 형질에 맞는 세포 유형 묶음에 속한 track의 score 전부.
4. Quantile score 절댓값 상위 20개 track.
5. Atlas가 제공하면 AVI feature importance 상위 항목과 model 기반 motif 정보.
6. Quantile score 절댓값이 0.99 이상인 TF binding track 전부. Mechanism class `tf_binding`의 판정에 쓴다.

| 출력 | Column |
| --- | --- |
| `m2_variant.parquet` | variant\_id, avi, ag\_impact, ag\_source, backend, model\_version, backend\_missing |
| `m2_tracks.parquet` | variant\_id, output\_type, track\_id, biosample, assay, raw\_score, quantile\_score, in\_context, selected\_by |
| `m2_motifs.parquet` | variant\_id, motif\_id, tf\_names, change(gain 또는 loss), score\_ref, score\_alt, strand, offset, source(local\_scan, atlas, live). Card 대상 variant |
| `m2_live.parquet` | variant\_id, 위치별 attribution 요약, REF와 ALT의 motif 비교, `ag_ref_concordance`. Tier 2 variant만 |

Tier 2는 card 대상 가운데 PIP가 높은 순서로 기본 100개에 대해 한다. 두 가지를 얻는다. 하나는 variant 주변의 in silico mutagenesis로, 어느 염기들이 예측을 움직이는지와 REF와 ALT에서 어떤 motif가 생기거나 깨지는지다. 다른 하나는 reference allele에 대한 AlphaGenome 예측과 M3의 관측 신호가 그 element에서 일치하는지다. Tier 2가 실패해도 실행은 실패하지 않고 card에 표지만 남는다.

Motif 변화는 Atlas에 의존하지 않고 local에서 계산한다(Claude 결정). Card 대상 variant마다 REF와 ALT sequence를 bundle의 `motifs/`에 있는 JASPAR CORE vertebrates non-redundant position weight matrix로 양쪽 strand에서 scan한다. Scan 범위는 variant를 포함하는 모든 위치다(길이 L인 matrix면 앞뒤 L − 1 bp). 한쪽 allele에서만 기준 점수를 넘으면 gain 또는 loss로 기록한다. 기준 점수는 matrix마다 균등 배경에서 p = 1e-4에 해당하는 값이고 bundle build 때 계산해 함께 둔다(잠정). 구현은 numpy로 하고 외부 motif 도구에 의존하지 않는다. 이 scan은 network 없이 실행 순서의 7단계에서 card 대상 전체에 대해 한다. Atlas나 tier 2가 motif 정보를 주면 `source`를 구분해서 함께 저장한다. Scan 결과는 sequence상의 일치일 뿐이고 그 TF가 실제로 결합한다는 뜻이 아니다. Card에 이 점을 적는다.

`ag_ref_concordance`는 다음과 같이 정의한다(Claude 결정). Tier 2 variant마다 reference sequence에 대한 track 예측을 한 번 받는다. 형질에 맞는 묶음의 biosample과 assay가 ENCODE ontology로 대응되는 track을 고른다. 예측 window 안의 cCRE마다 예측 신호(element 구간의 평균)와 M3의 관측 quantile을 짝지어 Spearman 순위 상관을 구하고, variant가 놓인 element에 대해서는 두 순위의 차이도 기록한다. 상관이 0.5 미만이거나 순위 차이가 window 안 cCRE 수의 절반을 넘으면 `ag_ref_discordant`를 붙인다(기준은 잠정). 대응되는 track이 없으면 계산하지 않고 그 사실을 적는다. AlphaGenome은 ENCODE track으로 학습되었으므로 이 값은 독립 검증이 아니다. 예측과 bundle 자료가 같은 자리를 가리키는지 보는 정합성 점검이다.

### M3 Observed context

|  | 내용 |
| --- | --- |
| 입력 | Bundle의 cCRE table, cCRE와 biosample별 신호 quantile, biosample을 세포 유형 묶음으로 나눈 표, compartment table(있으면) |
| 처리 | Variant와 cCRE의 겹침 계산. 묶음 안 biosample의 quantile을 평균해서 mark별 값을 구함. `ctx_active` 계산 |
| 출력 | `m3_context.parquet`: variant\_id, ccre\_id, ccre\_class, q\_access, q\_h3k27ac, q\_h3k4me1, q\_h3k4me3, q\_h3k27me3, q\_ctcf, ctx\_active, top\_biosamples, compartment, n\_biosamples\_in\_group |

세포 유형 묶음은 config의 `context.groups`로 정한다. 명시하는 것을 권장한다. `auto`로 두면 uniform prior posterior 질량이 각 묶음의 활성 cCRE에 몰린 정도(enrichment)를 locus bootstrap(2,000회)과 함께 계산해서 표로 내고, 다음 규칙으로 묶음 하나를 고른다(구현 후 정정, 2027-01-02). 모든 묶음에 동시에 성립하는 단측 97.5% 하한(log scale에서 bootstrap-t 통계량의 묶음 간 최댓값으로 구한다)이 1을 넘는 묶음 가운데 enrichment가 가장 큰 것을 쓴다. 묶음별 95% percentile 구간도 표에 나오지만 선택에는 쓰지 않는다. 묶음이 많을수록, 신호가 없어도 어느 한 묶음의 구간 하한이 1을 넘을 확률이 커지기 때문이다. `auto`의 표는 chr8과 chr22 밖의 locus로만 계산하고, 그런 locus가 10개 미만이면 고르지 않는다. 고른 묶음이 모든 variant의 `ctx_active`와 `ag_x_ctx`를 정하므로 묶음 선택도 추정의 일부이고, chr8과 chr22는 추정에 쓰지 않기 때문이다(Claude 결정, 사용자 확인 필요). 조건을 만족하는 묶음이 없으면 모든 묶음의 최댓값을 쓰고 `context_unresolved`를 기록한다. Enrichment 표는 묶음을 명시한 경우에도 참고용으로 항상 출력하며, 그때는 모든 locus로 계산한다.

묶음의 단위는 세포 유형 계열이다(예: `b_cell`, `t_cell`, `monocyte`, `erythroid`, `hepatocyte`, `adipocyte`). Bundle은 ENCODE의 모든 biosample의 신호를 담는다. 묶음 초안은 ENCODE metadata(ontology와 biosample 분류)에서 자동으로 만들고, reference workload와 양성 대조 locus에 필요한 묶음만 손으로 다듬는다(Claude 결정). `context.groups`에 여러 묶음을 적으면 그 biosample을 합쳐 한 묶음으로 다룬다. `context.groups: all`은 묶음별 값의 최댓값을 쓴다. 맞는 묶음이 없는 분석과 검증 V1에 쓴다.

### M4 Gene link

|  | 내용 |
| --- | --- |
| 입력 | Bundle의 enhancer-gene link table(ENCODE-rE2G), GENCODE의 gene, TSS, exon, splice site table |
| 처리 | Variant가 놓인 element의 link를 찾음. 형질에 맞는 묶음의 biosample에서 온 link를 우선하고, 없으면 전체 biosample에서 찾아 표지를 붙임. Gene마다 최고 점수로 집계. Link가 없으면 가까운 protein-coding TSS 3개를 거리와 함께 기록. `coding_splice` 계산 |
| 출력 | `m4_links.parquet`: variant\_id, gene\_id, gene\_symbol, link\_source(re2g, distance, coding), score, n\_biosamples, distance\_to\_tss, rank |

Hi-C는 여기서 쓰인다. rE2G의 link 점수가 3D contact를 feature로 쓰기 때문에 Hi-C를 따로 feature로 만들지 않는다. Compartment는 M3에서 card의 서술 항목으로만 쓴다.

### M5 Integrate

|  | 내용 |
| --- | --- |
| 입력 | M1 \~ M4의 출력, theta |
| 처리 | Annotation matrix 조립, prior, posterior(`uniform`은 항상, 그리고 선택한 mode), credible set, ledger, 진단 |
| 출력 | `m5_posterior.parquet`: locus\_id, variant\_id, log\_bf, annotation 값 column들, 항목별 기여 column들(theta\_m × a\_jm), prior\_score, log\_z\_locus, log\_alpha, alpha, alpha\_uniform, pip, in\_cs95, in\_cs95\_uniform, rank, flags |
|  | `m5_loci.parquet`: 통계 core의 locus 진단 |
|  | `m5_theta.json`: mode, theta, 구간, 제약, holdout 비교, 민감도 분석 요약, bundle version |
| 불변식 | Ledger 항의 합과 log\_alpha의 차이가 1e-9 이하. Locus마다 alpha의 합이 1 |

### M6 Mechanism card

다음 section에 따로 적는다.

### M7 Validate

개발과 release 때만 쓰는 command다. 공개 benchmark와 simulation으로 “Test, 검증, acceptance 기준”의 항목을 계산하고 `validation_report.md`와 수치 table을 낸다. 일반 사용자의 실행 경로에는 들어가지 않는다.

## Mechanism card 명세

### Card를 만드는 대상

- Locus마다 95% credible set 안에서 PIP가 0.1 이상인 variant. 그런 variant가 없으면 PIP 상위 3개.
- 실행 전체 상한은 500장이다. 넘으면 PIP 순으로 자른다.
- Locus마다 `locus_report.md`를 만든다. 후보 variant 표(PIP, uniform PIP, ledger 항, mechanism class, gene)와 credible set 비교가 들어간다.
- 실행 전체에 대해 `summary.md`를 만든다. Locus 표, theta 표, 진단 요약, 표지 집계가 들어간다.

### Card의 7개 영역

| 영역 | 내용 | 출처 |
| --- | --- | --- |
| 1. 통계 증거 | z, p, 형질을 높이는 allele, log BF, PIP(prior와 uniform), credible set 크기와 순위 | M0, M1, M5 |
| 2. Evidence ledger | log alpha의 항목별 분해(자연로그와 log10). 같은 locus의 다음 순위 variant와의 비교 | M5 |
| 3. 분자 효과 | Output type마다 효과가 가장 큰 track, 세포 유형, 방향(형질을 높이는 allele 기준), quantile. AVI score | M2 |
| 4. Sequence 원인 | 생기거나 깨지는 motif와 해당 TF. Tier 2면 attribution 요약 | M2 |
| 5. 관측 context | cCRE class, mark별 관측 quantile, 가장 활성인 biosample, compartment | M3 |
| 6. Target gene | 연결된 gene 순위, 점수, 근거 종류, TSS까지 거리 | M4 |
| 7. 신뢰도 표지 | 아래 표의 표지와 그 뜻 | 전체 |

### Mechanism class

규칙으로 정한다. 위에서부터 처음 만족하는 class를 붙인다. Class는 가설의 분류이며 검증된 mechanism이 아니다. Card 첫 줄에 이 문장을 적는다.

조건에 쓰는 두 용어를 먼저 정한다. "강한 sequence 효과"는 형질에 맞는 묶음에 속한 track에서 해당 output의 quantile 절댓값이 0.99 이상이라는 뜻이다. 묶음에 그 output의 track이 없으면 전체 track에서 판정하고 card에 그 사실을 적는다. 묶음이 정해지지 않은 실행(`context_unresolved` 또는 `all`)에서는 `ag_impact`가 0.9 이상인 것으로 대신한다. "활성"은 `ctx_active`가 0.5 이상이라는 뜻이다.

| Class | 조건 |
| --- | --- |
| `coding` | Protein-coding exon 안 |
| `splicing` | Splice site에서 2 bp 이내이거나 splicing output에 강한 sequence 효과 |
| `promoter_activity` | Promoter 계열 cCRE 안이고 활성이며, accessibility, histone mark, expression output 가운데 하나에 강한 sequence 효과 |
| `enhancer_activity` | Enhancer 계열 cCRE 안이고 활성이며, 같은 output 가운데 하나에 강한 sequence 효과 |
| `tf_binding` | Motif 변화가 있고 그 TF의 binding output quantile 절댓값이 0.99 이상. TF binding track은 세포 유형이 적으므로 묶음 밖 biosample도 허용하고 그 biosample을 card에 적는다 |
| `effect_in_active_element` | `ag_impact`가 0보다 크고 활성이지만 위 조건에는 못 미침 |
| `predicted_only` | `ag_impact`가 0보다 크지만 활성이 아님 |
| `context_only` | 활성이지만 `ag_impact`가 0 |
| `unexplained` | 위 어느 것도 아님 |

앞의 다섯 class에 들지 않은 variant는 `ag_impact`가 0보다 큰지와 활성인지의 네 조합 가운데 정확히 하나에 속하므로, 모든 variant가 class 하나를 받는다.

기준값 0.99, 0.9, 0.5는 잠정값이다(Claude 결정). Config로 바꿀 수 있고 card에 적용된 값을 적는다.

### 신뢰도 표지

| 표지 | 뜻 | 조건 |
| --- | --- | --- |
| `prior_dominated` | Prior가 없으면 유력하지 않은 variant다 | Uniform posterior가 0.05 미만인데 posterior가 0.5 이상 |
| `close_competitor` | 같은 locus에 posterior가 비슷한 variant가 있다 | 다음 순위 variant의 posterior가 절반 이상 |
| `predicted_not_observed` | 예측 효과는 큰데 그 자리가 관측상 비활성이다 | Class가 `predicted_only` |
| `context_mismatch` | 효과가 가장 큰 세포 유형이 형질의 묶음에 속하지 않는다 | 저장된 상위 20개 track에 묶음 소속 track이 없음 |
| `direction_conflict` | 관련 output끼리 방향이 다르다 | 같은 세포 유형에서 accessibility와 H3K27ac의 부호가 반대 |
| `ag_ref_discordant` | Reference allele 예측과 관측 신호가 어긋난다 | Tier 2 variant에서 상관이 0.5 미만이거나 순위 차이가 절반을 넘을 때 |
| `direction_ambiguous` | Allele 방향을 확정할 수 없다 | M0 |
| `backend_missing` | AlphaGenome 점수가 없다 | M2 |
| `coverage_low` | 후보 집합 밖에 남은 질량의 상한이 크다 | `excluded_mass_bound`가 0.05 초과 |
| `single_signal_assumed` | 2차 signal을 확인하지 않았다 | 기본 경로에서는 항상 |
| `w_sensitive` | W를 바꾸면 1위 variant가 바뀐다 | M5 |
| `link_fallback` | Gene 연결이 거리 기반이다 | M4 |
| `theta_sensitive` | 가중치를 절반이나 두 배로 바꾸면 1위 variant가 바뀐다 | M5 |

### 형식

- `cards/<locus_id>/<variant_id>.json`이 원본이다. `card_schema` version을 갖고, 영역마다 값을 가져온 stage 출력 file 이름을 `source`로 적는다.
- `cards/<locus_id>/<variant_id>.md`는 JSON에서 고정 template으로 만든다. 문장은 field 값을 끼워 넣는 template 문장뿐이다. 표와 문장만 쓰고 ASCII 그림은 쓰지 않는다.
- AlphaGenome output이 들어간 card와 보고서 끝에는 AlphaGenome Output Terms 고지를 자동으로 붙인다. 정확한 문구는 약관에서 가져온다.

### 형식 예시

아래 값은 형식을 보여 주려고 지어낸 것이며 계산 결과가 아니다. Variant도 가상이다. Ledger의 수치는 서로 맞도록 만들었다(18.42 + 2.65 − 21.32 = −0.25, exp(−0.25) = 0.78).

```markdown
# chrN:1234567:G:A, locus chrN_1234567

Mechanism class: enhancer_activity (가설 분류이며 검증된 mechanism이 아님)
표지: single_signal_assumed

## 1. 통계 증거

| 항목 | 값 |
|---|---|
| z, p | 7.1, 1.2e-12 |
| 형질을 높이는 allele | A |
| PIP (prior 사용) | 0.78, credible set 4개 중 1위 |
| PIP (uniform prior) | 0.30, credible set 9개 중 2위 |

## 2. Evidence ledger

| 항 | 값 (nat) | 값 (log10) |
|---|---|---|
| GWAS evidence (log BF) | 18.42 | 8.00 |
| ctx_active (0.80) | +0.88 | +0.38 |
| e2g_linked (1) | +0.41 | +0.18 |
| ag_impact (0.70) | +0.97 | +0.42 |
| ag_x_ctx (0.56) | +0.39 | +0.17 |
| Locus normalizer | −21.32 | −9.26 |
| 합 (log PIP) | −0.25 | −0.11 |

다음 순위 variant chrN:1239001:C:T와 비교: GWAS evidence는 −0.48로 이 variant가 약간 불리하지만 prior 항의 차이가 +2.35여서 posterior는 6.5배 높다.

## 3. 분자 효과

Accessibility가 B cell 계열 track에서 증가(quantile 0.996). H3K27ac도 같은 방향(0.991). AVI 0.97.

## 4. Sequence 원인

A allele에서 ETS 계열 motif가 생김(local motif scan. Sequence상의 일치이며 결합의 증거는 아님).

## 5. 관측 context

Distal enhancer 계열 cCRE. B cell 묶음에서 accessibility quantile 0.80, H3K27ac 0.74. Compartment A.

## 6. Target gene

1위 GENE1 (rE2G 점수 0.62, TSS까지 48 kb). 2위 GENE2 (0.21, 130 kb).

## 7. 신뢰도 표지

single_signal_assumed: 이 locus에서 2차 signal의 가능성은 확인하지 않았다.
```

## CLI, config, 산출물 layout, provenance

### CLI

Entry point는 v1과 같은 `epispectra`다.

| Command | 하는 일 |
| --- | --- |
| `epispectra init` | 주석이 달린 config template을 쓴다 |
| `epispectra doctor` | 환경 점검. Package, bundle, reference sequence, API key의 존재 여부(값은 출력하지 않음)를 확인하고, 시험 조회로 Atlas 처리율을 측정해 예상 소요 시간을 알려 준다 |
| `epispectra bundle fetch` | Zenodo에서 bundle을 내려받고 checksum을 검증한다 |
| `epispectra bundle verify` | 이미 받은 bundle의 checksum과 version을 확인한다 |
| `epispectra run CONFIG` | M0부터 M6까지 실행한다. `--stage`로 일부만, `--resume`으로 중단된 곳부터 실행한다. `--dry-run`은 locus 수, 후보 수, 예상 조회 수와 시간만 계산한다 |
| `epispectra report RUN_DIR` | 저장된 stage 출력에서 card와 보고서를 다시 만든다 |
| `epispectra validate` | M7. `dev` extra가 있을 때만 |
| `epispectra panel fit` | Panel 추정. 저자가 bundle을 만들 때만 쓴다. `bundle-build` extra가 있을 때만 |

`--dry-run`은 AlphaGenome을 호출하지 않는다. Pass 1까지만 계산해서, 24시간을 넘길 실행인지 미리 알 수 있게 한다.

### Config

YAML 하나다. 읽을 때 schema로 검증하고, 모르는 key는 오류로 처리한다.

```yaml
input:
  sumstats: path/to/sumstats.tsv.gz
  build: hg19            # hg19 또는 hg38
  trait_type: case_control   # case_control 또는 quantitative
  n_total: 100000
  case_fraction: 0.25
  ancestry: EAS
  columns: {chrom: chr, pos: bp, ea: a1, nea: a2, beta: beta, se: se, eaf: frq}
reference:
  genome: path/to/hg38 reference
  bundle: path/to/bundle
loci:
  p_threshold: 5.0e-8
  window_kb: 500
  exclude_regions: [mhc]
  max_loci: 300
finemap:
  method: abf            # abf 또는 susie_rss
  w: auto                # auto면 trait_type에 따라 0.04 또는 0.0225
prior:
  mode: fixed            # uniform, fixed, eb
  ag_source: avi         # avi 또는 context_max
  ridge_lambda: 1.0
  eb_include_lookup: false   # true는 약관 확인 뒤에만
context:
  groups: [b_cell]       # 또는 auto, all
sequence:
  backend: atlas         # atlas, none
  scope: candidates      # candidates 또는 all
  candidate_coverage: 0.999
  max_candidates_per_locus: 1000
  max_lookups: 60000
  live_top_k: 100
  live_fill_max: 500
cards:
  min_pip: 0.1
  max_cards: 500
runtime:
  out_dir: runs
  cache_dir: cache
  threads: 10
  seed: 20270101
```

위 값들은 형식을 보이기 위한 예시다. Key 이름은 builder가 다듬을 수 있지만, 이 문서에서 이름으로 가리킨 설정(`prior.mode`, `prior.ag_source`, `sequence.scope`, `candidate_coverage`, `max_lookups`, `finemap.method`, `context.groups`, `loci.restrict_to`, `prior.eb_include_lookup`, `sequence.live_fill_max`)은 모두 있어야 한다.

### 산출물 layout

```text
runs/<run_id>/
  manifest.json
  config.resolved.yaml
  m0_variants.parquet
  m1_loci.parquet
  m1_variants.parquet
  m2_variant.parquet
  m2_tracks.parquet
  m2_motifs.parquet
  m2_live.parquet
  m3_context.parquet
  m4_links.parquet
  m5_posterior.parquet
  m5_loci.parquet
  m5_theta.json
  cards/<locus_id>/<variant_id>.json
  cards/<locus_id>/<variant_id>.md
  reports/summary.md
  reports/<locus_id>.md
  logs/run.log
```

`run_id`는 시작 시각과 config 및 입력 hash의 앞부분으로 만든다. 산출물은 사용자가 지정한 `out_dir` 아래에만 쓴다. 입력 file과 bundle은 읽기만 한다.

### Provenance

`manifest.json`에 다음을 남긴다.

- 입력 file의 SHA-256과 크기, 해석된 config 전체.
- EpiSpectra version과 git commit, Python version, 주요 package version, OS.
- Bundle의 version과 DOI, `theta_frozen`의 version.
- Backend 이름, model version, scorer 집합 hash, 조회 수, cache 적중 수, 실패 수.
- Stage별 시작과 종료 시각, 소요 시간, 최대 memory, 행 수, 경고.
- Seed.

API key, 사용자 이름, home 경로는 manifest와 log에 남기지 않는다. 경로는 `out_dir` 기준 상대 경로로 적는다.

결정론: bootstrap 말고는 난수를 쓰지 않는다. 같은 입력, config, bundle, backend model version이면 stage 출력이 같아야 한다. 부동소수점 합의 순서를 고정해서 thread 수가 결과를 바꾸지 않게 한다.

## Zenodo bundle 명세

저자가 미리 계산한 자료를 version이 붙은 Zenodo record 하나로 배포한다. 사용자는 내려받기만 하면 M3, M4와 고정 prior가 동작한다.

### 내용

| File | 내용 | 원자료 | 예상 크기 |
| --- | --- | --- | --- |
| `ccre.parquet` | cCRE ID, 좌표, class | ENCODE cCRE registry (hg38) | 0.1 GB 미만 |
| `ccre_signal/` | cCRE와 biosample별 신호 quantile. Mark는 accessibility(DNase 또는 ATAC), H3K27ac, H3K4me1, H3K4me3, H3K27me3, CTCF. 값은 8 bit 정수 | ENCODE | 2 \~ 6 GB |
| `biosamples.parquet` | Biosample ID, 이름, ontology, 세포 유형 묶음, mark별 자료 유무 | ENCODE metadata와 수작업 분류 | 1 MB 미만 |
| `e2g_links.parquet` | Element, gene, biosample, link 점수. 기준 점수 이상만 | ENCODE-rE2G | 1 \~ 3 GB |
| `genes.parquet`, `tss.parquet`, `exons.parquet`, `splice_sites.parquet` | Gene annotation | GENCODE | 0.1 GB 미만 |
| `compartments.parquet` (선택) | 구간별 A/B compartment, biosample별 | 공개 Hi-C | 0.2 GB 미만 |
| `theta_frozen.json` | Local 가중치의 panel 추정값과 구간, 사전 지정 lookup 가중치, version | 저자 계산 | 1 MB 미만 |
| `ag_transform.json` | `ag_impact` 변환의 절단점과 version | 정의 | 1 MB 미만 |
| `validation/` | M7의 결과 표와 보고서 | 저자 계산 | 0.1 GB 미만 |
| `bundle_manifest.json`, `SHA256SUMS`, `LICENSES.md`, `SOURCES.tsv` | Version, checksum, 원자료별 license, 원자료 accession 전체 목록 |  |  |
| `motifs/` | Position weight matrix, matrix별 기준 점수, TF 이름. Release는 build 때 고정한다 | JASPAR CORE vertebrates non-redundant | 0.1 GB 미만 |
| `panel/` | Panel 형질 목록과 묶음(`panel_traits.tsv`), 추정 보고서(`panel_report.md`), 형질별 추정값 | 저자 계산 | 1 MB 미만 |

전체 크기 목표는 10 GB 이하다. 크기는 추정치이며 build 후 실측한다.

### 규칙

- AlphaGenome output은 bundle에 넣지 않는다. 약관상 고지와 함께 공유할 수 있다고 읽히지만, DeepMind 확인 전까지는 넣지 않는 쪽을 기본으로 한다(Claude 결정).
- 신호 quantile은 mark와 biosample마다 전체 cCRE 안에서의 순위로 정의한다. Biosample 사이의 sequencing depth 차이가 이 정의로 상쇄된다.
- 세포 유형 묶음은 ENCODE metadata에서 자동으로 만든 초안을 손으로 다듬은 분류표다. 분류 기준을 문서로 남기고 bundle version에 포함한다. v2.0은 reference workload와 양성 대조 locus에 필요한 묶음(혈액과 면역 계열, 간, 지방, 적혈구 계열)을 손으로 다듬고, 나머지는 자동 초안을 그대로 싣고 그렇게 표시한다(Claude 결정).
- 원자료별 license와 인용 요구를 `LICENSES.md`에 적는다. 재배포가 허용되지 않는 자료가 있으면 bundle에 넣지 않고, `bundle fetch`가 원래 위치에서 받아 변환한다. ENCODE의 문구는 재배포를 명시하지 않아 rE2G 예측 등의 재배포 조건은 확인된 것이 아니다. ENCODE 유래 table(`ccre`, `signals`, `e2g`)은 인용과 함께 bundle에 넣는다(저자 결정, 2027-01-02).
- Bundle은 `bundle_version`을 갖는다. Schema가 바뀌면 major를 올린다. EpiSpectra의 각 release는 호환되는 bundle major를 선언하고, 맞지 않으면 실행을 거부한다.
- Bundle을 만드는 script는 repo에 둔다. 입력은 `SOURCES.tsv`의 accession 목록이고, 같은 목록이면 같은 bundle이 나와야 한다. 이 script는 Linux 전용이어도 된다(`bundle-build` extra).
- Bundle build는 저자가 한 번 하는 작업이므로 24시간 제약의 대상이 아니다(사용자 결정: precompute 허용). Build에 필요한 download 크기와 시간은 미확인이며 구현 계획에서 먼저 측정한다.
- LD 자료는 bundle에 넣지 않는다. 기본 경로는 LD를 쓰지 않고, 선택 경로는 사용자가 자기 표본에 맞는 LD를 제공한다.

### Build와 공개

- Bundle build는 Linux나 WSL2에서 한다. Biosample 단위로 내려받아 변환한 뒤 원자료를 지우는 방식으로 진행해서 scratch disk 사용량을 제한하고, 중단되면 이어서 할 수 있게 한다.
- Build를 어디서 돌릴지(사용자 desktop의 WSL2 또는 사용자가 쓸 수 있는 Linux server)는 사용자가 정한다.
- Zenodo 공개는 되돌릴 수 없다. 공개된 record의 file은 바꿀 수 없고 새 version만 올릴 수 있다. 그래서 공개는 사용자가 자기 계정에서 직접 하거나, 사용자가 명시적으로 승인한 뒤에만 한다. Claude는 file, metadata, 설명문을 준비하는 데까지만 한다. 공개 전 검토에는 비공개 draft를 쓴다.
- Panel 추정은 bundle build의 한 단계다. AlphaGenome을 쓰지 않고 형질마다 M0, M1, M3, M4만 돌리므로 형질당 약 30분으로 추정한다(시간 예산 표의 비관값 기준, 실측 예정).

## Dependencies, platform, v1에서 옮길 것과 제거할 것

### Platform

- Python은 v1과 같이 3.11 이상 3.13 미만이다.
- Core는 native Windows, Linux, macOS에서 동작한다. CI는 Windows와 Linux 두 곳에서 돌린다.
- 설치와 실행은 uv로만 한다.
- 선택 경로(`susie`, `bundle-build`)는 Linux나 WSL2에서만 지원한다.

### Core dependency

Version은 builder가 Context7로 문서를 확인한 뒤 고정한다.

| Package | 쓰임 |
| --- | --- |
| numpy, scipy | 수치 계산, logsumexp, L-BFGS-B |
| polars, pyarrow | Table 처리와 parquet |
| pydantic, pyyaml | Config schema와 검증 |
| typer | CLI |
| alphagenome | Atlas와 API client |
| httpx | Bundle download |
| jinja2 | Card와 보고서 template |
| Reference sequence reader, 좌표 변환 library | Windows 지원을 확인한 뒤 builder가 고른다. 후보는 pyfaidx와 pyliftover |

### Extra

| Extra | 내용 | Platform |
| --- | --- | --- |
| `susie` | SuSiE-RSS 경로. R과 susieR, v1의 bridge | Linux, WSL2 |
| `research` | Spectral 후보 module | 모두 |
| `shell` | FastMCP, PydanticAI, FastAPI interface | 모두 |
| `bundle-build` | Bundle 제작 도구와 panel 추정 | Linux |
| `dev` | pytest, hypothesis, ruff, pyright, M7 benchmark 도구 | 모두 |

### Core에서 빠지는 dependency

torch, torch-geometric, lightgbm, flaml, autogluon.tabular, catboost, mapie, shap, onnxruntime, onnxmltools, skl2onnx, pywavelets, cooler, pyBigWig, pysam, pyranges, crossmap, zarr, openpyxl, fastmcp, pydantic-ai, fastapi. 이 가운데 pywavelets는 `research`로, fastmcp와 pydantic-ai와 fastapi는 `shell`로, cooler와 pyBigWig와 pysam은 필요하면 `bundle-build`로 간다. scikit-learn은 metric 계산용으로 `dev`에만 둔다. duckdb는 cache 저장소로 쓸지 builder가 정한다.

### v1 code의 처리

"옮김"은 그대로 복사한다는 뜻이 아니라 출발점으로 삼는다는 뜻이다. 옮기기 전에 file을 읽고, test와 함께 옮긴다.

| v1 subpackage | 줄 수 | v2에서 |
| --- | --- | --- |
| `finemap` | 671 | 옮김. R bridge는 `susie` extra로, summary statistics 입출력과 schema는 M0와 M1의 출발점으로 |
| `data` 중 gwas, liftover | 2,313의 일부 | M0의 출발점으로 옮김. crossmap 의존은 교체 |
| `data` 중 encode, gencode, hic 등 | 2,313의 일부 | 필요한 부분만 `bundle-build`로 옮김 |
| `alphagenome` | 1,804 | Cache와 재시도 logic은 M2로 옮김. 1 Mb 예측 batch는 제거하고 tier 2용 호출만 남김 |
| `ingest` | 430 | 옮김 (manifest, parquet 쓰기) |
| `util` | 504 | 옮김 |
| `stats` | 1,491 | Bootstrap과 metric만 M7로 옮김 |
| `cv` | 436 | M7의 locus 단위 분할에 사용 |
| `wavelet`, `spectral`, `graph` | 761, 711, 592 | Core에서 제거. `research` extra의 후보 |
| `models`, `conformal`, `features`, `ablation` | 1,333, 484, 622, 1,149 | 제거. Ablation의 비교 틀은 M7이 대신함 |
| `reporting` | 423 | M6가 대신함 |
| `shell` | 907 | `shell` extra로 이동. v2 산출물에 맞추는 수정은 v2.0 범위 밖 |
| `cli.py`, `facade.py` | 202, 514 | 다시 씀 |

### Repo 운영 (Claude 결정)

- 같은 repo와 같은 package 이름 `epispectra`를 쓴다. v1의 마지막 상태에 tag를 붙이고 v2는 새 branch에서 개발한다. Version은 2.0.0이다.
- `docs/`와 `epispectra_data/raw/`는 건드리지 않는다. v2 문서는 `README.md`와 새 폴더에 둔다.
- v1 test 32개 가운데 옮기는 module의 test는 함께 옮기고 나머지는 v1 tag에 남긴다.
- Pull request는 사용자가 요청할 때만 만든다.

## Test, 검증, acceptance 기준

### Test 계층

| 계층 | 내용 | Network |
| --- | --- | --- |
| Unit | 손으로 검산할 수 있는 작은 사례 | 없음 |
| Property | 임의 입력에서 성립해야 하는 불변식 | 없음 |
| Integration | 합성 summary statistics, 작은 합성 bundle, 가짜 backend로 M0부터 M6까지 실행 | 없음 |
| Live smoke | 실제 Atlas에서 variant 몇 개 조회. 직접 켜야 하고 API key가 필요 | 있음 |
| Performance | 합성 locus 300개, 후보 60,000개, 가짜 backend로 M2를 뺀 stage의 시간과 memory 측정 | 없음 |
| Platform | Windows와 Linux CI에서 설치와 위 test | 없음 |

### 통계 core에 반드시 있어야 하는 test

1. z가 0이면 BF가 sqrt(V / (V + W))와 같다. V가 같은 두 variant의 posterior 비가 exp((z1² − z2²) / 2 × W / (V + W))와 같다.
2. theta가 0이면 posterior가 uniform prior posterior와 같다.
3. Ledger 항등식과 alpha의 합이 임의 입력에서 성립한다(허용 오차 1e-9).
4. 두 variant 비교 항등식이 성립한다.
5. 한 annotation이 locus의 모든 variant에서 같은 값이면 posterior가 그 가중치와 무관하다.
6. 해석적 gradient가 수치 미분과 일치한다(상대 오차 1e-6).
7. 합성 locus 2,000개, local annotation 하나, ridge penalty 없음의 조건에서 실제 theta가 0인 경우와 1.0인 경우 모두 추정값과 참값의 차이가 bootstrap 표준오차의 4배 이내다(seed 고정).
8. 후보 집합의 coverage가 목표 이상이다. `scope: all`과 `scope: candidates`의 posterior 차이가 `excluded_mass_bound`를 B라 할 때 후보마다 B / (1 − B) 이하다.
9. z의 절댓값이 40이어도 overflow나 NaN이 없다.
10. 같은 입력으로 두 번 실행한 결과가 같다. Thread가 1개일 때와 10개일 때 결과가 같다.
11. 가짜 API key로 실행한 뒤 log, manifest, cache에서 그 문자열이 발견되지 않는다.
12. Locus가 서로 겹치지 않는다. 유의한 variant는 모두 정확히 한 locus에 속하거나 제외 영역에 있다.
13. `eb` mode가 `prior.eb_include_lookup`을 켜지 않는 한 lookup 가중치를 바꾸지 않는다.
14. `alpha_uniform`의 window 합이 1이고, `uniform_mass_outside`가 1에서 후보의 `alpha_uniform` 합을 뺀 값과 같다.
15. Mechanism class 규칙이 입력 격자 전체에서 정확히 하나의 class를 준다.
16. Local motif scan이 알려진 motif를 심은 합성 sequence에서 gain과 loss를 찾고, 두 allele의 점수가 같은 matrix는 보고하지 않는다.
17. 점수가 없는 variant의 lookup 항이 locus 중앙값으로 채워지고, 조회된 후보가 없는 locus에서는 0이 된다.
18. Panel 추정이 추정용 chromosome의 locus만 쓰고, 양성 대조 locus의 window를 쓰지 않는다.
19. Panel 추정 중에 backend 호출이 한 건도 일어나지 않는다(가짜 backend의 호출 수가 0).

### 검증 (M7)

| ID | 검증 | Data | 비교 | 지표 |
| --- | --- | --- | --- | --- |
| V1 | Prior의 우선순위 성능 | TraitGym complex trait. Positive 1,140개와 9배의 matched control([Benegas 2025](https://doi.org/10.1101/2025.02.11.637758)) | EpiSpectra prior 점수 대 AlphaGenome 단독 점수(`ag_impact`의 원점수) | 검증용 chromosome(chr8과 chr22를 뺀 짝수 상염색체)에서 chromosome별 AUPRC의 가중 평균과 bootstrap 구간. 무작위 기준은 0.1. chr8과 chr22의 값은 최종 holdout으로 따로 보고 |
| V2 | Calibration | Simulation 세 조건, 각 2,000 locus. 공개 reference panel의 실제 LD 위에 causal variant를 심어 z를 생성. Annotation은 합성 | S1: locus당 causal 하나를 prior에 따라 뽑음(model과 일치). S2: causal 하나를 균등하게 뽑음(prior가 틀림). S3: locus당 causal 1 \~ 3개를 prior에 따라 뽑고 polygenic 배경을 더함(현실에 가까움) | PIP 구간 5개(0 \~ 0.01, 0.01 \~ 0.1, 0.1 \~ 0.5, 0.5 \~ 0.9, 0.9 \~ 1)별 실제 causal 비율과 평균 PIP. Uniform과 prior 모두 |
| V3 | Cohort 간 재현 | 같은 형질의 독립 GWAS 두 개. 쌍은 구현 계획에서 정함 | 한쪽에서 PIP가 높은 variant가 다른 쪽 credible set에 없는 비율. Uniform 대 prior | 재현 실패율의 차이와 구간 |
| V4 | 실험 근거 | MPRA에서 확인된 expression-modulating variant([Siraj 2024](https://doi.org/10.1101/2024.05.05.592437)) | PIP 구간별 확인 비율. Uniform 대 prior | Enrichment와 구간 |
| V5 | 양성 대조 locus | SORT1 rs12740374, FTO rs1421085, BCL11A erythroid enhancer, TNFAIP3. 각 형질의 공개 GWAS를 해당 locus로 제한해 실행 | Card의 mechanism class, context, gene이 알려진 mechanism과 맞는지 | 4개 중 맞는 수 |
| V6 | Marginal likelihood 비교 | Reference workload의 모든 locus(`fixed` 대 `uniform`). `eb`를 쓸 때는 chr8과 chr22 locus | Locus당 평균 log marginal likelihood. `uniform`, `fixed`, `eb` | 차이와 locus bootstrap 구간 |

- V1에서 GWAS likelihood를 쓰지 않는 이유: TraitGym의 positive가 fine-mapping PIP로 정의되어 있어서 likelihood를 쓰면 순환이 된다. 그래서 prior 점수만 평가한다.
- V2의 S2에서는 `fixed` prior의 PIP가 과신되는 것이 정상이다. 얼마나 나빠지는지를 보고하고, `eb`가 theta를 0 근처로 되돌리는지 확인한다. 합격 여부를 가르는 항목은 아니다.
- V5를 위해 config에 분석 구간을 직접 지정하는 설정(`loci.restrict_to`)을 둔다. 한 locus만 빠르게 보고 싶은 사용자에게도 쓸모가 있다.
- V3과 V4의 참고 수치는 brainstorm 문서의 "검증 benchmark 계획"에 있다.
- V2의 S1은 model과 같은 방식으로 data를 만들므로 calibration이 맞아야 한다. 어긋나면 구현 오류다. S3이 실제 사용에 가까운 조건이다. 세 조건 모두 uniform과 prior의 결과를 나란히 보고한다.
- Simulation의 효과 크기는 S1에서 PIP 0.9 이상 구간에 variant가 200개 이상 들어가도록 정한다. 구간이 거의 비어 있으면 어떤 결과도 기준을 통과하기 때문이다.
- V6의 판정 통계량은 two-step 값이다(구현 후 정정, 2027-01-02, 사용자 확인). 정의와 이유는 이 목록 아래의 “V6의 two-step 통계량”에 있다. 두 prior를 모두 후보 집합 위에서 정규화해 비교하던 처음 정의의 값은 판정 없이 함께 보고한다.
- V1은 형질이 여럿이어서 묶음을 정할 수 없으므로 `context.groups: all`로 계산한다.
- V2의 S1에서는 effect 크기를 분석에 쓰는 것과 같은 W의 정규분포에서 뽑는다. Annotation이 합성이어서 조회가 필요 없으므로 `sequence.scope: all`로 계산한다. 후보 근사의 영향은 통계 core test 8이 따로 본다.
- Panel 추정에 쓴 자료와 검증 자료가 겹치지 않게 chromosome을 나눈다(통계 core의 “Panel 추정”). V1은 TraitGym의 positive가 panel 형질의 fine-mapping에서 왔을 수 있으므로 검증용 chromosome에서만 판정한다. V3, V4, V5도 panel에 들어간 형질의 GWAS를 쓰면 검증용 chromosome의 locus만 쓴다.
- 양성 대조 locus 가운데 SORT1은 chr1에 있어서 추정용 chromosome에 속한다. 양성 대조 locus의 window를 panel 추정에서 빼는 규칙이 이 경우를 처리한다. FTO(chr16), BCL11A(chr2), TNFAIP3(chr6)는 검증용 chromosome에 있다.

#### V6의 two-step 통계량

Locus l마다 아래 D\_l을 계산하고 그 평균과 locus bootstrap 구간(2,000회)을 보고한다. m\_S(theta)는 집합 S 위에서 정규화한 prior로 계산한 marginal likelihood다. Part 1은 local 가중치만 쓴 prior와 uniform prior를 window 전체에서 비교한 것이고, part 2는 local 가중치가 주어졌을 때 lookup 가중치가 더하는 부분을 후보 집합에서 비교한 것이다.

```latex
D_l = \underbrace{\log m_{\mathcal{W}_l}(\theta_{\text{loc}}) - \log m_{\mathcal{W}_l}(0)}_{\text{part 1}} \;+\; \underbrace{\log m_{C_l}(\theta) - \log m_{C_l}(\theta_{\text{loc}},\ \theta_{\text{lookup}} = 0)}_{\text{part 2}},\qquad m_S(\theta) = \sum_{j \in S} \pi^{S}_j(\theta)\,\mathrm{BF}_j
```

Lookup 점수는 후보에만 있어서 전체 가중치의 window 위 차이 D\*\_l은 직접 계산할 수 없다. D\_l은 그 근사다. Variant j의 lookup 인자를 v\_j(lookup 항의 exp), local 가중치만 쓴 prior와 posterior를 pi와 alpha라 하고 위첨자로 정규화한 집합을 적으면 다음이 성립한다.

```latex
D^{*}_l - \text{part 1} = \log \mathbb{E}_{\alpha^{\mathcal{W}}}[v] - \log \mathbb{E}_{\pi^{\mathcal{W}}}[v],\qquad \text{part 2} = \log \mathbb{E}_{\alpha^{C}}[v] - \log \mathbb{E}_{\pi^{C}}[v]
```

즉 two-step 값은 v의 posterior 가중 평균과 prior 가중 평균을 window 전체의 것 대신 후보 집합의 것으로 바꾼 값이다. 두 평균이 후보 안팎에서 같으면 정확하고, 다르면 그만큼 어긋난다. 근사라는 것과 simulation에서 본 오차의 크기를 validation report에 적는다.

두 prior를 모두 후보 집합 위에서 정규화해 비교하던 처음 정의는 판정에 쓰지 않는다. 후보를 local prior로 골랐기 때문에 정보가 있는 prior는 uniform prior보다 후보 집합에 더 많은 질량을 둔다. 후보 위에서 다시 정규화하면 그 차이만큼 prior 쪽 값이 낮아진다(“Empirical Bayes 추정”의 분해와 같은 항이다).

`fixed`의 가중치는 이 data로 추정한 값이 아니므로 모든 locus를 써도 비교가 공정하다. 다만 chr8과 chr22의 locus는 최종 holdout이므로, `validate --holdout`으로 한 번 열기 전에는 그 밖의 locus로만 계산하고 범위를 보고서에 적는다.

### Acceptance 기준 (v2.0 release)

| ID | 기준 | 판정 |
| --- | --- | --- |
| A1 | 통계 core test 전부와 integration test가 Windows와 Linux에서 통과 | CI |
| A2 | Reference workload의 모든 후보 variant에서 ledger 항등식 오차가 1e-9 이하 | M5 진단 |
| A3 | Reference workload가 사용자 desktop에서 24시간 안에 끝나고 stage별 실측 시간이 기록됨 | Manifest |
| A4 | 비열등성. V1에서 (EpiSpectra prior의 AUPRC − AlphaGenome 단독의 AUPRC)의 95% bootstrap 구간 하한이 −0.02보다 큼 | M7 |
| A5 | Calibration. V2의 S1에서 PIP 구간 5개 각각의 실제 causal 비율이, 그 구간의 평균 PIP를 성공 확률로 하는 binomial 99.8% 구간 안에 있음(5개 구간 전체로 약 99%) | M7 |
| A6 | V2의 S3에서 PIP 0.9 이상인 variant의 실제 causal 비율 차이(prior − uniform)의 95% bootstrap 구간 하한이 −0.05보다 큼 | M7 |
| A7 | V6에서 locus당 two-step log marginal likelihood 차이(`fixed` − `uniform`)의 평균에 대한 95% locus bootstrap 구간 하한이 0 이상. Reference workload의 모든 locus에 대한 값은 holdout을 연 실행에서 얻고, 그 전에는 chr8과 chr22 밖의 locus로 계산한다 | M7 |
| A8 | V3에서 재현 실패율 차이(prior − uniform)의 95% bootstrap 구간 상한이 0.05보다 작음 | M7 |
| A9 | V5의 4개 locus 중 3개 이상에서 card의 class, context, gene이 알려진 mechanism과 일치 | 사람이 확인 |
| A10 | 최대 memory 24 GB 이하, GPU 미사용 | Manifest |
| A11 | Secret test 통과. AlphaGenome output이 들어간 산출물에 고지가 붙음 | CI |
| A12 | 사전 고정. Panel 추정에 홀수 상염색체만 썼음. `theta_frozen`과 `ag_transform`의 값과 hash가 V1 \~ V6을 처음 계산하기 전의 commit에 있고 그 뒤 바뀌지 않음. 바뀌었다면 이유와 횟수가 기록되어 있음. chr8과 chr22의 holdout 결과는 최종 확정 뒤에 한 번만 계산함 | Git 이력 |
| A13 | `theta_frozen`의 local 가중치가 panel 추정값이고 `panel_report.md`와 `panel_traits.tsv`가 bundle에 들어 있음 | Bundle |

A4가 실패하면 release하지 않는다. Annotation 집합이나 가중치를 고치려면 A12의 절차를 따른다. A7이 실패하면 가중치를 고치지 않는다. 그 형질에서 prior가 fit을 개선한다는 근거가 없다는 것을 보고서에 적고, release 여부는 사용자와 다시 정한다. 사용자가 허용한 "약간 낮은 성능"을 AUPRC 0.02로 수치화한 것과 A6, A8의 margin 0.05는 Claude 결정이다.

## 결정 기록과 builder에게 남기는 것

### 사용자 결정

| 결정 | 시점 |
| --- | --- |
| v2 방향은 A+B 혼합이다 | 2027-01-01, decision card |
| 한 번 실행은 사용자 desktop에서 24시간 이내다. 저자가 미리 계산해 Zenodo로 배포하는 방식은 허용한다 | 처음 요청 |
| 성능은 AlphaGenome alone과 비슷하거나 약간 낮아도 된다. 해석이 우선이다 | 처음 요청 |
| Project 폴더는 `F:\Claude_cw\EpiSpectra`다 | 2027-01-01 |
| Design spec을 승인한다. 고정 prior의 local 가중치는 v2.0에서 공개 GWAS panel로 추정한다 | 2027-01-01, decision card |
| 구현 계획을 subagent-driven 방식으로 실행한다 | 2027-01-01, decision card |
| ENCODE 유래 table을 인용과 함께 Zenodo bundle에 넣는다 | 2027-01-02, decision card |
| Panel GWAS 목록은 조건을 충족한 24행 그대로다 | 2027-01-02, decision card |
| 통계 정의 두 가지(EB 추정의 범위와 holdout 규칙, V6과 A7의 통계량)는 구현에서 바로잡은 정의로 간다 | 2027-01-02, decision card |

### Claude 결정

검토하면서 바꾸고 싶은 것이 있으면 번호로 알려 주면 된다.

| ID | 결정 | 이유 |
| --- | --- | --- |
| C1 | 기본 fine-mapping은 LD 없이 locus당 signal 하나를 가정한다. SuSiE-RSS는 선택 extra다 | 작은 LD reference에서 생기는 false positive를 피하고 R 없이 동작한다 |
| C2 | Prior 가중치의 기본은 고정값이다. 분석 대상 GWAS에서 추정하는 EB는 선택이다 | 약관 위험이 작고, locus가 적은 GWAS에서도 동작한다 |
| C3 | Annotation은 5개다. 사전 지정 가중치와 상한을 둔다 | 증거를 두 번 세지 않고 추정을 안정시킨다 |
| C4 | Two-pass로 후보를 고른다. Coverage 0.999, 조회 상한 60,000 | Atlas 처리율이 낮아도 24시간 안에 끝난다 |
| C5 | `ag_impact`의 기본 source는 AVI score다 | 약관에서 허용 범위가 넓은 산출물로 읽힌다(확인 필요) |
| C6 | Locus는 500 kb 거리 기준으로 묶고 중간점에서 나눈다. MHC 제외, 상한 300 | 겹치지 않는 구간이 필요하다 |
| C7 | Core는 native Windows를 지원한다. R 경로와 bundle 제작은 Linux나 WSL2다 | 사용자 desktop이 Windows다 |
| C8 | AlphaGenome output은 Zenodo bundle에 넣지 않는다 | DeepMind 확인 전까지 보수적으로 |
| C9 | Mechanism class는 규칙으로 정한다. 기준값은 0.99, 0.9, 0.5 | Anti-goal X1 |
| C10 | 비열등성 margin은 AUPRC 0.02다 | "약간 낮아도 된다"의 수치화 |
| C11 | 같은 repo와 이름을 쓴다. v1은 tag로 남기고 v2는 새 branch, version 2.0.0 | 이력을 보존한다 |
| C12 | Reference workload는 GCST90011866이다 | v1 Workflow B와 이어진다 |
| C13 | 상염색체만, minor allele frequency 0.005 이상, INFO 0.8 이상 | 흔한 variant fine-mapping의 관례 |
| C14 | Card는 PIP 0.1 이상, 상한 500장. Tier 2는 100개 | 연산 예산 |
| C15 | W의 기본값은 0.04(case-control)와 0.0225(quantitative)다 | coloc의 기본값 |
| C16 | Bundle v2.0의 세포 유형 묶음은 혈액과 면역 계열, 간, 지방, 적혈구 계열부터 만든다 | Reference workload와 양성 대조 locus |

아래는 reviewer 점검 뒤에 더한 결정이다.

| ID | 결정 | 이유 |
| --- | --- | --- |
| C17 | `eb` mode는 기본적으로 local 가중치만 추정한다. Lookup 가중치 추정은 `prior.eb_include_lookup`을 켜야 한다 | 기본 동작에서 AlphaGenome output으로 parameter를 추정하지 않는다(G8) |
| C18 | `excluded_mass_bound`는 최종 local 가중치와 실제로 쓴 lookup 가중치의 합으로 계산한다. EB 뒤 상한이 0.05를 넘는 locus가 10%를 넘으면 `fixed`로 되돌린다 | 상한은 실제 계산에 쓴 값으로 구해야 성립한다 |
| C19 | Uniform 기준선은 window 전체에서 계산하고 `uniform_mass_outside`를 기록한다 | 후보를 local prior로 고르므로 후보 안에서만 구한 기준선은 왜곡된다 |
| C20 | Atlas에 없는 variant는 실패로 세지 않는다. Live scoring으로 보충하고(상한 500), 그래도 없으면 locus 중앙값으로 채운다 | 점수가 없다는 이유만으로 불리해지지 않게 한다 |
| C21 | Motif 변화는 JASPAR matrix로 local에서 계산한다. 기준은 p = 1e-4 | Atlas field에 의존하지 않고 모든 card에 같은 기준을 쓴다 |
| C22 | `ag_ref_concordance`는 window 안 cCRE에서 예측 신호와 관측 quantile의 순위 상관으로 정의한다. 기준은 0.5 | Variant당 호출 한 번으로 계산된다. 독립 검증이 아니라 정합성 점검이다 |
| C23 | Mechanism class에 `effect_in_active_element`를 더하고, 강한 sequence 효과는 묶음의 track에서 판정한다 | 규칙의 빈틈을 없애고, 형질과 무관한 세포 유형의 효과로 class가 정해지지 않게 한다 |
| C24 | 검증 V2는 세 조건(S1, S2, S3)으로 한다. Acceptance는 구간으로 판정하고 A6과 A8의 margin은 0.05다. Test 7은 합성 locus 2,000개에서 한다 | 점추정과 소수의 locus에 기대는 판정을 없앤다 |
| C25 | 세포 유형 묶음의 단위는 세포 유형 계열이다. 초안은 ENCODE metadata에서 자동으로 만들고 필요한 묶음만 손으로 다듬는다. `context.groups: all`을 둔다 | 손으로 전부 분류하기에는 biosample이 많다 |
| C26 | Bundle build는 Linux나 WSL2에서 biosample 단위로 이어서 할 수 있게 한다. Zenodo 공개는 사용자가 직접 하거나 사용자가 승인한 뒤에만 한다 | 공개는 되돌릴 수 없다 |
| C27 | v2.0의 `theta_frozen`의 lookup 가중치는 사전 지정값이다. Local 가중치도 panel 추정이 끝나기 전에는 사전 지정값을 초기값으로 쓴다. 검증 전에 고정하고 민감도 분석을 함께 낸다 | Lookup 가중치를 추정하려면 약관 확인이 먼저다 |
| C28 | 측정이 가정과 다를 때의 대응 순서를 Constraints에 둔다 | 첫 측정 결과 때문에 구현이 멈추지 않게 한다 |
| C29 | Panel 추정은 local annotation만 쓰는 model에서 하고 AlphaGenome 조회를 하지 않는다 | 약관 위험이 없고 조회 예산이 들지 않는다. 증거를 겹쳐 세는 정도는 lookup 가중치의 상한으로 제한된다 |
| C30 | Chromosome을 셋으로 나눈다. 홀수 상염색체는 추정, chr8과 chr22를 뺀 짝수 상염색체는 검증, chr8과 chr22는 최종 holdout이다 | Panel 형질이 검증 data와 겹쳐도 검증이 독립으로 남는다. Project 규칙과 맞는다 |
| C31 | Panel 조건은 형질 10개 이상, locus 1,000개 이상, 묶음 계열 3개 이상이다. Reference workload의 형질은 넣지 않는다. 묶음은 형질마다 미리 정한다 | 한 형질이나 한 세포 유형에 치우친 가중치를 피하고, 같은 data를 두 번 쓰지 않는다 |
| C32 | 추정값의 구간은 형질과 locus의 2단계 bootstrap으로 낸다. 형질을 하나씩 뺀 범위와 ancestry별 값을 함께 보고한다 | 형질 사이의 차이가 불확실성의 큰 부분일 수 있다 |

### 사용자 확인이 필요한 것

아래는 사용자만 정할 수 있다. T1은 사용자가 2027-01-01에 정했다(panel 추정). T2 \~ T5는 구현 계획을 쓰는 동안 정해도 된다.

| ID | 질문 | Claude의 추천 | 다른 선택의 영향 |
| --- | --- | --- | --- |
| T1 | v2.0의 고정 prior 가중치를 사전 지정값으로 둘지, 공개 GWAS panel에서 추정할지 | 사전 지정값을 추천했으나 사용자가 panel 추정을 골랐다. 절차는 통계 core의 “Panel 추정”에 있다 | v2.0에 넣으면 panel 선정, 추정 실행, 검증 data와 겹치는 형질의 제외 작업이 더해진다. Lookup 가중치는 약관 확인 전까지 어느 쪽이든 고정이다 |
| T2 | Bundle build를 어디서 돌릴지, 그리고 Zenodo 공개를 사용자가 직접 할지 | Desktop의 WSL2에서 build하고 공개는 사용자가 직접 | 쓸 수 있는 Linux server가 있으면 build가 빨라진다 |
| T3 | License. `pyproject.toml`은 MIT이고 repo의 공개 표기는 Apache-2.0이다 | Apache-2.0으로 통일 | MIT로 통일해도 설계는 달라지지 않는다 |
| T4 | DeepMind(alphagenome@google.com)에 약관 해석을 문의할지. 물을 것은 AVI score의 사용 범위, lookup 가중치 추정이 금지 조항에 해당하는지, AlphaGenome output을 Zenodo bundle에 넣어도 되는지다 | 문의한다. 답이 오기 전에는 이 문서의 보수적인 기본값으로 진행한다 | 문의하지 않으면 `eb_include_lookup`과 output 공유는 계속 꺼 둔다 |
| T5 | Panel에 넣을 GWAS 목록과 형질별 세포 유형 묶음 | Claude가 조건에 맞는 후보 목록을 만들어 제시하고 사용자가 확인한다 | 목록에 따라 추정값과 v2.0의 작업량이 달라진다 |

Reference workload(C12)와 그 형질에 쓸 세포 유형 묶음도 사용자가 확인해 주면 좋다.

T5는 2027-01-02에 확정됐다(24행). T3은 구현에서 추천안(Apache-2.0)을 적용했고 release 때 확인받는다. T2와 T4는 열려 있다. Reference workload의 묶음과 V3에 쓸 cohort 쌍도 아직 확인받지 않았다.

### 구현 후 정정 기록 (2027-01-02)

구현하면서 이 문서와 다르게 정했거나 이 문서가 비워 둔 것을 채운 항목이다. 본문의 해당 절은 이미 아래 내용으로 고쳤다. “사용자 확인”은 사용자가 decision card로 확인한 것이고, 나머지는 Claude 결정이므로 검토하면서 바꿀 수 있다. 개별 판단 전체와 근거, 남은 항목은 구현 기록(project 공유 폴더의 `epispectra-v2/final/rulings_and_deferred.md`)에 있다.

| 위치 | 구현된 내용 | 이유 | 결정 |
| --- | --- | --- | --- |
| 통계 core, Empirical Bayes 추정 | Local 가중치를 후보 집합이 아니라 window 전체에서 추정한다. Holdout에서는 단측 paired t-test(0.05)로 `uniform`보다 유의하게 낮고 `fixed`의 평균이 더 높을 때만 `fixed`로 되돌린다 | 후보 위의 추정은 낮은 쪽으로 치우친다. 부호만 보는 규칙은 noise만으로 추정값을 자주 버린다 | 사용자 확인 (2027-01-02) |
| 검증 V6, acceptance A7 | Two-step 통계량으로 판정한다. 후보 집합에서 정규화한 처음 정의의 값은 판정 없이 보고한다. Holdout을 열기 전에는 chr8과 chr22 밖의 locus로 계산한다 | 후보 선정 때문에 처음 정의는 아래로 치우친다 | 사용자 확인 (2027-01-02) |
| `prior.eb_include_lookup` | 둘째 단계로 분리했다. 후보 위에서 local 가중치를 고정하고 추정하며, 근사로 기록하고 자체 holdout 점검을 둔다 | Lookup 점수가 후보에만 있다 | Claude |
| M3, `context.groups: auto` | 동시 하한이 1을 넘는 묶음 가운데 enrichment가 가장 큰 것. Locus 10개 이상. 표는 chr8과 chr22 밖의 locus로 계산 | 묶음 수에 따른 다중 비교. Holdout chromosome은 추정에 쓰지 않는다 | Claude. chr8과 chr22 제외는 사용자 확인 필요 |
| 가중치, 최대 prior odds | Non-coding variant의 최대 prior odds를 exp(max(0, theta\_e2g) + max(0, theta\_ctx, theta\_ag, theta\_ctx + theta\_ag + theta\_x))로 계산한다. 사전 지정값에서는 36으로 같다 | Panel 추정값은 음수일 수 있어서 가중치의 단순 합은 최댓값이 아니다 | Claude |
| Bundle 내용 | Bundle 2.0에서 H3K4me1과 H3K27me3의 quantile은 null이고 accessibility는 DNase만 쓴다. 신호는 ENCODE의 cCRE 신호 행렬 4개(DNase, H3K4me3, H3K27ac, CTCF)에서 만든다. Compartment table은 만들지 않는다 | 나머지 mark는 원자료가 300 GB를 넘고 행렬이 없다 | Claude |
| Bundle 배포 형식 | 최상위 폴더마다 tar 하나(`ccre_signal`은 mark마다). Reference FASTA와 chain file은 싣지 않고 `bundle fetch`가 받는다(chain은 약관 동의 flag가 있을 때만). Component는 그 원자료 행이 모두 재배포 가능일 때만 싣는다. Build recipe와 원자료의 sha256을 함께 싣는다 | Zenodo의 record당 file 100개 한도와 원자료 license | Claude. ENCODE 유래 table을 싣는 것은 사용자 결정 (2027-01-02) |
| M0 | Strand가 뒤집힌 행의 비율이 `input.max_strand_flipped`(기본 0.05, 20행 이상)를 넘으면 멈춘다. FASTA에 없는 chromosome은 오류다. 읽은 행이나 남은 행이 없으면 실패한다. Indel은 긴 allele이 reference와 맞는 쪽으로 방향을 정한다 | 잘못된 genome build나 빈 입력이 조용히 성공으로 끝나는 것을 막는다 | Claude |
| M2 | Spec의 항목 5(AVI feature importance, model 기반 motif)는 넣지 않았다. `prior.ag_source`(`avi` 또는 `context_max`)를 두었다. 저장하는 track 행 수에 상한(5천만)이 있다. 점수가 없는 `ok` 응답을 세고 경고한다 | Atlas가 항목 5를 제공하는지 미확인이다(사용자 desktop의 probe 대기) | Claude |
| Card와 report의 언어 | 모든 문장이 English다 | Repo에 올라가는 것은 English로 쓴다는 사용자 규칙 | Claude |
| AlphaGenome output 고지 | Backend를 쓴 실행의 모든 card, report, validation report에 고지와 수정 사실 문장을 붙이고 실행 폴더에 약관 file을 둔다 | 그런 실행의 PIP와 ledger는 모두 output에서 나온 값이다. 약관 해석은 Claude의 것이며 법률 자문이 아니다 | Claude |
| Card의 수치 | 기준값과 비교되는 값은 반올림하지 않고 0 쪽으로 잘라 소수 셋째 자리까지 적는다. JSON card는 원래 값을 둔다 | 반올림한 값이 기준에 닿은 것처럼 보이는 일을 막는다 | Claude |
| M7 | 사전 고정 기록과 그 hash를 보고서마다 확인한다(hash는 줄 끝을 LF로 맞춘 뒤 계산). `--holdout`은 `--reason`과 함께 한 번만 쓰고 기록한다. V2는 chr8과 chr22의 window를 읽지 않는다. V3과 V4의 uniform 판정은 window 전체에서 한다. V3의 bootstrap 단위는 서로 겹치는 locus의 묶음이고 20개 미만이면 A8은 `not evaluable`이다 | A12의 절차를 code가 강제하게 한다 | Claude |
| 여러 signal (선택 경로) | Fit 1은 local prior, fit 2는 전체 prior로 한다. LD file이 없는 locus는 single-signal 계산으로 되돌리고 `ld_missing`을 붙인다. 이 경로는 실제 R로 실행된 적이 없다 | 구현 환경에 R이 없다 | Claude |
| Release | `scripts/v2/reference_run_report.py`가 실행 폴더에서 A2, A3, A10을 판정한다. Cold run이고 모든 stage가 한 번씩 시작된 것이 log에 있을 때만 `pass`다. `pyproject.toml`의 license는 Apache-2.0으로 맞췄다(T3의 추천안). 저자 표기는 “EpiSpectra contributors”다 | 손으로 옮기는 수치를 없앤다 | Claude. License와 저자는 release 때 사용자 확인 |
| Config | 모든 수치 설정에 범위 검사를 두었다. 벗어나면 key 이름과 함께 exit 2로 끝난다 | `credible_level: 95` 같은 값이 잘못된 결과로 끝났다 | Claude |

### Builder에게 남기는 것

- Package version 고정, module 내부 구조, 함수와 class 이름.
- `AtlasClient` adapter의 구체적인 호출 방식, batch 크기, 동시 요청 수. 측정한 뒤 정한다.
- Reference sequence reader와 좌표 변환 library의 선택.
- Cache 저장소의 형식.
- `ag_impact` 변환의 절단점. 고정되고, 단조이고, version이 붙는다는 조건 안에서 정한다.
- Bundle parquet의 내부 layout(partition, 압축).
- Card template의 문구.
- Test fixture와 CI 구성.
- Motif matrix별 기준 점수를 구하는 방법(정확한 분포 계산 또는 sampling). 균등 배경에서 p = 1e-4에 해당한다는 조건 안에서 정한다.
- 세포 유형 묶음의 자동 초안을 만드는 규칙. ENCODE ontology를 쓴다는 조건 안에서 정한다.
- Simulation(V2)의 세부 설정. 조건 셋, locus 수, 실제 LD를 쓴다는 조건 안에서 정한다.

### 구현 순서 제안

정확한 순서는 구현 계획에서 정한다. 다만 설계의 가정을 먼저 확인하도록 측정을 맨 앞에 둔다.

1. 측정. Atlas 조회 처리율과 field 구조, Windows에서의 dependency 설치, bundle 원자료의 크기, panel 후보 GWAS의 목록.
2. 통계 core(M1, M5)와 그 test. 외부 의존이 없다.
3. M0.
4. Bundle 제작과 M3, M4. 이어서 panel 목록 확정과 panel 추정.
5. M2 adapter와 cache.
6. M6.
7. M7과 acceptance 확인.
