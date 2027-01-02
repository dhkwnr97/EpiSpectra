# EpiSpectra v2 Implementation Plan

2027년 1월 1일 (실행 완료: 2027년 1월 2일. 결과는 끝의 “실행 기록”에 있다)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** GWAS summary statistics 하나로 PIP, evidence ledger, mechanism card를 내는 EpiSpectra 2.0.0을 승인된 design spec대로 35개 task로 구현한다.

**Architecture:** 순수 numpy 통계 core(ABF, log-linear prior, ledger, empirical Bayes) 위에 stage 단위 pipeline(M0 \~ M6)을 얹는다. 각 stage는 parquet와 stage 기록을 남기고, AlphaGenome은 backend interface 하나(M2) 뒤에만 있다. 저자가 만드는 Zenodo bundle이 관측 context, gene link, 고정 prior 가중치를 공급한다.

**Tech Stack:** Python 3.11 \~ 3.12, uv, numpy, scipy, polars, pyarrow, pydantic v2, pyyaml, typer, jinja2, httpx, pyfaidx, pyliftover, alphagenome 2.1 이상, SQLite(표준 library), zstandard, pytest, hypothesis, ruff, pyright.

**Spec:** [EpiSpectra v2 design spec](https://claude.ai/artifact/4EyArWUXrSm55N9LqHUvVC). Repo에서는 `design/v2/EpiSpectra_v2_design_spec.md`다(Task 1이 복사한다). 이 계획의 수치와 규칙은 모두 spec에서 왔다. 둘이 다르면 spec이 맞고 계획을 고친다.

## 읽는 법

- Task는 번호 순서로 실행한다. Phase가 끝날 때마다 gate가 있고, gate를 통과해야 다음 phase로 간다.
- Task 제목 옆의 표시는 실행 위치다. `[dev]`는 Linux 개발 환경, `[desktop]`은 사용자의 Windows desktop, `[build]`는 bundle build host(WSL2 또는 Linux server)다.
- “spec test N”은 spec의 "통계 core에 반드시 있어야 하는 test" 목록의 번호다. A1 \~ A13은 acceptance 기준, V1 \~ V6은 검증 항목, C와 T는 spec의 결정 기록 번호다.
- 이 계획에서 새로 정한 것은 P1 \~ P20으로 적었다. Spec이 builder에게 맡긴 범위 안의 결정이다.
- Interfaces의 signature는 task 사이의 약속이다. 이름이나 type을 바꾸려면 그것을 쓰는 task의 Interfaces도 같은 commit에서 고친다. Code block의 대부분은 test와 signature다. 함수의 본문은 signature와 test만으로 정해지지 않는 algorithm에만 적었다.
- Commit은 task마다 한 번 이상 하고, 바뀐 file을 path로 지정해서 add한다.

## Global Constraints

모든 task의 요구사항에 아래가 포함된다. 값은 spec과 project 규칙(repo의 `CLAUDE.md`, clone에는 없음)에서 그대로 옮겼다.

- Python은 `>=3.11,<3.13`이다. 설치와 실행은 uv로만 한다. `pip install`과 `conda install`은 쓰지 않는다.
- Library API를 쓰기 전에 Context7로 그 library의 문서를 확인한다.
- `docs/`와 `epispectra_data/raw/`는 수정하지 않는다. `.env*`, `secrets/**`, `epispectra_data/raw/methylation/rosmap/**`는 읽지 않는다.
- chr8과 chr22는 어떤 추정에도 쓰지 않는다. Panel 추정은 홀수 상염색체만 쓴다. 검증은 chr8과 chr22를 뺀 짝수 상염색체에서 한다. chr8과 chr22의 holdout 수치는 가중치와 annotation 집합을 확정한 뒤에 한 번만 계산한다.
- AlphaGenome output에는 sigmoid 같은 변환을 하지 않는다. Raw score와 quantile score를 그대로 저장하고 annotation 값은 별도 column에 둔다.
- 기본 동작에서는 AlphaGenome output으로 어떤 parameter도 추정하지 않는다. Lookup 가중치는 고정이고 `prior.eb_include_lookup`의 기본값은 false다.
- AlphaGenome output은 bundle, repo, test fixture에 넣지 않는다. Fixture의 점수는 합성값이다.
- API key는 환경 변수 `ALPHAGENOME_API_KEY`에서만 읽는다. Log, manifest, cache, 예외 message에 쓰지 않는다. 사용자 이름과 home 경로도 manifest와 log에 남기지 않는다. 경로는 `out_dir` 기준 상대 경로로 적는다.
- Core는 native Windows에서 설치되고 실행된다. Core dependency에는 Windows wheel이 없는 package(pysam, pyBigWig, crossmap, cooler)를 넣지 않는다. GPU, R, deep learning framework 없이 실행된다.
- Memory 상한은 24 GB다. Reference workload는 24시간 안에 끝나야 하고 목표는 6시간이다.
- Genome build는 hg38이다. Variant ID는 `chr:pos:ref:alt`이고 pos는 1-based다. Interval은 BED 관례(0-based, half-open)다.
- Posterior 계산은 모두 log scale에서 하고 합은 logsumexp로 구한다. Ledger 항등식 오차와 locus별 alpha 합의 오차는 1e-9 이하다.
- 기본값: p 기준 5e-8, window 앞뒤 500 kb, MHC(chr6의 25 \~ 34 Mb) 제외, locus 상한 300, minor allele frequency 0.005 이상, INFO 0.8 이상, W는 0.04(case-control)와 0.0225(quantitative), `candidate_coverage` 0.999, locus당 후보 상한 1,000, `max_lookups` 60,000, `live_top_k` 100, `live_fill_max` 500, `cards.min_pip` 0.1, `max_cards` 500, `ridge_lambda` 1.0, bootstrap 200회, seed 20270101, EB의 최소 locus 수 30.
- 사전 지정 가중치: `ctx_active` log 3, `e2g_linked` log 1.5, `coding_splice` log 10, `ag_impact` log 4, `ag_x_ctx` log 2. 제약: lookup 가중치는 0 이상이고 `ag_impact`는 log 10 이하, `ag_x_ctx`는 log 2 이하다. Local 가중치의 절댓값은 log 50 이하다.
- Mechanism 기준값: 강한 sequence 효과는 quantile 절댓값 0.99 이상, 묶음이 없는 실행에서는 `ag_impact` 0.9 이상, 활성은 `ctx_active` 0.5 이상.
- 난수는 bootstrap과 simulation에서만 쓰고 seed를 고정한다. 같은 입력, config, bundle, backend model version이면 stage 출력이 같다. Thread 수가 결과를 바꾸지 않는다.
- Card와 보고서의 문장은 template과 field 값으로만 만든다. Core에는 LLM이 없다. ASCII 그림을 쓰지 않는다.
- AlphaGenome output이 들어간 card와 보고서 끝에는 AlphaGenome Output Terms 고지를 붙인다.
- 요청 오류로 끝내 실패한 조회 비율이 5%를 넘으면 stage를 실패로 끝낸다. 부분 성공을 성공으로 기록하지 않는다.
- Zenodo 공개와 pull request 생성은 사용자가 요청하거나 승인한 때에만 한다.
- Test를 지우거나 skip으로 바꿔서 통과시키지 않는다.

## Review Focus

Spec이 직접 말하지 않지만 사용자가 가장 먼저 부딪힐 입력과 실패 상황 다섯 가지다. 각각을 고정하는 test를 해당 task에 넣었다.

| 순위 | 입력 또는 상황 | 기대 동작 | Test가 있는 곳 |
| --- | --- | --- | --- |
| 1 | Summary statistics의 흔한 변형. p가 0으로 underflow된 행, chromosome 표기 `1`과 `chr1`과 `23`과 `X`, SE가 0 이하이거나 없는 행, odds ratio만 있고 beta가 없는 file | 실행이 죽지 않는다. z는 p가 아니라 beta와 SE로 계산한다. 쓸 수 없는 행은 이유별 개수와 함께 제외한다 | Task 11 |
| 2 | 유의한 locus가 하나도 없는 GWAS, 또는 locus가 모두 MHC에 있는 GWAS | 빈 산출물과 “locus 0개”라고 적힌 summary를 쓰고 exit code 0으로 끝난다. 조회는 0건이다 | Task 17, Task 30 |
| 3 | 조회 도중 network가 끊긴 뒤 `--resume`으로 다시 실행 | 이미 받은 variant는 cache에서 읽고 다시 조회하지 않는다. 중단된 stage는 성공으로 기록되어 있지 않다 | Task 24 |
| 4 | Windows의 file 이름. Variant ID의 `:`, 긴 indel allele, 공백과 한글이 든 `out_dir` | Card file이 Windows와 Linux에서 같은 이름으로 만들어진다. JSON 안의 `variant_id`는 원형이다 | Task 30 |
| 5 | Config의 묶음 이름 오타, bundle에 없는 묶음, bundle major version 불일치 | 계산을 시작하기 전에 쓸 수 있는 이름 목록과 함께 오류로 끝난다 | Task 13, Task 14 |

## 계획을 쓰면서 확인한 사실과 정한 것

### 확인한 사실 (2027-01-01)

| 사실 | 근거 | 계획에 미친 영향 |
| --- | --- | --- |
| `alphagenome` 2.1.0의 wheel은 pure Python(`py3-none-any`)이고 Python 3.11 이상을 요구한다. Dependency는 grpcio, anndata, pandas, matplotlib, seaborn, pyfaidx, pyarrow, zstandard 등이다 | PyPI metadata | Native Windows 설치 가능성이 높다. 확정은 Task 1의 Windows CI가 한다. pyfaidx를 reference sequence reader로 쓴다(추가 dependency가 아니다) |
| `alphagenome.atlas.atlas.create(api_key, *, timeout=None, address=None)`이 `AtlasClient`를 만든다. `query_variants(variants, *, requested_scorers, ontology_terms=None, gene_ids=None, gene_names=None, progress_bar=True, max_workers=10)`은 variant마다 요청 하나를 thread로 병렬 호출한다. `query_interval`은 구간 안의 모든 SNV를 준다. `scorer_metadata()`는 scorer 이름, `is_signed`, track metadata를 준다 | Wheel 2.1.0의 source | M2 adapter의 호출 방식이 정해졌다. 처리율은 `max_workers`별 초당 variant 수로 잰다 |
| 반환값은 scorer 이름에서 AnnData로 가는 mapping이다. `.X`가 raw score, `.layers['quantiles']`가 calibrated score(있을 때), `.var`가 track metadata, `.obs`가 variant와 gene이다 | Wheel 2.1.0의 source | `m2_tracks.parquet`의 raw와 quantile column에 그대로 대응한다 |
| `AtlasClient` source에는 AVI 전용 method나 field가 없다. Scorer 이름은 server가 `scorer_metadata()`로 돌려준다. Package의 plot test에 `AVI Phred`라는 축 이름이 있다 | Wheel 2.1.0의 source | AVI를 Atlas에서 받을 수 있는지는 아직 미확인이다. Task 2가 scorer 목록으로 확인한다. 없으면 spec의 대응표대로 `ag_source: context_max`가 기본이 된다. `ag_transform`은 quantile 입력과 Phred 입력을 모두 지원하게 만든다 |
| gRPC 오류 변환: NOT\_FOUND와 INVALID\_ARGUMENT는 `ValueError`, UNAUTHENTICATED와 PERMISSION\_DENIED는 `PermissionError`, DEADLINE\_EXCEEDED는 `TimeoutError`다 | Wheel 2.1.0의 source | “Atlas에 없음”과 "요청 오류"를 가르는 규칙의 출발점이다(Task 24, Task 25) |
| numpy 2.6과 scipy 1.18은 Python 3.12 이상을 요구한다 | PyPI metadata | Python 3.11에서는 uv가 이전 release를 고른다. CI를 3.11과 3.12에서 모두 돌린다 |
| v1 repo의 `.gitignore`에 `tests/`가 있다(기존 test file 34개는 추적 중이다). `CLAUDE.md`와 `.claude/`도 ignore 대상이다 | Repo | 새 test file이 commit에서 빠지지 않게 Task 1에서 그 줄을 지운다. Project 규칙은 clone에 없으므로 Global Constraints에 옮겨 적었다 |
| v1의 `wavelet`, `spectral`, `graph`는 numpy, scipy, pywt, polars, pydantic과 `util`만 import한다. `shell`은 제거 대상인 `facade`와 `models`를 import한다 | Repo | `research` extra는 그대로 옮길 수 있다. `shell`은 P9로 처리한다 |
| 이 cloud 개발 환경에서는 ENCODE, UCSC, Zenodo, JASPAR host에 접속할 수 없다 | Session의 network 설정 | Bundle build와 원자료 download는 `[build]`나 `[desktop]`에서 한다 |

### 이 계획에서 정한 것

Spec이 builder에게 맡긴 범위 안의 결정이다. 바꾸고 싶은 것은 번호로 알려 주면 된다.

| ID | 결정 | 이유 |
| --- | --- | --- |
| P1 | Package 구조는 아래 “File 구조”와 같다. 통계 core는 I/O가 없는 순수 함수로 둔다 | Core test가 file과 network 없이 돈다 |
| P2 | Reference sequence는 pyfaidx, 좌표 변환은 pyliftover로 읽는다. hg38 FASTA와 chain file은 bundle에 넣지 않고 `epispectra bundle fetch --reference`가 UCSC에서 사용자 PC로 직접 받는다 | 둘 다 pure Python이다. 원자료 재배포 조건을 따질 필요가 없다 |
| P3 | M2 cache는 SQLite file 하나다. Key는 backend, model version, scorer 집합 hash, variant ID이고 값은 zstd로 압축한 float32 배열이다 | 표준 library라 Windows에서 그대로 돈다. 중단과 재개에 안전하다 |
| P4 | Card file 이름은 variant ID의 `:`를 `_`로 바꾼 것이다. REF와 ALT 길이의 합이 40을 넘으면 allele 자리에 길이와 hash 8자를 쓴다. JSON 안의 `variant_id`는 원형이다 | Windows는 file 이름에 `:`를 허용하지 않는다. Spec의 layout 표기와 다른 유일한 점이다 |
| P5 | Posterior 계산은 locus마다 위치순으로 정렬한 numpy 배열에서 한다. Thread는 locus 단위 병렬에만 쓰고 결과는 locus 순서로 이어 붙인다 | Thread 수가 부동소수점 합의 순서를 바꾸지 못한다 |
| P6 | Locus ID는 `<chrom>_<lead 위치>`, `run_id`는 `YYYYMMDDTHHMMSSZ_<hash 8자>`다 | Spec의 예시와 같다 |
| P7 | Bundle에 파생 table 셋을 더한다. `ccre_group_signal.parquet`(cCRE, 묶음, mark별 평균 quantile과 biosample 수), `ccre_top_biosamples.parquet`, `groups.parquet`다. M3는 이 셋만 읽는다. Biosample별 행렬 `ccre_signal/`은 spec대로 만들되 선택 download로 둔다 | 일반 사용자의 download가 약 10 GB에서 2 GB 안쪽으로 줄어든다(추정, Task 19에서 실측) |
| P8 | `coding`은 GENCODE basic protein-coding transcript의 CDS 구간이다. Splice site는 그 transcript들의 intron 양 끝 2 bp다 | “Protein-coding exon 안”과 “2 bp 이내”를 계산할 수 있는 정의로 옮겼다 |
| P9 | v1 `shell` code는 `src/epispectra/shell/`에 남기되, import하면 v2 pipeline에 아직 연결되지 않았다는 `ImportError`를 낸다. v1 shell test는 tag `v1-final`에 남긴다 | Spec이 shell의 v2 대응을 v2.0 범위 밖으로 뒀다. 동작하는 척하는 server를 두지 않는다 |
| P10 | `loci.restrict_to`는 구간 목록이다. 구간 하나가 locus 하나가 된다. p 기준을 적용하지 않고 lead는 구간 안에서 z 절댓값이 가장 큰 variant다. 구간은 2 Mb 이하만 받는다 | V5와 "한 locus만 빠르게 보기"에 함께 쓴다 |
| P11 | MHC 규칙은 spec 그대로다. 모든 lead로 window를 만든 다음 lead가 제외 영역에 있는 locus를 뺀다 | 제외 영역 밖으로 번진 MHC signal이 별도 locus로 남지 않는다 |
| P12 | Motif 기준 점수는 sampling이 아니라 점수 분포의 정확한 계산으로 구한다(0.01 bit 단위의 dynamic programming, pseudocount 0.8). p 1e-4 이하가 불가능한 짧은 matrix는 scan에서 빼고 목록에 남긴다 | 결과가 결정적이다 |
| P13 | V2 simulation은 1000 Genomes EAS의 실제 유전형으로 만든다. 상염색체 window 400개(MHC 제외, 250 kb, minor allele frequency 0.01 이상)에 반복 5회로 조건마다 2,000 locus다. 표본 수 N은 5만, 10만, 20만, 50만, 100만 가운데 S1의 PIP 0.9 이상 구간이 200개를 넘는 가장 작은 값이다 | Spec의 조건(세 조건, 2,000 locus, 실제 LD, 구간이 비지 않을 것)을 채운다 |
| P14 | Tier 2의 in silico mutagenesis는 variant 앞뒤 10 bp(21 bp)에서 한다. Scorer는 그 variant에서 묶음 안 quantile 절댓값이 가장 큰 track의 output 하나다. Reference 예측은 1 Mb 입력으로 한 번 받는다 | Variant당 호출 수가 spec의 추정(수십 call) 안에 들어온다 |
| P15 | H3K4me1과 H3K27me3은 prior에 들어가지 않는다. Task 3의 측정에서 이 두 mark의 원자료가 300 GB를 넘거나 build가 48시간을 넘으면 bundle 2.0에서는 null로 두고 release note에 적는다 | Card의 서술 항목일 뿐이어서 통계 결과가 달라지지 않는다 |
| P16 | V3의 cohort 쌍은 조건으로 고른다. 같은 형질, 같은 ancestry, 표본이 겹치지 않는 두 cohort, 둘 다 전체 summary statistics 공개, 검증용 chromosome의 유의 locus가 각각 50개 이상이다. 1순위 후보는 EAS의 정량 형질(BioBank Japan 대 Taiwan Biobank), 2순위는 EUR의 질병 형질(UK Biobank 대 FinnGen)이다. 후보의 공개 여부와 locus 수는 미확인이고 Task 4에서 확인해 사용자 확인을 받는다 | Spec이 쌍의 선정을 구현 계획에 맡겼다 |
| P17 | 선택 경로 `susie_rss`는 Task 34 하나로 만든다. LD는 사용자가 locus마다 `<ld_dir>/<locus_id>.npz` file(`variant_id`와 ALT 기준의 부호 있는 상관 `r`)로 준다. SuSiE는 locus마다 두 번 돌린다. 1회는 local prior로 후보를 정하고, 2회는 조회 뒤 전체 prior로 계산한다. Acceptance에는 넣지 않는다 | Spec이 선택 경로로 두고 core acceptance에서 뺐다. LD를 계산하는 도구를 dependency에 넣지 않는다 |
| P18 | 묶음이 정해지지 않은 실행(`all` 또는 미확정)에서 accessibility, histone, expression은 `ag_impact`가 0.9 이상이면 강한 효과로 본다. `splicing`은 이 규칙을 쓰지 않고 `top_output` track의 quantile 절댓값 0.99 이상으로 판정한다 | `ag_impact` 하나로 splicing까지 판정하면 impact가 큰 variant가 모두 `splicing`으로 분류된다. Class 순서에서 splicing이 promoter와 enhancer보다 앞이기 때문이다 |
| P19 | `direction_conflict`는 같은 biosample의 accessibility track과 H3K27ac track이 둘 다 quantile 절댓값 0.9 이상이고 부호가 반대일 때만 붙인다 | 크기 조건이 없으면 0 근처의 부호 차이만으로 표지가 붙는다 |
| P20 | M7의 구간 추정 bootstrap은 2,000회다(EB의 `bootstrap` 기본값 200회와 별개다). V3의 기준 PIP는 0.9이고 0.5의 결과를 함께 낸다. S3은 causal 1, 2, 3개의 확률이 0.5, 0.3, 0.2이고 polygenic 배경의 분산 합은 window당 1e-4다. A5는 S1의 locus 전체로 판정한다 | Spec이 수치를 정하지 않은 곳이다. 95% 구간의 끝을 추정하려면 200회보다 많은 반복이 필요하다 |

## File 구조

v2는 같은 repo의 새 branch `v2`에서 만든다. v1의 마지막 상태는 tag `v1-final`로 남긴다. v1 code를 출발점으로 삼을 때는 `git show v1-final:<path>`로 읽는다.

| 경로 | 책임 |
| --- | --- |
| `src/epispectra/__init__.py` | `__version__ = "2.0.0"` |
| `src/epispectra/cli.py` | typer app. `init`, `doctor`, `bundle fetch`, `bundle verify`, `run`, `report`, `validate`, `panel fit` |
| `src/epispectra/config.py` | pydantic `Config`와 하위 model, `load_config`, 기본값 |
| `src/epispectra/templates/config.template.yaml` | `init`이 복사하는 config template. 값은 `config.py`의 기본값과 같다 |
| `src/epispectra/schemas.py` | Stage 출력의 필수 column 목록과 `validate_columns` |
| `src/epispectra/provenance.py` | File hash, `run_id`, stage 기록, manifest, secret 제거 |
| `src/epispectra/pipeline.py` | Stage 순서, resume, dry-run, `RunContext` |
| `src/epispectra/core/abf.py` | Wakefield ABF, 분산 근사, W 기본값 |
| `src/epispectra/core/posterior.py` | Prior 점수, posterior, credible set, ledger |
| `src/epispectra/core/theta.py` | Annotation 이름, 사전 지정값, 제약, `Theta`, `theta_frozen.json` 입출력 |
| `src/epispectra/core/candidates.py` | 후보 선정, 조회 예산에 맞춘 coverage, `excluded_mass_bound` |
| `src/epispectra/core/eb.py` | `LocusBatch`, likelihood와 gradient, `fit_theta`, bootstrap, marginal likelihood |
| `src/epispectra/core/diagnostics.py` | `prior_dominated`, W 민감도, 가중치 민감도 |
| `src/epispectra/m0/` | `refseq.py`(pyfaidx), `liftover.py`(pyliftover), `harmonize.py` |
| `src/epispectra/m1/` | `loci.py`(locus 정의), `finemap.py`(Bayes factor, pass 1), `susie_path.py`(선택 경로) |
| `src/epispectra/bundle/` | `manifest.py`(version, checksum, 호환성), `reader.py`(`Bundle`), `fetch.py`(download) |
| `src/epispectra/m3/context.py` | Variant와 cCRE의 겹침, 묶음별 신호, `ctx_active`, 묶음 enrichment |
| `src/epispectra/m4/links.py` | Enhancer-gene link, 가까운 TSS, `e2g_linked`, `coding_splice` |
| `src/epispectra/m2/` | `backend.py`(interface), `fake.py`, `cache.py`, `transform.py`, `lookup.py`, `atlas.py`, `live.py`, `motifs.py`, `tier2.py` |
| `src/epispectra/m5/integrate.py` | Annotation 조립, prior, posterior, ledger, 진단, EB mode |
| `src/epispectra/m6/` | `mechanism.py`, `cards.py`, `render.py`, `notice.py`, `templates/*.j2` |
| `src/epispectra/bundle_build/` | Bundle 제작(Linux, `bundle-build` extra). `sources.py`, `gencode.py`, `ccre.py`, `motifs.py`, `biosamples.py`, `signals.py`, `e2g.py`, `assemble.py` |
| `src/epispectra/panel/` | `traits.py`, `fit.py`, `report.py` |
| `src/epispectra/validate/` | M7(`dev` extra). `metrics.py`, `sim.py`, `traitgym.py`, `mloglik.py`, `replication.py`, `mpra.py`, `controls.py`, `report.py` |
| `src/epispectra/util/` | v1의 `logging.py`, `seeds.py`를 옮김 |
| `src/epispectra/research/` | v1의 `wavelet`, `spectral`, `graph`를 옮김(`research` extra) |
| `src/epispectra/susie/` | v1의 `finemap`(R bridge)을 옮김(`susie` extra) |
| `src/epispectra/shell/` | v1 code, P9의 guard |
| `tests/` | `core/`, `m0/` \~ `m6/`, `bundle/`, `panel/`, `validate/`, `integration/`, `research/`, `fixtures/` |
| `tests/fixtures/` | `sumstats.py`(합성 summary statistics), `mini_bundle.py`(합성 bundle), `genome.py`(합성 FASTA), `simulate.py`(합성 locus batch) |
| `design/v2/` | Spec과 이 계획의 사본, `validation/`, `measurements/`, `panel/`, `bundle/` |
| `scripts/v2/` | `probe_atlas.py`, `survey_bundle_sources.py`, `make_sim_windows.py` |
| `.github/workflows/ci.yml` | Windows와 Linux, Python 3.11과 3.12 |

v2 branch에서 지우는 것(tag에는 남는다): `ablation`, `conformal`, `cv`, `data`, `features`, `ingest`, `models`, `reporting`, `stats`, `alphagenome`, `facade.py`, v1의 `scripts/`, 지운 module의 test, `Dockerfile`, `docker-compose.yml`, `environment.yaml`.

모든 stage module은 같은 모양을 갖는다. DataFrame을 받아 DataFrame을 돌려주는 순수 함수가 계산을 하고, `run(ctx: RunContext) -> StageRecord`가 file을 읽고 쓴다. Test는 순수 함수를 직접 부른다.

### 여러 task가 쓰는 test fixture와 helper

Test code에 나오지만 Interfaces에 없는 이름은 그 test file 안의 helper다. 이름과 옆의 주석이 말하는 입력을 만드는 함수이고 구현자가 쓴다. 둘 이상의 task가 쓰는 것은 아래에 모았다. `tests/conftest.py`에 두고, 처음 쓰는 task가 만든다.

| 이름 | 처음 만드는 task | 내용 |
| --- | --- | --- |
| `genome` | 11 | `RefGenome(make_genome(tmp_path))` |
| `frame(rows=None, **columns)` | 11 | dict의 list나 column별 list로 polars frame을 만든다 |
| `mini` | 13 | `make_mini_bundle(tmp_path, genome)`이 돌려준 `MiniBundle` |
| `synth_m0`, `variant_at(chrom, pos)` | 14 | `synth_m0`은 `synth_sumstats`의 locus 5개를 `harmonize`한 frame이다. `variant_at`은 그 위치의 SNV 한 행으로 된 `M0_VARIANTS` frame이다 |
| `offline_cfg`, `offline_cfg_null`, `offline_cfg_path` | 17 | 앞의 둘은 `Config`다. `offline_cfg_null`은 유의한 variant가 없는 summary statistics를 쓴다. `offline_cfg_path`는 `write_yaml(tmp_path, offline_cfg)`의 경로다 |
| `cli(args)` | 17 | `typer.testing.CliRunner`로 app을 실행한 결과. `exit_code`와 `stdout`을 읽는다 |
| `with_patch(cfg, **sections)` | 17 | Section별 dict를 덮어쓴 새 `Config` |
| `write_yaml(dir, cfg)` | 17 | `Config`를 YAML로 쓰고 경로를 돌려준다 |
| `last_run(res)`, `latest_run_dir(cfg)` | 17 | `last_run`은 CLI 출력의 마지막 줄에 있는 `run_dir`이다. `latest_run_dir`은 그 config의 `runs/` 아래에서 가장 최근 directory다 |
| `T_AVI`, `T_CTX` | 24 | `AgTransform(version="test", source="avi", input_scale="quantile")`과, `source`만 `context_max`인 것 |
| `new_cache(dir, backend=None)` | 24 | 그 backend(없으면 `FakeBackend()`)의 이름, model version, scorer hash로 연 `LookupCache` |
| `fake_cfg`, `with_fake` | 24 | `fake_cfg`는 `offline_cfg`에서 `sequence.backend`만 `atlas`로 바꾼 `Config`다. `with_fake`는 `lookup.make_backend`가 `FakeBackend()`를 돌려주게 바꿔 끼운다. Task 28부터는 `lookup.make_live`도 `FakeLiveBackend()`로 바꾼다 |

## Phase 0: 준비와 측정

Task 2 \~ 4는 사용자의 desktop이나 확인이 필요하다. Task 5 \~ 17은 그 결과를 기다리지 않으므로 함께 진행한다.

### Task 1: Repo 준비와 v2 scaffold `[dev]`

**Files:**

- Modify: `.gitignore`, `pyproject.toml`, `src/epispectra/__init__.py`, `src/epispectra/shell/__init__.py`
- Create: `.github/workflows/ci.yml`, `design/v2/EpiSpectra_v2_design_spec.md`, `design/v2/EpiSpectra_v2_implementation_plan.md`, `src/epispectra/cli.py`(새로 씀), `tests/test_scaffold.py`
- Move: `src/epispectra/{wavelet,spectral,graph}`를 `src/epispectra/research/` 아래로, `src/epispectra/finemap`을 `src/epispectra/susie`로, `tests/test_dft_synthetic.py`와 `tests/test_dft_validation.py`와 `tests/test_graph_heat_kernel.py`를 `tests/research/`로
- Delete: “File 구조”의 지우는 목록

**Interfaces:**

- Produces: branch `v2`, tag `v1-final`, `epispectra.__version__ == "2.0.0"`, console script `epispectra`(명령은 뒤 task가 채운다), extra `dev`, `research`, `shell`, `susie`, `bundle-build`, pytest marker `slow`, `live`, `perf`.

* [ ] **Step 1: Tag와 branch를 만든다**

```bash
git tag v1-final 08f8a6d
git switch -c v2
```

- [ ] **Step 2: `.gitignore`에서 `tests/` 줄을 지운다**

  Run: `git check-ignore -q tests/x.py; echo $?`. Expected: `1`.
- [ ] **Step 3: 실패하는 test를 쓴다** (`tests/test_scaffold.py`)

```python
import importlib
import subprocess
import sys

import pytest


def test_version():
    import epispectra
    assert epispectra.__version__ == "2.0.0"


def test_core_import_is_light():
    code = (
        "import sys, epispectra, epispectra.cli;"
        "print([m for m in ('torch','lightgbm','pywt','fastmcp','alphagenome') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_shell_is_guarded():
    with pytest.raises(ImportError, match="v1-final"):
        importlib.import_module("epispectra.shell")
```

- [ ] **Step 4: 지우고 옮긴다**

  `git rm -r`과 `git mv`로 한다. `research`와 `susie` 안의 import 경로를 새 위치로 고친다. `shell/__init__.py`는 `ImportError("epispectra.shell is not wired to the v2 pipeline yet; the v1 shell is at tag v1-final")`만 낸다. `cli.py`는 `app = typer.Typer(no_args_is_help=True)`와 `--version`만 둔다.
- [ ] **Step 5: `pyproject.toml`의 project 부분을 바꾼다**

  Version 하한은 Context7로 각 library의 현재 문서를 확인한 뒤 확정한다. `license`는 T3이 정해질 때까지 그대로 둔다. v1의 `[dependency-groups]`와 `[tool.uv] default-groups`는 지운다.

```toml
[project]
name = "epispectra"
version = "2.0.0"
description = "Functionally informed fine-mapping with an evidence ledger and mechanism cards on top of AlphaGenome."
requires-python = ">=3.11,<3.13"
dependencies = [
    "numpy>=2.0", "scipy>=1.14", "polars>=1.0", "pyarrow>=16",
    "pydantic>=2.7", "pyyaml>=6.0", "typer>=0.12",
    "httpx>=0.27", "jinja2>=3.1", "zstandard>=0.23",
    "pyfaidx>=0.8", "pyliftover>=0.4",
    "alphagenome>=2.1",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0", "pytest-cov>=4.1", "hypothesis>=6.100", "ruff>=0.4", "pyright>=1.1",
    "scikit-learn>=1.7", "huggingface-hub>=0.24",
    "cyvcf2>=0.31; sys_platform == 'linux'",
]
research = ["pywavelets>=1.6"]
shell = ["fastmcp>=0.4", "pydantic-ai>=0.0.14", "fastapi>=0.110"]
susie = []
bundle-build = ["pyBigWig>=0.3.22; sys_platform == 'linux'"]

[project.scripts]
epispectra = "epispectra.cli:app"
```

- [ ] **Step 6: CI를 쓴다** (`.github/workflows/ci.yml`. Action의 major version은 쓰기 전에 확인한다)

```yaml
name: ci
on: [push, pull_request]
jobs:
  test:
    strategy:
      fail-fast: false
      matrix:
        os: [ubuntu-latest, windows-latest]
        python: ["3.11", "3.12"]
    runs-on: ${{ matrix.os }}
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --python ${{ matrix.python }} --extra dev --extra research
      - run: uv run pytest -q -m "not live and not perf"
      - run: uv run ruff check .
      - run: uv run pyright
```

- [ ] **Step 7: Spec과 이 계획의 markdown 사본을 `design/v2/`에 넣는다**
- [ ] **Step 8: 확인한다**

  Run: `uv lock && uv sync --extra dev --extra research && uv run pytest -q && uv run ruff check . && uv run pyright`. Expected: test 전부 PASS, ruff와 pyright 오류 0.
- [ ] **Step 9: Commit하고 push한 뒤 CI의 job 4개가 통과하는지 본다**

  Windows job에서 `alphagenome` 설치가 실패하면 dependency를 `alphagenome>=2.1; sys_platform != 'win32'`로 바꾸고, spec의 대응표(M2만 WSL2에서 실행)를 `design/v2/measurements/decisions.md`에 적는다. M2 밖의 module은 `alphagenome`을 import하지 않으므로 나머지는 그대로다.

### Task 2: Atlas 측정 `[desktop]`

**Files:**

- Create: `scripts/v2/probe_atlas.py`, `tests/m2/test_probe_report.py`, `design/v2/measurements/atlas_probe.json`(실행 결과), `design/v2/measurements/ag_output_notice.txt`, `design/v2/measurements/decisions.md`

**Interfaces:**

- Consumes: `alphagenome.atlas.atlas.create`, `AtlasClient.scorer_metadata`, `query_interval`, `query_variants`("확인한 사실" 표).
- Produces:

```python
def build_report(client, *, workers: tuple[int, ...] = (1, 5, 10, 20), n_variants: int = 50) -> dict: ...
# keys: package_version, scorers[{name, is_signed, n_tracks, var_columns, has_quantiles,
#       quantile_min, quantile_max, obs_per_variant}], avi_scorer (str | None),
#       throughput[{max_workers, variants, seconds, variants_per_s}],
#       interval_query{n_variants, seconds}, missing_variant_error, indel_error, bytes_per_variant
```

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_report_has_no_scores_and_no_key(fake_atlas_client, monkeypatch):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    rep = build_report(fake_atlas_client, workers=(1, 2), n_variants=4)
    text = json.dumps(rep)
    assert "FAKE-KEY-9d1c" not in text
    assert {"scorers", "avi_scorer", "throughput", "indel_error"} <= rep.keys()
    assert all(set(s) >= {"name", "n_tracks", "has_quantiles", "quantile_min", "quantile_max"} for s in rep["scorers"])
    assert not any(isinstance(v, list) and len(v) > 64 for s in rep["scorers"] for v in s.values())


def test_avi_detection_is_case_insensitive(fake_atlas_client_with_scorer):
    assert build_report(fake_atlas_client_with_scorer("Avi_Phred"), workers=(1,), n_variants=2)["avi_scorer"] == "Avi_Phred"
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m2/test_probe_report.py -q`. Expected: FAIL (`build_report` 없음).
- [ ] **Step 3: `build_report`와 command-line 진입점을 구현한다**

  변이 목록은 `query_interval`로 chr1의 32 bp 구간 하나에서 얻는다. 그 가운데 `n_variants`개를 `query_variants`로 `max_workers`를 바꿔 가며 다시 조회해 시간을 잰다. 가상의 1 bp deletion 하나와 REF가 틀린 SNV 하나를 조회해 예외의 type과 message를 기록한다. 점수는 scorer별 최솟값, 최댓값만 남긴다. Key는 환경 변수에서만 읽는다.
- [ ] **Step 4: 통과를 확인한다.** Run: 같은 명령. Expected: PASS.
- [ ] **Step 5: 사용자의 desktop에서 실행한다**

  Run: `uv run python scripts/v2/probe_atlas.py --out design/v2/measurements/atlas_probe.json`. API key는 사용자가 직접 환경 변수로 넣는다. Expected: exit code 0, JSON file 생성.
- [ ] **Step 6: 아래 규칙으로 결정을 `decisions.md`에 적고 commit한다**

| 측정 결과 | 결정 |
| --- | --- |
| `avi_scorer`가 없다 | `prior.ag_source`의 기본값을 `context_max`로 한다. `ag_transform.json`의 `input_scale`은 `quantile`이다 |
| `avi_scorer`가 있다 | 값의 범위가 0 \~ 1이면 `input_scale: quantile`, 1을 넘으면 `phred`다. 정의를 공식 문서에서 확인해 함께 적는다 |
| Quantile이 없는 scorer | `ag_impact`와 mechanism class 판정에서 빼고 card에는 raw score만 쓴다 |
| 최고 처리율 v (초당 variant) | 기본 `max_workers`는 최고 처리율의 90% 이상을 내는 가장 작은 값이다 |
| 60,000 ÷ v가 12시간을 넘는다 | `max_lookups`의 기본값을 12시간 × v로 낮추고 사용자에게 알린다 |
| v가 0.5 미만이거나 Atlas를 쓸 수 없다 | Spec의 대응표대로 후보를 live variant scoring으로 조회한다 |
| v가 15 이상이다 | `epispectra doctor`가 `sequence.scope: all`이 가능한 규모를 안내한다 |
| Indel 조회의 예외 type | `AtlasBackend`가 `not_in_backend`를 판정하는 기준으로 쓴다 |
| Variant score의 부호 | ALT에서 REF를 뺀 방향인지 공식 문서에서 확인해 적는다. 다르면 Task 30의 `direction` 규칙을 같은 commit에서 맞춘다 |
| AlphaGenome Output Terms의 고지 문구 | 약관의 문구를 그대로 `design/v2/measurements/ag_output_notice.txt`에 옮긴다. Task 30의 `AG_OUTPUT_NOTICE`가 이 문자열이다 |

### Task 3: Bundle 원자료 조사 `[build]`

**Files:**

- Create: `scripts/v2/survey_bundle_sources.py`, `design/v2/measurements/bundle_sources.md`, `design/v2/bundle/SOURCES.draft.tsv`

**Interfaces:**

- Produces: `SOURCES.draft.tsv`의 column은 `component, source, accession_or_url, assembly, file_format, bytes, license, redistribution(yes, no, unknown), citation`이다. Task 18 \~ 20이 이 file을 입력으로 쓴다.

* [ ] **Step 1: Metadata만 읽는 조사 script를 쓴다.** 원자료 본문은 내려받지 않는다. ENCODE는 search API의 JSON, 나머지는 HTTP HEAD로 크기를 읽는다.
* [ ] **Step 2: 아래 질문마다 출처 URL과 함께 답을 `bundle_sources.md`에 적는다**
  1. ENCODE cCRE registry의 현재 version, cCRE 수, class 목록.
  2. cCRE 단위의 biosample별 신호(DNase, ATAC, H3K27ac, H3K4me3, CTCF)를 ENCODE가 행렬로 제공하는지. 제공하면 file 수와 크기.
  3. H3K4me1과 H3K27me3의 GRCh38 fold-change bigWig 수와 합계 크기. P15의 기준(300 GB, 48시간)으로 판정한다.
  4. ENCODE-rE2G의 기준 점수 이상 예측 file의 위치, biosample 수, 크기, 재배포 조건.
  5. 고정할 GENCODE release와 basic annotation file.
  6. JASPAR CORE vertebrates non-redundant의 release, matrix 수, license.
  7. 가공된 A/B compartment 자료가 있는지. 없으면 `compartments.parquet`는 2.0에서 만들지 않는다(spec에서 선택 항목이다).
  8. 1000 Genomes high-coverage의 EAS 유전형 file 위치(V2용).
  9. Zenodo record의 용량 한도.
  10. UCSC의 hg38 FASTA와 hg19 to hg38 chain file의 크기.
* [ ] **Step 3: Build에 필요한 disk와 시간을 추정해 적고 commit한다.** 재배포 조건이 `no`나 `unknown`인 자료는 spec 규칙대로 bundle에 넣지 않고 `bundle fetch`가 원래 위치에서 받게 표시한다.

### Task 4: Panel과 검증 자료의 후보, 사용자 확인 `[dev]`

**Files:**

- Create: `design/v2/panel/panel_traits.candidates.tsv`, `design/v2/panel/validation_datasets.md`

**Interfaces:**

- Produces: `panel_traits.candidates.tsv`의 column은 `trait_id, trait_name, ancestry, accession, url, license, trait_type, n_total, case_fraction, build, context_groups, group_rationale, reference_doi, n_gws_loci_reported, meets_conditions`다. Task 21의 `PanelTrait`가 앞의 13개를 읽는다.

* [ ] **Step 1: Panel 후보를 조사한다.** 조건은 spec의 “Panel 추정”과 같다. 형질 10개 이상(목표 15 \~ 25개), 세포 유형 묶음 계열 3개 이상, EAS GWAS 포함, summary statistics 공개, license가 추정값의 재배포를 막지 않을 것. SLE는 reference workload의 형질이므로 넣지 않는다. 묶음은 형질마다 문헌 근거로 미리 정하고 근거의 DOI를 확인해 적는다. 근거가 없는 형질은 넣지 않는다.
* [ ] **Step 2: 검증 자료를 정리한다** (`validation_datasets.md`)
  - Reference workload GCST90011866의 출처 논문, ancestry, 표본 수, build를 GWAS Catalog에서 확인한다.
  - V3의 cohort 쌍을 P16의 조건으로 고른다.
  - V4의 MPRA 자료 위치와 license.
  - V5의 locus 4개마다 쓸 GWAS, lead variant의 hg38 좌표(dbSNP나 Ensembl로 확인), 알려진 mechanism의 요약과 출처. A9의 판정 기준이 된다.
  - TraitGym의 자료 위치와 version.
* [ ] **Step 3: 조건을 만족하는 형질이 10개에 못 미치면 멈추고 사용자에게 묻는다**(spec의 대응표).
* [ ] **Step 4: 사용자 확인을 받는다.** Panel 목록과 형질별 묶음(T5), reference workload와 그 묶음, V3 쌍. 확인된 목록을 `design/v2/panel/panel_traits.tsv`로 저장하고 commit한다.

**Gate 0:** CI의 job 4개 통과. `atlas_probe.json`과 `decisions.md`가 있음. `bundle_sources.md`의 질문 10개에 답이 있음. 사용자가 panel 목록을 확인함.

## Phase 1: 통계 core

외부 의존이 없는 순수 함수다. 입력은 numpy 배열이고 locus 안의 행은 (pos, ref, alt) 순서로 정렬되어 있다고 가정한다(P5). Task 5 \~ 9의 공통 명령은 `uv run pytest tests/core -q`다.

### Task 5: Approximate Bayes factor `[dev]`

**Files:**

- Create: `src/epispectra/core/__init__.py`, `src/epispectra/core/abf.py`
- Test: `tests/core/test_abf.py`

**Interfaces:**

- Produces:

```python
TraitType = Literal["case_control", "quantitative"]

def default_w(trait_type: TraitType) -> float: ...            # 0.04, 0.0225
def approx_variance(n_total: float, eaf: NDArray[np.float64], trait_type: TraitType,
                    case_fraction: float | None = None) -> NDArray[np.float64]: ...
def log_abf(z: NDArray[np.float64], v: NDArray[np.float64], w: float) -> NDArray[np.float64]: ...
```

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_bf_at_z_zero():                      # spec test 1
    v, w = 4e-4, 0.04
    bf = math.exp(log_abf(np.array([0.0]), np.array([v]), w)[0])
    assert math.isclose(bf, math.sqrt(v / (v + w)), rel_tol=1e-12)


def test_log_bf_difference_same_v():          # spec test 1
    v, w = 4e-4, 0.04
    lb = log_abf(np.array([5.0, 3.0]), np.array([v, v]), w)
    assert math.isclose(lb[0] - lb[1], (25.0 - 9.0) / 2 * w / (v + w), rel_tol=1e-12)


def test_finite_at_abs_z_40():                # spec test 9
    lb = log_abf(np.array([40.0, -40.0, 0.0]), np.full(3, 1e-4), 0.04)
    assert np.all(np.isfinite(lb)) and lb[0] == lb[1] and lb[0] > 700


def test_default_w():
    assert default_w("case_control") == 0.04 and default_w("quantitative") == 0.0225


def test_approx_variance():
    p = np.array([0.5, 0.1])
    assert np.allclose(approx_variance(1e5, p, "quantitative"), 1 / (2 * 1e5 * p * (1 - p)))
    assert np.allclose(approx_variance(1e5, p, "case_control", 0.25),
                       1 / (2 * 1e5 * 0.25 * 0.75 * p * (1 - p)))
    with pytest.raises(ValueError):
        approx_variance(1e5, p, "case_control", None)
```

- [ ] **Step 2: 실패를 확인한다.** Expected: FAIL (`epispectra.core.abf` 없음).
- [ ] **Step 3: 구현한다.** `log_abf`는 `0.5 * log(v / (v + w)) + 0.5 * z**2 * w / (v + w)`다. 지수 함수를 쓰지 않는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.** `git add src/epispectra/core tests/core/test_abf.py && git commit -m "core: Wakefield ABF"`

### Task 6: Prior, posterior, ledger, credible set `[dev]`

**Files:**

- Create: `src/epispectra/core/posterior.py`
- Test: `tests/core/test_posterior.py`

**Interfaces:**

- Produces:

```python
def prior_score(a: NDArray, theta: NDArray) -> NDArray: ...            # a (n, m), theta (m,) -> s (n,)
def log_posterior(log_bf: NDArray, s: NDArray) -> tuple[NDArray, float]: ...
#   returns (log_alpha (n,), log_z) with log_z = logsumexp(s + log_bf)
def credible_set(alpha: NDArray, level: float = 0.95) -> NDArray[np.bool_]: ...

@dataclass(frozen=True)
class Ledger:
    log_bf: NDArray          # (n,)
    contrib: NDArray         # (n, m), contrib[j, m] = theta[m] * a[j, m]
    log_z: float
    log_alpha: NDArray       # (n,)
    def residual(self) -> NDArray: ...   # |log_bf + contrib.sum(1) - log_z - log_alpha|

def make_ledger(log_bf: NDArray, a: NDArray, theta: NDArray) -> Ledger: ...
```

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
locus = st.integers(1, 200).flatmap(lambda n: st.tuples(
    arrays(np.float64, n, elements=st.floats(-50, 800)),
    arrays(np.float64, (n, 5), elements=st.floats(0, 1)),
    arrays(np.float64, 5, elements=st.floats(-3.9, 3.9))))


@given(locus)
def test_ledger_identity_and_sum(x):                  # spec test 3
    log_bf, a, theta = x
    led = make_ledger(log_bf, a, theta)
    assert led.residual().max() <= 1e-9
    assert abs(np.exp(led.log_alpha).sum() - 1.0) <= 1e-9


@given(locus)
def test_theta_zero_is_uniform(x):                    # spec test 2
    log_bf, a, _ = x
    la, _ = log_posterior(log_bf, prior_score(a, np.zeros(5)))
    la0, _ = log_posterior(log_bf, np.zeros(len(log_bf)))
    assert np.array_equal(la, la0)


@given(locus)
def test_pairwise_identity(x):                        # spec test 4
    log_bf, a, theta = x
    la = make_ledger(log_bf, a, theta).log_alpha
    j, k = 0, len(la) - 1
    rhs = (log_bf[j] - log_bf[k]) + theta @ (a[j] - a[k])
    assert abs((la[j] - la[k]) - rhs) <= 1e-9


@given(locus, st.floats(0, 1), st.floats(-3.9, 3.9))
def test_constant_annotation_is_irrelevant(x, c, t):  # spec test 5
    log_bf, a, theta = x
    a2 = a.copy(); a2[:, 0] = c
    th2 = theta.copy(); th2[0] = t
    p1 = np.exp(make_ledger(log_bf, a2, theta).log_alpha)
    p2 = np.exp(make_ledger(log_bf, a2, th2).log_alpha)
    assert np.abs(p1 - p2).max() <= 1e-9


def test_single_variant_locus():
    la, lz = log_posterior(np.array([3.0]), np.array([0.7]))
    assert la[0] == 0.0 and math.isclose(lz, 3.7)


def test_credible_set_is_smallest_and_ties_are_stable():
    assert credible_set(np.array([0.5, 0.25, 0.25, 0.0]), 0.75).tolist() == [True, True, False, False]
    assert credible_set(np.array([0.95, 0.05])).tolist() == [True, False]
    assert credible_set(np.array([0.94, 0.06])).tolist() == [True, True]


def test_shift_from_uniform():
    rng = np.random.default_rng(0)
    log_bf, s = rng.normal(0, 5, 50), rng.normal(0, 1, 50)
    la, _ = log_posterior(log_bf, s)
    la0, _ = log_posterior(log_bf, np.zeros(50))
    assert np.allclose(la - la0, s - np.log(np.sum(np.exp(la0) * np.exp(s))), atol=1e-9)
```

- [ ] **Step 2: 실패를 확인한다.** Expected: FAIL (module 없음).
- [ ] **Step 3: 구현한다.** 합은 `scipy.special.logsumexp`로 구한다. `credible_set`은 alpha 내림차순, 같은 값은 index 오름차순으로 정렬하고(stable sort), 누적합이 `level - 1e-12` 이상이 되는 가장 짧은 앞부분을 고른다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 7: Theta와 제약 `[dev]`

**Files:**

- Create: `src/epispectra/core/theta.py`
- Test: `tests/core/test_theta.py`

**Interfaces:**

- Produces:

```python
ANNOTATIONS: tuple[str, ...] = ("ctx_active", "e2g_linked", "coding_splice", "ag_impact", "ag_x_ctx")
LOCAL: tuple[str, ...] = ANNOTATIONS[:3]
LOOKUP: tuple[str, ...] = ANNOTATIONS[3:]
PRESPECIFIED: dict[str, float]               # log 3, log 1.5, log 10, log 4, log 2
BOUNDS: dict[str, tuple[float, float]]       # LOCAL: (-log 50, log 50); ag_impact: (0, log 10); ag_x_ctx: (0, log 2)

@dataclass(frozen=True)
class Theta:
    values: dict[str, float]
    source: dict[str, str]                   # {"local": "prespecified" | "panel" | "eb", "lookup": "prespecified" | "eb"}
    version: str
    intervals: dict[str, tuple[float, float]] | None = None
    def vector(self, names: Sequence[str] = ANNOTATIONS) -> NDArray: ...
    def lookup_sum(self) -> float: ...                 # R
    def scaled(self, factor: float) -> "Theta": ...    # 곱한 뒤 BOUNDS로 자른다
    def max_noncoding_prior_odds(self) -> float: ...   # exp(ctx_active + e2g_linked + ag_impact + ag_x_ctx)

def prespecified_theta() -> Theta: ...
def uniform_theta() -> Theta: ...
def load_theta_frozen(path: Path) -> Theta: ...        # 제약 위반이나 모르는 이름이면 ValueError
def save_theta_frozen(theta: Theta, path: Path, estimation: dict | None) -> None: ...
```

`theta_frozen.json`의 key는 `schema`(1), `version`, `source`, `theta`, `intervals`, `estimation`(chromosome 목록, 목적함수 값, 형질 수, locus 수, `ridge_lambda`, code version, seed. 사전 지정값이면 null), `max_noncoding_prior_odds`다.

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_prespecified_and_groups():
    assert PRESPECIFIED == {"ctx_active": math.log(3), "e2g_linked": math.log(1.5),
                            "coding_splice": math.log(10), "ag_impact": math.log(4), "ag_x_ctx": math.log(2)}
    assert LOCAL == ("ctx_active", "e2g_linked", "coding_splice") and LOOKUP == ("ag_impact", "ag_x_ctx")


def test_bounds():
    assert BOUNDS["ag_impact"] == (0.0, math.log(10)) and BOUNDS["ag_x_ctx"] == (0.0, math.log(2))
    assert all(BOUNDS[k] == (-math.log(50), math.log(50)) for k in LOCAL)


def test_default_r_and_odds():
    t = prespecified_theta()
    assert math.isclose(t.lookup_sum(), math.log(8))
    assert math.isclose(t.max_noncoding_prior_odds(), 36.0)


def test_scaled_clips():
    t2 = prespecified_theta().scaled(2.0)
    assert math.isclose(t2.values["ag_impact"], math.log(10))
    assert math.isclose(t2.values["ag_x_ctx"], math.log(2))
    assert math.isclose(t2.values["ctx_active"], 2 * math.log(3))
    assert math.isclose(prespecified_theta().scaled(0.5).values["coding_splice"], 0.5 * math.log(10))


def test_frozen_roundtrip_and_validation(tmp_path):
    p = tmp_path / "theta_frozen.json"
    save_theta_frozen(prespecified_theta(), p, estimation=None)
    assert load_theta_frozen(p).values == PRESPECIFIED
    bad = json.loads(p.read_text()); bad["theta"]["ag_impact"] = 3.0
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="ag_impact"):
        load_theta_frozen(p)
```

- [ ] **Step 2: 실패를 확인한다.** Expected: FAIL.
- [ ] **Step 3: 구현한다.**
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 8: 후보 선정과 오차 상한 `[dev]`

**Files:**

- Create: `src/epispectra/core/candidates.py`
- Test: `tests/core/test_candidates.py`

**Interfaces:**

- Consumes: `log_posterior`(Task 6), `prespecified_theta`(Task 7).
- Produces:

```python
def select_candidates(alpha_pass1: NDArray, coverage: float = 0.999, max_per_locus: int = 1000) -> NDArray[np.bool_]: ...
def coverage_for_budget(alphas: Sequence[NDArray], coverage: float, max_per_locus: int, max_total: int) -> float: ...
def excluded_mass_bound(m_out: float, r: float) -> float: ...   # m_out*e^r / (m_out*e^r + 1 - m_out)
```

`select_candidates`의 정렬 규칙은 `credible_set`과 같다. `coverage_for_budget`은 목표 coverage에서 후보 합계가 `max_total` 이하면 그 값을 돌려주고, 넘으면 0과 목표 사이를 40회 이분해서 합계가 `max_total` 이하인 가장 큰 공통 coverage를 돌려준다. `m_out`은 locus당 상한까지 적용한 뒤 실제로 덮인 질량으로 계산한다.

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_bound_at_defaults_is_0p8_percent():
    assert math.isclose(excluded_mass_bound(0.001, math.log(8)), 0.008 / 1.007, rel_tol=1e-12)
    assert excluded_mass_bound(0.0, math.log(20)) == 0.0 and excluded_mass_bound(1.0, 0.0) == 1.0


def test_coverage_is_reached_and_minimal():
    a = np.random.default_rng(1).dirichlet(np.full(5000, 0.05))
    m = select_candidates(a, 0.999, 5000)
    assert a[m].sum() >= 0.999 - 1e-12
    assert a[m].sum() - a[m].min() < 0.999
    assert select_candidates(a, 0.999, 10).sum() == 10


def test_budget_lowers_common_coverage():
    rng = np.random.default_rng(2)
    alphas = [rng.dirichlet(np.full(2000, 0.3)) for _ in range(50)]
    c = coverage_for_budget(alphas, 0.999, 1000, 5000)
    assert c < 0.999
    assert sum(int(select_candidates(a, c, 1000).sum()) for a in alphas) <= 5000


@given(st.integers(0, 10_000))
def test_candidate_posterior_is_within_bound(seed):   # spec test 8
    rng = np.random.default_rng(seed)
    n, th = 300, prespecified_theta()
    log_bf = rng.normal(0, 4, n)
    a_loc, a_look = rng.uniform(0, 1, (n, 3)), rng.uniform(0, 1, (n, 2))
    s_loc, s_look = a_loc @ th.vector(LOCAL), a_look @ th.vector(LOOKUP)
    alpha1 = np.exp(log_posterior(log_bf, s_loc)[0])
    c = select_candidates(alpha1, 0.99, 1000)
    b = excluded_mass_bound(1 - alpha1[c].sum(), th.lookup_sum())
    full = np.exp(log_posterior(log_bf, s_loc + s_look)[0])
    cand = np.exp(log_posterior(log_bf[c], (s_loc + s_look)[c])[0])
    assert full[~c].sum() <= b + 1e-12
    assert np.all(cand - full[c] <= b / (1 - b) + 1e-12) and np.all(cand >= full[c] - 1e-12)


def test_uniform_mass_outside():                      # spec test 14
    rng = np.random.default_rng(4)
    log_bf, s_loc = rng.normal(0, 4, 500), rng.uniform(0, 2, 500)
    alpha_u = np.exp(log_posterior(log_bf, np.zeros(500))[0])
    c = select_candidates(np.exp(log_posterior(log_bf, s_loc)[0]), 0.999, 1000)
    assert abs(alpha_u.sum() - 1.0) <= 1e-9
    assert 0.0 <= 1.0 - alpha_u[c].sum() <= 1.0
```

- [ ] **Step 2: 실패를 확인한다.** Expected: FAIL.
- [ ] **Step 3: 구현한다.**
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 9: Empirical Bayes 추정 `[dev]`

**Files:**

- Create: `src/epispectra/core/eb.py`, `tests/fixtures/simulate.py`
- Test: `tests/core/test_eb.py`

**Interfaces:**

- Consumes: `log_abf`(Task 5), `BOUNDS`, `LOCAL`, `LOOKUP`, `PRESPECIFIED`(Task 7).
- Produces:

```python
@dataclass(frozen=True)
class LocusBatch:
    log_bf: NDArray[np.float64]     # (N,)
    a: NDArray[np.float64]          # (N, m), column 순서는 names
    offsets: NDArray[np.int64]      # (L + 1,), locus l = 행 offsets[l]:offsets[l + 1]
    names: tuple[str, ...]
    @property
    def n_loci(self) -> int: ...

def concat_batches(batches: Sequence[LocusBatch]) -> tuple[LocusBatch, NDArray[np.int64]]: ...   # (합친 batch, locus별 group 번호)
def loglik_and_grad(theta: NDArray, batch: LocusBatch, weights: NDArray | None = None) -> tuple[float, NDArray]: ...
def mean_log_marginal(theta: NDArray, batch: LocusBatch) -> float: ...

@dataclass(frozen=True)
class FitResult:
    theta: dict[str, float]         # free와 fixed를 모두 담는다
    objective: float
    converged: bool
    multiple_optima: bool
    n_loci: int

def fit_theta(batch: LocusBatch, free: Sequence[str], fixed: Mapping[str, float],
              starts: Sequence[Mapping[str, float]], ridge_lambda: float = 1.0,
              weights: NDArray | None = None) -> FitResult: ...
def bootstrap_theta(batch: LocusBatch, free: Sequence[str], fixed: Mapping[str, float],
                    starts: Sequence[Mapping[str, float]], ridge_lambda: float = 1.0,
                    n_boot: int = 200, seed: int = 20270101,
                    groups: NDArray[np.int64] | None = None) -> NDArray: ...   # (n_boot, len(free))

# tests/fixtures/simulate.py
def simulate_batch(n_loci: int, n_variants: int, theta_true: Mapping[str, float], p_annot: float = 0.3,
                   v: float = 4e-4, w: float = 0.04, seed: int = 0) -> LocusBatch: ...
```

계산 규칙:

- Locus l의 기여는 `logsumexp(s + log_bf) - logsumexp(s)`다. Penalty를 뺀 합이 l0이고, gradient는 locus별 (posterior 평균 annotation − prior 평균 annotation)의 가중합이다. `weights`는 locus별 가중치다.
- `fit_theta`는 `l0 - ridge_lambda / 2 * (free 성분의 제곱합)`을 최대화한다. `scipy.optimize.minimize(method="L-BFGS-B", jac=True)`에 `BOUNDS`를 box constraint로 준다. 시작점마다 실행해서 목적함수가 가장 높은 해를 고른다. 수렴한 다른 해가 어느 좌표에서든 1e-3 넘게 다르면 `multiple_optima`가 True다.
- `bootstrap_theta`는 locus를 복원추출한 횟수를 `weights`로 넣어 다시 맞춘다. `groups`가 있으면 group을 먼저 복원추출하고, 뽑힌 group마다 그 안의 locus를 복원추출한다(2단계).
- `simulate_batch`는 annotation을 Bernoulli(`p_annot`)로, causal variant를 softmax(a · theta)로 뽑는다. Causal의 z는 N(0, 1 + w / v), 나머지는 N(0, 1)이다. LD는 없다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_gradient_matches_finite_difference():        # spec test 6
    b = simulate_batch(40, 30, {"ctx_active": 0.7, "e2g_linked": -0.3, "coding_splice": 1.1}, seed=3)
    th, h = np.array([0.4, -0.2, 0.9]), 1e-5
    _, g = loglik_and_grad(th, b)
    num = np.array([(loglik_and_grad(th + h * e, b)[0] - loglik_and_grad(th - h * e, b)[0]) / (2 * h)
                    for e in np.eye(3)])
    assert np.allclose(g, num, rtol=1e-6, atol=1e-8)


@pytest.mark.slow
@pytest.mark.parametrize("true", [0.0, 1.0])
def test_recovers_theta(true):                        # spec test 7
    b = simulate_batch(2000, 50, {"ctx_active": true}, seed=11)
    start = [{"ctx_active": 0.0}]
    fit = fit_theta(b, ["ctx_active"], {}, start, ridge_lambda=0.0)
    boot = bootstrap_theta(b, ["ctx_active"], {}, start, ridge_lambda=0.0, n_boot=200, seed=20270101)
    se = boot[:, 0].std(ddof=1)
    assert fit.converged and se < 0.1
    assert abs(fit.theta["ctx_active"] - true) <= 4 * se


def test_fixed_weights_are_untouched():               # spec test 13
    b = simulate_batch(100, 40, dict(PRESPECIFIED), seed=5)
    fixed = {k: PRESPECIFIED[k] for k in LOOKUP}
    starts = [{k: 0.0 for k in LOCAL}, {k: PRESPECIFIED[k] for k in LOCAL}]
    fit = fit_theta(b, list(LOCAL), fixed, starts)
    assert all(fit.theta[k] == PRESPECIFIED[k] for k in LOOKUP)
    assert all(BOUNDS[k][0] <= fit.theta[k] <= BOUNDS[k][1] for k in LOCAL)


def test_bootstrap_is_seeded_and_grouped():
    b = simulate_batch(60, 20, {"ctx_active": 0.5}, seed=7)
    g = np.repeat(np.arange(6), 10)
    args = (b, ["ctx_active"], {}, [{"ctx_active": 0.0}])
    x = bootstrap_theta(*args, n_boot=20, seed=1, groups=g)
    assert x.shape == (20, 1) and np.array_equal(x, bootstrap_theta(*args, n_boot=20, seed=1, groups=g))


def test_marginal_at_zero_theta():
    b = simulate_batch(10, 25, {"ctx_active": 0.0}, seed=9)
    expect = np.mean([logsumexp(b.log_bf[i:j]) - math.log(j - i) for i, j in zip(b.offsets[:-1], b.offsets[1:])])
    assert math.isclose(mean_log_marginal(np.zeros(1), b), expect, rel_tol=1e-12)
```

- [ ] **Step 2: 실패를 확인한다.** Expected: FAIL.
- [ ] **Step 3: 구현한다.** Locus별 logsumexp는 locus마다 최댓값을 뺀 뒤 `np.add.reduceat`로 구한다. Python loop를 locus 수만큼 돌리지 않는다.
- [ ] **Step 4: 통과를 확인한다.** Run: `uv run pytest tests/core -q -m "slow or not slow"`. Expected: PASS. `test_recovers_theta`는 60초 안에 끝난다.
- [ ] **Step 5: Commit한다.**

**Gate 1:** `tests/core` 전부 통과. Spec test 1 \~ 9, 13, 14의 core 형태가 모두 있음. pyright 오류 0.

## Phase 2: 입력과 locus

### Task 10: Config, schema, provenance `[dev]`

**Files:**

- Create: `src/epispectra/config.py`, `src/epispectra/schemas.py`, `src/epispectra/provenance.py`, `src/epispectra/pipeline.py`(`RunContext`만. 실행 순서는 Task 17)
- Test: `tests/test_config.py`, `tests/test_schemas.py`, `tests/test_provenance.py`

**Interfaces:**

- Consumes: `TraitType`(Task 5).
- Produces:

```python
# config.py. 모든 model은 extra="forbid", frozen=True
class InputConfig:     sumstats: Path; build: Literal["hg19", "hg38"]; trait_type: TraitType
                       n_total: float | None = None; case_fraction: float | None = None
                       ancestry: str | None = None; columns: dict[str, str] = {}
class ReferenceConfig: genome: Path; bundle: Path; chain: Path | None = None
class LociConfig:      p_threshold: float = 5e-8; window_kb: int = 500; exclude_regions: list[str] = ["mhc"]
                       max_loci: int = 300; restrict_to: list[str] | None = None
class FinemapConfig:   method: Literal["abf", "susie_rss"] = "abf"; w: float | Literal["auto"] = "auto"
                       credible_level: float = 0.95; ld_dir: Path | None = None
class PriorConfig:     mode: Literal["uniform", "fixed", "eb"] = "fixed"; ag_source: Literal["avi", "context_max"] = "avi"
                       ridge_lambda: float = 1.0; eb_include_lookup: bool = False
class ContextConfig:   groups: list[str] | Literal["auto", "all"]
class SequenceConfig:  backend: Literal["atlas", "live", "none"] = "atlas"; scope: Literal["candidates", "all"] = "candidates"
                       candidate_coverage: float = 0.999; max_candidates_per_locus: int = 1000; max_lookups: int = 60000
                       max_workers: int = 10; live_top_k: int = 100; live_fill_max: int = 500
class Thresholds:      strong: float = 0.99; impact: float = 0.9; active: float = 0.5
class CardsConfig:     min_pip: float = 0.1; max_cards: int = 500; thresholds: Thresholds = Thresholds()
class RuntimeConfig:   out_dir: Path = Path("runs"); cache_dir: Path = Path("cache"); threads: int = 10; seed: int = 20270101
class Config:          input; reference; loci; finemap; prior; context; sequence; cards; runtime

MHC: tuple[str, int, int] = ("chr6", 25_000_000, 34_000_000)           # BED
def parse_region(text: str) -> tuple[str, int, int]: ...                # "mhc" 또는 "chr1:1000001-1500000"(1-based, 양 끝 포함) -> BED
def load_config(path: Path) -> Config: ...
def resolved_yaml(cfg: Config) -> str: ...
def config_hash(cfg: Config, sections: Sequence[str] | None = None) -> str: ...   # sections만 골라 hash

# schemas.py. 값은 spec의 "Module 명세" column 목록 그대로
M0_VARIANTS, M1_LOCI, M1_VARIANTS, M2_VARIANT, M2_TRACKS, M2_MOTIFS, M2_LIVE, M3_CONTEXT, M4_LINKS, M5_POSTERIOR, M5_LOCI: tuple[str, ...]
def validate_columns(df: pl.DataFrame, required: Sequence[str], name: str) -> None: ...   # 없는 column 이름을 모두 담아 ValueError
def write_parquet_atomic(df: pl.DataFrame, path: Path) -> None: ...                       # 임시 file에 쓰고 os.replace

# provenance.py
def sha256_file(path: Path) -> str: ...
def make_run_id(started: datetime, cfg_hash: str, input_hash: str) -> str: ...            # P6
def redact(text: str, secrets: Sequence[str]) -> str: ...                                 # 각 secret을 "[REDACTED]"로
@dataclass(frozen=True)
class StageRecord:
    stage: str; status: Literal["ok", "failed"]; input_hashes: dict[str, str]; config_hash: str
    outputs: dict[str, str]; rows: dict[str, int]; started: str; finished: str; seconds: float
    max_rss_mb: float; warnings: list[str]
def write_stage_record(run_dir: Path, rec: StageRecord) -> None: ...                      # stages/<stage>.json
def stage_is_fresh(run_dir: Path, stage: str, input_hashes: Mapping[str, str], config_hash: str) -> bool: ...
def build_manifest(run_dir: Path, cfg: Config, extra: Mapping[str, object]) -> dict: ...  # spec "Provenance"의 항목

# pipeline.py
@dataclass
class RunContext:
    cfg: Config; run_dir: Path; log: logging.Logger; secrets: tuple[str, ...] = ()
    def path(self, name: str) -> Path: ...
    def read(self, name: str, required: Sequence[str]) -> pl.DataFrame: ...
    def write(self, name: str, df: pl.DataFrame, required: Sequence[str]) -> None: ...
```

규칙:

- `flags` column은 정렬된 문자열 list다. `M5_POSTERIOR`의 annotation column은 `ANNOTATIONS`의 이름, 기여 column은 `contrib_<이름>`이다.
- `build`가 hg19면 `reference.chain`이 있어야 한다. `restrict_to`의 구간은 2 Mb 이하이고 서로 겹치지 않아야 한다(P10). `context.groups`의 빈 list는 오류다. `candidate_coverage`는 0 초과 1 이하, `case_fraction`은 0과 1 사이다.
- `prior.ag_source`의 기본값은 Task 2의 결정에 따라 Task 25에서 확정한다.
- `stage_is_fresh`는 기록이 있고, `status`가 ok이고, 두 hash가 같고, 출력 file이 모두 있을 때만 True다.
- Manifest의 경로는 `out_dir` 기준 상대 경로다. `getpass.getuser()`나 home 경로를 넣지 않는다. Log handler는 `redact`를 거쳐 쓴다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_unknown_key_is_error(tmp_path):
    p = write_cfg(tmp_path, prior={"mode": "fixed", "moed": 1})
    with pytest.raises(ValidationError, match="moed"):
        load_config(p)


def test_defaults_match_spec(tmp_path):
    c = load_config(write_cfg(tmp_path))
    assert (c.loci.p_threshold, c.loci.window_kb, c.loci.max_loci, c.loci.exclude_regions, c.loci.restrict_to) == (5e-8, 500, 300, ["mhc"], None)
    assert (c.finemap.method, c.finemap.w, c.finemap.credible_level) == ("abf", "auto", 0.95)
    assert (c.prior.mode, c.prior.ridge_lambda, c.prior.eb_include_lookup) == ("fixed", 1.0, False)
    s = c.sequence
    assert (s.backend, s.scope, s.candidate_coverage, s.max_candidates_per_locus, s.max_lookups, s.live_top_k, s.live_fill_max) == ("atlas", "candidates", 0.999, 1000, 60000, 100, 500)
    assert (c.cards.min_pip, c.cards.max_cards, c.runtime.threads, c.runtime.seed) == (0.1, 500, 10, 20270101)
    assert (c.cards.thresholds.strong, c.cards.thresholds.impact, c.cards.thresholds.active) == (0.99, 0.9, 0.5)


@pytest.mark.parametrize("patch", [
    {"input": {"build": "hg19"}},                                            # chain 없음
    {"loci": {"restrict_to": ["chr1:1-2000002"]}},                           # 2 Mb 초과
    {"loci": {"restrict_to": ["chr1:1-500000", "chr1:400000-900000"]}},      # 겹침
    {"context": {"groups": []}},
    {"sequence": {"candidate_coverage": 1.5}},
])
def test_invalid_configs(tmp_path, patch):
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, **patch))


def test_parse_region():
    assert parse_region("mhc") == ("chr6", 25_000_000, 34_000_000)
    assert parse_region("chr1:1000001-1500000") == ("chr1", 1_000_000, 1_500_000)


def test_run_id_and_hash_sections(tmp_path):
    c = load_config(write_cfg(tmp_path))
    assert re.fullmatch(r"\d{8}T\d{6}Z_[0-9a-f]{8}", make_run_id(datetime(2027, 1, 1, tzinfo=UTC), config_hash(c), "ab" * 32))
    c2 = load_config(write_cfg(tmp_path, cards={"max_cards": 10}))
    assert config_hash(c, ["input", "loci"]) == config_hash(c2, ["input", "loci"]) and config_hash(c) != config_hash(c2)


def test_stage_freshness(tmp_path):
    out = tmp_path / "a.parquet"; out.write_bytes(b"x")
    rec = make_record(stage="m0", status="ok", input_hashes={"s": "1"}, config_hash="c", outputs={"a.parquet": "h"})
    write_stage_record(tmp_path, rec)
    assert stage_is_fresh(tmp_path, "m0", {"s": "1"}, "c")
    assert not stage_is_fresh(tmp_path, "m0", {"s": "2"}, "c") and not stage_is_fresh(tmp_path, "m0", {"s": "1"}, "d")
    write_stage_record(tmp_path, dataclasses.replace(rec, status="failed"))
    assert not stage_is_fresh(tmp_path, "m0", {"s": "1"}, "c")


def test_redact_and_manifest_privacy(tmp_path, monkeypatch):
    assert redact("key=FAKE-KEY-9d1c end", ["FAKE-KEY-9d1c"]) == "key=[REDACTED] end"
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    text = json.dumps(build_manifest(tmp_path, load_config(write_cfg(tmp_path)), {}))
    assert "FAKE-KEY-9d1c" not in text and str(Path.home()) not in text and getpass.getuser() not in text


def test_validate_columns_lists_all_missing():
    with pytest.raises(ValueError, match="m0_variants.*ea_is_alt.*flags"):
        validate_columns(pl.DataFrame({"variant_id": ["x"]}), ("variant_id", "ea_is_alt", "flags"), "m0_variants")
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/test_config.py tests/test_schemas.py tests/test_provenance.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `write_cfg`는 `tests/conftest.py`의 helper로, 유효한 최소 config에 인자를 덮어써 YAML로 쓴다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 11: M0 Harmonize `[dev]`

**Files:**

- Create: `src/epispectra/m0/__init__.py`, `src/epispectra/m0/refseq.py`, `src/epispectra/m0/liftover.py`, `src/epispectra/m0/harmonize.py`, `tests/fixtures/genome.py`, `tests/fixtures/sumstats.py`
- Test: `tests/m0/test_refseq_liftover.py`, `tests/m0/test_harmonize.py`

**Interfaces:**

- Consumes: `InputConfig`, `RunContext`, `M0_VARIANTS`(Task 10), `approx_variance`(Task 5).
- Produces:

```python
class RefGenome:
    def __init__(self, fasta: Path) -> None: ...
    def fetch(self, chrom: str, start0: int, end0: int) -> str: ...       # 대문자
    def lengths(self) -> dict[str, int]: ...                             # chromosome 이름 -> 길이
class Lifter:
    def __init__(self, chain: Path) -> None: ...
    def lift(self, chrom: str, pos1: int) -> tuple[str, int, str] | None: ...   # (chrom, pos1, strand). 대응이 없거나 둘 이상이면 None

STANDARD = ("chrom", "pos", "ea", "nea", "beta", "odds_ratio", "se", "z", "p", "eaf", "n", "info")
GWAS_SSF: dict[str, str]     # chromosome, base_pair_location, effect_allele, other_allele, beta, odds_ratio,
                             # standard_error, p_value, effect_allele_frequency, n, info
def read_sumstats(path: Path, columns: Mapping[str, str]) -> pl.DataFrame: ...   # 표준 이름의 column. 구분자 자동 판별, gzip 가능

@dataclass(frozen=True)
class Filters:
    autosomes_only: bool = True; min_maf: float = 0.005; min_info: float = 0.8

def harmonize(raw: pl.DataFrame, cfg: InputConfig, genome: RefGenome, lifter: Lifter | None,
              filters: Filters = Filters()) -> tuple[pl.DataFrame, dict[str, int]]: ...
def run(ctx: RunContext) -> StageRecord: ...       # stage "m0": m0_variants.parquet

# tests/fixtures
def make_genome(dir: Path, lengths: Mapping[str, int] | None = None, seed: int = 0) -> Path: ...   # 기본 chr1, chr2, chr8, chr22 각 4 Mb
def make_chain(dir: Path, blocks: Sequence[tuple[str, int, int, str, int, str]]) -> Path: ...      # (원 chrom, start0, 길이, 새 chrom, start0, strand)
@dataclass(frozen=True)
class SynthLocus:
    chrom: str; causal_pos: int; z: float; n_variants: int = 400; span: int = 400_000
def synth_sumstats(genome: RefGenome, loci: Sequence[SynthLocus], n_background: int = 20_000,
                   n_total: int = 100_000, seed: int = 0) -> pl.DataFrame: ...     # GWAS-SSF column. NEA는 genome의 REF
# conftest의 fixture: genome은 make_genome으로 만든 RefGenome. ssf_cfg는 build hg38, 정량 형질, n_total 100_000, columns가 GWAS_SSF인 InputConfig
```

`harmonize`의 처리 순서와 제외 이유(`reason_counts`의 key. 한 건도 없는 이유는 넣지 않는다):

| 순서 | 처리 | 제외 이유 |
| --- | --- | --- |
| 1 | Chromosome 표기를 `chr1` 꼴로 통일한다(`1`, `chr1`, `CHR1`). `autosomes_only`면 `23`, `X`, `Y`, `M`, `MT` 등을 뺀다 | `non_autosomal` |
| 2 | 위치가 1 이상의 정수가 아니면 뺀다. Allele을 대문자로 바꾸고 A, C, G, T만으로 된 문자열이 아니면(`I`, `D`, `-`, `<DEL>` 등) 뺀다 | `bad_position`, `unsupported_allele` |
| 3 | beta가 없고 odds ratio가 양수면 beta = ln(odds ratio) |  |
| 4 | z를 정한다. z column이 유한하면 그 값. 아니면 SE가 유한한 양수일 때 beta ÷ SE. 아니면 p가 0 초과 1 이하일 때 절댓값은 `norm.isf(p / 2)`이고 부호는 beta의 부호(beta도 없으면 양수로 두고 `direction_unknown` 표지). 어느 것도 안 되면 뺀다 | `no_usable_statistic` |
| 5 | V를 정한다. SE가 유한한 양수면 SE의 제곱. 아니면 `approx_variance`(표본 수는 행의 n, 없으면 `n_total`). 필요한 값이 없으면 뺀다 | `no_variance` |
| 6 | hg19면 좌표를 옮긴다. Strand가 `-`면 두 allele을 reverse complement로 바꾼다 | `liftover_failed` |
| 7 | Reference와 대조한다. NEA가 REF와 같으면 ALT는 EA이고 `ea_is_alt`는 true. EA가 REF와 같으면 ALT는 NEA이고 false. 둘 다 아니면 두 allele의 reverse complement로 한 번 더 시도하고 맞으면 `strand_flipped` 표지. 그래도 아니면 뺀다 | `ref_mismatch` |
| 8 | A/T나 C/G variant이고 EAF가 0.4 이상 0.6 이하이거나 없으면 `direction_ambiguous` 표지 |  |
| 9 | EAF가 있으면 minor allele frequency 기준, INFO column이 있으면 INFO 기준을 적용한다. EAF가 없으면 남기고 `eaf_missing` 표지 | `low_maf`, `low_info` |
| 10 | 같은 variant ID는 n이 가장 큰 행만 남긴다(같으면 file에서 먼저 나온 행) | `duplicate` |
| 11 | (chromosome 번호, pos, ref, alt) 순으로 정렬한다 |  |

`beta`, `z`, `eaf`는 effect allele 기준 그대로 둔다. Case-control인데 SE가 없고 `case_fraction`도 없으면 계산 전에 오류로 끝낸다.

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_common_sumstats_quirks(genome, ssf_cfg):               # Review Focus 1
    raw = rows(genome, [
        dict(chrom="1",    pos=101_000, beta=0.5,  se=0.01, p=0.0),              # p underflow
        dict(chrom="chr1", pos=102_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="23",   pos=103_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="X",    pos=104_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="1",    pos=105_000, beta=0.2,  se=0.0,  p=1e-3, eaf=0.3),    # SE 0: p에서 |z|, V는 근사
        dict(chrom="1",    pos=106_000, beta=-0.2, se=None, p=1e-3, eaf=0.3),    # SE 없음
        dict(chrom="1",    pos=107_000, beta=None, odds_ratio=1.2, se=0.05, p=2.6e-4),
        dict(chrom="1",    pos=108_000, beta=None, se=None, p=0.0),              # 쓸 수 없음
        dict(chrom="1",    pos=109_000, ea="I", nea="D", beta=0.1, se=0.02, p=5.7e-7),
    ])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    z = dict(zip(out["pos"], out["z"]))
    assert z[101_000] == pytest.approx(50.0) and z[107_000] == pytest.approx(math.log(1.2) / 0.05)
    assert z[105_000] == pytest.approx(norm.isf(5e-4)) and z[106_000] == pytest.approx(-norm.isf(5e-4))
    assert out.filter(pl.col("pos") == 105_000)["v"][0] == pytest.approx(1 / (2 * 1e5 * 0.3 * 0.7))
    assert why == {"non_autosomal": 2, "no_usable_statistic": 1, "unsupported_allele": 1}
    assert out.columns[:13] == list(M0_VARIANTS) and out["chrom"].unique().to_list() == ["chr1"]


def test_allele_orientation(genome, ssf_cfg):
    ref = genome.fetch("chr1", 199_999, 200_000); alt = other_base(ref)
    out, why = harmonize(frame([
        dict(chrom="1", pos=200_000, ea=alt, nea=ref, beta=0.1, se=0.02),                 # EA가 ALT
        dict(chrom="1", pos=200_000 + 10, ea=ref_at(genome, 200_010), nea=other_base(ref_at(genome, 200_010)), beta=0.1, se=0.02),
        dict(chrom="1", pos=200_020, ea="N", nea="N", beta=0.1, se=0.02),
        dict(chrom="1", pos=200_030, **mismatch_alleles(genome, 200_030), beta=0.1, se=0.02),
    ]), ssf_cfg, genome, None)
    assert out["ea_is_alt"].to_list() == [True, False]
    assert out["variant_id"][0] == f"chr1:200000:{ref}:{alt}"
    assert why == {"unsupported_allele": 1, "ref_mismatch": 1}


def test_direction_ambiguous_flag(genome, ssf_cfg): ...
    # A/T variant에 EAF 0.5 -> 표지 있음. EAF 0.2 -> 없음. A/G variant에 EAF 0.5 -> 없음


def test_filters_and_duplicates(genome, ssf_cfg): ...
    # EAF 0.004 -> low_maf. INFO 0.79 -> low_info. 같은 variant 두 행(n 5만, 10만) -> n 10만 행이 남고 duplicate 1


def test_liftover_and_strand(tmp_path, genome, hg19_cfg):
    chain = make_chain(tmp_path, [("chr1", 0, 1000, "chr1", 500_000, "+"), ("chr1", 2000, 1000, "chr2", 300_000, "-")])
    lifter = Lifter(chain)
    assert lifter.lift("chr1", 1) == ("chr1", 500_001, "+") and lifter.lift("chr1", 5000) is None
    # "-" block의 행은 allele이 reverse complement된 뒤 REF와 맞아 남는다. Block 밖의 행은 liftover_failed


def test_case_control_without_se_needs_case_fraction(genome, ssf_cfg): ...   # ValueError, match="case_fraction"


def test_read_sumstats_mapping_and_gzip(tmp_path): ...
    # tab, comma, 공백 구분 file과 .gz를 읽는다. config의 columns mapping이 GWAS_SSF보다 우선한다. 필수 column이 없으면 이름을 담아 ValueError
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m0 -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** pyfaidx와 pyliftover의 API는 Context7로 확인한다. Reference 대조는 chromosome별로 구간을 한 번 읽어 numpy로 비교한다(행마다 `fetch`를 부르지 않는다). `synth_sumstats`의 locus는 LD 없이 만든다. Causal의 z만 지정값이고 나머지는 N(0, 1)이다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS. `make_genome`은 session 범위 fixture로 한 번만 만든다.
- [ ] **Step 5: Commit한다.**

### Task 12: M1 locus 정의와 Bayes factor `[dev]`

**Files:**

- Create: `src/epispectra/m1/__init__.py`, `src/epispectra/m1/loci.py`, `src/epispectra/m1/finemap.py`
- Test: `tests/m1/test_loci.py`, `tests/m1/test_bf.py`

**Interfaces:**

- Consumes: `LociConfig`, `FinemapConfig`, `parse_region`(Task 10), `log_abf`, `default_w`(Task 5), `log_posterior`(Task 6).
- Produces:

```python
def z_threshold(p: float) -> float: ...                                   # norm.isf(p / 2)
def define_loci(variants: pl.DataFrame, cfg: LociConfig) -> pl.DataFrame: ...
#   locus_id, chrom, start, end, lead_variant, lead_pos, lead_z, status, rank.  status: "kept" | "excluded_region" | "over_max"
def assign_variants(variants: pl.DataFrame, loci: pl.DataFrame) -> pl.DataFrame: ...
#   status가 kept인 locus의 구간에 든 variant에 locus_id를 붙인다. (locus 순위, pos, ref, alt) 순
def resolve_w(cfg: FinemapConfig, trait_type: TraitType) -> float: ...
def compute_bf(assigned: pl.DataFrame, w: float) -> pl.DataFrame: ...     # locus_id, variant_id, chrom, pos, log_bf, alpha_uniform
def run_bf(ctx: RunContext) -> StageRecord: ...                           # stage "m1_bf": m1_loci_def.parquet, m1_bf.parquet
```

`define_loci`의 규칙(spec “M1 Fine-map”의 1 \~ 5와 P10, P11):

1. 유의 variant는 z의 절댓값이 `z_threshold(p_threshold)`보다 큰 것이다. 절댓값 내림차순, 같으면 (chromosome 번호, pos, ref, alt) 순으로 정렬한다.
2. 맨 위를 lead로 잡고, 같은 chromosome에서 위치 차이가 `window_kb` × 1000 이하인 유의 variant를 흡수한다. 남은 것에서 반복한다.
3. Lead의 구간은 BED로 \[lead − 1 − 500,000, lead + 500,000)이고 시작은 0 아래로 내려가지 않는다. 같은 chromosome의 이웃 lead와 구간이 겹치면 mid = (두 lead 위치의 합) // 2에서 자른다. 왼쪽 locus의 end와 오른쪽 locus의 start가 모두 mid다(pos가 mid 이하면 왼쪽).
4. 모든 구간을 만든 다음, lead가 `exclude_regions` 안에 있는 locus의 status를 `excluded_region`으로 한다.
5. 남은 locus를 lead의 z 절댓값 순으로 세어 `max_loci`를 넘는 것은 `over_max`다.
6. `restrict_to`가 있으면 1 \~ 5를 하지 않는다. 구간 하나가 locus 하나이고 lead는 구간 안에서 z 절댓값이 가장 큰 variant다. Variant가 없는 구간은 오류다.
7. `locus_id`는 `<chrom>_<lead 위치>`다.

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_z_threshold():
    assert z_threshold(5e-8) == pytest.approx(5.4513, abs=1e-3)


@given(st.lists(st.tuples(st.sampled_from(["chr1", "chr2", "chr6"]), st.integers(1, 60_000_000), st.floats(5.5, 30)),
                min_size=1, max_size=80, unique_by=lambda t: (t[0], t[1])))
def test_loci_partition_significant_variants(sig):      # spec test 12
    loci = define_loci(variant_frame(sig), LociConfig())
    for _, g in loci.sort(["chrom", "start"]).group_by("chrom", maintain_order=True):
        assert all(a <= b for a, b in zip(g["end"][:-1], g["start"][1:]))
    for chrom, pos, _ in sig:
        inside = loci.filter((pl.col("chrom") == chrom) & (pl.col("start") < pos) & (pos <= pl.col("end")))
        assert inside.height == 1


def test_absorb_and_midpoint_cut():
    one = define_loci(variant_frame([("chr1", 1_000_000, 9.0), ("chr1", 1_400_000, 8.0)]), LociConfig())
    assert one.height == 1 and one["locus_id"][0] == "chr1_1000000" and (one["start"][0], one["end"][0]) == (499_999, 1_500_000)
    two = define_loci(variant_frame([("chr1", 1_000_000, 9.0), ("chr1", 1_600_000, 7.0)]), LociConfig()).sort("start")
    assert two["end"][0] == 1_300_000 and two["start"][1] == 1_300_000


def test_mhc_lead_takes_its_spill_with_it():            # P11
    loci = define_loci(variant_frame([("chr6", 33_900_000, 12.0), ("chr6", 34_200_000, 6.0)]), LociConfig())
    assert loci["status"].to_list() == ["excluded_region"]


def test_max_loci_keeps_most_significant():
    v = variant_frame([(f"chr{c}", 1_000_000, 6.0 + c) for c in range(1, 6)])
    loci = define_loci(v, LociConfig(max_loci=3))
    assert sorted(loci.filter(pl.col("status") == "kept")["chrom"]) == ["chr3", "chr4", "chr5"]
    assert loci.filter(pl.col("status") == "over_max").height == 2


def test_no_significant_variant_gives_empty_frame():
    loci = define_loci(variant_frame([("chr1", 1_000_000, 3.0)]), LociConfig())
    assert loci.height == 0 and "locus_id" in loci.columns


def test_restrict_to_ignores_p_threshold():             # P10
    v = variant_frame([("chr1", 1_100_000, 2.0), ("chr1", 1_200_000, -3.0), ("chr1", 3_000_000, 9.0)])
    loci = define_loci(v, LociConfig(restrict_to=["chr1:1000001-1500000"]))
    assert loci["locus_id"].to_list() == ["chr1_1200000"] and (loci["start"][0], loci["end"][0]) == (1_000_000, 1_500_000)


def test_bf_and_uniform_posterior():                    # spec test 14의 앞 절반
    a = assign_variants(variants, define_loci(variants, LociConfig()))
    out = compute_bf(a, 0.04)
    assert np.allclose(out["log_bf"], log_abf(a["z"].to_numpy(), a["v"].to_numpy(), 0.04), rtol=0, atol=1e-12)
    assert all(abs(s - 1.0) <= 1e-9 for s in out.group_by("locus_id").agg(pl.col("alpha_uniform").sum())["alpha_uniform"])


def test_resolve_w():
    assert resolve_w(FinemapConfig(), "case_control") == 0.04 and resolve_w(FinemapConfig(), "quantitative") == 0.0225
    assert resolve_w(FinemapConfig(w=0.01), "case_control") == 0.01
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m1 -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `finemap.method`가 `susie_rss`면 `run_bf`는 Task 34의 경로로 넘긴다. Task 34 전에는 `susie` extra가 필요하다는 message의 오류를 낸다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

**Gate 2:** 합성 summary statistics(`synth_sumstats`로 locus 5개)를 M0와 `m1_bf`에 통과시키면 locus 5개가 나오고 locus마다 `alpha_uniform`의 합이 1이다. `tests/m0`, `tests/m1` 전부 통과.

## Phase 3: Offline pipeline

이 phase가 끝나면 AlphaGenome 없이(`sequence.backend: none`) M0부터 M5까지가 합성 자료에서 끝까지 돈다. 실제 bundle은 Phase 4에서 만들고, 여기서는 같은 schema의 합성 mini bundle을 쓴다.

### Task 13: Bundle reader와 합성 mini bundle `[dev]`

**Files:**

- Create: `src/epispectra/bundle/__init__.py`, `src/epispectra/bundle/manifest.py`, `src/epispectra/bundle/reader.py`, `tests/fixtures/mini_bundle.py`
- Test: `tests/bundle/test_reader.py`

**Interfaces:**

- Consumes: `Theta`, `load_theta_frozen`, `save_theta_frozen`, `prespecified_theta`(Task 7), `make_genome`(Task 11).
- Produces: bundle의 file schema(아래 표)와 reader.

| File | Column 또는 key | 비고 |
| --- | --- | --- |
| `bundle_manifest.json` | `bundle_version`, `schema_major`, `doi`, `created`, `files{이름: {sha256, bytes}}`, `optional[]`, `notes[]` | `optional`은 없어도 되는 file 목록 |
| `ccre.parquet` | `ccre_idx`(uint32, 0부터), `ccre_id`, `chrom`, `start`, `end`, `ccre_class` | (chrom, start) 순 |
| `groups.parquet` | `group`, `family`, `curated`, `description`, `n_biosamples`, `n_access`, `n_h3k27ac`, `n_h3k4me1`, `n_h3k4me3`, `n_h3k27me3`, `n_ctcf` | `all`이라는 행이 하나 있다 |
| `biosamples.parquet` | `biosample_idx`(uint16), `biosample_id`, `name`, `ontology_id`, `group`, `has_access`, `has_h3k27ac`, `has_h3k4me1`, `has_h3k4me3`, `has_h3k27me3`, `has_ctcf` |  |
| `ccre_group_signal.parquet` | `ccre_idx`, `group`, `q_access`, `q_h3k27ac`, `q_h3k4me1`, `q_h3k4me3`, `q_h3k27me3`, `q_ctcf`(uint8, null 가능) | P7. 값 ÷ 255가 quantile. (group, ccre\_idx) 순. `group`이 `all`인 행은 묶음별 값의 최댓값 |
| `ccre_top_biosamples.parquet` | `ccre_idx`, `rank`(1 \~ 3), `biosample_idx`, `q_access`, `q_h3k27ac` | P7. max(q\_access, q\_h3k27ac)가 큰 순 |
| `e2g_links/<chrom>.parquet` | `start`, `end`, `gene_id`, `biosample_idx`, `score`(float32) | Spec의 `e2g_links.parquet`를 chromosome별로 나눈 것. start 순 |
| `genes.parquet` | `gene_id`, `gene_symbol`, `chrom`, `start`, `end`, `strand`, `gene_type` |  |
| `tss.parquet` | `gene_id`, `chrom`, `pos`(1-based), `strand` | Protein-coding gene의 basic transcript |
| `exons.parquet` | `gene_id`, `chrom`, `start`, `end`, `is_cds` | P8 |
| `splice_sites.parquet` | `gene_id`, `chrom`, `start`, `end` | Intron 양 끝의 2 bp 구간 |
| `compartments.parquet` (선택) | `chrom`, `start`, `end`, `group`, `compartment` |  |
| `theta_frozen.json` | Task 7의 형식 |  |
| `ag_transform.json` | `schema`, `version`, `source`, `input_scale`, `cut` | Task 23 |
| `motifs/pwms.npz`, `motifs/motifs.parquet` | `motifs.parquet`: `motif_id`, `tf_names`(list), `length`, `offset`, `threshold`, `excluded`. `pwms.npz`: `logodds`(float32, (길이 합, 4), 열 순서 A, C, G, T) | 실제 값은 Task 18이 만든다. Mini bundle의 `threshold`는 consensus 점수에서 2를 뺀 값을 직접 넣는다 |

```python
SUPPORTED_BUNDLE_MAJOR = 2
class BundleError(Exception): ...

class Bundle:
    def __init__(self, root: Path) -> None: ...                # manifest를 읽고 major가 다르면 BundleError
    version: str
    doi: str | None
    def resolve_groups(self, names: Sequence[str] | Literal["auto", "all"]) -> list[str]: ...
    def groups(self) -> pl.DataFrame: ...
    def biosamples(self) -> pl.DataFrame: ...
    def ccre(self) -> pl.DataFrame: ...
    def group_signal(self, groups: Sequence[str]) -> pl.DataFrame: ...
    def top_biosamples(self) -> pl.DataFrame: ...
    def e2g(self, chrom: str, start: int, end: int) -> pl.DataFrame: ...   # 구간과 겹치는 link
    def genes(self) -> pl.DataFrame: ...
    def tss(self) -> pl.DataFrame: ...
    def exons(self) -> pl.DataFrame: ...
    def splice_sites(self) -> pl.DataFrame: ...
    def compartments(self) -> pl.DataFrame | None: ...
    def theta_frozen(self) -> Theta: ...
    def read_json(self, name: str) -> dict: ...

def verify_bundle(root: Path, checksums: bool = True) -> list[str]: ...     # 문제 목록. 비어 있으면 정상

# tests/fixtures/mini_bundle.py
@dataclass(frozen=True)
class MiniBundle:
    root: Path
    spots: dict[str, tuple[str, int]]     # 이름 -> (chrom, pos)
def make_mini_bundle(dir: Path, genome: RefGenome, seed: int = 0, major: int = 2) -> MiniBundle: ...
```

`make_mini_bundle`이 만드는 것: 묶음 `b_cell`, `t_cell`, `hepatocyte`와 `all`. Fixture genome의 chromosome마다 5 kb 간격의 cCRE(class는 PLS, pELS, dELS, CTCF-only가 섞임), 100 kb 간격의 gene(CDS exon 2개, TSS, splice site), dELS의 20%에 link, 사전 지정값의 `theta_frozen.json`, quantile 입력의 `ag_transform.json`, matrix 3개의 `motifs/`. `spots`의 key는 `active_enhancer`(b\_cell에서 q 1.0이고 다른 묶음에서 0), `inactive_enhancer`(모든 묶음에서 0), `active_promoter`, `linked_enhancer`(b\_cell biosample의 link 있음), `linked_elsewhere`(hepatocyte biosample의 link만 있음), `cds`, `splice_site`, `no_ccre`다. AlphaGenome output은 들어가지 않는다.

- [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_major_mismatch_is_refused_before_any_read(tmp_path, genome):     # Review Focus 5
    mb = make_mini_bundle(tmp_path, genome, major=3)
    with pytest.raises(BundleError, match=r"bundle major 3.*supports 2"):
        Bundle(mb.root)


def test_unknown_group_lists_valid_names(mini):                           # Review Focus 5
    with pytest.raises(BundleError, match=r"b_cel.*b_cell.*hepatocyte.*t_cell"):
        Bundle(mini.root).resolve_groups(["b_cel"])
    assert Bundle(mini.root).resolve_groups(["t_cell", "b_cell"]) == ["b_cell", "t_cell"]
    assert Bundle(mini.root).resolve_groups("all") == ["all"]


def test_verify_detects_corruption_and_missing(mini):
    assert verify_bundle(mini.root) == []
    (mini.root / "genes.parquet").write_bytes(b"broken")
    (mini.root / "tss.parquet").unlink()
    assert sorted(p.split(":")[0] for p in verify_bundle(mini.root)) == ["genes.parquet", "tss.parquet"]


def test_optional_files_may_be_absent(mini):
    assert Bundle(mini.root).compartments() is None and verify_bundle(mini.root) == []


def test_e2g_window_query(mini):
    chrom, pos = mini.spots["linked_enhancer"]
    links = Bundle(mini.root).e2g(chrom, pos - 1, pos)
    assert links.height >= 1 and {"start", "end", "gene_id", "biosample_idx", "score"} <= set(links.columns)


def test_theta_frozen_is_validated(mini):
    assert Bundle(mini.root).theta_frozen().values == PRESPECIFIED
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/bundle -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Parquet는 `pl.scan_parquet`으로 읽고 필요한 행만 모은다. `resolve_groups`는 없는 이름마다 `difflib.get_close_matches`의 제안과 전체 이름 목록을 message에 넣는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 14: M3 Observed context `[dev]`

**Files:**

- Create: `src/epispectra/m3/__init__.py`, `src/epispectra/m3/context.py`
- Test: `tests/m3/test_context.py`

**Interfaces:**

- Consumes: `Bundle`, `BundleError`(Task 13), `M3_CONTEXT`(Task 10), `m1_bf.parquet`의 column(Task 12).
- Produces:

```python
PROMOTER_CLASSES = frozenset({"PLS"})
ENHANCER_CLASSES = frozenset({"pELS", "dELS"})

def annotate_context(variants: pl.DataFrame, bundle: Bundle, groups: Sequence[str]) -> pl.DataFrame: ...   # M3_CONTEXT
def group_enrichment(bf: pl.DataFrame, bundle: Bundle, active: float = 0.5,
                     n_boot: int = 200, seed: int = 20270101) -> pl.DataFrame: ...
#   group, enrichment, ci_low, ci_high, n_loci. 묶음마다 한 행(`all` 제외)
def choose_groups(cfg_groups: Sequence[str] | Literal["auto", "all"], enrichment: pl.DataFrame,
                  bundle: Bundle) -> tuple[list[str], list[str]]: ...       # (쓸 묶음, 실행 수준 표지)
def run(ctx: RunContext) -> StageRecord: ...     # stage "m3": m3_context.parquet, m3_enrichment.parquet, m3_groups.json
```

규칙:

- Variant의 구간은 BED로 \[pos − 1, pos − 1 + len(ref))다. cCRE와 겹치면 그 cCRE에 놓인 것이다. 둘 이상과 겹치면 겹친 길이가 가장 긴 것, 같으면 start가 작은 것을 쓴다.
- Mark 값은 uint8 ÷ 255다. 묶음을 여러 개 적으면 mark마다 biosample 수(`groups.parquet`의 `n_<mark>`)로 가중평균한다. `all`은 bundle의 `all` 행을 쓴다.
- `ctx_active`는 `q_access`와 `q_h3k27ac` 가운데 큰 값이다. 하나가 null이면 다른 하나, 둘 다 null이거나 cCRE 밖이면 0이다. cCRE 밖이면 `ccre_id`와 mark 값은 null이다.
- Enrichment는 묶음 g마다 (locus별 “활성 cCRE에 놓인 variant의 `alpha_uniform` 합”의 평균) ÷ (locus별 “활성 cCRE에 놓인 variant의 비율”의 평균)이다. 활성은 그 묶음의 `ctx_active`가 `active` 이상인 것이다. 구간은 locus를 복원추출한 bootstrap의 2.5%와 97.5% 분위수다. 분모가 0인 묶음은 null이다.
- `choose_groups`: 이름 목록이면 `resolve_groups`의 결과. `auto`면 `ci_low`가 1보다 큰 묶음 가운데 enrichment가 가장 높은 것 하나와 표지 `context_auto_selected`. 그런 묶음이 없으면 `all`과 표지 `context_unresolved`. `all`이면 `all`과 표지 없음. 선택 결과와 표지는 `m3_groups.json`에 쓴다.
- `run`은 계산 전에 `resolve_groups`를 부른다. Enrichment 표는 묶음을 명시한 경우에도 쓴다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def ctx_at(mini, key, groups):
    chrom, pos = mini.spots[key]
    return annotate_context(variant_at(chrom, pos), Bundle(mini.root), groups).row(0, named=True)


def test_ctx_active_by_group(mini):
    assert ctx_at(mini, "active_enhancer", ["b_cell"])["ctx_active"] == 1.0
    assert ctx_at(mini, "active_enhancer", ["hepatocyte"])["ctx_active"] == 0.0
    assert ctx_at(mini, "active_enhancer", ["all"])["ctx_active"] == 1.0
    r = ctx_at(mini, "no_ccre", ["b_cell"])
    assert r["ctx_active"] == 0.0 and r["ccre_id"] is None and r["q_access"] is None


def test_union_is_biosample_weighted_mean(mini):
    b = Bundle(mini.root); g = {r["group"]: r for r in b.groups().iter_rows(named=True)}
    qb, qt = ctx_at(mini, "active_promoter", ["b_cell"])["q_access"], ctx_at(mini, "active_promoter", ["t_cell"])["q_access"]
    nb, nt = g["b_cell"]["n_access"], g["t_cell"]["n_access"]
    assert ctx_at(mini, "active_promoter", ["b_cell", "t_cell"])["q_access"] == pytest.approx((qb * nb + qt * nt) / (nb + nt))


def test_columns_and_one_row_per_variant(mini, synth_m0):
    out = annotate_context(synth_m0, Bundle(mini.root), ["b_cell"])
    assert out.columns[:13] == list(M3_CONTEXT) and out.height == synth_m0.height
    assert out["ctx_active"].is_between(0, 1).all()


def test_unknown_group_fails_before_compute(mini, synth_m0):                # Review Focus 5
    with pytest.raises(BundleError, match="b_cell"):
        annotate_context(synth_m0, Bundle(mini.root), ["bcell"])


def test_auto_picks_planted_group_and_falls_back(mini):
    planted = bf_with_causals_in(mini, group="b_cell", n_loci=40, seed=1)   # causal을 b_cell 활성 cCRE에 심는다
    e = group_enrichment(planted, Bundle(mini.root))
    assert choose_groups("auto", e, Bundle(mini.root)) == (["b_cell"], ["context_auto_selected"])
    null = bf_with_causals_in(mini, group=None, n_loci=40, seed=1)          # causal을 균등하게 뽑는다
    assert choose_groups("auto", group_enrichment(null, Bundle(mini.root)), Bundle(mini.root)) == (["all"], ["context_unresolved"])


def test_enrichment_is_seeded(mini): ...    # 같은 seed면 표가 같다
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m3 -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** 겹침은 chromosome별로 cCRE의 start 배열에 `np.searchsorted`를 써서 구한다. ENCODE cCRE는 서로 겹치지 않으므로 variant의 양 끝만 찾으면 된다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 15: M4 Gene link `[dev]`

**Files:**

- Create: `src/epispectra/m4/__init__.py`, `src/epispectra/m4/links.py`
- Test: `tests/m4/test_links.py`

**Interfaces:**

- Consumes: `Bundle`(Task 13), `M4_LINKS`(Task 10).
- Produces:

```python
def annotate_links(variants: pl.DataFrame, bundle: Bundle, groups: Sequence[str]) -> tuple[pl.DataFrame, pl.DataFrame]: ...
#   m4_links:   M4_LINKS + in_context(bool)
#   m4_variant: variant_id, e2g_linked, coding_splice, in_cds, near_splice, link_fallback
def run(ctx: RunContext) -> StageRecord: ...     # stage "m4": m4_links.parquet, m4_variant.parquet. 묶음은 m3_groups.json에서 읽는다
```

규칙:

- Variant 구간(Task 14와 같은 정의)이 link의 element 구간과 겹치면 그 link를 갖는다.
- 묶음 안 biosample의 link가 있으면 gene마다 최고 점수로 집계하고 `n_biosamples`는 그 gene에 link가 있는 묶음 안 biosample 수다(`in_context` true). 묶음 안 link가 하나도 없는 variant는 전체 biosample에서 같은 집계를 한다(`in_context` false). `all`이면 전체 biosample이 묶음이다.
- `link_source`는 세 가지다. `coding`은 variant가 그 gene의 CDS 안이거나 splice site 구간 안일 때다. `re2g`는 위의 link다. `distance`는 `coding`과 `re2g`가 모두 없는 variant에 붙이는 가장 가까운 protein-coding TSS 3개이고 `score`는 null이다.
- `rank`는 variant 안에서 `coding`, 묶음 안 `re2g`(점수 내림차순), 묶음 밖 `re2g`(점수 내림차순), `distance`(거리 오름차순)의 순서다. 같으면 `gene_id` 순이다.
- `distance_to_tss`는 그 gene의 TSS 가운데 가장 가까운 것까지의 bp 거리(0 이상)다.
- `e2g_linked`는 `in_context`가 true인 `re2g` link가 하나라도 있으면 1이다. `coding_splice`는 `in_cds`나 `near_splice`가 true면 1이다. `link_fallback`은 link가 `distance`뿐일 때 true다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def links_at(mini, key, groups=("b_cell",)):
    chrom, pos = mini.spots[key]
    return annotate_links(variant_at(chrom, pos), Bundle(mini.root), list(groups))


def test_in_context_link(mini):
    links, v = links_at(mini, "linked_enhancer")
    assert v["e2g_linked"][0] == 1 and v["link_fallback"][0] is False
    top = links.sort("rank").row(0, named=True)
    assert top["link_source"] == "re2g" and top["in_context"] is True and top["rank"] == 1 and top["n_biosamples"] >= 1


def test_link_only_in_other_group(mini):
    links, v = links_at(mini, "linked_elsewhere")
    assert v["e2g_linked"][0] == 0 and v["link_fallback"][0] is False
    assert links["link_source"].unique().to_list() == ["re2g"] and not links["in_context"].any()
    assert links_at(mini, "linked_elsewhere", ("all",))[1]["e2g_linked"][0] == 1


def test_distance_fallback(mini):
    links, v = links_at(mini, "no_ccre")
    assert v["link_fallback"][0] is True and links.height == 3
    assert links["link_source"].unique().to_list() == ["distance"] and links["score"].null_count() == 3
    assert links.sort("rank")["distance_to_tss"].is_sorted()


def test_coding_and_splice(mini):
    for key, col in (("cds", "in_cds"), ("splice_site", "near_splice")):
        links, v = links_at(mini, key)
        assert v["coding_splice"][0] == 1 and v[col][0] is True
        assert links.sort("rank")["link_source"][0] == "coding"
    assert links_at(mini, "active_enhancer")[1]["coding_splice"][0] == 0


def test_columns_and_coverage(mini, synth_m0):
    links, v = annotate_links(synth_m0, Bundle(mini.root), ["b_cell"])
    assert links.columns[:8] == list(M4_LINKS) and v.height == synth_m0.height
    assert set(links["variant_id"]) == set(synth_m0["variant_id"])        # 모든 variant가 행을 하나 이상 갖는다
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m4 -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Chromosome마다 locus 구간과 겹치는 link만 `Bundle.e2g`로 읽는다. 가까운 TSS는 정렬된 TSS 위치에 `np.searchsorted`로 찾는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 16: Pass 1, M5 Integrate, 진단 `[dev]`

**Files:**

- Create: `src/epispectra/core/diagnostics.py`, `src/epispectra/m5/__init__.py`, `src/epispectra/m5/integrate.py`
- Modify: `src/epispectra/m1/finemap.py`(pass 1)
- Test: `tests/core/test_diagnostics.py`, `tests/m1/test_pass1.py`, `tests/m5/test_integrate.py`

**Interfaces:**

- Consumes: Task 5 \~ 8의 core 함수, `m1_bf.parquet`, `m3_context.parquet`, `m4_variant.parquet`, `Bundle.theta_frozen`, `M1_LOCI`, `M1_VARIANTS`, `M5_POSTERIOR`, `M5_LOCI`.
- Produces:

```python
# core/diagnostics.py. 입력은 locus 하나의 배열
def prior_dominated(alpha: NDArray, alpha_uniform: NDArray) -> NDArray[np.bool_]: ...    # alpha_uniform < 0.05 이고 alpha >= 0.5
def close_competitor(alpha: NDArray) -> NDArray[np.bool_]: ...                            # 바로 다음 순위의 alpha가 자기 alpha의 절반 이상
def top_stable_under_w(z: NDArray, v: NDArray, s: NDArray, w: float, factors: Sequence[float] = (0.25, 4.0)) -> bool: ...
def top_stable_under_theta(log_bf: NDArray, a: NDArray, theta: Theta, factors: Sequence[float] = (0.5, 2.0)) -> bool: ...

# m1/finemap.py
def pass1(bf: pl.DataFrame, local: pl.DataFrame, theta: Theta, seq: SequenceConfig,
          loci: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]: ...                  # (M1_VARIANTS, M1_LOCI)
#   local: variant_id, ctx_active, e2g_linked, coding_splice
def run_pass1(ctx: RunContext) -> StageRecord: ...       # stage "m1_pass1": m1_variants.parquet, m1_loci.parquet

# m5/integrate.py
def assemble_annotations(candidates: pl.DataFrame, local: pl.DataFrame, m2_variant: pl.DataFrame | None) -> pl.DataFrame: ...
#   variant_id + ANNOTATIONS. m2_variant가 None이면 ag_impact와 ag_x_ctx는 0
@dataclass(frozen=True)
class IntegrateOutputs:
    posterior: pl.DataFrame      # M5_POSTERIOR. 행은 후보 variant
    loci: pl.DataFrame           # M5_LOCI
    theta_json: dict
def integrate(m1_variants: pl.DataFrame, m1_loci: pl.DataFrame, m0: pl.DataFrame, annot: pl.DataFrame,
              theta: Theta, mode: Literal["uniform", "fixed", "eb"], w: float, level: float = 0.95,
              threads: int = 1) -> IntegrateOutputs: ...
def run(ctx: RunContext) -> StageRecord: ...             # stage "m5": m5_posterior.parquet, m5_loci.parquet, m5_theta.json
```

`M5_LOCI`의 column: `locus_id`, `n_variants`, `n_candidates`, `coverage`, `excluded_mass_bound`, `uniform_mass_outside`, `lead_z`, `lead_neg_log10_p`, `cs95_size`, `cs95_size_uniform`, `top_variant`, `top_variant_uniform`, `prior_changed_top`, `w_stable`, `theta_stable`, `flags`.

규칙:

- Pass 1의 prior는 mode와 무관하게 `theta`의 local 가중치만 쓴다. `alpha_uniform`은 window 전체에서 구한다.
- 후보 선정은 `coverage_for_budget`과 `select_candidates`로 한다. `sequence.scope`가 `all`이면 모든 variant가 후보이고 `coverage`는 1, `excluded_mass_bound`는 0이다. 공통 coverage가 목표보다 낮아지면 모든 locus에 `coverage_lowered` 표지를 붙인다.
- `excluded_mass_bound`의 R은 lookup 가중치의 합이다. `m1_loci`에는 pass 1에 준 `theta`의 `lookup_sum()`으로 구한 값을 쓴다(pass 1은 mode를 모른다. `backend: none`이면 0이다). `m5_loci`에는 최종 posterior에 실제로 쓴 가중치로 다시 구한 값을 쓴다. 그래서 `m5_loci`의 값은 `uniform` mode와 `backend: none`에서는 0이다.
- 최종 posterior는 후보 위에서 구한다. `uniform` mode의 `alpha`는 `alpha_uniform`을 후보 위에서 다시 정규화한 값이다. `pip`는 `alpha`와 같다(single signal).
- `in_cs95`는 후보 위의 `alpha`로, `in_cs95_uniform`과 `cs95_size_uniform`은 window 전체의 `alpha_uniform`으로 구한다.
- Variant 표지: `prior_dominated`, `close_competitor`, `backend_missing`(lookup 값이 없을 때), M0의 `direction_ambiguous`. Locus 표지: `coverage_low`(`excluded_mass_bound` 0.05 초과), `single_signal_assumed`(항상), `w_sensitive`(`w_stable`이 false), `theta_sensitive`(`theta_stable`이 false), `coverage_lowered`.
- `integrate`는 끝에서 ledger 잔차와 locus별 alpha 합을 검사하고 1e-9를 넘으면 locus ID와 함께 오류를 낸다(A2).
- Locus 단위 계산은 thread pool로 나누고 결과는 locus 순서로 이어 붙인다(P5).
- `eb` mode는 Task 26에서 붙인다. 여기서는 `eb`를 받으면 `NotImplementedError`를 낸다.
- `m5.run`은 `sequence.backend`가 `none`이면 `m2_variant.parquet` 없이 진행하고, 아니면 그 file이 없을 때 오류를 낸다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
# tests/core/test_diagnostics.py
def test_prior_dominated_thresholds():
    a, u = np.array([0.5, 0.5, 0.49, 0.9]), np.array([0.049, 0.05, 0.01, 0.04])
    assert prior_dominated(a, u).tolist() == [True, False, False, True]


def test_close_competitor():
    assert close_competitor(np.array([0.5, 0.3, 0.1, 0.1])).tolist() == [True, False, True, False]


def test_theta_sensitivity_detects_a_flip():
    log_bf, a = np.array([2.0, 0.5]), np.array([[0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0]])     # s = (0, log 3): 1위는 0번
    assert top_stable_under_theta(log_bf, a, prespecified_theta()) is False            # 두 배면 2 log 3 = 2.2 > 1.5
    assert top_stable_under_theta(np.array([5.0, 0.5]), a, prespecified_theta()) is True


def test_w_sensitivity_detects_a_flip(): ...
    # V가 크게 다른 두 variant(z 6과 V 1e-4, z 6.4와 V 4e-3)에서 W를 0.25배와 4배로 바꾸면 1위가 바뀐다 -> False

# tests/m1/test_pass1.py
def test_pass1_ignores_lookup_weights_and_mode(bf, local, loci):
    t1 = prespecified_theta()
    t2 = dataclasses.replace(t1, values={**t1.values, "ag_impact": 0.0, "ag_x_ctx": 0.0})
    v1, _ = pass1(bf, local, t1, SequenceConfig(), loci); v2, _ = pass1(bf, local, t2, SequenceConfig(), loci)
    assert v1["alpha_pass1"].equals(v2["alpha_pass1"])


def test_uniform_mass_outside_identity(bf, local, loci):                   # spec test 14
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(), loci)
    for row in l.iter_rows(named=True):
        g = v.filter(pl.col("locus_id") == row["locus_id"])
        assert abs(g["alpha_uniform"].sum() - 1.0) <= 1e-9
        assert row["uniform_mass_outside"] == pytest.approx(1.0 - g.filter("is_candidate")["alpha_uniform"].sum(), abs=1e-12)
        assert g.filter("is_candidate")["alpha_pass1"].sum() >= row["coverage"] - 1e-12
        assert row["excluded_mass_bound"] == pytest.approx(excluded_mass_bound(1 - g.filter("is_candidate")["alpha_pass1"].sum(), math.log(8)))


def test_budget_and_scope(bf, local, loci):
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(max_lookups=200), loci)
    assert v["is_candidate"].sum() <= 200 and l["coverage"].n_unique() == 1 and l["coverage"][0] < 0.999
    assert all("coverage_lowered" in f for f in l["flags"])
    v, l = pass1(bf, local, prespecified_theta(), SequenceConfig(scope="all"), loci)
    assert v["is_candidate"].all() and (l["excluded_mass_bound"] == 0).all() and (l["coverage"] == 1).all()

# tests/m5/test_integrate.py
def test_invariants_and_contributions(m5_inputs):                          # spec test 3, A2
    out = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04).posterior
    resid = out["log_bf"] + sum(out[f"contrib_{n}"] for n in ANNOTATIONS) - out["log_z_locus"] - out["log_alpha"]
    assert resid.abs().max() <= 1e-9
    assert all(abs(s - 1) <= 1e-9 for s in out.group_by("locus_id").agg(pl.col("alpha").sum())["alpha"])
    assert np.allclose(out["contrib_ctx_active"], math.log(3) * out["ctx_active"].to_numpy(), atol=1e-12)
    assert out.columns[: len(M5_POSTERIOR)] == list(M5_POSTERIOR)


def test_uniform_mode_is_renormalized_uniform(m5_inputs): ...
    # mode="uniform": alpha == alpha_uniform / (locus 안 후보의 alpha_uniform 합), 모든 contrib column이 0


def test_candidate_posterior_within_bound(m5_inputs_full_and_candidates):  # spec test 8
    full, cand, b = m5_inputs_full_and_candidates        # 같은 locus를 scope all과 candidates로 계산한 alpha, 그리고 excluded_mass_bound
    assert np.all(cand - full <= b / (1 - b) + 1e-12) and np.all(cand >= full - 1e-12)


def test_flags(m5_inputs_with_planted_cases): ...
    # prior_dominated, close_competitor가 심은 variant에만 붙는다. 모든 locus에 single_signal_assumed.
    # max_lookups를 줄여 bound가 0.05를 넘긴 locus에 coverage_low. 조회 값이 없는 variant에 backend_missing


def test_threads_do_not_change_output(m5_inputs):                          # spec test 10
    a = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04, threads=1)
    b = integrate(**m5_inputs, theta=prespecified_theta(), mode="fixed", w=0.04, threads=10)
    assert a.posterior.equals(b.posterior) and a.loci.equals(b.loci)


def test_none_backend_sets_lookup_to_zero(m5_inputs): ...
    # assemble_annotations(..., m2_variant=None): ag_impact와 ag_x_ctx가 0, 모든 행의 flags에 backend_missing
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/core/test_diagnostics.py tests/m1/test_pass1.py tests/m5 -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `lead_neg_log10_p`는 `-(norm.logsf(abs(z)) + log 2) / log 10`으로 구한다(p가 underflow되지 않는다).
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 17: Pipeline, CLI(run, init), offline integration `[dev]`

**Files:**

- Modify: `src/epispectra/pipeline.py`, `src/epispectra/cli.py`
- Create: `src/epispectra/templates/config.template.yaml`
- Test: `tests/integration/conftest.py`, `tests/integration/test_offline_run.py`, `tests/integration/test_cli.py`

**Interfaces:**

- Consumes: 모든 stage의 `run`(Task 11, 12, 14, 15, 16), Task 10의 provenance 함수.
- Produces:

```python
STAGES: tuple[str, ...] = ("m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs", "m2_live", "m6")
STAGE_FUNCS: dict[str, Callable[[RunContext], StageRecord]]     # 구현된 stage만 등록한다. 뒤 task가 자기 stage를 더한다
STAGE_SECTIONS: dict[str, tuple[str, ...]]                      # stage의 config hash에 들어가는 section
STAGE_INPUTS: dict[str, tuple[str, ...]]                        # stage가 읽는 file(run_dir 기준)

def run_pipeline(cfg: Config, stages: Sequence[str] | None = None, resume: bool = False,
                 dry_run: bool = False) -> Path: ...             # run_dir를 돌려준다
def dry_run_report(ctx: RunContext) -> dict: ...                 # n_loci, n_window_variants, n_candidates, expected_lookups, hours_low, hours_high

# tests/integration/conftest.py
@pytest.fixture
def offline_cfg(tmp_path, genome, mini) -> Config: ...           # synth_sumstats의 locus 5개(chr1 3개, chr2 2개), backend none, groups [b_cell]
```

CLI:

| 명령 | 동작 | Exit code |
| --- | --- | --- |
| `epispectra init [PATH]` | 주석이 달린 config template을 쓴다. File이 이미 있으면 덮어쓰지 않는다 | 0, 이미 있으면 2 |
| `epispectra run CONFIG [--stage NAME]... [--resume] [--dry-run]` | `run_pipeline`. 끝나면 `run_dir`를 출력한다 | 0. Config나 bundle 오류는 2. 실행 중 실패는 1 |

규칙:

- Stage마다 입력 file의 hash와 `config_hash(cfg, STAGE_SECTIONS[stage])`를 만들고 `stage_is_fresh`면 건너뛴다. Stage가 예외로 끝나면 `status: failed` 기록을 남기고 다시 던진다. 출력은 `write_parquet_atomic`으로만 쓴다.
- `run_id`는 P6이다. `--resume`은 `out_dir`에서 hash 부분이 같은 가장 최근 `run_dir`를 찾아 이어 간다. 없으면 오류다. `--resume`이 없으면 항상 새 `run_dir`를 만든다.
- 시작할 때 `config.resolved.yaml`을 쓰고, 끝날 때(실패해도) `manifest.json`을 쓴다. Manifest의 `stages`는 stage 이름을 key로 하는 `StageRecord`의 dict, `n_loci`는 남은 locus 수다. `backend`는 `name`과 `lookups`를 갖고, `backend: none`이면 `name`은 `none`, `lookups`는 0이다(나머지 key는 Task 24가 더한다). Log는 `logs/run.log`에 `redact`를 거쳐 쓴다.
- 유의한 locus가 없으면 남은 stage는 올바른 column의 빈 table을 쓰고 정상 종료한다.
- `--dry-run`은 `m1_pass1`까지만 돌리고 `dry_run_report`를 출력한다. Backend를 만들지 않는다. 예상 시간은 조회 수 ÷ 초당 20과 조회 수 ÷ 초당 1.5다(Task 25가 실측 처리율로 바꾼다).
- `hours_high`가 24를 넘으면 경고를 출력한다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_offline_run_end_to_end(offline_cfg):
    rd = run_pipeline(offline_cfg)
    loci, post = pl.read_parquet(rd / "m5_loci.parquet"), pl.read_parquet(rd / "m5_posterior.parquet")
    assert loci.height == 5
    for name, cols in (("m0_variants", M0_VARIANTS), ("m1_loci", M1_LOCI), ("m1_variants", M1_VARIANTS),
                       ("m3_context", M3_CONTEXT), ("m4_links", M4_LINKS), ("m5_posterior", M5_POSTERIOR)):
        validate_columns(pl.read_parquet(rd / f"{name}.parquet"), cols, name)
    assert all(abs(s - 1) <= 1e-9 for s in post.group_by("locus_id").agg(pl.col("alpha").sum())["alpha"])
    assert all("backend_missing" in f for f in post["flags"])
    m = json.loads((rd / "manifest.json").read_text())
    assert m["backend"]["lookups"] == 0 and m["seed"] == 20270101 and set(m["stages"]) >= {"m0", "m1_bf", "m3", "m4", "m1_pass1", "m5"}
    assert (rd / "config.resolved.yaml").exists()


def test_planted_causal_is_top_in_each_locus(offline_cfg, planted): ...
    # synth_sumstats가 심은 causal(z 8)이 locus마다 rank 1이다


def test_no_significant_locus_exits_cleanly(offline_cfg_null, cli, tmp_path):         # Review Focus 2
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg_null))])
    rd = Path(res.stdout.strip().splitlines()[-1])
    assert res.exit_code == 0
    assert pl.read_parquet(rd / "m1_loci.parquet").height == 0 and pl.read_parquet(rd / "m5_posterior.parquet").height == 0
    assert pl.read_parquet(rd / "m5_posterior.parquet").columns[: len(M5_POSTERIOR)] == list(M5_POSTERIOR)
    m = json.loads((rd / "manifest.json").read_text())
    assert m["n_loci"] == 0 and m["backend"]["lookups"] == 0


def test_all_loci_in_excluded_region_exits_cleanly(offline_cfg, cli, tmp_path):   # Review Focus 2
    cfg = with_patch(offline_cfg, loci={"exclude_regions": ["chr1:1-4000000", "chr2:1-4000000"]})
    res = cli(["run", str(write_yaml(tmp_path, cfg))])
    assert res.exit_code == 0 and json.loads((last_run(res) / "manifest.json").read_text())["n_loci"] == 0


def test_rerun_is_identical_and_resume_skips(offline_cfg):                  # spec test 10
    a = run_pipeline(offline_cfg); b = run_pipeline(offline_cfg)
    for name in ("m0_variants", "m1_variants", "m3_context", "m4_links", "m5_posterior", "m5_loci"):
        assert pl.read_parquet(a / f"{name}.parquet").equals(pl.read_parquet(b / f"{name}.parquet"))
    before = (b / "stages" / "m0.json").read_text()
    assert run_pipeline(offline_cfg, resume=True) == b and (b / "stages" / "m0.json").read_text() == before


def test_threads_1_and_10_agree(offline_cfg): ...                           # spec test 10. runtime.threads만 다른 두 실행의 m5_posterior가 같다


def test_failed_stage_is_not_recorded_ok(offline_cfg, monkeypatch):
    monkeypatch.setitem(STAGE_FUNCS, "m4", raising_stage)
    with pytest.raises(RuntimeError):
        run_pipeline(offline_cfg)
    rd = latest_run_dir(offline_cfg)
    assert json.loads((rd / "stages" / "m4.json").read_text())["status"] == "failed"
    assert not (rd / "m4_links.parquet").exists() and (rd / "manifest.json").exists()


def test_dry_run_stops_after_pass1_and_reports(offline_cfg, cli, tmp_path):
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg)), "--dry-run"])
    assert res.exit_code == 0 and "expected_lookups" in res.stdout and not (last_run(res) / "m5_posterior.parquet").exists()


def test_config_error_exit_code(cli, tmp_path):
    bad = tmp_path / "c.yaml"; bad.write_text("input: {sumstats: x}\nunknown: 1\n")
    assert cli(["run", str(bad)]).exit_code == 2


def test_init_writes_loadable_template(cli, tmp_path):
    p = tmp_path / "config.yaml"
    assert cli(["init", str(p)]).exit_code == 0 and cli(["init", str(p)]).exit_code == 2
    assert set(yaml.safe_load(p.read_text())) == {"input", "reference", "loci", "finemap", "prior", "context", "sequence", "cards", "runtime"}


def test_outputs_stay_under_out_dir(offline_cfg): ...
    # 실행 전후로 입력 file과 bundle directory의 hash가 같고, out_dir와 cache_dir 밖에 새 file이 없다
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/integration -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Typer의 option 문법은 Context7로 확인한다. Test의 `cli`는 `typer.testing.CliRunner`를 감싼 fixture다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit하고 push해서 Windows CI의 통과를 확인한다.**

**Gate 3:** `uv run pytest -q`가 Windows와 Linux에서 전부 통과한다. `epispectra run`이 합성 자료에서 M0 \~ M5를 끝내고 두 번 실행한 결과가 같다.

## Phase 4: Bundle과 panel 추정

Task 18 \~ 20의 code와 test는 `[dev]`에서 합성 입력으로 쓰고, 실제 build는 `[build]`에서 돌린다. 원자료의 file 형식은 Task 3의 `SOURCES.draft.tsv`가 정한다. 아래 변환 규칙과 출력 schema는 형식과 무관하게 고정이다. Build 위치(T2)가 정해지지 않았으면 code와 test까지만 하고 실행 step에서 멈춘다.

### Task 18: Bundle build: source 목록, gene, cCRE, motif `[build]`

**Files:**

- Create: `src/epispectra/bundle_build/__init__.py`, `src/epispectra/bundle_build/sources.py`, `src/epispectra/bundle_build/gencode.py`, `src/epispectra/bundle_build/ccre.py`, `src/epispectra/bundle_build/motifs.py`, `src/epispectra/m2/__init__.py`, `src/epispectra/m2/motifs.py`(matrix 부분만. Scan은 Task 27), `design/v2/bundle/SOURCES.tsv`
- Test: `tests/bundle/test_sources.py`, `tests/bundle/test_gencode.py`, `tests/bundle/test_ccre.py`, `tests/m2/test_pwm.py`

**Interfaces:**

- Consumes: Task 13의 file schema, Task 3의 `SOURCES.draft.tsv`.
- Produces:

```python
# bundle_build/sources.py
@dataclass(frozen=True)
class Source:
    component: str; source: str; accession_or_url: str; assembly: str; file_format: str
    bytes: int; license: str; redistribution: Literal["yes", "no", "unknown"]; citation: str; sha256: str | None
def load_sources(path: Path) -> list[Source]: ...
def sources_hash(sources: Sequence[Source]) -> str: ...
def fetch(source: Source, dest_dir: Path, client: httpx.Client | None = None) -> Path: ...
#   이어받기(Range), 크기 확인, sha256이 있으면 대조. 이미 온전한 file이 있으면 받지 않는다

# bundle_build/gencode.py, ccre.py
def build_gene_tables(gtf: Path) -> dict[str, pl.DataFrame]: ...     # key: genes, tss, exons, splice_sites
def build_ccre(bed: Path) -> pl.DataFrame: ...

# m2/motifs.py
def parse_jaspar(path: Path) -> list[tuple[str, list[str], NDArray[np.float64]]]: ...   # (motif_id, tf_names, counts (L, 4))
def pfm_to_logodds(counts: NDArray[np.float64], pseudocount: float = 0.8) -> NDArray[np.float32]: ...
def pwm_threshold(logodds: NDArray[np.float32], p: float = 1e-4, step: float = 0.01) -> float | None: ...

# bundle_build/motifs.py
def build_motifs(jaspar_file: Path, out_dir: Path, release: str) -> pl.DataFrame: ...
```

규칙:

- Gene table(P8): `genes`는 GTF의 모든 gene이다. `gene_id`는 version suffix를 뗀 Ensembl ID이고 `_PAR_Y` 행은 뺀다. `tss`, `exons`, `splice_sites`는 gene type이 `protein_coding`이고 tag가 `basic`인 transcript에서만 만든다. `tss`는 transcript의 5' 끝(1-based)을 gene마다 중복 없이 모은 것이다. `exons`는 exon feature(`is_cds` false)와 CDS feature(`is_cds` true)의 구간이다. `splice_sites`는 transcript마다 이웃한 두 exon 사이 intron의 양 끝 2 bp 구간이다.
- cCRE: class 문자열은 원자료 그대로 둔다. (chromosome 번호, start) 순으로 정렬한 뒤 `ccre_idx`를 0부터 붙인다. 상염색체만 남긴다.
- Motif file 형식: `motifs/motifs.parquet`의 column은 `motif_id`, `tf_names`(list), `length`, `offset`, `threshold`, `excluded`다. `motifs/pwms.npz`의 `logodds`는 모든 matrix를 `offset` 순으로 이어 붙인 float32 (길이 합, 4) 배열이고 열 순서는 A, C, G, T다. `motifs/release.json`에 JASPAR release와 matrix 수를 적는다.
- Log-odds는 위치마다 log2(((count + pseudocount ÷ 4) ÷ (열의 합 + pseudocount)) ÷ 0.25)다.
- `pwm_threshold`(P12): 위치별 점수를 `step` 단위 정수로 반올림하고, 균등 배경에서 점수 합의 분포를 위치 순서대로 convolution해서 구한다. 위쪽 꼬리 확률이 `p` 이하가 되는 가장 작은 점수를 돌려준다. 최고 점수의 확률이 이미 `p`를 넘으면 None이다. None인 matrix는 `excluded`가 true다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_gene_tables_from_tiny_gtf(tmp_path):
    # Gene A(+): basic transcript의 exon 1000-1100, 2000-2100, 3000-3100(1-based, 양 끝 포함). CDS는 1050-1100, 2000-2100, 3000-3050
    # Gene B(-): exon 5000-5100, 6000-6100. Gene C: lncRNA. Gene A의 두 번째 transcript는 basic tag가 없다
    t = build_gene_tables(write_tiny_gtf(tmp_path))
    assert t["genes"].height == 3 and t["genes"]["gene_id"].str.contains(r"\.").sum() == 0
    assert t["tss"].sort("pos").select("gene_id", "pos", "strand").rows() == [("ENSG_A", 1000, "+"), ("ENSG_B", 6100, "-")]
    cds = t["exons"].filter("is_cds").sort("start").select("start", "end").rows()
    assert cds[:3] == [(1049, 1100), (1999, 2100), (2999, 3050)]
    ss = t["splice_sites"].filter(pl.col("gene_id") == "ENSG_A").sort("start").select("start", "end").rows()
    assert ss == [(1100, 1102), (1997, 1999), (2100, 2102), (2997, 2999)]
    assert "ENSG_C" not in set(t["tss"]["gene_id"])


def test_ccre_is_sorted_indexed_autosomal(tmp_path):
    out = build_ccre(write_bed(tmp_path, [("chr2", 10, 300, "E2", "dELS"), ("chr1", 500, 800, "E1", "PLS"), ("chrX", 1, 9, "E3", "dELS")]))
    assert out.select("ccre_idx", "ccre_id", "chrom", "ccre_class").rows() == [(0, "E1", "chr1", "PLS"), (1, "E2", "chr2", "dELS")]


def test_logodds_values():
    lo = pfm_to_logodds(np.array([[10.0, 0, 0, 0]]))
    assert lo[0, 0] == pytest.approx(math.log2((10.2 / 10.8) / 0.25), abs=1e-6)
    assert lo[0, 1] == pytest.approx(math.log2((0.2 / 10.8) / 0.25), abs=1e-6)


def test_threshold_is_exact_tail():
    pwm = lambda n: np.tile(np.array([[2.0, -2.0, -2.0, -2.0]], dtype=np.float32), (n, 1))
    assert pwm_threshold(pwm(8)) == pytest.approx(16.0, abs=0.01)     # 완전 일치 1 / 65536 <= 1e-4 < 25 / 65536
    assert pwm_threshold(pwm(6)) is None                              # 1 / 4096 > 1e-4
    assert pwm_threshold(pwm(8), p=25 / 65536) == pytest.approx(12.0, abs=0.01)


def test_build_motifs_marks_short_matrices_excluded(tmp_path): ...
    # 길이 6과 길이 10인 matrix 둘: 앞의 것은 excluded true, threshold null. pwms.npz의 행 수는 16, offset은 (0, 6)


def test_fetch_resumes_and_checks(tmp_path): ...
    # httpx.MockTransport. 절반만 있는 file이면 Range header로 나머지만 받는다. sha256이 다르면 오류를 내고 file을 남기지 않는다.
    # 온전한 file이 있으면 요청이 0건이다
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/bundle tests/m2/test_pwm.py -q`. Expected: 새 test가 FAIL.
- [ ] **Step 3: 구현한다.** GTF는 polars로 tab 구분 text를 읽고 attribute column을 정규식으로 푼다. 외부 GTF library를 넣지 않는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: `SOURCES.draft.tsv`를 검토해 `SOURCES.tsv`로 확정하고 commit한다.** 재배포 조건이 `no`나 `unknown`인 행은 그대로 표시해 둔다(Task 20이 처리한다).
- [ ] **Step 6: Build host에서 gene, cCRE, motif table을 만든다.** Run: `uv run --extra bundle-build epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only genes,ccre,motifs`. Expected: file 7개와 `motifs/`가 생기고, cCRE 수와 matrix 수가 `bundle_sources.md`의 값과 같다.

### Task 19: Bundle build: biosample 묶음과 신호 quantile `[build]`

**Files:**

- Create: `src/epispectra/bundle_build/biosamples.py`, `src/epispectra/bundle_build/signals.py`, `design/v2/bundle/group_rules.yaml`, `design/v2/bundle/GROUPS.md`
- Test: `tests/bundle/test_biosamples.py`, `tests/bundle/test_signals.py`

**Interfaces:**

- Consumes: `ccre.parquet`(Task 18), Task 13의 schema, `Source`, `fetch`.
- Produces:

```python
MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")

# biosamples.py
def draft_groups(metadata: pl.DataFrame, rules: Path) -> tuple[pl.DataFrame, pl.DataFrame]: ...   # (biosamples, groups) schema는 Task 13

# signals.py
class SignalSource(Protocol):
    def biosample_marks(self) -> Iterable[tuple[str, str]]: ...                   # (biosample_id, mark)
    def signal(self, biosample_id: str, mark: str, ccre: pl.DataFrame) -> NDArray[np.float32]: ...   # cCRE마다 평균 신호, ccre_idx 순
def rank_quantile_u8(values: NDArray[np.float32]) -> NDArray[np.uint8]: ...
def build_biosample_signals(src: SignalSource, ccre: pl.DataFrame, out_dir: Path) -> int: ...     # 새로 만든 file 수
#   ccre_signal/<mark>/<biosample_id>.u8.zst  (uint8, ccre_idx 순, zstd)
def build_group_signal(signal_dir: Path, biosamples: pl.DataFrame, n_ccre: int) -> pl.DataFrame: ...   # ccre_group_signal.parquet
def build_top_biosamples(signal_dir: Path, biosamples: pl.DataFrame, n_ccre: int, k: int = 3) -> pl.DataFrame: ...
```

규칙:

- Quantile은 mark와 biosample마다 전체 cCRE 안에서의 순위다. 값이 같으면 평균 순위를 쓴다. q = 순위 ÷ (n − 1)이고 저장값은 255 × q를 반올림한 uint8이다.
- Accessibility는 biosample에 DNase와 ATAC이 모두 있으면 DNase를 쓴다. 쓴 assay를 `biosamples.parquet`에 적는다.
- 묶음 값은 그 mark가 있는 묶음 안 biosample들의 q 평균이다. 그런 biosample이 없으면 null이다. `all` 행은 묶음별 값의 최댓값이다.
- `build_biosample_signals`는 (biosample, mark) 하나를 끝낼 때마다 임시 file에 쓰고 이름을 바꾼다. 이미 있는 file은 다시 만들지 않는다. 원자료는 변환 뒤 지운다.
- 묶음 규칙은 `group_rules.yaml`에 둔다. ENCODE ontology term이나 biosample 분류에서 묶음과 계열로 가는 대응이다. 혈액과 면역 계열, 간, 지방, 적혈구 계열은 손으로 검토해서 `curated: true`로 하고 기준을 `GROUPS.md`에 적는다. 나머지는 자동 초안 그대로 `curated: false`다.
- `SignalSource`의 구현은 Task 3의 2번 답에 따라 하나만 만든다. ENCODE가 cCRE 단위 행렬을 주면 그 행렬을 읽는 구현, 아니면 bigWig에서 cCRE 구간 평균을 내는 구현(pyBigWig)이다. P15의 기준을 넘으면 H3K4me1과 H3K27me3은 만들지 않는다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_rank_quantile_with_ties():
    assert rank_quantile_u8(np.array([10, 20, 20, 40], dtype=np.float32)).tolist() == [0, 128, 128, 255]
    assert rank_quantile_u8(np.array([3, 1, 2], dtype=np.float32)).tolist() == [255, 0, 128]


def test_group_mean_null_and_all(tmp_path):
    # Biosample b1, b2는 b_cell, h1은 hepatocyte. access는 셋 모두, h3k27ac는 b1만 있다. cCRE 4개
    gs = build_group_signal(make_signals(tmp_path), BIOSAMPLES, n_ccre=4)
    row = lambda g, i: gs.filter((pl.col("group") == g) & (pl.col("ccre_idx") == i)).row(0, named=True)
    assert row("b_cell", 0)["q_access"] == round((Q["b1"][0] + Q["b2"][0]) / 2)
    assert row("hepatocyte", 0)["q_h3k27ac"] is None
    assert row("all", 0)["q_access"] == max(row("b_cell", 0)["q_access"], row("hepatocyte", 0)["q_access"])
    assert gs.columns == ["ccre_idx", "group", "q_access", "q_h3k27ac", "q_h3k4me1", "q_h3k4me3", "q_h3k27me3", "q_ctcf"]


def test_build_is_resumable(tmp_path):
    src = CountingSource(n_biosamples=3)
    assert build_biosample_signals(src, CCRE, tmp_path) == 3 and src.calls == 3
    assert build_biosample_signals(src, CCRE, tmp_path) == 0 and src.calls == 3


def test_top_biosamples_rank(tmp_path): ...
    # cCRE마다 max(q_access, q_h3k27ac)가 큰 순서로 rank 1 ~ 3


def test_draft_groups_applies_rules_and_marks_curated(tmp_path): ...
    # 규칙에 있는 ontology term은 그 묶음과 curated 값을 받는다. 규칙에 없는 biosample은 자동 초안 묶음과 curated false를 받는다.
    # groups의 n_<mark>가 biosamples의 has_<mark> 합과 같다. all 행이 있다
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/bundle/test_signals.py tests/bundle/test_biosamples.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `build_group_signal`은 묶음 하나씩 처리해서 memory를 biosample 수 × cCRE 수가 아니라 cCRE 수에 비례하게 쓴다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: 묶음 규칙을 쓰고 검토한다.** 손으로 다듬는 네 계열의 biosample 목록을 `GROUPS.md`에 표로 싣는다.
- [ ] **Step 6: Build host에서 실행한다.** Run: `uv run --extra bundle-build epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only biosamples,signals`. 소요 시간, scratch disk 최대 사용량, 산출물 크기를 `design/v2/measurements/bundle_build.md`에 적는다. Expected: `ccre_group_signal.parquet`와 `ccre_top_biosamples.parquet`의 합이 2 GB 이하(P7의 추정. 넘으면 실측값을 적고 사용자에게 알린다).

### Task 20: Bundle build: rE2G link, 조립, fetch와 verify `[build]`

**Files:**

- Create: `src/epispectra/bundle_build/e2g.py`, `src/epispectra/bundle_build/assemble.py`, `src/epispectra/bundle/fetch.py`
- Modify: `src/epispectra/cli.py`(`bundle fetch`, `bundle verify`, `bundle build`)
- Test: `tests/bundle/test_e2g.py`, `tests/bundle/test_assemble.py`, `tests/bundle/test_fetch.py`

**Interfaces:**

- Consumes: Task 13, 18, 19의 산출물, `verify_bundle`.
- Produces:

```python
# bundle_build/e2g.py. polars만 쓴다(Windows에서도 돈다)
def build_e2g(predictions: Iterable[tuple[str, Path]], biosamples: pl.DataFrame, genes: pl.DataFrame,
              threshold: float, out_dir: Path) -> dict[str, int]: ...     # (biosample_id, file). chromosome별 행 수

# bundle_build/assemble.py
def assemble(work_dir: Path, out_dir: Path, version: str, sources: Path, optional: Sequence[str] = ("ccre_signal/", "compartments.parquet")) -> Path: ...
#   bundle_manifest.json, SHA256SUMS, LICENSES.md, SOURCES.tsv를 만들고 verify_bundle을 통과해야 끝난다

# bundle/fetch.py
def fetch_bundle(record: str, dest: Path, include_optional: bool = False, client: httpx.Client | None = None) -> Path: ...
def fetch_reference(dest: Path, with_chain: bool = True, client: httpx.Client | None = None) -> dict[str, Path]: ...   # P2
```

CLI:

| 명령 | 동작 |
| --- | --- |
| `epispectra bundle fetch [--record ID] [--dest DIR] [--optional] [--reference]` | Zenodo record의 file 목록과 checksum을 읽어 받고 `verify_bundle`을 돌린다. `--reference`는 hg38 FASTA와 hg19 to hg38 chain을 UCSC에서 받는다. `--record`의 기본값은 release에 고정한 record다 |
| `epispectra bundle verify DIR` | 문제 목록을 출력한다. 문제가 있으면 exit code 1 |
| `epispectra bundle build --sources TSV --work DIR [--only ...]` | `bundle-build` extra가 없으면 설치 방법을 알리고 exit code 2 |

규칙:

- rE2G는 Task 3의 4번 답에 적힌 기준 점수 이상인 행만 남긴다. Gene ID는 `genes.parquet`에 있는 것만 남기고 버린 수를 기록한다. Chromosome별 file은 start 순이다.
- 재배포 조건이 `yes`가 아닌 component는 bundle에 넣지 않는다. `bundle_manifest.json`의 `fetch_from_source`에 그 component와 원래 위치를 적고, `bundle fetch`가 사용자 PC에서 받아 같은 변환 함수로 만든다. 그래서 `e2g.py`는 Linux 전용 package를 쓰지 않는다.
- `SHA256SUMS`는 file 이름 순이다. `created` 시각은 manifest에만 있고 다른 file의 내용에 들어가지 않는다. 같은 입력이면 `SHA256SUMS`가 같다.
- `fetch_bundle`과 `fetch_reference`는 `dest` 밖에 쓰지 않는다. Checksum이 다르면 그 file을 지우고 오류로 끝낸다. 받은 FASTA가 bgzip이 아니면 풀어서 `.fa`로 두고 index를 만든다.
- AlphaGenome output은 어떤 file에도 넣지 않는다. `assemble`은 `work_dir`에 `m2_`로 시작하는 file이 있으면 거부한다.
- Zenodo의 record API 형식은 구현할 때 공식 문서로 확인한다(미확인).

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_e2g_threshold_partition_and_sort(tmp_path):
    n = build_e2g(tiny_predictions(tmp_path), BIOSAMPLES, GENES, threshold=0.5, out_dir=tmp_path / "e2g_links")
    assert n == {"chr1": 3, "chr2": 1}                               # 0.5 미만 2행과 모르는 gene 1행이 빠진다
    c1 = pl.read_parquet(tmp_path / "e2g_links" / "chr1.parquet")
    assert c1.columns == ["start", "end", "gene_id", "biosample_idx", "score"] and c1["start"].is_sorted() and c1["score"].min() >= 0.5


def test_assemble_is_verifiable_and_deterministic(tmp_path, work_dir):
    a = assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES); b = assemble(work_dir, tmp_path / "b", "2.0.0", SOURCES)
    assert verify_bundle(a) == [] and (a / "SHA256SUMS").read_text() == (b / "SHA256SUMS").read_text()
    m = json.loads((a / "bundle_manifest.json").read_text())
    assert m["bundle_version"] == "2.0.0" and m["schema_major"] == 2 and Bundle(a).version == "2.0.0"
    assert {"LICENSES.md", "SOURCES.tsv", "SHA256SUMS"} <= {p.name for p in a.iterdir()}


def test_assemble_refuses_alphagenome_outputs(tmp_path, work_dir):
    (work_dir / "m2_tracks.parquet").write_bytes(b"x")
    with pytest.raises(ValueError, match="AlphaGenome"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)


def test_non_redistributable_component_is_left_out(tmp_path, work_dir): ...
    # SOURCES의 e2g 행이 redistribution unknown이면 e2g_links/가 bundle에 없고 manifest의 fetch_from_source에 있다


def test_fetch_bundle_with_mock_record(tmp_path): ...
    # httpx.MockTransport. 필수 file만 받는다. --optional이면 ccre_signal/도 받는다. Checksum 불일치는 오류이고 file이 남지 않는다.
    # dest 밖에 생긴 file이 없다


def test_bundle_verify_cli_exit_code(mini, cli):
    assert cli(["bundle", "verify", str(mini.root)]).exit_code == 0
    (mini.root / "ccre.parquet").unlink()
    assert cli(["bundle", "verify", str(mini.root)]).exit_code == 1
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/bundle -q`. Expected: 새 test가 FAIL.
- [ ] **Step 3: 구현한다.**
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Build host에서 rE2G를 만들고 조립한다.** 이 시점의 `theta_frozen.json`은 사전 지정값이다(Task 22가 바꾼다). Run: `uv run --extra bundle-build epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only e2g,assemble --version 2.0.0-rc1` 다음에 `uv run epispectra bundle verify WORK/bundle`. Expected: 문제 0건. 전체 크기와 필수 file만의 크기를 `bundle_build.md`에 적는다.
- [ ] **Step 6: 실제 bundle로 offline 실행을 한 번 돌린다.** Reference workload의 summary statistics에 `sequence.backend: none`으로 `epispectra run`을 실행한다. Expected: M0 \~ M5가 끝나고 stage별 시간과 최대 memory가 manifest에 남는다. 값을 `bundle_build.md`에 적는다.

### Task 21: Panel 추정 code `[dev]`

**Files:**

- Create: `src/epispectra/panel/__init__.py`, `src/epispectra/panel/traits.py`, `src/epispectra/panel/fit.py`, `src/epispectra/panel/report.py`
- Modify: `src/epispectra/cli.py`(`panel fit`)
- Test: `tests/panel/test_traits.py`, `tests/panel/test_fit.py`

**Interfaces:**

- Consumes: `harmonize`(Task 11), `define_loci`, `assign_variants`, `compute_bf`(Task 12), `annotate_context`(Task 14), `annotate_links`(Task 15), `LocusBatch`, `concat_batches`, `fit_theta`, `bootstrap_theta`, `mean_log_marginal`(Task 9), `Theta`, `save_theta_frozen`, `PRESPECIFIED`, `LOCAL`, `LOOKUP`(Task 7), `simulate_batch`(Task 9).
- Produces:

```python
# traits.py
EST_CHROMS: tuple[str, ...]      # chr1, chr3, ..., chr21
HOLDOUT_CHROMS = ("chr8", "chr22")
VAL_CHROMS: tuple[str, ...]      # chr2, chr4, chr6, chr10, ..., chr20
@dataclass(frozen=True)
class PanelTrait:
    trait_id: str; trait_name: str; ancestry: str; accession: str; url: str; license: str
    trait_type: TraitType; n_total: float; case_fraction: float | None; build: Literal["hg19", "hg38"]
    context_groups: tuple[str, ...]; group_rationale: str; reference_doi: str
def load_panel_traits(path: Path) -> list[PanelTrait]: ...
def check_panel_conditions(traits: Sequence[PanelTrait], n_loci_est: Mapping[str, int],
                           family_of: Mapping[str, str], reference_trait: str) -> list[str]: ...   # 위반 목록

# fit.py
@dataclass(frozen=True)
class TraitBatch:
    batch: LocusBatch            # names == LOCAL, locus마다 window 전체
    loci: pl.DataFrame           # locus_id, chrom, start, end
def build_trait_batch(trait: PanelTrait, sumstats: Path, bundle: Bundle, genome: RefGenome, lifter: Lifter | None,
                      exclude_windows: Sequence[tuple[str, int, int]], chroms: Sequence[str] = EST_CHROMS) -> TraitBatch: ...
@dataclass(frozen=True)
class PanelFit:
    theta: Theta                 # local은 추정값과 구간, lookup은 사전 지정값
    fit: FitResult; boot: NDArray
    per_trait: dict[str, dict[str, float]]; leave_one_out: dict[str, dict[str, float]]; per_ancestry: dict[str, dict[str, float]]
    n_loci: dict[str, int]
def fit_panel(batches: Mapping[str, LocusBatch], ancestry: Mapping[str, str], ridge_lambda: float = 1.0,
              n_boot: int = 200, seed: int = 20270101) -> PanelFit: ...
def validation_table(val_batches: Mapping[str, LocusBatch], theta: Theta) -> pl.DataFrame: ...
#   trait_id, n_loci, mean_log_marginal_local, mean_log_marginal_uniform, diff

# report.py
def write_panel_outputs(fit: PanelFit, traits: Sequence[PanelTrait], validation: pl.DataFrame, out_dir: Path) -> None: ...
#   theta_frozen.json, panel_report.md, panel_traits.tsv, per_trait.tsv
```

CLI: `epispectra panel fit --traits TSV --sumstats-dir DIR --bundle DIR --genome FASTA [--chain FILE] --controls TSV --reference-trait NAME --out DIR`. `bundle-build` extra가 없으면 exit code 2다.

규칙(spec “Panel 추정”):

- 형질마다 M0, locus 정의(`max_loci` 300, genome 전체에서 유의한 순서), Bayes factor, M3, M4를 돌린다. 그 다음 `chroms`에 있는 locus만 남기고, window가 `exclude_windows`(양성 대조 locus) 가운데 하나와 겹치는 locus를 뺀다.
- M3의 묶음은 `PanelTrait.context_groups`다. `auto`를 쓰지 않는다.
- `fit_panel`은 형질별 batch를 `concat_batches`로 합치고 free는 `LOCAL`, fixed는 없음, 시작점은 0과 사전 지정값으로 `fit_theta`를 부른다. 구간은 `groups`에 형질 번호를 넣은 2단계 bootstrap의 2.5%와 97.5% 분위수다.
- `per_trait`는 형질 하나만으로 맞춘 값, `leave_one_out`은 형질 하나를 뺀 값, `per_ancestry`는 ancestry별로 맞춘 값이다.
- `check_panel_conditions`의 조건: 형질 10개 이상, 추정용 locus 합계 1,000개 이상, 묶음 계열 3개 이상, 형질마다 추정용 locus 20개 이상, EAS 형질 1개 이상, `reference_trait`와 이름이 같은 형질 없음. 위반이 있으면 `panel fit`은 추정하지 않고 위반 목록과 함께 exit code 1로 끝난다.
- `theta_frozen.json`의 `source`는 local이 `panel`, lookup이 `prespecified`다. `estimation`에 `EST_CHROMS`, 목적함수 값, 형질 수, locus 수, `ridge_lambda`, code version, seed, `multiple_optima`를 적는다.
- `panel_report.md`에는 추정값과 구간, 형질별 값, leave-one-out의 범위, ancestry별 값, `validation_table`, 조건 점검 결과, `max_noncoding_prior_odds`가 들어간다. 문장은 template이다.
- Panel code는 `epispectra.m2`를 import하지 않는다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_chromosome_sets():
    assert EST_CHROMS == tuple(f"chr{i}" for i in range(1, 23, 2))
    assert VAL_CHROMS == ("chr2", "chr4", "chr6", "chr10", "chr12", "chr14", "chr16", "chr18", "chr20")
    assert not set(EST_CHROMS) & set(VAL_CHROMS) and not set(HOLDOUT_CHROMS) & (set(EST_CHROMS) | set(VAL_CHROMS))


def test_batch_uses_only_estimation_chromosomes_and_skips_controls(panel_inputs):      # spec test 18
    # 합성 GWAS: chr1에 locus 3개(그중 하나가 양성 대조 window와 겹침), chr2에 2개, chr8에 1개
    tb = build_trait_batch(**panel_inputs, exclude_windows=[("chr1", 900_000, 1_100_000)])
    assert set(tb.loci["chrom"]) == {"chr1"} and tb.loci.height == 2 and tb.batch.n_loci == 2
    assert not any(s < 1_100_000 and e > 900_000 for s, e in zip(tb.loci["start"], tb.loci["end"]))
    assert tb.batch.names == LOCAL


def test_panel_code_never_imports_m2():                                               # spec test 19의 앞 절반
    code = "import sys, epispectra.panel.fit, epispectra.panel.report; print(any(m.startswith('epispectra.m2') for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


@pytest.mark.slow
def test_fit_panel_recovers_weights():
    true = {"ctx_active": 1.0, "e2g_linked": 0.4, "coding_splice": 2.0}
    batches = {f"t{i}": simulate_batch(600, 50, true, seed=i) for i in range(3)}
    pf = fit_panel(batches, {f"t{i}": "EAS" for i in range(3)}, n_boot=100)
    se = pf.boot.std(axis=0, ddof=1)
    for k, name in enumerate(LOCAL):
        assert abs(pf.theta.values[name] - true[name]) <= 4 * se[k] + 0.05
        lo, hi = pf.theta.intervals[name]; assert lo < pf.theta.values[name] < hi
    assert all(pf.theta.values[n] == PRESPECIFIED[n] for n in LOOKUP)
    assert pf.theta.source == {"local": "panel", "lookup": "prespecified"} and set(pf.leave_one_out) == set(batches)


def test_conditions():
    ok = check_panel_conditions(TEN_TRAITS, {t.trait_id: 120 for t in TEN_TRAITS}, FAMILIES, "sle")
    assert ok == []
    bad = check_panel_conditions(TEN_TRAITS[:9], {t.trait_id: 15 for t in TEN_TRAITS[:9]}, ONE_FAMILY, TEN_TRAITS[0].trait_name)
    assert len(bad) == 5      # 형질 수, locus 합계, 계열 수, 형질별 locus 수, reference 형질 포함


def test_outputs_written_and_loadable(tmp_path, small_fit):
    write_panel_outputs(small_fit, TRAITS, VALIDATION, tmp_path)
    t = load_theta_frozen(tmp_path / "theta_frozen.json")
    est = json.loads((tmp_path / "theta_frozen.json").read_text())["estimation"]
    assert t.source["local"] == "panel" and est["chromosomes"] == list(EST_CHROMS) and est["ridge_lambda"] == 1.0
    assert (tmp_path / "panel_report.md").exists() and (tmp_path / "panel_traits.tsv").exists()
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/panel -q -m "slow or not slow"`. Expected: FAIL.
- [ ] **Step 3: 구현한다.**
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 22: Panel 실행과 `theta_frozen` 고정 `[build]`

**Files:**

- Create: `design/v2/panel/controls.tsv`, `design/v2/panel/theta_frozen.json`, `design/v2/panel/panel_report.md`, `design/v2/panel/per_trait.tsv`
- Modify: `design/v2/measurements/decisions.md`

**Interfaces:**

- Consumes: 사용자가 확인한 `design/v2/panel/panel_traits.tsv`와 V5 좌표(Task 4), Task 20의 bundle, `epispectra panel fit`(Task 21).
- Produces: bundle에 들어갈 `theta_frozen.json`, `panel/`. 이 commit 뒤로 `theta_frozen.json`은 A12의 절차 없이는 바뀌지 않는다.

* [ ] **Step 1: `controls.tsv`를 쓴다.** Task 4에서 확인한 양성 대조 locus 4개의 lead 좌표 앞뒤 500 kb 구간이다(column: name, chrom, start, end, source).
* [ ] **Step 2: Panel의 summary statistics를 build host에 받는다.** `panel_traits.tsv`의 url에서 받고 SHA-256을 `design/v2/panel/sumstats_checksums.tsv`에 적는다. 원본은 repo에 넣지 않는다.
* [ ] **Step 3: 추정을 실행한다.** Run: `uv run --extra bundle-build epispectra panel fit --traits design/v2/panel/panel_traits.tsv --sumstats-dir SUMSTATS --bundle WORK/bundle --genome HG38 --chain CHAIN --controls design/v2/panel/controls.tsv --reference-trait <reference workload의 형질> --out design/v2/panel`. Expected: exit code 0, 조건 위반 0건. 형질당 시간을 `bundle_build.md`에 적는다.
* [ ] **Step 4: 결과를 점검한다.** 볼 것은 `multiple_optima`, 제약 경계에 붙은 가중치, leave-one-out의 범위, ancestry별 차이, 검증용 chromosome에서 local prior와 uniform의 평균 log marginal likelihood 차이다. 이 점검 결과로 가중치나 annotation 집합을 고치지 않는다. 이상이 있으면 보고서에 적고 사용자에게 알린다.
* [ ] **Step 5: 조건 위반이 있으면 멈추고 사용자에게 돌아간다**(spec의 대응표).
* [ ] **Step 6: 고정한다.** `theta_frozen.json`, `panel_report.md`, `panel_traits.tsv`, `per_trait.tsv`를 commit하고, commit hash와 `theta_frozen.json`의 SHA-256을 `decisions.md`에 적는다. 이 commit은 V1 \~ V6을 처음 계산하기 전이어야 한다(A12).
* [ ] **Step 7: Bundle을 다시 조립한다.** `theta_frozen.json`과 `panel/`을 넣고 `--version 2.0.0-rc2`로 `assemble`한 뒤 `bundle verify`를 돌린다. Expected: 문제 0건, `Bundle(...).theta_frozen().source["local"] == "panel"`(A13).

**Gate 4:** `bundle verify` 통과. 필수 file의 크기와 build 시간이 기록됨. `theta_frozen.json`이 commit되고 hash가 기록됨. 실제 bundle과 `backend: none`으로 reference workload의 M0 \~ M5가 끝남. Zenodo에는 아직 올리지 않는다.

## Phase 5: AlphaGenome 조회 (M2)

`alphagenome` package는 `m2/atlas.py`와 `m2/live.py`의 함수 안에서만 import한다. 나머지 code와 CI test는 `FakeBackend`만 쓴다. 실제 조회가 필요한 step은 `[desktop]`이고 사용자의 API key로 사용자가 실행한다.

### Task 23: Backend interface, fake backend, cache, ag\_transform `[dev]`

**Files:**

- Create: `src/epispectra/m2/backend.py`, `src/epispectra/m2/fake.py`, `src/epispectra/m2/cache.py`, `src/epispectra/m2/transform.py`, `tests/m2/contract.py`
- Test: `tests/m2/test_fake_backend.py`, `tests/m2/test_cache.py`, `tests/m2/test_transform.py`

**Interfaces:**

- Consumes: `Bundle.read_json`(Task 13).
- Produces:

```python
# backend.py
SCORER_OUTPUT_TYPE: dict[str, str] = {
    "ATAC": "accessibility", "DNASE": "accessibility", "CHIP_HISTONE": "histone", "CHIP_TF": "tf_binding",
    "RNA_SEQ": "expression", "CAGE": "expression", "PROCAP": "expression",
    "SPLICE_SITES": "splicing", "SPLICE_SITE_USAGE": "splicing", "SPLICE_JUNCTIONS": "splicing",
}                                            # 여기 없는 scorer의 output_type은 "other"
@dataclass(frozen=True)
class TrackTable:
    frame: pl.DataFrame                      # scorer, track_index, track_id, output_type, biosample, ontology_curie, assay, target, strand
    def hash(self) -> str: ...
@dataclass(frozen=True)
class ScorerBlock:
    scorer: str
    raw: NDArray[np.float32]                 # (그 scorer의 track 수,)
    quantile: NDArray[np.float32] | None
@dataclass(frozen=True)
class VariantScores:
    variant_id: str
    status: Literal["ok", "not_in_backend", "error"]
    blocks: tuple[ScorerBlock, ...] = ()
    avi: float | None = None
    error: str | None = None
class BackendAuthError(Exception): ...
class SequenceBackend(Protocol):
    name: str
    model_version: str
    has_avi: bool
    def track_table(self) -> TrackTable: ...
    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]: ...

# fake.py
class FakeBackend:                           # SequenceBackend를 만족한다
    def __init__(self, seed: int = 0, tracks_per_scorer: int = 6, groups: Sequence[str] = ("b_cell", "t_cell", "hepatocyte"),
                 missing: Collection[str] = (), fail: Mapping[str, int] | None = None, fail_after: int | None = None,
                 has_avi: bool = True) -> None: ...
    calls: int                               # score_variants가 처리한 variant 수의 누계
    def plant(self, variant_id: str, *, avi: float | None = None, quantiles: Mapping[tuple[str, str], float] | None = None) -> None: ...
    #   quantiles의 key는 (scorer, biosample)

# cache.py
class LookupCache:
    def __init__(self, path: Path, backend: str, model_version: str, scorer_hash: str) -> None: ...
    def get_many(self, variant_ids: Sequence[str]) -> dict[str, VariantScores]: ...
    def put(self, scores: VariantScores) -> None: ...
    def stats(self) -> dict[str, int]: ...    # hits, misses, rows
    def close(self) -> None: ...

# transform.py
@dataclass(frozen=True)
class AgTransform:
    version: str
    source: Literal["avi", "context_max"]
    input_scale: Literal["quantile", "phred"]
    cut: float = 0.9
    def to_quantile(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...
    def impact(self, x: NDArray[np.float64]) -> NDArray[np.float64]: ...
def load_ag_transform(bundle: Bundle) -> AgTransform: ...

# tests/m2/contract.py
def check_backend_contract(backend: SequenceBackend, variant_ids: Sequence[str]) -> None: ...
```

규칙:

- `score_variants`는 입력 variant마다 결과를 정확히 하나 낸다. 순서는 입력과 달라도 된다. Variant 하나의 실패는 예외가 아니라 `status`로 알린다. 인증 실패만 `BackendAuthError`로 던진다.
- Variant당 행이 여러 개인 scorer(gene이나 junction 단위)는 track마다 quantile 절댓값이 가장 큰 행의 값으로 줄인다. Quantile이 없으면 raw 절댓값으로 고른다.
- `FakeBackend`의 점수는 `sha256(seed, variant_id)`에서 만든다. Quantile은 −1 \~ 1이다. `missing`의 variant는 `not_in_backend`, `fail[v] = k`는 처음 k번 `error`, `fail_after = n`은 n개를 처리한 뒤의 모든 variant가 `error`다(network 끊김).
- Cache는 SQLite file 하나다(P3). Primary key는 (backend, model\_version, scorer\_hash, variant\_id)다. `ok`와 `not_in_backend`만 저장하고 `error`는 저장하지 않는다. Payload는 block들을 이어 붙인 float32를 zstd로 압축한 것이다. `put` 200건마다, 그리고 `close`에서 commit한다. API key나 요청 header를 저장하지 않는다.
- `to_quantile`: `quantile` 입력은 절댓값을 0 \~ 1로 자른 값이고, `phred` 입력은 1 − 10^(−x ÷ 10)이다. `impact`: q가 `cut` 미만이면 0, 아니면 (q − cut) ÷ (1 − cut)이다. NaN은 NaN으로 둔다. `phred`의 정의는 Task 2가 공식 문서로 확인한 뒤에만 쓴다.
- 이 변환은 annotation 값을 만드는 것이다. Raw score와 quantile score는 바꾸지 않고 저장한다(Global Constraints).

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_fake_backend_meets_contract_and_is_deterministic():
    ids = [f"chr1:{1000 + i}:A:G" for i in range(50)]
    check_backend_contract(FakeBackend(seed=1), ids)
    a = {s.variant_id: s for s in FakeBackend(seed=1).score_variants(ids)}
    b = {s.variant_id: s for s in FakeBackend(seed=1).score_variants(ids[::-1])}
    assert all(np.array_equal(a[i].blocks[0].raw, b[i].blocks[0].raw) for i in ids)


def test_fake_failure_modes():
    fb = FakeBackend(missing={"chr1:5:AT:A"}, fail={"chr1:6:A:G": 2}, fail_after=3)
    st = lambda v: next(iter(fb.score_variants([v]))).status
    assert st("chr1:5:AT:A") == "not_in_backend"
    assert [st("chr1:6:A:G") for _ in range(2)] == ["error", "error"]
    assert st("chr1:7:A:G") == "error" and fb.calls == 4          # 세 개를 처리한 뒤로는 모두 error


def test_cache_roundtrip_and_key_isolation(tmp_path):
    vs = next(iter(FakeBackend().score_variants(["chr1:1000:A:G"])))
    c = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1"); c.put(vs); c.close()
    got = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1").get_many(["chr1:1000:A:G", "chr1:2:A:G"])
    assert set(got) == {"chr1:1000:A:G"} and np.array_equal(got["chr1:1000:A:G"].blocks[0].raw, vs.blocks[0].raw)
    assert got["chr1:1000:A:G"].avi == vs.avi
    assert LookupCache(tmp_path / "c.sqlite", "fake", "v2", "h1").get_many(["chr1:1000:A:G"]) == {}
    assert LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h2").get_many(["chr1:1000:A:G"]) == {}


def test_cache_does_not_store_errors(tmp_path):
    c = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1")
    c.put(VariantScores("chr1:9:A:G", "error", error="timeout")); c.put(VariantScores("chr1:5:AT:A", "not_in_backend"))
    assert set(c.get_many(["chr1:9:A:G", "chr1:5:AT:A"])) == {"chr1:5:AT:A"}


def test_impact_values():
    t = AgTransform("1", "avi", "quantile")
    assert t.impact(np.array([0.5, 0.89, 0.9, 0.95, 1.0, -0.95])).tolist() == pytest.approx([0, 0, 0, 0.5, 1.0, 0.5])
    p = AgTransform("1", "avi", "phred")
    assert p.impact(np.array([10.0, 20.0, 10 * math.log10(20)])).tolist() == pytest.approx([0.0, 0.9, 0.5])
    assert np.isnan(t.impact(np.array([np.nan]))[0])


@given(st.lists(st.floats(0, 1), min_size=2, max_size=50))
def test_impact_is_monotone(xs):
    y = AgTransform("1", "avi", "quantile").impact(np.sort(np.array(xs)))
    assert np.all(np.diff(y) >= 0) and y.min() >= 0 and y.max() <= 1
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m2 -q`. Expected: 새 test가 FAIL.
- [ ] **Step 3: 구현한다.** `check_backend_contract`가 확인하는 것: 입력마다 결과 하나, block의 길이가 `track_table`의 scorer별 track 수와 같음, raw가 float32, quantile이 None이거나 같은 길이, 같은 입력에 같은 값.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 24: Lookup stage `[dev]`

**Files:**

- Create: `src/epispectra/m2/lookup.py`
- Modify: `src/epispectra/m5/integrate.py`(점수 없는 variant의 보충), `src/epispectra/pipeline.py`(`m2_lookup` 등록)
- Test: `tests/m2/test_lookup.py`, `tests/integration/test_lookup_resume.py`, `tests/integration/test_secrets.py`

**Interfaces:**

- Consumes: Task 23 전부, `m1_variants.parquet`, `m3_context.parquet`, `m3_groups.json`, `Bundle.biosamples`, `M2_VARIANT`, `M2_TRACKS`.
- Produces:

```python
class LookupFailed(RuntimeError): ...
@dataclass(frozen=True)
class LookupResult:
    variant: pl.DataFrame        # M2_VARIANT + status, n_tracks_stored
    tracks: pl.DataFrame         # M2_TRACKS
    stats: dict[str, int]        # candidates, cache_hits, lookups, not_in_backend, live_filled, failed

def track_in_context(tt: TrackTable, bundle: Bundle, groups: Sequence[str]) -> NDArray[np.bool_]: ...
def select_tracks(vs: VariantScores, tt: TrackTable, in_context: NDArray[np.bool_], strong: float = 0.99) -> pl.DataFrame: ...
def run_lookup(candidates: pl.DataFrame, backend: SequenceBackend, cache: LookupCache, transform: AgTransform,
               in_context: NDArray[np.bool_], live_fill: SequenceBackend | None = None, live_fill_max: int = 500,
               retries: int = 5, backoff: Callable[[int], float] = lambda k: min(60.0, 2.0 ** k),
               sleep: Callable[[float], None] = time.sleep, max_fail_frac: float = 0.05) -> LookupResult: ...
def make_backend(cfg: Config) -> SequenceBackend | None: ...     # none이면 None. Task 25와 28이 atlas와 live를 잇는다
def run(ctx: RunContext) -> StageRecord: ...                     # stage "m2_lookup": m2_variant.parquet, m2_tracks.parquet
```

규칙:

- 순서: cache에서 읽는다. 없는 것만 500개씩 backend에 보낸다. 결과는 받는 즉시 cache에 넣는다. `error`는 `backoff(k)`만큼 쉬고 다시 보내며 variant당 `retries`회까지 한다. 그래도 `error`면 실패 목록에 넣는다.
- 실패 수가 후보 수 × `max_fail_frac`을 넘는 순간 남은 조회를 멈추고 `LookupFailed`를 던진다. 그때까지 받은 것은 cache에 남는다.
- `not_in_backend`는 실패로 세지 않는다. `live_fill`이 있으면 `alpha_pass1`이 큰 순서로 `live_fill_max`개까지 그쪽에서 다시 조회한다.
- `track_in_context`: track의 `ontology_curie`가 묶음에 속한 biosample의 `ontology_id`와 같으면 true다. 묶음이 `all`이면 모두 true다.
- `ag_impact`의 원점수: `avi`면 `VariantScores.avi`, `context_max`면 묶음 안 track의 quantile 절댓값의 최댓값이다. `m2_variant`의 `avi`에는 원점수를, `ag_impact`에는 `transform.impact`의 값을 넣는다. 점수가 없는 variant는 둘 다 null이고 `backend_missing`이 true다.
- `transform.source`가 `avi`인데 `backend.has_avi`가 false면 조회를 시작하기 전에 `context_max`를 쓰라는 message의 오류로 끝낸다.
- 저장할 track(spec “Variant마다 저장하는 것”의 2, 3, 4, 6)과 `selected_by`의 값: output type마다 quantile 절댓값이 가장 큰 track은 `top_output`, 묶음 안 track 전부는 `context`, 전체에서 quantile 절댓값 상위 20개는 `top20`, quantile 절댓값이 `strong` 이상인 `tf_binding` track 전부는 `tf_strong`이다. 한 track이 여러 규칙에 걸리면 행은 하나이고 `selected_by`에 이름을 정렬해 쉼표로 잇는다. Quantile이 없는 scorer의 track은 `context` 규칙으로만 저장한다. `select_tracks`가 돌려주는 column은 `M2_TRACKS`에서 `variant_id`를 뺀 8개이고 그 뒤에 `scorer`와 `target`이 붙는다. `m2_tracks.parquet`에도 이 둘을 함께 쓴다(Task 28과 Task 29가 읽는다).
- Spec의 5번(AVI feature importance와 model 기반 motif)은 Task 2가 Atlas에서 제공된다고 확인한 경우에만 같은 방식으로 더한다.
- `m5.assemble_annotations`의 보충: `ag_impact`가 null인 후보는 `ag_impact`와 `ag_x_ctx`를 각각 같은 locus에서 조회된 후보들의 중앙값으로 채운다. 조회된 후보가 없는 locus에서는 0이다. 그 variant의 flags에 `backend_missing`을 넣는다.
- `sequence.backend`가 `none`이면 조회 없이 `backend` column이 `none`이고 모든 행이 `backend_missing`인 `m2_variant.parquet`와 빈 `m2_tracks.parquet`를 쓴다.
- Manifest의 `backend`에 `name`, `model_version`, `scorer_hash`, `lookups`(backend를 실제로 호출한 variant 수), `stats`를 넣는다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_second_run_hits_cache_only(cands, ctx_all, tmp_path):
    fb = FakeBackend(); cache = new_cache(tmp_path, fb)
    r1 = run_lookup(cands, fb, cache, T_AVI, ctx_all); n = fb.calls
    r2 = run_lookup(cands, fb, cache, T_AVI, ctx_all)
    assert n == cands.height and fb.calls == n and r2.stats["cache_hits"] == n and r2.stats["lookups"] == 0
    assert r1.variant.equals(r2.variant) and r1.tracks.equals(r2.tracks)


def test_transient_errors_are_retried_with_backoff(cands, ctx_all, tmp_path):
    v = cands["variant_id"][0]; fb = FakeBackend(fail={v: 2}); slept = []
    r = run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all, sleep=slept.append)
    assert r.stats["failed"] == 0 and slept == [1.0, 2.0]


def test_failure_fraction_boundary(cands100, ctx_all, tmp_path):
    ids = cands100["variant_id"].to_list()
    ok = run_lookup(cands100, FakeBackend(fail={v: 99 for v in ids[:5]}), new_cache(tmp_path / "a"), T_AVI, ctx_all, sleep=lambda s: None)
    assert ok.stats["failed"] == 5 and ok.variant.filter("backend_missing").height == 5
    with pytest.raises(LookupFailed, match="6 of 100"):
        run_lookup(cands100, FakeBackend(fail={v: 99 for v in ids[:6]}), new_cache(tmp_path / "b"), T_AVI, ctx_all, sleep=lambda s: None)


def test_missing_variants_are_not_failures_and_get_live_fill(cands100, ctx_all, tmp_path):
    ids = cands100.sort("alpha_pass1", descending=True)["variant_id"].to_list()
    fb, live = FakeBackend(missing=set(ids[:4])), FakeBackend(seed=9)
    r = run_lookup(cands100, fb, new_cache(tmp_path, fb), T_AVI, ctx_all, live_fill=live, live_fill_max=3)
    assert r.stats == {**r.stats, "failed": 0, "not_in_backend": 4, "live_filled": 3} and live.calls == 3
    miss = r.variant.filter("backend_missing")
    assert miss["variant_id"].to_list() == [ids[3]] and miss["ag_impact"][0] is None


def test_imputation_uses_locus_median_or_zero():                      # spec test 17
    cand = frame(locus=["L1"] * 4 + ["L2"], ctx_active=[1.0, 0.5, 0.0, 1.0, 1.0])
    m2v = frame(ag_impact=[0.2, 0.6, 1.0, None, None])               # L1의 조회된 ag_impact 중앙값 0.6, ag_x_ctx (0.2, 0.3, 0.0)의 중앙값 0.2
    a = assemble_annotations(cand, LOCAL_COLS, m2v)
    assert (a["ag_impact"][3], a["ag_x_ctx"][3]) == pytest.approx((0.6, 0.2))
    assert (a["ag_impact"][4], a["ag_x_ctx"][4]) == (0.0, 0.0)
    assert a["ag_x_ctx"][1] == pytest.approx(0.3)


def test_track_selection_rules(tmp_path):
    fb = FakeBackend(); v = "chr1:1000:A:G"
    fb.plant(v, quantiles={("CHIP_TF", "hepatocyte"): 0.995, ("DNASE", "b_cell"): -0.97})
    tt = fb.track_table(); inctx = track_in_context(tt, MINI_BUNDLE, ["b_cell"])
    t = select_tracks(next(iter(fb.score_variants([v]))), tt, inctx)
    by = lambda name: t.filter(pl.col("selected_by").str.contains(name))
    assert by("top20").height == 20 and by("context").height == int(inctx.sum()) and by("context")["in_context"].all()
    assert by("tf_strong").filter(pl.col("biosample") == "hepatocyte").height == 1 and (by("tf_strong")["quantile_score"].abs() >= 0.99).all()
    assert by("top_output").filter(pl.col("output_type") == "accessibility")["quantile_score"][0] == pytest.approx(-0.97)
    assert t["track_id"].n_unique() == t.height and t.columns[:8] == list(M2_TRACKS)[1:]


def test_ag_impact_sources(cands, tmp_path):
    fb = FakeBackend(); v = cands["variant_id"][0]
    fb.plant(v, avi=0.95, quantiles={("DNASE", "b_cell"): 1.0})
    inctx = track_in_context(fb.track_table(), MINI_BUNDLE, ["b_cell"])
    get = lambda T, d: run_lookup(cands, fb, new_cache(tmp_path / d, fb), T, inctx).variant.filter(pl.col("variant_id") == v).row(0, named=True)
    assert get(T_AVI, "a")["ag_impact"] == pytest.approx(0.5) and get(T_AVI, "a")["avi"] == pytest.approx(0.95)
    assert get(T_CTX, "b")["ag_impact"] == pytest.approx(1.0)


def test_avi_source_without_avi_fails_before_any_call(cands, ctx_all, tmp_path):
    fb = FakeBackend(has_avi=False)
    with pytest.raises(ValueError, match="context_max"):
        run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all)
    assert fb.calls == 0

# tests/integration/test_lookup_resume.py
def test_resume_after_network_loss(fake_cfg, monkeypatch):            # Review Focus 3
    down = FakeBackend(fail_after=120); monkeypatch.setattr(lookup, "make_backend", lambda cfg: down)
    monkeypatch.setattr(lookup.time, "sleep", lambda s: None)
    with pytest.raises(LookupFailed):
        run_pipeline(fake_cfg)
    rd = latest_run_dir(fake_cfg)
    assert json.loads((rd / "stages" / "m2_lookup.json").read_text())["status"] == "failed" and not (rd / "m2_variant.parquet").exists()
    up = FakeBackend(); monkeypatch.setattr(lookup, "make_backend", lambda cfg: up)
    assert run_pipeline(fake_cfg, resume=True) == rd
    n = pl.read_parquet(rd / "m1_variants.parquet").filter("is_candidate").height
    assert up.calls == n - 120 and json.loads((rd / "stages" / "m2_lookup.json").read_text())["status"] == "ok"
    assert json.loads((rd / "manifest.json").read_text())["backend"]["stats"]["cache_hits"] == 120

# tests/integration/test_secrets.py
def test_fake_key_never_reaches_disk(fake_cfg, monkeypatch):          # spec test 11
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: FakeBackend())
    rd = run_pipeline(fake_cfg)
    for root in (rd, fake_cfg.runtime.cache_dir):
        for f in Path(root).rglob("*"):
            assert f.is_dir() or b"FAKE-KEY-9d1c" not in f.read_bytes(), f


def test_panel_fit_makes_no_backend_calls(panel_cli_args, cli, monkeypatch):   # spec test 19
    fb = FakeBackend(); monkeypatch.setattr(lookup, "make_backend", lambda cfg: fb)
    assert cli(["panel", "fit", *panel_cli_args]).exit_code in (0, 1) and fb.calls == 0
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m2/test_lookup.py tests/integration/test_lookup_resume.py tests/integration/test_secrets.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `fake_cfg`는 Task 17의 `offline_cfg`에서 `sequence.backend`만 `atlas`로 바꾼 fixture이고, test가 `make_backend`를 `FakeBackend`로 바꿔 끼운다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 25: Atlas adapter와 doctor `[dev]`, `[desktop]`

**Files:**

- Create: `src/epispectra/m2/atlas.py`, `tests/m2/stub_atlas.py`
- Modify: `src/epispectra/m2/lookup.py`(`make_backend`), `src/epispectra/cli.py`(`doctor`), `src/epispectra/config.py`(측정으로 정한 기본값), `src/epispectra/pipeline.py`(`dry_run_report`의 처리율)
- Test: `tests/m2/test_atlas_adapter.py`, `tests/m2/test_atlas_live.py`(marker `live`), `tests/integration/test_doctor.py`

**Interfaces:**

- Consumes: Task 23의 interface, Task 2의 `atlas_probe.json`과 `decisions.md`, `alphagenome.atlas.atlas.create`와 `AtlasClient`("확인한 사실" 표).
- Produces:

```python
class AtlasBackend:                                    # SequenceBackend
    name = "atlas"
    def __init__(self, client: object, max_workers: int = 10, scorers: Sequence[str] | None = None) -> None: ...
    @classmethod
    def from_env(cls, max_workers: int = 10, timeout: float | None = 120.0, env: str = "ALPHAGENOME_API_KEY") -> "AtlasBackend": ...
def parse_variant_id(variant_id: str) -> tuple[str, int, str, str]: ...
def classify_error(exc: BaseException) -> Literal["not_in_backend", "error", "auth"]: ...
def anndata_to_block(scorer: str, adata: object, n_tracks: int) -> ScorerBlock: ...
def measure_throughput(backend: SequenceBackend, variant_ids: Sequence[str]) -> float: ...     # 초당 variant 수
```

규칙:

- `alphagenome`은 함수 안에서 import한다. Module을 import하는 것만으로는 `alphagenome`이 load되지 않는다.
- Key는 환경 변수에서 읽어 `create`에 넘기고 어디에도 보관하지 않는다. 없으면 변수 이름만 담은 `BackendAuthError`를 낸다. `repr`과 예외 message에 key가 없다.
- 조회는 adapter의 thread pool(`max_workers`)에서 variant마다 `client.query_variant`를 부르고 예외를 variant 단위로 잡는다. 한 variant의 실패가 다른 variant의 결과를 버리지 않게 하기 위해서다.
- `classify_error`: `ValueError`는 `not_in_backend`, `PermissionError`는 `auth`(`BackendAuthError`로 바꿔 던지고 stage를 끝낸다), 그 밖은 `error`다. Task 2가 잰 indel 조회의 예외 type이 이와 다르면 `decisions.md`의 값에 맞춘다.
- 요청하는 scorer는 `scorer_metadata()`의 이름 가운데 `SCORER_OUTPUT_TYPE`에 있는 것과, Task 2가 찾은 AVI scorer다. `track_table`은 `scorer_metadata()`의 track metadata에서 만든다. `has_avi`는 AVI scorer가 있을 때 true다.
- `model_version`은 server가 version을 주면 그 값, 아니면 `atlas-` 뒤에 `track_table().hash()`의 앞 12자다.
- `anndata_to_block`: `.X`가 raw, `.layers["quantiles"]`가 있으면 quantile이다. 행이 여럿이면 Task 23의 규칙으로 줄인다. 값에 어떤 변환도 하지 않는다.
- `epispectra doctor [CONFIG] [--no-network]`가 확인하는 것: Python version, core package의 import, bundle(`verify_bundle`의 checksum 생략 mode와 major 호환), reference FASTA와 chain의 존재, API key의 유무(값은 출력하지 않는다). Network를 쓰면 SNV 20개를 시험 조회해 처리율과 30,000개, 60,000개의 예상 시간을 출력하고 `cache_dir/throughput.json`에 처리율을 쓴다. 필수 항목이 모두 통과하면 exit code 0, 아니면 1이다.
- `dry_run_report`는 `throughput.json`이 있으면 그 값으로 예상 시간을 낸다.
- `decisions.md`의 결정(기본 `max_workers`, `prior.ag_source`의 기본값, 필요하면 낮춘 `max_lookups`)을 `config.py`의 기본값과 config template에 반영하고 Task 10의 기본값 test를 같은 commit에서 고친다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_adapter_meets_contract_with_stub_client():
    be = AtlasBackend(StubAtlasClient(scorers={"DNASE": 5, "CHIP_TF": 7, "RNA_SEQ": 4}), max_workers=4)
    check_backend_contract(be, [f"chr1:{1000 + i}:A:G" for i in range(30)])
    assert be.track_table().frame["output_type"].unique().sort().to_list() == ["accessibility", "expression", "tf_binding"]


def test_gene_level_scorer_is_reduced_per_track():
    ad = make_anndata(x=[[0.1, -0.2], [0.5, 0.1], [-0.3, 0.4]], quantiles=[[0.2, -0.9], [0.8, 0.1], [-0.5, 0.3]])   # gene 3개 x track 2개
    b = anndata_to_block("RNA_SEQ", ad, 2)
    assert b.quantile.tolist() == pytest.approx([0.8, -0.9]) and b.raw.tolist() == pytest.approx([0.5, -0.2])


def test_block_without_quantile_layer():
    assert anndata_to_block("DNASE", make_anndata(x=[[1.0, 2.0]], quantiles=None), 2).quantile is None


def test_error_classification_and_isolation():
    assert [classify_error(e) for e in (ValueError("x"), PermissionError("x"), TimeoutError("x"), RuntimeError("x"))] == ["not_in_backend", "auth", "error", "error"]
    stub = StubAtlasClient(scorers={"DNASE": 5}, raises={"chr1:5:AT:A": ValueError("not found"), "chr1:6:A:G": TimeoutError("slow")})
    out = {s.variant_id: s.status for s in AtlasBackend(stub).score_variants(["chr1:5:AT:A", "chr1:6:A:G", "chr1:7:A:G"])}
    assert out == {"chr1:5:AT:A": "not_in_backend", "chr1:6:A:G": "error", "chr1:7:A:G": "ok"}
    with pytest.raises(BackendAuthError):
        list(AtlasBackend(StubAtlasClient(scorers={"DNASE": 5}, raises={"chr1:7:A:G": PermissionError("denied")})).score_variants(["chr1:7:A:G"]))


def test_key_handling(monkeypatch):
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    with pytest.raises(BackendAuthError, match="ALPHAGENOME_API_KEY"):
        AtlasBackend.from_env()


def test_module_import_is_lazy():
    code = "import sys, epispectra.m2.atlas, epispectra.m2.lookup; print('alphagenome' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "False"


def test_doctor_reports_without_printing_key(cli, offline_cfg_path, monkeypatch):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    res = cli(["doctor", str(offline_cfg_path), "--no-network"])
    assert res.exit_code == 0 and "FAKE-KEY-9d1c" not in res.stdout and "API key: set" in res.stdout


@pytest.mark.live
def test_live_atlas_contract():
    be = AtlasBackend.from_env(max_workers=4)
    check_backend_contract(be, LIVE_SNVS)            # Task 2의 probe가 조회에 성공한 SNV 5개
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m2/test_atlas_adapter.py tests/integration/test_doctor.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `alphagenome`의 `Variant` 생성과 `query_variant`의 인자는 Context7과 설치된 package의 source로 확인한다. `StubAtlasClient`는 `scorer_metadata`와 `query_variant`만 가진 test용 class이고 손으로 만든 AnnData를 돌려준다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS. `live` test는 CI에서 돌지 않는다.
- [ ] **Step 5: 사용자의 desktop에서 실제 조회를 확인한다.** Run: `uv run pytest -m live tests/m2/test_atlas_live.py -q` 다음에 `uv run epispectra doctor CONFIG`. Expected: PASS, 처리율과 예상 시간이 출력된다. 결과를 `decisions.md`에 적는다.
- [ ] **Step 6: 측정으로 정한 기본값을 반영하고 commit한다.**

### Task 26: Pass 2 결합과 EB mode `[dev]`

**Files:**

- Modify: `src/epispectra/m5/integrate.py`
- Test: `tests/m5/test_eb_mode.py`, `tests/integration/test_fake_backend_run.py`

**Interfaces:**

- Consumes: `fit_theta`, `bootstrap_theta`, `mean_log_marginal`, `LocusBatch`(Task 9), `excluded_mass_bound`(Task 8), `HOLDOUT_CHROMS`(Task 21), `PriorConfig`, Task 16의 `integrate`.
- Produces:

```python
@dataclass(frozen=True)
class EbOutcome:
    theta: Theta                               # 최종 posterior에 쓸 값
    used: Literal["eb", "fixed"]
    reason: str | None                         # fixed로 되돌린 이유. too_few_loci, holdout_worse_than_uniform, coverage_bound
    fit: FitResult | None
    holdout: dict[str, float] | None           # chr8과 chr22의 locus당 평균 log marginal: uniform, fixed, eb
    n_loci_est: int
    frac_bound_over: float | None              # excluded_mass_bound가 0.05를 넘는 locus의 비율
def estimate_eb(cand: LocusBatch, window_local: LocusBatch, locus_chroms: Sequence[str], pass1_candidate: NDArray[np.bool_],
                theta_frozen: Theta, cfg: PriorConfig, seed: int) -> EbOutcome: ...
#   cand: 후보 위의 batch(names == ANNOTATIONS). window_local: window 전체의 batch(names == LOCAL). 둘의 locus 순서는 같다
```

규칙(spec “Empirical Bayes 추정”):

- 추정에는 chr8과 chr22에 없는 locus만 쓴다. 그런 locus가 30개 미만이면 `used`는 `fixed`이고 `reason`은 `too_few_loci`다.
- Free 성분은 `LOCAL`이고 lookup 가중치는 `theta_frozen`의 값으로 고정한다. `eb_include_lookup`이 true일 때만 free가 `ANNOTATIONS` 전체다. 시작점은 0과 `theta_frozen` 두 곳, `ridge_lambda`는 config의 값이다. 구간은 locus bootstrap 200회의 2.5%와 97.5% 분위수다.
- chr8과 chr22의 locus로 `uniform`, `fixed`, `eb`의 `mean_log_marginal`을 구한다. `eb`가 `uniform`보다 낮으면 `fixed`로 되돌린다. Holdout locus가 없으면 비교는 null이고 `eb`를 유지하며 그 사실을 기록한다.
- 수렴한 local 가중치로 window 전체의 posterior(lookup 항 없음)를 다시 구해 m\_out을 계산하고, R에 실제 lookup 가중치의 합을 넣어 `excluded_mass_bound`를 다시 구한다. 0.05를 넘는 locus가 10%를 넘으면 `fixed`로 되돌린다. `m5_loci`의 `excluded_mass_bound`에는 다시 구한 값을 쓴다.
- `m5_theta.json`에 mode, 쓴 theta, 구간, 제약, `multiple_optima`, holdout 비교, `reason`, 민감도 요약, bundle version을 쓴다.
- `eb_include_lookup`이 true면 log와 manifest에 “AlphaGenome output으로 parameter를 추정함. 약관 확인은 사용자 책임”이라는 고정 문장을 남긴다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_eb_keeps_lookup_weights(eb_inputs):                          # spec test 13
    out = estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb"), seed=1)
    assert out.used == "eb" and all(out.theta.values[k] == PRESPECIFIED[k] for k in LOOKUP)
    assert out.theta.source == {"local": "eb", "lookup": "prespecified"} and set(out.theta.intervals) == set(LOCAL)


def test_eb_include_lookup_moves_within_bounds(eb_inputs):
    out = estimate_eb(**eb_inputs, cfg=PriorConfig(mode="eb", eb_include_lookup=True), seed=1)
    assert 0.0 <= out.theta.values["ag_impact"] <= math.log(10) and 0.0 <= out.theta.values["ag_x_ctx"] <= math.log(2)
    assert out.theta.source["lookup"] == "eb"


def test_estimation_skips_holdout_chromosomes(eb_inputs):
    chroms = ["chr8"] * 10 + ["chr22"] * 5 + ["chr1"] * 45
    out = estimate_eb(**{**eb_inputs, "locus_chroms": chroms}, cfg=PriorConfig(mode="eb"), seed=1)
    assert out.n_loci_est == 45 and set(out.holdout) == {"uniform", "fixed", "eb"}


def test_too_few_loci_falls_back(eb_inputs_29_loci):
    out = estimate_eb(**eb_inputs_29_loci, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason, out.fit) == ("fixed", "too_few_loci", None) and out.theta.values == eb_inputs_29_loci["theta_frozen"].values


def test_reverts_when_holdout_is_worse_than_uniform(eb_inputs_adversarial_holdout):
    # 추정용 locus에서는 annotation이 causal을 가리키고 holdout locus에서는 반대로 심는다
    out = estimate_eb(**eb_inputs_adversarial_holdout, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason) == ("fixed", "holdout_worse_than_uniform") and out.holdout["eb"] < out.holdout["uniform"]


def test_reverts_on_coverage_bound(eb_inputs_tight_candidates):
    out = estimate_eb(**eb_inputs_tight_candidates, cfg=PriorConfig(mode="eb"), seed=1)
    assert (out.used, out.reason) == ("fixed", "coverage_bound") and out.frac_bound_over > 0.10

# tests/integration/test_fake_backend_run.py
def test_full_run_with_fake_backend(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg)
    post = pl.read_parquet(rd / "m5_posterior.parquet")
    assert post["ag_impact"].max() > 0 and np.allclose(post["ag_x_ctx"], post["ag_impact"] * post["ctx_active"], atol=1e-12)
    assert np.allclose(post["contrib_ag_impact"], math.log(4) * post["ag_impact"].to_numpy(), atol=1e-12)
    resid = post["log_bf"] + sum(post[f"contrib_{n}"] for n in ANNOTATIONS) - post["log_z_locus"] - post["log_alpha"]
    assert resid.abs().max() <= 1e-9
    assert json.loads((rd / "manifest.json").read_text())["backend"]["stats"]["lookups"] == post.height


def test_scope_all_and_candidates_agree_within_bound(fake_cfg, with_fake):   # spec test 8
    a = pl.read_parquet(run_pipeline(with_patch(fake_cfg, sequence={"scope": "all"})) / "m5_posterior.parquet")
    c = pl.read_parquet(run_pipeline(fake_cfg) / "m5_posterior.parquet")
    j = c.join(a, on="variant_id", suffix="_all").join(pl.read_parquet(latest_run_dir(fake_cfg) / "m5_loci.parquet"), on="locus_id")
    b = j["excluded_mass_bound"]
    assert ((j["alpha"] - j["alpha_all"]) <= b / (1 - b) + 1e-12).all() and (j["alpha"] >= j["alpha_all"] - 1e-12).all()


def test_eb_mode_run_records_outcome(fake_cfg_60_loci, with_fake):
    rd = run_pipeline(with_patch(fake_cfg_60_loci, prior={"mode": "eb"}))
    t = json.loads((rd / "m5_theta.json").read_text())
    assert t["mode"] == "eb" and t["used"] in ("eb", "fixed") and t["theta"]["ag_impact"] == pytest.approx(math.log(4))
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m5/test_eb_mode.py tests/integration/test_fake_backend_run.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Task 16에서 `eb`에 두었던 `NotImplementedError`를 `estimate_eb` 호출로 바꾼다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 27: Card 대상 선정과 local motif scan `[dev]`

**Files:**

- Create: `src/epispectra/m6/__init__.py`, `src/epispectra/m6/cards.py`(`select_card_variants`만. 나머지는 Task 30)
- Modify: `src/epispectra/m2/motifs.py`(scan), `src/epispectra/pipeline.py`(`m2_motifs` 등록)
- Test: `tests/m6/test_select.py`, `tests/m2/test_motif_scan.py`

**Interfaces:**

- Consumes: `pfm_to_logodds`, motif file 형식(Task 18), `RefGenome`(Task 11), `m5_posterior.parquet`, `M2_MOTIFS`, `CardsConfig`.
- Produces:

```python
# m6/cards.py
def select_card_variants(posterior: pl.DataFrame, min_pip: float = 0.1, max_cards: int = 500) -> pl.DataFrame: ...
#   posterior의 행 가운데 card 대상. locus_id, variant_id, pip, rank, card_reason("cs95_pip" | "top3")

# m2/motifs.py
@dataclass(frozen=True)
class MotifSet:
    ids: list[str]; tf_names: list[list[str]]; lengths: NDArray[np.int64]; offsets: NDArray[np.int64]
    thresholds: NDArray[np.float32]; logodds: NDArray[np.float32]
def load_motifs(bundle: Bundle) -> MotifSet: ...        # excluded인 matrix는 뺀다
def scan_variant(ref_seq: str, alt_seq: str, var_start: int, ref_len: int, alt_len: int, motifs: MotifSet) -> pl.DataFrame: ...
#   motif_id, tf_names, change, score_ref, score_alt, strand, offset. ref_seq와 alt_seq는 variant 앞뒤로 같은 flank를 붙인 서열
def motif_changes(variants: pl.DataFrame, genome: RefGenome, motifs: MotifSet) -> pl.DataFrame: ...    # M2_MOTIFS, source는 local_scan
def run(ctx: RunContext) -> StageRecord: ...            # stage "m2_motifs": m2_motifs.parquet
```

규칙:

- Card 대상(spec “Card를 만드는 대상”): locus마다 `in_cs95`이고 `pip`가 `min_pip` 이상인 variant다. 그런 variant가 없는 locus에서는 `pip` 상위 3개다. 합계가 `max_cards`를 넘으면 `pip`가 큰 순서로 자른다. 같은 값이면 `variant_id` 순이다.
- Scan: 길이 L인 matrix마다 variant의 allele과 한 염기라도 겹치는 모든 window를 양쪽 strand에서 점수 낸다. Flank는 가장 긴 matrix의 길이 − 1이다. `score_ref`와 `score_alt`는 각 allele의 서열에서 그런 window 점수의 최댓값이다.
- `score_alt`가 기준 점수 이상이고 `score_ref`가 미만이면 `gain`, 그 반대면 `loss`다. 둘 다 이상이거나 둘 다 미만이면 보고하지 않는다. `strand`와 `offset`은 기준을 넘은 쪽 allele의 최고 점수 window의 것이다(`offset`은 variant 시작에서 window 시작까지의 bp, 음수 가능).
- A, C, G, T가 아닌 문자가 든 window는 건너뛴다.
- `motif_changes`는 card 대상 variant에만 한다. Network를 쓰지 않는다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
# tests/m6/test_select.py
def test_card_selection_rules():
    post = posterior_frame({
        "L1": [(0.60, True), (0.25, True), (0.08, True), (0.07, False)],      # (pip, in_cs95)
        "L2": [(0.09, True), (0.08, True), (0.07, True), (0.06, True)],
    })
    sel = select_card_variants(post)
    assert sel.filter(pl.col("locus_id") == "L1")["pip"].to_list() == [0.60, 0.25]
    l2 = sel.filter(pl.col("locus_id") == "L2")
    assert l2["pip"].to_list() == [0.09, 0.08, 0.07] and l2["card_reason"].unique().to_list() == ["top3"]


def test_card_cap_keeps_highest_pip():
    post = posterior_frame({f"L{i}": [(0.5 + i / 2000, True)] for i in range(600)})
    sel = select_card_variants(post, max_cards=500)
    assert sel.height == 500 and sel["pip"].min() == pytest.approx(0.5 + 100 / 2000)

# tests/m2/test_motif_scan.py.  M은 consensus가 ACGTTGCAAC인 길이 10의 matrix 하나를 가진 MotifSet(기준 점수는 consensus 점수 - 2)
def test_gain_and_loss_on_planted_motif():                            # spec test 16
    # scan_snv(M, left, ref, alt, right)는 양쪽에 T 9개를 붙여 scan_variant를 부르는 test helper다
    gain = scan_snv(M, left="ACGT", ref="A", alt="T", right="GCAAC")          # ALT가 consensus를 완성한다
    assert gain.select("motif_id", "change", "strand", "offset").rows() == [("M1", "gain", "+", -4)]
    assert gain["score_alt"][0] > gain["score_ref"][0]
    loss = scan_snv(M, left="ACGT", ref="T", alt="A", right="GCAAC")
    assert loss["change"].to_list() == ["loss"]


def test_reverse_strand_hit():
    out = scan_snv(M, left=revcomp("GCAAC"), ref="T", alt="A", right=revcomp("ACGT"))   # revcomp(ACGTTGCAAC)의 가운데를 바꾼다
    assert out.select("change", "strand").rows() == [("loss", "-")]


def test_no_report_when_both_alleles_score_the_same():                # spec test 16
    assert scan_snv(M, left="GGGG", ref="A", alt="T", right="GGGGG").height == 0          # 둘 다 기준 미만
    assert scan_snv(M, left="ACGTTGCAAC" + "GGG", ref="A", alt="C", right="GGG").height == 0   # motif 밖의 변화


def test_deletion_breaking_a_motif():
    out = scan_variant(ref_seq="T" * 9 + "ACGTTGCAAC" + "T" * 9, alt_seq="T" * 9 + "ACGTGCAAC" + "T" * 9, var_start=12, ref_len=2, alt_len=1, motifs=M)
    assert out["change"].to_list() == ["loss"]


def test_windows_with_n_are_skipped():
    assert scan_snv(M, left="ACNT", ref="A", alt="T", right="GCAAC").height == 0


def test_stage_scans_only_card_variants(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg, stages=["m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs"])
    cards = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet"))
    mot = pl.read_parquet(rd / "m2_motifs.parquet")
    assert set(mot["variant_id"]) <= set(cards["variant_id"]) and (mot["source"] == "local_scan").all()
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m6/test_select.py tests/m2/test_motif_scan.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Matrix를 길이별로 묶어 `numpy.lib.stride_tricks.sliding_window_view`로 한 번에 점수 낸다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 28: Tier 2 live 분석 `[dev]`, `[desktop]`

**Files:**

- Create: `src/epispectra/m2/live.py`, `src/epispectra/m2/tier2.py`
- Modify: `src/epispectra/m2/fake.py`(`FakeLiveBackend`), `src/epispectra/m2/lookup.py`(`make_backend`의 live, `live_fill`), `src/epispectra/pipeline.py`(`m2_live` 등록)
- Test: `tests/m2/test_tier2.py`, `tests/m2/test_live_smoke.py`(marker `live`)

**Interfaces:**

- Consumes: `select_card_variants`(Task 27), `m2_tracks.parquet`, `m2_motifs.parquet`, `m3_context.parquet`, `Bundle.ccre`, `Bundle.group_signal`, `track_in_context`(Task 24), `M2_LIVE`.
- Produces:

```python
# live.py
@dataclass(frozen=True)
class RefPrediction:
    chrom: str; start: int; end: int; resolution: int
    tracks: pl.DataFrame                    # track_id, assay, ontology_curie
    values: NDArray[np.float32]             # (bin 수, track 수)
class LiveBackend:                           # SequenceBackend + 아래 둘
    name = "live"
    @classmethod
    def from_env(cls, timeout: float | None = 300.0, env: str = "ALPHAGENOME_API_KEY") -> "LiveBackend": ...
    def ism(self, variant_id: str, scorer: str, track_index: int, flank: int = 10) -> NDArray[np.float32]: ...   # (2 * flank + 1, 4), 열은 A, C, G, T
    def predict_reference(self, chrom: str, center: int, ontology_curies: Sequence[str], width: int = 1_048_576) -> RefPrediction: ...

# tier2.py
def pick_ism_track(tracks: pl.DataFrame) -> tuple[str, str] | None: ...      # 묶음 안 quantile 절댓값이 가장 큰 track의 (scorer, track_id). 없으면 전체에서
def ism_summary(ism: NDArray[np.float32], ref_seq: str, var_offset: int) -> dict: ...
#   max_abs, max_pos(variant 기준 bp), max_base, variant_rank(위치별 최대 절댓값의 순위, 1부터), footprint(start, end), top5[(pos, base, value)]
def ref_concordance(pred: RefPrediction, ccre: pl.DataFrame, observed_q: Mapping[int, float], variant_ccre_idx: int | None,
                    min_ccre: int = 10) -> dict: ...
#   computed, reason, spearman, n_ccre, rank_diff, discordant
def run(ctx: RunContext) -> StageRecord: ...          # stage "m2_live": m2_live.parquet
```

`M2_LIVE`의 column: `variant_id`, `tier2_status`(ok, failed, skipped), `tier2_reason`, `ism_scorer`, `ism_track_id`, `ism_summary`(JSON 문자열), `motif_compare`(JSON 문자열), `ag_ref_concordance`, `ag_ref_rank_diff`, `ag_ref_n_ccre`, `ag_ref_discordant`.

규칙(spec M2의 tier 2와 `ag_ref_concordance`, P14):

- 대상은 card 대상 가운데 `pip`가 큰 순서로 `live_top_k`개다. `sequence.backend`가 `none`이면 stage는 빈 table을 쓴다.
- ISM은 variant 앞뒤 `flank` bp의 모든 위치를 다른 세 염기로 바꾼 raw score 변화다. Reference 염기의 칸은 0이다. Scorer와 track은 `pick_ism_track`이 고른 하나다.
- `footprint`는 위치별 최대 절댓값이 전체 최댓값의 절반 이상인 위치 가운데 variant를 포함하는 연속 구간이다. Variant 위치가 절반에 못 미치면 null이다.
- `motif_compare`는 그 variant의 `m2_motifs` 행에 `in_footprint`(motif window가 footprint와 겹치는지)를 붙인 목록이다.
- `ref_concordance`: `predict_reference`에는 묶음 biosample의 ontology 가운데 accessibility track이 있는 것을 넘긴다. 예측 window 안의 cCRE마다 element 구간의 예측 평균(track들의 평균)을 구하고 M3의 `q_access`와 짝지어 `scipy.stats.spearmanr`로 상관을 낸다. `rank_diff`는 variant가 놓인 cCRE의 두 순위 차이의 절댓값이다. 상관이 0.5 미만이거나 `rank_diff`가 cCRE 수의 절반을 넘으면 `discordant`다.
- 대응되는 track이 없으면 `computed`는 false이고 `reason`은 `no_matching_track`, cCRE가 `min_ccre`개 미만이면 `too_few_ccre`, variant가 cCRE 밖이면 상관만 내고 `rank_diff`는 null이다.
- Variant 하나의 tier 2가 예외로 끝나면 그 행의 `tier2_status`를 `failed`로 하고 계속한다. Stage와 실행은 실패하지 않는다. 인증 실패도 여기서는 모든 대상을 `failed`로 적고 stage를 ok로 끝낸다.
- `LiveBackend`의 variant scoring, ISM, interval 예측에 쓰는 `alphagenome` client method는 Context7과 설치된 package의 source로 확인해서 이 file 안에 가둔다(미확인).
- `make_backend`: `sequence.backend`가 `live`면 후보 조회도 `LiveBackend.score_variants`로 한다(Task 2의 대응표). `atlas`면 `live_fill`에 `LiveBackend`를 쓴다. Key가 없어 `LiveBackend`를 만들 수 없으면 `live_fill` 없이 진행하고 경고를 남긴다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_ism_summary_on_known_array():
    ism = np.zeros((21, 4), dtype=np.float32); ism[10, 3] = -2.0; ism[9, 1] = 1.2; ism[11, 0] = 1.0; ism[3, 2] = 0.4
    s = ism_summary(ism, ref_seq="A" * 21, var_offset=10)
    assert (s["max_abs"], s["max_pos"], s["max_base"], s["variant_rank"]) == (2.0, 0, "T", 1)
    assert s["footprint"] == (-1, 1) and s["top5"][0] == (0, "T", -2.0)
    weak = np.zeros((21, 4), dtype=np.float32); weak[2, 1] = 3.0; weak[10, 1] = 0.5
    assert ism_summary(weak, "A" * 21, 10)["footprint"] is None and ism_summary(weak, "A" * 21, 10)["variant_rank"] == 2


def test_ref_concordance_cases():
    ccre = ccre_frame(n=40, width=300, gap=2000); obs = {i: i / 39 for i in range(40)}
    same = ref_concordance(pred_from(ccre, lambda i: float(i)), ccre, obs, variant_ccre_idx=20)
    assert same["computed"] and same["spearman"] == pytest.approx(1.0) and same["rank_diff"] == 0 and same["discordant"] is False
    rev = ref_concordance(pred_from(ccre, lambda i: float(-i)), ccre, obs, variant_ccre_idx=20)
    assert rev["spearman"] == pytest.approx(-1.0) and rev["discordant"] is True
    swap = ref_concordance(pred_from(ccre, lambda i: 100.0 if i == 0 else float(i)), ccre, obs, variant_ccre_idx=0)
    assert swap["spearman"] >= 0.5 and swap["rank_diff"] == 39 and swap["discordant"] is True     # 순위 차이가 절반을 넘는다
    none = ref_concordance(pred_from(ccre, lambda i: float(i), n_tracks=0), ccre, obs, 20)
    assert none == {**none, "computed": False, "reason": "no_matching_track"}
    few = ref_concordance(pred_from(ccre.head(5), lambda i: float(i)), ccre.head(5), obs, 2)
    assert few["reason"] == "too_few_ccre"


def test_stage_takes_top_k_and_survives_failures(fake_cfg, with_fake, monkeypatch):
    live = FakeLiveBackend(fail_ism={"__first__"})                     # 첫 대상의 ISM이 예외를 낸다
    monkeypatch.setattr(lookup, "make_live", lambda cfg: live)
    rd = run_pipeline(with_patch(fake_cfg, sequence={"live_top_k": 3}))
    t = pl.read_parquet(rd / "m2_live.parquet")
    cards = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet")).sort("pip", descending=True)
    assert t["variant_id"].to_list() == cards["variant_id"].head(3).to_list()
    assert t["tier2_status"].to_list() == ["failed", "ok", "ok"] and t.columns[: len(M2_LIVE)] == list(M2_LIVE)
    assert json.loads((rd / "stages" / "m2_live.json").read_text())["status"] == "ok"


def test_none_backend_writes_empty_table(offline_cfg): ...
    # m2_live.parquet의 행이 0이고 column은 M2_LIVE


@pytest.mark.live
def test_live_one_variant():
    be = LiveBackend.from_env(); v = LIVE_SNVS[0]
    check_backend_contract(be, [v])
    tt = be.track_table().frame.filter(pl.col("output_type") == "accessibility").row(0, named=True)
    assert be.ism(v, tt["scorer"], tt["track_index"]).shape == (21, 4)
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m2/test_tier2.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `lookup.py`에 `make_live(cfg) -> LiveBackend | None`을 두어 test가 바꿔 끼울 수 있게 한다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: 사용자의 desktop에서 확인한다.** Run: `uv run pytest -m live tests/m2/test_live_smoke.py -q`. Variant 하나의 tier 2에 걸린 시간을 `decisions.md`에 적는다. Expected: PASS. Variant당 72초를 넘으면(100개에 2시간 초과) `live_top_k`의 기본값을 2시간 ÷ 실측 시간으로 낮추고 사용자에게 알린다.
- [ ] **Step 6: Commit한다.**

**Gate 5:** `FakeBackend`로 M0부터 `m2_live`까지가 Windows와 Linux CI에서 통과한다. 사용자의 desktop에서 `live` test 둘이 통과하고 처리율이 기록됐다. `prior.ag_source`와 `max_workers`의 기본값이 측정으로 확정됐다.

## Phase 6: Mechanism card (M6)

### Task 29: Mechanism class와 신뢰도 표지 `[dev]`

**Files:**

- Create: `src/epispectra/m6/mechanism.py`
- Test: `tests/m6/test_mechanism.py`, `tests/m6/test_flags.py`

**Interfaces:**

- Consumes: `Thresholds`(Task 10), `PROMOTER_CLASSES`, `ENHANCER_CLASSES`(Task 14), `m2_tracks`의 column(Task 24. `target` 포함), `m2_motifs`의 column(Task 27).
- Produces:

```python
CLASSES: tuple[str, ...] = ("coding", "splicing", "promoter_activity", "enhancer_activity", "tf_binding",
                            "effect_in_active_element", "predicted_only", "context_only", "unexplained")
ACTIVITY_OUTPUTS: tuple[str, ...] = ("accessibility", "histone", "expression")
FLAGS: tuple[str, ...] = ("prior_dominated", "close_competitor", "predicted_not_observed", "context_mismatch",
                          "direction_conflict", "ag_ref_discordant", "direction_ambiguous", "backend_missing",
                          "coverage_low", "single_signal_assumed", "w_sensitive", "link_fallback", "theta_sensitive")
FLAG_TEXT: dict[str, str]                      # 표지마다 spec "신뢰도 표지" 표의 "뜻" 문장

@dataclass(frozen=True)
class MechanismInputs:
    in_cds: bool = False
    near_splice: bool = False
    ccre_class: str | None = None
    ctx_active: float = 0.0
    ag_impact: float = 0.0                     # 점수가 없는 variant는 0.0
    strong: frozenset[str] = frozenset()       # 강한 sequence 효과가 있는 output type
    tf_hits: tuple[tuple[str, str], ...] = ()  # (TF, biosample)

def conditions(x: MechanismInputs, thr: Thresholds) -> dict[str, bool]: ...     # key는 CLASSES 순서
def classify(x: MechanismInputs, thr: Thresholds) -> str: ...                    # conditions에서 처음 true인 class
def strong_outputs(tracks: pl.DataFrame, ag_impact: float, groups_resolved: bool,
                   thr: Thresholds) -> tuple[frozenset[str], frozenset[str]]: ...
#   (강한 효과가 있는 output type, 묶음에 track이 없어 전체 track으로 판정한 output type)
def tf_hits(tracks: pl.DataFrame, motifs: pl.DataFrame, thr: Thresholds) -> tuple[tuple[str, str], ...]: ...
def card_flags(variant_flags: Sequence[str], locus_flags: Sequence[str], cls: str, tracks: pl.DataFrame,
               link_fallback: bool, ag_ref_discordant: bool | None, groups_resolved: bool, thr: Thresholds) -> list[str]: ...
```

`tracks`와 `motifs`는 variant 하나의 `m2_tracks`, `m2_motifs` 행이다. `groups_resolved`는 실행의 묶음이 `all`이 아니고 `context_unresolved`도 아닐 때 true다.

`conditions`의 조건(spec “Mechanism class” 표 그대로. 활성은 `ctx_active >= thr.active`):

| Class | 조건 |
| --- | --- |
| `coding` | `in_cds` |
| `splicing` | `near_splice`이거나 `strong`에 `splicing`이 있음 |
| `promoter_activity` | `ccre_class`가 `PROMOTER_CLASSES`에 있고, 활성이고, `strong`에 `ACTIVITY_OUTPUTS` 가운데 하나가 있음 |
| `enhancer_activity` | `ccre_class`가 `ENHANCER_CLASSES`에 있고, 활성이고, `strong`에 `ACTIVITY_OUTPUTS` 가운데 하나가 있음 |
| `tf_binding` | `tf_hits`가 비어 있지 않음 |
| `effect_in_active_element` | `ag_impact > 0`이고 활성 |
| `predicted_only` | `ag_impact > 0`이고 활성이 아님 |
| `context_only` | `ag_impact == 0`이고 활성 |
| `unexplained` | `ag_impact == 0`이고 활성이 아님 |

규칙:

- `strong_outputs`, `groups_resolved`가 true일 때: output type마다 `in_context`이고 quantile이 있는 track 가운데 quantile 절댓값이 `thr.strong` 이상인 것이 있으면 강한 효과다. 그런 track이 하나도 저장되어 있지 않은 output type은 그 type의 `top_output` track으로 판정하고 둘째 집합에 넣는다.
- `strong_outputs`, `groups_resolved`가 false일 때: `ACTIVITY_OUTPUTS`의 세 type은 `ag_impact >= thr.impact`이면 강한 효과다. `splicing`은 `top_output` track의 quantile로 판정한다(P18).
- `tf_hits`: `output_type`이 `tf_binding`이고 quantile 절댓값이 `thr.strong` 이상인 track의 `target`이, 그 variant에서 gain이나 loss가 보고된 motif의 `tf_names` 가운데 하나와 대소문자를 무시하고 같을 때 (TF, biosample)을 낸다. Biosample이 묶음 밖이어도 된다. 결과는 정렬하고 중복을 없앤다.
- 점수가 없는 variant(`backend_missing`)는 `ag_impact` 0.0, `strong`과 `tf_hits`는 빈 값으로 분류한다. Locus 중앙값으로 채운 prior용 값은 분류에 쓰지 않는다.
- `card_flags`는 `FLAGS`의 순서로 돌려준다. `variant_flags`와 `locus_flags`에서는 `FLAGS`에 있는 이름만 가져온다(`coverage_lowered`는 locus 보고서에만 쓴다). 여기에 다음을 더한다.
  - `predicted_not_observed`: `cls`가 `predicted_only`.
  - `context_mismatch`: `groups_resolved`이고, `selected_by`에 `top20`이 있는 행이 하나 이상이며, 그 가운데 `in_context`인 행이 없음.
  - `direction_conflict`: 같은 `biosample`에 accessibility track과 `target`이 `H3K27ac`인 histone track이 있고, 둘 다 quantile 절댓값이 `thr.impact` 이상이며 부호가 반대(P19).
  - `ag_ref_discordant`: 인자가 true.
  - `link_fallback`: 인자가 true.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
THR = Thresholds()
GRID = itertools.product([False, True], [False, True], [None, "PLS", "pELS", "dELS", "CA-CTCF"], [0.0, 0.49, 0.5, 1.0],
                         [0.0, 0.3, 0.9, 1.0], map(frozenset, powerset(("accessibility", "histone", "expression", "splicing"))),
                         [(), (("SPI1", "b_cell"),)])


def test_exactly_one_class_on_full_grid():                            # spec test 15. 10,240개 조합
    for args in GRID:
        x = MechanismInputs(*args); c = conditions(x, THR)
        assert list(c) == list(CLASSES) and sum(c[k] for k in CLASSES[5:]) == 1
        assert classify(x, THR) == next(k for k in CLASSES if c[k])


@pytest.mark.parametrize("kw, expected", [
    (dict(in_cds=True, near_splice=True, strong={"splicing"}), "coding"),
    (dict(near_splice=True, ccre_class="PLS", ctx_active=1.0, strong={"accessibility"}), "splicing"),
    (dict(strong={"splicing"}), "splicing"),
    (dict(ccre_class="PLS", ctx_active=0.5, ag_impact=1.0, strong={"expression"}), "promoter_activity"),
    (dict(ccre_class="dELS", ctx_active=0.5, ag_impact=1.0, strong={"histone"}), "enhancer_activity"),
    (dict(ccre_class="dELS", ctx_active=0.49, ag_impact=1.0, strong={"histone"}, tf_hits=(("SPI1", "hepatocyte"),)), "tf_binding"),
    (dict(ccre_class="dELS", ctx_active=0.49, ag_impact=1.0, strong={"histone"}), "predicted_only"),
    (dict(ccre_class="CA-CTCF", ctx_active=0.8, ag_impact=0.2, strong={"accessibility"}), "effect_in_active_element"),
    (dict(ccre_class="dELS", ctx_active=0.8), "context_only"),
    (dict(), "unexplained"),
])
def test_class_precedence(kw, expected):
    kw = {**kw, "strong": frozenset(kw.get("strong", ()))}
    assert classify(MechanismInputs(**kw), THR) == expected


# tracks_frame의 행: (output_type, biosample, quantile_score, in_context, selected_by[, target])
def test_strong_outputs_in_context_and_fallback():
    tr = tracks_frame([("accessibility", "b_cell", 0.995, True, "context"), ("histone", "b_cell", 0.98, True, "context"),
                       ("histone", "hepatocyte", -0.999, False, "top20,top_output"), ("expression", "hepatocyte", 0.992, False, "top_output")])
    strong, fallback = strong_outputs(tr, ag_impact=1.0, groups_resolved=True, thr=THR)
    assert strong == {"accessibility", "expression"} and fallback == {"expression"}


def test_strong_outputs_without_resolved_groups():
    tr = tracks_frame([("accessibility", "b_cell", 0.5, True, "context"), ("splicing", "b_cell", 0.995, True, "top_output")])
    assert strong_outputs(tr, 0.9, False, THR)[0] == {"accessibility", "histone", "expression", "splicing"}
    assert strong_outputs(tr, 0.89, False, THR)[0] == {"splicing"}


def test_tf_hits_need_motif_change_and_strong_binding():
    tr = tracks_frame([("tf_binding", "hepatocyte", -0.995, False, "tf_strong", "SPI1"), ("tf_binding", "b_cell", 0.98, True, "context", "CTCF"),
                       ("tf_binding", "b_cell", 0.999, True, "context,tf_strong", "GATA1")])
    mo = motifs_frame([("MA0080.1", ["Spi1"], "gain"), ("MA0139.1", ["CTCF"], "loss"), ("MA0059.1", ["MAX", "MYC"], "gain")])
    assert tf_hits(tr, mo, THR) == (("SPI1", "hepatocyte"),)


def test_card_flags_order_and_rules():
    tr = tracks_frame([("accessibility", "hepatocyte", 0.95, False, "top20"), ("histone", "hepatocyte", -0.93, False, "top20", "H3K27ac")])
    f = card_flags(["prior_dominated"], ["single_signal_assumed", "coverage_lowered"], "predicted_only", tr,
                   link_fallback=True, ag_ref_discordant=None, groups_resolved=True, thr=THR)
    assert f == ["prior_dominated", "predicted_not_observed", "context_mismatch", "direction_conflict", "single_signal_assumed", "link_fallback"]


def test_flags_not_raised_without_evidence():
    weak = tracks_frame([("accessibility", "b_cell", 0.95, True, "context,top20"), ("histone", "b_cell", -0.5, True, "context", "H3K27ac")])
    assert card_flags([], [], "unexplained", weak, False, False, True, THR) == []
    out_of_group = tracks_frame([("accessibility", "hepatocyte", 0.95, False, "top20")])
    assert card_flags([], [], "unexplained", out_of_group, False, None, False, THR) == []          # 묶음이 정해지지 않은 실행
    assert card_flags([], [], "unexplained", tracks_frame([]), False, None, True, THR) == []        # track이 없는 variant
    assert card_flags([], [], "unexplained", weak, False, True, True, THR) == ["ag_ref_discordant"]


def test_flag_text_covers_all_flags():
    assert len(FLAGS) == 13 and set(FLAG_TEXT) == set(FLAGS)
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m6/test_mechanism.py tests/m6/test_flags.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `powerset`은 `itertools` 문서의 recipe를 test helper로 둔다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Commit한다.**

### Task 30: Card, 보고서, report command `[dev]`

**Files:**

- Create: `src/epispectra/m6/render.py`, `src/epispectra/m6/notice.py`, `src/epispectra/m6/templates/card.md.j2`, `src/epispectra/m6/templates/locus_report.md.j2`, `src/epispectra/m6/templates/summary.md.j2`
- Modify: `src/epispectra/m6/cards.py`, `src/epispectra/pipeline.py`(`m6` 등록), `src/epispectra/cli.py`(`report`)
- Test: `tests/m6/test_cards.py`, `tests/m6/test_render.py`, `tests/integration/test_cards_run.py`, `tests/integration/test_perf.py`(marker `perf`)

**Interfaces:**

- Consumes: `select_card_variants`(Task 27), Task 29 전부, 모든 stage 출력, `m3_groups.json`, `m5_theta.json`, `Thresholds`.
- Produces:

```python
# cards.py
CARD_SCHEMA = 1
def safe_name(variant_id: str) -> str: ...                                         # P4
def trait_increasing_allele(ref: str, alt: str, ea_is_alt: bool | None, beta: float) -> str | None: ...
@dataclass(frozen=True)
class RunTables:                                                                  # run_dir에서 읽은 table 묶음
    m0: pl.DataFrame; posterior: pl.DataFrame; loci: pl.DataFrame; m2_variant: pl.DataFrame; tracks: pl.DataFrame
    motifs: pl.DataFrame; live: pl.DataFrame; context: pl.DataFrame; links: pl.DataFrame; m4_variant: pl.DataFrame
    groups: dict; theta: dict; thresholds: Thresholds
def load_run_tables(run_dir: Path, thresholds: Thresholds) -> RunTables: ...
def build_card(variant_id: str, t: RunTables) -> dict: ...
def run(ctx: RunContext) -> StageRecord: ...                                       # stage "m6"

# notice.py
AG_OUTPUT_NOTICE: str                                                              # 약관의 문구 그대로(Task 2가 ag_output_notice.txt에 옮긴 것)
def needs_notice(card: Mapping) -> bool: ...                                       # sequence나 molecular 영역에 AlphaGenome 값이 있을 때

# render.py
def render_card_md(card: Mapping) -> str: ...
def render_locus_report(locus_id: str, cards: Sequence[Mapping], t: RunTables) -> str: ...
def render_summary(t: RunTables, cards: Sequence[Mapping], manifest: Mapping) -> str: ...
```

Card JSON의 key(값을 가져온 file 이름을 영역마다 `source`에 적는다):

| Key | 내용 |
| --- | --- |
| `card_schema`, `variant_id`, `locus_id`, `mechanism_class`, `class_note`, `thresholds` | `class_note`는 고정 문장 "가설 분류이며 검증된 mechanism이 아님". `thresholds`는 적용한 기준값 셋 |
| `stat` | `z`, `neg_log10_p`, `trait_increasing_allele`, `log_bf`, `pip`, `pip_uniform`, `rank`, `rank_uniform`, `cs95_size`, `cs95_size_uniform`, `in_cs95`, `in_cs95_uniform` |
| `ledger` | `terms`(이름, annotation 값, nat, log10의 list. 순서는 log BF, `ANNOTATIONS`, locus normalizer, 합), `next_variant`(variant ID, log BF 차이, prior 항 차이, posterior 비) |
| `molecular` | Output type마다 `top_output` track의 `track_id`, `biosample`, `quantile`, `direction`(increase 또는 decrease, 형질을 높이는 allele 기준), `in_context`. `avi`. `fallback_outputs` |
| `sequence` | `motifs`(motif ID, TF, gain 또는 loss, 형질을 높이는 allele 기준의 방향, `source`), `tf_hits`, `tier2`(없으면 null) |
| `context` | `ccre_id`, `ccre_class`, mark별 quantile, `ctx_active`, `top_biosamples`, `compartment`, `groups`, `groups_resolved` |
| `genes` | `list`에 순위순의 gene(`gene_symbol`, `gene_id`, `link_source`, `score`, `distance_to_tss`, `in_context`) |
| `flags` | `card_flags`의 결과를 `list`에 넣는다. `text`는 표지 이름을 key로 하는 `FLAG_TEXT`의 문장 |
| `notice` | `needs_notice`면 `AG_OUTPUT_NOTICE`, 아니면 null |

규칙:

- 산출물 경로는 spec의 layout이다. `cards/<locus_id>/<safe_name>.json`과 `.md`, `reports/<locus_id>.md`, `reports/summary.md`다. 경로는 `pathlib`으로만 조립한다.
- `safe_name`(P4): `:`를 `_`로 바꾼다. REF와 ALT 길이의 합이 40을 넘으면 allele 자리에 `<REF 길이>_<ALT 길이>_<sha256(variant_id)의 앞 8자>`를 쓴다. 결과는 `[A-Za-z0-9_.-]`만 갖는다.
- `neg_log10_p`는 `-(log(2) + scipy.stats.norm.logsf(abs(z))) / log(10)`이다. p 자체는 저장하지 않는다(z가 크면 0으로 underflow된다). Markdown에는 `10^-x` 꼴로 쓴다.
- `trait_increasing_allele`: effect allele의 beta가 양수면 effect allele, 음수면 반대 allele이다. `ea_is_alt`가 null이거나 beta가 0이면 None이고, 그 card의 방향 field는 모두 null이며 `direction_ambiguous`가 붙는다.
- AlphaGenome score의 부호는 ALT에서 REF를 뺀 방향이다(Task 2에서 확인). 형질을 높이는 allele이 REF면 부호를 뒤집어 `direction`을 정한다. Motif의 gain과 loss도 같은 방식으로 뒤집는다.
- `ledger.next_variant`는 같은 locus에서 순위가 바로 다음인 variant다(1위가 아닌 card에서는 바로 위 순위). 후보가 하나뿐이면 null이다.
- Markdown은 JSON만으로 만든다. Template은 jinja2의 `StrictUndefined`로 읽고, 문장은 template의 고정 문장에 field 값을 끼운 것뿐이다. 첫 줄 다음에 class와 `class_note`를 적는다. Motif 문장에는 “Sequence상의 일치이며 결합의 증거는 아님”을 붙인다. 영역의 값이 없으면 "자료 없음"이라고 쓴다.
- `reports/<locus_id>.md`: 후보 variant 표(PIP, uniform PIP, ledger 항, mechanism class, 1위 gene), credible set 비교, locus 표지(`coverage_lowered` 포함). Card가 없는 후보의 class 칸은 비운다.
- `reports/summary.md`: locus 표, theta 표(mode, 값, 구간, 출처), 진단 요약, 표지별 card 수, 묶음과 enrichment 표, 실행 정보. Locus가 없으면 “locus 0개”라는 문장과 실행 정보만 쓴다.
- 고지: AlphaGenome 값이 들어간 card, locus 보고서, summary의 끝에 `AG_OUTPUT_NOTICE`를 붙인다. `backend: none` 실행의 산출물에는 붙이지 않는다.
- `epispectra report RUN_DIR`는 저장된 stage 출력에서 `m6`만 다시 실행한다. 다른 file은 바꾸지 않는다. `config.resolved.yaml`의 `cards` section을 쓴다. Exit code는 0, `RUN_DIR`에 필요한 file이 없으면 2다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
# tests/m6/test_cards.py
@pytest.mark.parametrize("vid, expected", [
    ("chr1:1000:A:G", "chr1_1000_A_G"),
    ("chr2:500:" + "A" * 20 + ":" + "C" * 20, "chr2_500_" + "A" * 20 + "_" + "C" * 20),          # 합 40은 그대로
])
def test_safe_name_plain(vid, expected):
    assert safe_name(vid) == expected


def test_safe_name_long_alleles():                                    # Review Focus 4
    a, b = "chr2:500:" + "A" * 40 + ":C", "chr2:500:" + "A" * 39 + "T:C"
    assert re.fullmatch(r"chr2_500_40_1_[0-9a-f]{8}", safe_name(a)) and safe_name(a) != safe_name(b)
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", safe_name(v)) and len(safe_name(v)) < 80 for v in (a, b))


def test_neg_log10_p_survives_large_z(tables):
    card = build_card(variant_with_z(tables, 40.0), tables)
    assert card["stat"]["neg_log10_p"] == pytest.approx(-(math.log(2) + norm.logsf(40.0)) / math.log(10)) and card["stat"]["neg_log10_p"] > 300


def test_trait_increasing_allele():
    f = trait_increasing_allele
    assert (f("G", "A", True, 0.1), f("G", "A", True, -0.1), f("G", "A", False, 0.1), f("G", "A", None, 0.1), f("G", "A", True, 0.0)) == ("A", "G", "G", None, None)


def test_direction_follows_trait_increasing_allele(tables):
    up = build_card(planted(tables, quantile=0.996, ea_is_alt=True, beta=0.1), tables)       # ALT가 형질을 높이고 ALT에서 증가
    dn = build_card(planted(tables, quantile=0.996, ea_is_alt=True, beta=-0.1), tables)      # REF가 형질을 높임
    assert up["molecular"]["accessibility"]["direction"] == "increase" and dn["molecular"]["accessibility"]["direction"] == "decrease"
    assert up["molecular"]["accessibility"]["quantile"] == dn["molecular"]["accessibility"]["quantile"] == pytest.approx(0.996)


def test_card_ledger_matches_posterior(tables):
    card = build_card(top_variant(tables), tables); terms = {t["name"]: t["nat"] for t in card["ledger"]["terms"]}
    assert abs(sum(v for k, v in terms.items() if k != "total") - terms["total"]) <= 1e-9
    assert math.exp(terms["total"]) == pytest.approx(card["stat"]["pip"], abs=1e-12)
    nxt = card["ledger"]["next_variant"]
    assert math.log(nxt["posterior_ratio"]) == pytest.approx(nxt["log_bf_diff"] + nxt["prior_diff"], abs=1e-9)   # spec test 4의 항등식


def test_card_has_sources_and_schema(tables):
    card = build_card(top_variant(tables), tables)
    assert card["card_schema"] == 1 and card["class_note"] and card["thresholds"] == {"strong": 0.99, "impact": 0.9, "active": 0.5}
    assert {k: card[k]["source"] for k in ("stat", "ledger", "molecular", "context", "genes")} == {
        "stat": ["m0_variants.parquet", "m5_posterior.parquet", "m5_loci.parquet"], "ledger": ["m5_posterior.parquet"],
        "molecular": ["m2_variant.parquet", "m2_tracks.parquet"], "context": ["m3_context.parquet"], "genes": ["m4_links.parquet"]}

# tests/m6/test_render.py
def test_markdown_is_deterministic_and_plain(tables):
    card = build_card(top_variant(tables), tables); md = render_card_md(card)
    assert md == render_card_md(json.loads(json.dumps(card)))
    lines = md.splitlines()
    assert lines[0] == f"# {card['variant_id']}, locus {card['locus_id']}" and "가설 분류이며 검증된 mechanism이 아님" in lines[2]
    assert [l for l in lines if l.startswith("## ")] == ["## 1. 통계 증거", "## 2. Evidence ledger", "## 3. 분자 효과", "## 4. Sequence 원인",
                                                       "## 5. 관측 context", "## 6. Target gene", "## 7. 신뢰도 표지"]
    assert not re.search(r"[\u2500-\u257f]|\+--|--\+", md)                 # 상자 그림 문자가 없다


def test_notice_follows_alphagenome_content(tables, tables_no_backend):    # A11
    with_ag = build_card(top_variant(tables), tables); without = build_card(top_variant(tables_no_backend), tables_no_backend)
    assert render_card_md(with_ag).rstrip().endswith(AG_OUTPUT_NOTICE.rstrip()) and with_ag["notice"] == AG_OUTPUT_NOTICE
    assert without["notice"] is None and AG_OUTPUT_NOTICE not in render_card_md(without)


def test_missing_field_fails_loudly(tables):
    card = build_card(top_variant(tables), tables); del card["stat"]["pip"]
    with pytest.raises(jinja2.UndefinedError):
        render_card_md(card)

# tests/integration/test_cards_run.py
def test_run_writes_cards_and_reports(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg)
    sel = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet"))
    js = sorted((rd / "cards").rglob("*.json"))
    assert len(js) == sel.height == len(list((rd / "cards").rglob("*.md")))
    assert {json.loads(p.read_text(encoding="utf-8"))["variant_id"] for p in js} == set(sel["variant_id"])
    assert all(p.stem == safe_name(json.loads(p.read_text(encoding="utf-8"))["variant_id"]) for p in js)
    loci = pl.read_parquet(rd / "m5_loci.parquet")["locus_id"].to_list()
    assert sorted(p.stem for p in (rd / "reports").glob("chr*.md")) == sorted(loci) and (rd / "reports" / "summary.md").exists()
    assert (rd / "reports" / "summary.md").read_text(encoding="utf-8").rstrip().endswith(AG_OUTPUT_NOTICE.rstrip())


def test_out_dir_with_space_and_hangul(fake_cfg, with_fake, tmp_path):     # Review Focus 4
    rd = run_pipeline(with_patch(fake_cfg, runtime={"out_dir": str(tmp_path / "결과 폴더" / "run 1")}))
    assert list((rd / "cards").rglob("*.json")) and ":" not in "".join(p.name for p in (rd / "cards").rglob("*"))


def test_long_indel_gets_a_card_file(fake_cfg_long_indel, with_fake):      # Review Focus 4. 합성 locus의 causal이 45 bp deletion
    rd = run_pipeline(fake_cfg_long_indel)
    hit = [p for p in (rd / "cards").rglob("*.json") if len(json.loads(p.read_text(encoding="utf-8"))["variant_id"]) > 50]
    assert len(hit) == 1 and re.fullmatch(r"chr1_\d+_46_1_[0-9a-f]{8}", hit[0].stem)


def test_zero_locus_summary(offline_cfg_null):                             # Review Focus 2
    rd = run_pipeline(offline_cfg_null)
    assert "locus 0개" in (rd / "reports" / "summary.md").read_text(encoding="utf-8") and not list((rd / "cards").rglob("*.json"))


def test_report_command_rebuilds_only_m6(fake_cfg, with_fake, cli):
    rd = run_pipeline(fake_cfg); before = {p: p.read_bytes() for p in rd.glob("*.parquet")}
    cards = {p: p.read_bytes() for p in (rd / "cards").rglob("*") if p.is_file()}
    shutil.rmtree(rd / "cards")
    assert cli(["report", str(rd)]).exit_code == 0
    assert {p: p.read_bytes() for p in (rd / "cards").rglob("*") if p.is_file()} == cards
    assert {p: p.read_bytes() for p in rd.glob("*.parquet")} == before
    assert cli(["report", str(rd / "missing")]).exit_code == 2

# tests/integration/test_perf.py
@pytest.mark.perf
def test_reference_size_run_without_network(perf_cfg, with_fake):          # 합성 locus 300개, 후보 60,000개
    rd = run_pipeline(perf_cfg); m = json.loads((rd / "manifest.json").read_text())
    assert m["n_loci"] == 300 and 55_000 <= m["backend"]["lookups"] <= 60_000
    assert sum(s["seconds"] for s in m["stages"].values()) <= 1800 and max(s["max_rss_mb"] for s in m["stages"].values()) <= 8192
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m6 tests/integration/test_cards_run.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Jinja2의 `Environment`, `PackageLoader`, `StrictUndefined` 사용법은 Context7로 확인한다. Template은 package data로 넣고 `pyproject.toml`의 build 설정에 포함한다. File은 모두 `encoding="utf-8"`, `newline="\n"`으로 쓴다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Performance test를 돌린다.** Run: `uv run pytest -m perf tests/integration/test_perf.py -q`. Expected: PASS. 시간과 memory를 `design/v2/measurements/perf.md`에 적는다. Fixture `perf_cfg`는 chromosome 8개(각 20 Mb)의 합성 genome에 lead 300개를 520 kb 간격으로 두고, locus마다 z가 거의 같은 variant 250개를 넣어 후보의 합이 조회 상한에 걸리게 한다. 기준(30분, 8 GB)은 개발 환경용 잠정값이고, 사용자 desktop의 실측은 Task 35에서 한다.
- [ ] **Step 6: Commit하고 push해서 Windows CI의 통과를 확인한다.**

**Gate 6:** `FakeBackend`로 M0부터 M6까지가 Windows와 Linux에서 통과한다. 합성 실행의 card를 사람이 읽고 형식을 확인했다(사용자에게 card 3장과 summary를 보여 준다).

## Phase 7: 검증(M7), 선택 경로, release

M7은 `dev` extra다. 일반 사용자의 실행 경로에 들어가지 않는다. 검증용 chromosome은 chr8과 chr22를 뺀 짝수 상염색체다. chr8과 chr22의 수치는 `--holdout`을 줄 때만 계산한다.

### Task 31: M7 틀, metric, V2 simulation `[dev]`, `[build]`

**Files:**

- Create: `src/epispectra/validate/__init__.py`, `src/epispectra/validate/metrics.py`, `src/epispectra/validate/sim.py`, `src/epispectra/validate/report.py`, `scripts/v2/make_sim_windows.py`
- Modify: `src/epispectra/cli.py`(`validate`)
- Test: `tests/validate/test_metrics.py`, `tests/validate/test_sim.py`, `tests/validate/test_holdout_guard.py`

**Interfaces:**

- Consumes: `approx_variance`, `log_abf`(Task 5), `prior_score`, `log_posterior`(Task 6), `Theta`, `ANNOTATIONS`(Task 7), `VAL_CHROMS`, `HOLDOUT_CHROMS`(Task 21), `sklearn.metrics.average_precision_score`.
- Produces:

```python
# metrics.py
PIP_BINS: tuple[float, ...] = (0.0, 0.01, 0.1, 0.5, 0.9, 1.0)          # 구간은 [a, b). 마지막만 [0.9, 1.0]. 표의 bin은 "[0.0, 0.01)" ~ "[0.9, 1.0]" 꼴의 문자열
def weighted_auprc_by_chrom(df: pl.DataFrame, score: str, label: str = "label") -> float: ...
#   chromosome마다 average_precision_score를 구해 positive 수로 가중 평균한다. Positive나 negative가 없는 chromosome은 뺀다
def cluster_bootstrap(df: pl.DataFrame, stat: Callable[[pl.DataFrame], float], cluster: str,
                      n_boot: int = 2000, seed: int = 20270101) -> tuple[float, float, float]: ...     # (점추정, 2.5%, 97.5%)
def binom_interval(n: int, p: float, level: float = 0.998) -> tuple[float, float]: ...
def calibration_table(pip: NDArray, causal: NDArray[np.bool_], level: float = 0.998) -> pl.DataFrame: ...
#   bin, n, mean_pip, frac_causal, lo, hi, within

# sim.py
@dataclass(frozen=True)
class Window:
    id: str
    x: NDArray[np.float64]                 # (reference 표본 수, m). 열마다 평균 0, 분산 1
    maf: NDArray[np.float64]
def load_windows(npz_dir: Path) -> list[Window]: ...
def synthetic_annotations(m: int, rng: np.random.Generator) -> NDArray[np.float64]: ...      # (m, 5), ANNOTATIONS 순서
def simulate_z(x: NDArray, b: NDArray, n_gwas: int, rng: np.random.Generator) -> NDArray[np.float64]: ...
def run_condition(cond: Literal["S1", "S2", "S3"], windows: Sequence[Window], reps: int, n_gwas: int, theta: Theta, w: float,
                  seed: int, bg_h2: float = 1e-4, n_causal_probs: tuple[float, ...] = (0.5, 0.3, 0.2)) -> pl.DataFrame: ...
#   condition, window, rep, variant, causal, z, pip_uniform, pip_prior
def choose_n(windows: Sequence[Window], theta: Theta, w: float, seed: int,
             grid: tuple[int, ...] = (50_000, 100_000, 200_000, 500_000, 1_000_000), min_top: int = 200) -> int: ...

# report.py
def record_holdout_use(log_path: Path, which: str, theta_sha256: str, reason: str | None) -> int: ...     # 이번이 몇 번째 사용인지
def write_validation_report(out_dir: Path, sections: Mapping[str, pl.DataFrame], acceptance: Mapping[str, dict]) -> Path: ...
```

CLI: `epispectra validate --which v1,v2,v3,v4,v5,v6 --spec FILE --out DIR [--holdout] [--reason TEXT]`. `FILE`은 검증 입력의 경로를 적은 YAML이다(`design/v2/validation/validate.yaml`). `dev` extra가 없으면 exit code 2다. 결과는 `validation_report.md`와 항목별 TSV다.

규칙:

- `simulate_z`: z = sqrt(N) × R b + xᵀu ÷ sqrt(n\_ref)다. R = xᵀx ÷ n\_ref, u는 표준정규 vector다. 그러면 잡음의 공분산이 R과 같다.
- `run_condition`: causal의 allele당 효과는 N(0, w)에서 뽑고(spec: 분석과 같은 W), 표준화 효과는 b = beta × sqrt(2 f (1 − f))다. 분석은 실제 실행과 같은 함수로 한다. V는 `approx_variance(n_gwas, maf, "quantitative")`, BF는 `log_abf`, prior는 `synthetic_annotations`와 `theta`의 `prior_score`다. 후보 선정 없이 window 전체에서 posterior를 구한다(`scope: all`).
- S1은 causal 하나를 prior 확률로, S2는 균등하게 뽑는다. S3은 causal 수를 `n_causal_probs`(1, 2, 3개)로 정해 prior 확률로 비복원 추출하고, 모든 variant에 분산 `bg_h2 ÷ m`의 표준화 효과를 더한다(P13, P20).
- `synthetic_annotations`: `ctx_active`는 확률 0.2로 Uniform(0.5, 1), 아니면 0. `e2g_linked`는 Bernoulli(0.1). `coding_splice`는 Bernoulli(0.01). `ag_impact`는 확률 0.05로 Uniform(0, 1), 아니면 0. `ag_x_ctx`는 곱이다. AlphaGenome 값이 아니라 난수다.
- `choose_n`은 S1에서 PIP 0.9 이상인 variant가 `min_top`개를 넘는 가장 작은 N을 고른다(P13). 고른 N과 구간별 개수를 보고서에 적는다.
- A5는 S1의 모든 simulation locus에서 `calibration_table`의 `within`이 5개 구간 모두 true인지로 판정한다. 유의한 locus만 쓴 표는 참고로 함께 낸다. A6은 S3에서 PIP 0.9 이상인 variant의 causal 비율 차이(prior − uniform)를 locus 단위 `cluster_bootstrap`으로 구해 하한이 −0.05보다 큰지로 판정한다. S2는 판정 없이 보고한다.
- `--holdout` 없이는 chr8과 chr22의 자료를 읽지 않는다. `--holdout`을 주면 `record_holdout_use`가 `design/v2/measurements/holdout_log.tsv`에 날짜, 항목, `theta_frozen.json`의 SHA-256을 적는다. 두 번째부터는 `--reason`이 없으면 exit code 2다(A12).
- 보고서 첫머리에 git commit, `theta_frozen.json`과 `ag_transform.json`의 SHA-256, Task 22가 `decisions.md`에 적은 값과 같은지를 적는다. 다르면 보고서에 "사전 고정 위반"이라고 적고 exit code 1로 끝낸다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
# tests/validate/test_metrics.py
def test_weighted_auprc_by_chrom():
    df = frame(chrom=["chr2"] * 4 + ["chr4"] * 2 + ["chr6"] * 2, label=[1, 0, 1, 0, 1, 0, 0, 0], s=[0.9, 0.8, 0.7, 0.1, 0.2, 0.9, 0.3, 0.4])
    assert weighted_auprc_by_chrom(df, "s") == pytest.approx((2 * 5 / 6 + 1 * 1 / 2) / 3)      # chr2 5/6, chr4 1/2, chr6은 positive가 없어 빠진다


def test_binom_interval_and_bins():
    lo, hi = binom_interval(1000, 0.5)
    assert (lo, hi) == (binom.ppf(0.001, 1000, 0.5) / 1000, binom.ppf(0.999, 1000, 0.5) / 1000) and lo < 0.5 < hi
    t = calibration_table(np.array([0.005, 0.01, 0.0999, 0.1, 0.5, 0.9, 1.0]), np.array([0, 0, 0, 1, 1, 1, 1], bool))
    assert t["n"].to_list() == [1, 2, 1, 1, 2] and t["frac_causal"].to_list() == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_cluster_bootstrap_is_paired_and_deterministic():
    df = frame(g=[0, 0, 1, 1, 2, 2], a=[1.0, 2, 3, 4, 5, 6], b=[1.0, 2, 3, 4, 5, 6])
    diff = lambda d: d["a"].mean() - d["b"].mean()
    assert cluster_bootstrap(df, diff, "g", n_boot=200) == (0.0, 0.0, 0.0)
    mean_a = lambda d: d["a"].mean()
    assert cluster_bootstrap(df, mean_a, "g", n_boot=200, seed=1) == cluster_bootstrap(df, mean_a, "g", n_boot=200, seed=1)

# tests/validate/test_sim.py
def test_noise_covariance_and_mean():
    x = standardized_genotypes(n=400, m=30, seed=0); r = x.T @ x / 400
    b = np.zeros(30); b[7] = 0.02
    z0 = np.stack([simulate_z(x, np.zeros(30), 100_000, np.random.default_rng(i)) for i in range(4000)])
    z1 = np.stack([simulate_z(x, b, 100_000, np.random.default_rng(i)) for i in range(4000)])
    assert np.abs(np.cov(z0.T) - r).max() < 0.12 and np.allclose(z1.mean(0), math.sqrt(100_000) * r @ b, atol=0.08)


def test_s1_is_calibrated_and_shuffled_labels_are_not():
    res = run_condition("S1", synthetic_windows(40, n=500, m=60, seed=1), reps=25, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=1)
    assert res["pip_prior"].sum() == pytest.approx(1000, abs=1e-6) and res["causal"].sum() == 1000
    assert calibration_table(res["pip_prior"].to_numpy(), res["causal"].to_numpy(), level=0.9999)["within"].all()
    shuffled = np.random.default_rng(0).permutation(res["causal"].to_numpy())
    assert not calibration_table(res["pip_prior"].to_numpy(), shuffled, level=0.9999)["within"].all()


def test_s2_uniform_analysis_is_calibrated():
    res = run_condition("S2", synthetic_windows(40, n=500, m=60, seed=2), reps=25, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=2)
    assert calibration_table(res["pip_uniform"].to_numpy(), res["causal"].to_numpy(), level=0.9999)["within"].all()


def test_s3_has_one_to_three_causals_per_locus():
    res = run_condition("S3", synthetic_windows(10, n=300, m=40, seed=3), reps=20, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=3)
    k = res.group_by("window", "rep").agg(pl.col("causal").sum())["causal"]
    assert set(k.unique()) <= {1, 2, 3} and k.n_unique() >= 2

# tests/validate/test_holdout_guard.py
def test_second_holdout_use_needs_a_reason(tmp_path):
    log = tmp_path / "holdout_log.tsv"
    assert record_holdout_use(log, "v1", "ab" * 32, None) == 1
    with pytest.raises(ValueError, match="reason"):
        record_holdout_use(log, "v1", "ab" * 32, None)
    assert record_holdout_use(log, "v1", "ab" * 32, "annotation 집합 수정 뒤 재계산") == 2 and len(log.read_text().splitlines()) == 3
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/validate -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** Test의 calibration 수준 0.9999는 우연한 실패를 막기 위한 것이다. Seed를 바꿔서 통과시키지 않는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: Build host에서 simulation window를 만든다.** `scripts/v2/make_sim_windows.py`는 1000 Genomes high-coverage EAS의 VCF(Task 3의 8번 답)에서 `bcftools`로 window 400개(P13)의 유전형을 뽑아 `windows/<id>.npz`(`g` int8, `pos`, `ref`, `alt`, `maf`)로 쓴다. Window는 seed 20270101로 고르고 목록을 `design/v2/validation/sim_windows.tsv`에 commit한다. 유전형 file은 commit하지 않는다.
- [ ] **Step 6: V2를 실행한다.** Run: `uv run --extra dev epispectra validate --which v2 --spec design/v2/validation/validate.yaml --out design/v2/validation/out`. Expected: 조건 셋의 calibration 표, 고른 N, A5와 A6의 판정이 `validation_report.md`에 있다. A5가 실패하면 구현 오류이므로(spec) Task 5 \~ 6의 test부터 다시 본다.
- [ ] **Step 7: Commit한다.**

### Task 32: V1(TraitGym)과 V6(marginal likelihood) `[dev]`, `[desktop]`

**Files:**

- Create: `src/epispectra/validate/traitgym.py`, `src/epispectra/validate/mloglik.py`
- Test: `tests/validate/test_traitgym.py`, `tests/validate/test_mloglik.py`

**Interfaces:**

- Consumes: Task 31의 metric, `annotate_context`(Task 14), `annotate_links`(Task 15), `run_lookup`, `track_in_context`(Task 24), `AgTransform`(Task 23), `assemble_annotations`(Task 16, 24), `prior_score`(Task 6), `mean_log_marginal`, `LocusBatch`(Task 9), `Bundle.theta_frozen`.
- Produces:

```python
# traitgym.py
def load_traitgym(path: Path) -> pl.DataFrame: ...                  # variant_id, chrom, pos, ref, alt, label, match_group
def score_traitgym(variants: pl.DataFrame, bundle: Bundle, backend: SequenceBackend, cache: LookupCache,
                   theta: Theta, transform: AgTransform) -> pl.DataFrame: ...
#   + prior_score(annotation 5개), local_score(local 3개만), ag_raw(ag_impact의 원점수), annotation column, backend_missing
def v1_table(scored: pl.DataFrame, chroms: Collection[str], n_boot: int = 2000, seed: int = 20270101) -> pl.DataFrame: ...
#   row: prior_score, ag_raw, local_score, 각 annotation, 그리고 diff(prior_score − ag_raw).  column: name, auprc, ci_low, ci_high, n_pos, n_total

# mloglik.py
def batches_from_run(run_dir: Path) -> tuple[LocusBatch, LocusBatch, list[str]]: ...     # 후보 batch(ANNOTATIONS), window batch(LOCAL), locus별 chromosome
def v6_table(cand: LocusBatch, window: LocusBatch, chroms: Sequence[str], theta_fixed: Theta, theta_eb: Theta | None = None,
             n_boot: int = 2000, seed: int = 20270101) -> pl.DataFrame: ...
#   comparison(fixed_vs_uniform, local_vs_uniform_window, eb_vs_uniform_holdout), mean_diff, ci_low, ci_high, n_loci
```

규칙:

- V1의 묶음은 `all`이다(spec). Annotation은 실제 실행과 같은 함수로 만든다. Matched set 안에 locus 구분이 없으므로 점수가 없는 variant의 `ag_impact`는 0으로 두고 그 수를 보고한다. `ag_raw`가 없는 variant는 AlphaGenome 단독 점수에서 가장 낮은 값으로 둔다.
- V1에는 GWAS likelihood를 쓰지 않는다(spec: positive가 fine-mapping PIP로 정의되어 순환이 된다).
- A4: `chroms`가 `VAL_CHROMS`일 때 diff 행의 `ci_low`가 −0.02보다 크다. Bootstrap은 `match_group` 단위이고, 두 점수를 같은 재표본에서 계산한다. 무작위 기준 0.1을 표에 함께 적는다.
- 조회는 variant 11,400개 안팎이다(초당 1.5개면 약 2시간). 사용자의 key로 desktop에서 하고 cache를 쓴다. 조회한 점수는 cache에만 두고 repo와 보고서에는 집계값만 쓴다.
- V6: `fixed_vs_uniform`은 모든 locus의 후보 집합 위에서 `mean_log_marginal(theta_fixed) − mean_log_marginal(0)`이다. `local_vs_uniform_window`는 window 전체에서 local 가중치만 쓴 값이다. `eb_vs_uniform_holdout`은 실행이 `eb`였을 때 chr8과 chr22의 locus만으로 낸다. 구간은 locus bootstrap이다.
- A7: reference workload 실행에서 `fixed_vs_uniform`의 `ci_low`가 0 이상이다. 실패해도 가중치를 고치지 않는다(spec). 보고서에 적고 사용자와 release 여부를 다시 정한다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_v1_table_on_synthetic_sets():
    s = synthetic_matched_sets(n_pos=200, controls=9, chroms=["chr2", "chr4", "chr8"], informative="prior_score", seed=0)
    t = {r["name"]: r for r in v1_table(s, {"chr2", "chr4"}, n_boot=200).iter_rows(named=True)}
    assert t["prior_score"]["auprc"] > 0.5 and abs(t["ag_raw"]["auprc"] - 0.1) < 0.05          # ag_raw는 난수로 만들었다
    assert t["diff"]["ci_low"] > 0 and t["prior_score"]["n_total"] == 10 * t["prior_score"]["n_pos"]
    assert t["prior_score"]["n_pos"] == s.filter(pl.col("chrom").is_in(["chr2", "chr4"]) & (pl.col("label") == 1)).height


def test_identical_scores_give_zero_diff():
    s = synthetic_matched_sets(50, 9, ["chr2"], informative="prior_score", seed=1).with_columns(ag_raw=pl.col("prior_score"))
    d = v1_table(s, {"chr2"}, n_boot=100).filter(pl.col("name") == "diff").row(0, named=True)
    assert (d["auprc"], d["ci_low"], d["ci_high"]) == (0.0, 0.0, 0.0)


def test_score_traitgym_uses_pipeline_annotations(mini, genome, tmp_path):
    v = traitgym_like(mini)                                            # mini bundle의 spot에 놓은 variant 8개
    out = score_traitgym(v, Bundle(mini.root), FakeBackend(), new_cache(tmp_path), prespecified_theta(), T_AVI)
    row = out.filter(pl.col("pos") == mini.spots["active_enhancer"][1]).row(0, named=True)
    assert row["ctx_active"] >= 0.5 and row["prior_score"] == pytest.approx(sum(PRESPECIFIED[k] * row[k] for k in ANNOTATIONS))
    assert row["local_score"] == pytest.approx(sum(PRESPECIFIED[k] * row[k] for k in LOCAL))


def test_v6_signs_and_zero():
    batch, _ = concat_batches([simulate_batch(300, 50, {"ctx_active": 1.0}, seed=0)]); chroms = ["chr1"] * 300
    informative = Theta({**dict.fromkeys(ANNOTATIONS, 0.0), "ctx_active": 1.0}, source={}, version="t")
    t = v6_table(batch, batch, chroms, informative, n_boot=200)
    row = t.filter(pl.col("comparison") == "fixed_vs_uniform").row(0, named=True)
    assert row["mean_diff"] > 0 and row["ci_low"] > 0 and row["n_loci"] == 300
    zero = v6_table(batch, batch, chroms, uniform_theta(), n_boot=50).filter(pl.col("comparison") == "fixed_vs_uniform").row(0, named=True)
    assert (zero["mean_diff"], zero["ci_low"], zero["ci_high"]) == (0.0, 0.0, 0.0)
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/validate/test_traitgym.py tests/validate/test_mloglik.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** TraitGym file의 column 이름은 Task 4의 `validation_datasets.md`에 적은 것을 쓴다(미확인). `load_traitgym`이 위의 column 이름으로 바꾼다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: 사용자의 desktop에서 V1을 실행한다.** Run: `uv run --extra dev epispectra validate --which v1 --spec design/v2/validation/validate.yaml --out design/v2/validation/out`. Expected: 검증용 chromosome의 표와 A4 판정. A4가 실패하면 release하지 않고(spec) 사용자에게 알린다.
- [ ] **Step 6: Commit한다.** V6의 실제 실행은 reference workload가 끝난 뒤 Task 35에서 한다.

### Task 33: V3(재현), V4(MPRA), V5(양성 대조) `[dev]`, `[desktop]`

**Files:**

- Create: `src/epispectra/validate/replication.py`, `src/epispectra/validate/mpra.py`, `src/epispectra/validate/controls.py`, `design/v2/validation/v5/*.yaml`(locus별 config 4개), `design/v2/validation/v5_expected.yaml`
- Test: `tests/validate/test_replication.py`, `tests/validate/test_mpra.py`, `tests/validate/test_controls.py`

**Interfaces:**

- Consumes: 실행 산출물(`m0_variants`, `m1_loci`, `m5_posterior`, `m5_loci`, `cards/`), Task 31의 metric, `loci.restrict_to`(P10), Task 4의 `validation_datasets.md`.
- Produces:

```python
# replication.py
def replication_failures(disc_run: Path, rep_run: Path, chroms: Collection[str], pip_min: float = 0.9) -> pl.DataFrame: ...
#   variant_id, locus_id(discovery), method("prior" | "uniform"), failed
def failure_rate_diff(fails: pl.DataFrame, n_boot: int = 2000, seed: int = 20270101) -> dict: ...
#   rate_prior, rate_uniform, n_prior, n_uniform, diff, ci_low, ci_high

# mpra.py
def load_mpra(path: Path) -> pl.DataFrame: ...                                    # variant_id, emvar(bool), cell_type
def mpra_table(posteriors: pl.DataFrame, mpra: pl.DataFrame, min_n: int = 20) -> pl.DataFrame: ...
#   method, bin, n_tested, n_emvar, frac, sufficient
def mpra_enrichment(posteriors: pl.DataFrame, mpra: pl.DataFrame, hi: float = 0.5, lo: float = 0.01,
                    n_boot: int = 2000, seed: int = 20270101) -> pl.DataFrame: ...   # method, enrichment, ci_low, ci_high

# controls.py
def control_row(run_dir: Path, expected: Mapping) -> dict: ...
#   name, variant_id, found, rank, pip, mechanism_class, groups, top_biosamples, top_genes, class_ok, context_ok, gene_ok
def controls_report(rows: Sequence[Mapping]) -> str: ...
```

규칙:

- V3, 대상: discovery 실행에서 PIP가 `pip_min` 이상인 variant 가운데 (1) replication 실행의 `m0_variants`에 있고 (2) replication에서 `kept`인 locus의 구간 안에 있으며 (3) `chroms` 안에 있는 것이다. (1)이나 (2)를 못 채운 variant는 분모에서 빼고 수를 따로 보고한다.
- V3, 실패: 그 variant가 replication의 95% credible set에 없다. `prior`는 `pip`와 `in_cs95`로, `uniform`은 `alpha_uniform`과 `in_cs95_uniform`으로 두 cohort 모두에서 판정한다. 두 방향(A에서 B, B에서 A)을 합친다. `validate` command가 `replication_failures`를 방향마다 한 번씩 부르고 결과를 이어 붙인다.
- A8: `failure_rate_diff`의 `ci_high`가 0.05보다 작다(차이는 prior − uniform, 구간은 discovery locus 단위 bootstrap). `pip_min` 0.5의 결과도 참고로 낸다(P20).
- V3 보고서에 고정 문장을 넣는다. "두 cohort에 같은 prior가 들어가므로 prior를 쓴 쪽의 일치 가운데 일부는 prior의 공유에서 온다. 이 항목은 prior가 재현성을 해치지 않는지만 본다."
- V3의 두 실행은 실제 bundle과 Atlas로 한다(사용자의 desktop, cohort마다 reference workload 하나의 시간). Panel에 든 형질이면 `VAL_CHROMS`의 locus만 쓴다.
- V4: `posteriors`는 V3과 reference workload 실행의 `m5_posterior`를 이어 붙인 것이다. MPRA에서 시험된 variant만 센다. `PIP_BINS`의 구간마다 확인 비율을 `prior`(`pip`)와 `uniform`(`alpha_uniform`)으로 낸다. 시험된 variant가 `min_n`개 미만인 구간은 `sufficient`가 false다. Enrichment는 PIP가 `hi` 이상인 구간의 확인 비율 ÷ `lo` 미만인 구간의 확인 비율이다. 판정 기준이 없는 보고 항목이다. MPRA의 세포 유형이 형질의 묶음과 다를 수 있다는 문장을 보고서에 넣는다.
- V5: locus 4개마다 `loci.restrict_to` config로 실행한다. `v5_expected.yaml`은 locus마다 `variant_id`, 맞다고 볼 `classes`, `groups`, `genes`와 출처 DOI를 갖는다. 값은 Task 4가 출처와 함께 정리한 것에서 옮기고 실행 전에 commit한다.
- `control_row`: `class_ok`는 card의 class가 `classes`에 있음, `context_ok`는 실행의 묶음이나 `top_biosamples`의 묶음이 `groups`와 겹침, `gene_ok`는 card의 gene 상위 3개에 `genes` 가운데 하나가 있음이다. 그 variant의 card가 없으면 `found`가 false이고 셋 다 false다.
- A9는 사람이 판정한다. `controls_report`가 기대값과 card 내용을 나란히 놓은 표를 만들고, 사용자가 locus마다 일치 여부를 확인한다. 기계 판정(`class_ok`, `context_ok`, `gene_ok`)은 참고다.

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_replication_failures_and_rates(tmp_path):
    disc, rep = fake_run(tmp_path / "a", DISC), fake_run(tmp_path / "b", REP)
    # DISC: L1의 v1(pip 0.95, alpha_uniform 0.95), L2의 v2(0.92, 0.40), L3의 v3(0.97, 0.91), L4의 v4(0.93, 0.93, chr8)
    # REP : v1은 in_cs95와 in_cs95_uniform 모두 true. v2는 둘 다 false. v3은 m0_variants에 없음. v4는 true
    f = replication_failures(disc, rep, chroms={"chr2", "chr4"})
    assert sorted(f.filter(pl.col("method") == "prior").select("variant_id", "failed").rows()) == [("v1", False), ("v2", True)]
    assert f.filter(pl.col("method") == "uniform").select("variant_id", "failed").rows() == [("v1", False)]
    d = failure_rate_diff(f, n_boot=100)
    assert (d["rate_prior"], d["rate_uniform"], d["diff"], d["n_prior"], d["n_uniform"]) == (0.5, 0.0, 0.5, 2, 1)


def test_mpra_table_and_enrichment():
    post = frame(variant_id=[f"v{i}" for i in range(8)], locus_id=["L1"] * 4 + ["L2"] * 4,
                 pip=[0.95, 0.6, 0.005, 0.001, 0.7, 0.002, 0.003, 0.2], alpha_uniform=[0.3] * 8)
    mpra = frame(variant_id=[f"v{i}" for i in range(8)], emvar=[True, True, False, False, False, True, False, False], cell_type=["K562"] * 8)
    t = mpra_table(post, mpra, min_n=2).filter(pl.col("method") == "prior")
    assert t.filter(pl.col("bin") == "[0.5, 0.9)").select("n_tested", "n_emvar").row(0) == (2, 1)
    assert not mpra_table(post, mpra, min_n=20)["sufficient"].any()
    e = mpra_enrichment(post, mpra, n_boot=50).filter(pl.col("method") == "prior").row(0, named=True)
    assert e["enrichment"] == pytest.approx((2 / 3) / (1 / 4))          # PIP 0.5 이상 3개 중 2개, 0.01 미만 4개 중 1개


def test_control_row(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg); top = top_card(rd)
    ok = control_row(rd, {"name": "x", "variant_id": top["variant_id"], "classes": [top["mechanism_class"]], "groups": ["b_cell"],
                          "genes": [top["genes"]["list"][0]["gene_symbol"]]})
    assert (ok["found"], ok["class_ok"], ok["context_ok"], ok["gene_ok"], ok["rank"]) == (True, True, True, True, 1)
    miss = control_row(rd, {"name": "y", "variant_id": "chr1:1:A:G", "classes": [], "groups": [], "genes": []})
    assert (miss["found"], miss["class_ok"], miss["gene_ok"]) == (False, False, False)
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/validate/test_replication.py tests/validate/test_mpra.py tests/validate/test_controls.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.**
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS.
- [ ] **Step 5: 사용자의 desktop에서 V5의 locus 4개를 실행한다.** Run: locus마다 `uv run epispectra run design/v2/validation/v5/<이름>.yaml`. 한 locus는 조회가 1,000건 이하다. Expected: 4개 실행이 끝나고 `controls_report`가 만들어진다. 사용자에게 표를 보이고 A9의 판정을 받는다.
- [ ] **Step 6: V3의 두 cohort를 실행하고 V3, V4를 계산한다.** Run: cohort마다 `uv run epispectra run <config>` 다음에 `uv run --extra dev epispectra validate --which v3,v4 --spec design/v2/validation/validate.yaml --out design/v2/validation/out`. Expected: A8 판정과 V4 표.
- [ ] **Step 7: Commit한다.**

### Task 34: 선택 경로 susie\_rss `[dev]`

Core acceptance에 들어가지 않는다(spec). Linux와 WSL2에서만 지원한다. Task 35를 막지 않는다.

**Files:**

- Create: `src/epispectra/m1/susie_path.py`
- Modify: `src/epispectra/susie/bridge.py`(v1의 bridge), `src/epispectra/m1/finemap.py`, `src/epispectra/m5/integrate.py`, `src/epispectra/schemas.py`(`M5_EFFECTS`)
- Test: `tests/m1/test_susie_path.py`, `tests/m1/test_susie_r.py`(marker `susie`, R과 susieR이 있을 때만)

**Interfaces:**

- Consumes: `FinemapConfig.ld_dir`(Task 10), `log_posterior`, `credible_set`(Task 6), `m0_variants`의 `ea_is_alt`, v1 bridge(`git show v1-final:src/epispectra/finemap/`로 읽는다).
- Produces:

```python
# susie/bridge.py
@dataclass(frozen=True)
class SusieFit:
    lbf: NDArray[np.float64]            # (L, m). effect별 variant의 log BF
    alpha: NDArray[np.float64]          # (L, m). susieR이 낸 값
    prior_var: NDArray[np.float64]      # (L,)
    converged: bool
    ld_z_lambda: float | None           # LD와 z의 불일치 진단값
def susie_rss(z: NDArray, r: NDArray, n: int, prior_weights: NDArray, n_effects: int = 10) -> SusieFit: ...

# m1/susie_path.py
class LdCoverageError(ValueError): ...
def load_ld(ld_dir: Path, locus_id: str) -> tuple[list[str], NDArray[np.float32]]: ...       # <ld_dir>/<locus_id>.npz: variant_id, r
def align_to_ld(variants: pl.DataFrame, ld_ids: Sequence[str], r: NDArray, lead_variant: str,
                max_drop_frac: float = 0.1) -> tuple[pl.DataFrame, NDArray, dict[str, int]]: ...
#   (LD 순서로 맞춘 variant와 z_alt, 부분 행렬, 제외 수: no_ld, no_direction)
def effect_ledger(lbf: NDArray, s: NDArray) -> tuple[NDArray, NDArray]: ...                   # (log_alpha (L, m), log_z (L,))
def pip_from_alpha(alpha: NDArray, keep: NDArray[np.bool_]) -> NDArray: ...                   # 1 − prod_e (1 − alpha_ej), keep인 effect만
def effect_credible_sets(alpha: NDArray, r: NDArray, level: float = 0.95, min_abs_corr: float = 0.5) -> list[dict]: ...
#   effect, members(index), purity, kept
```

규칙(P17):

- LD file은 사용자가 만든다. `r`은 ALT allele 수 기준의 부호 있는 상관이고 `variant_id`는 같은 순서의 ID다. `run --dry-run`이 locus ID와 구간을 출력하므로 그것으로 file을 만든다. 형식은 README에 적는다.
- `align_to_ld`: z를 ALT 기준으로 바꾼다(`ea_is_alt`가 false면 부호를 뒤집는다). LD에 없는 variant와 `ea_is_alt`가 null인 variant는 빼고 센다. Lead가 빠지거나 window variant의 10%를 넘게 빠지면 `LdCoverageError`다. 그 locus는 ABF 경로로 계산하고 `ld_missing` 표지를 붙인다.
- Locus마다 SuSiE를 두 번 돌린다. 1회는 local prior만으로 window 전체에서 돌리고, effect마다 alpha 누적 0.999까지의 variant를 모은 합집합을 후보로 한다(locus당 상한은 그대로). 후보를 조회한 뒤 2회는 window 전체에서 돌리되, 후보가 아닌 variant의 lookup 항은 0이다.
- `effect_ledger`: log\_z\_e = logsumexp\_j(lbf\_ej + s\_j), log\_alpha\_ej = lbf\_ej + s\_j − log\_z\_e다. Python이 다시 계산한 alpha와 susieR의 alpha가 1e-6 넘게 다르면 오류다.
- `keep`은 `prior_var`가 1e-9보다 큰 effect다. `pip_from_alpha`와 credible set은 그 effect만 쓴다. Purity가 `min_abs_corr` 미만인 credible set은 `kept`가 false다.
- 출력: `m5_effects.parquet`(`M5_EFFECTS`: `locus_id`, `effect`, `variant_id`, `lbf`, `log_z`, `log_alpha`, `alpha`, `in_cs`, `cs_purity`). `m5_posterior`의 ledger column에는 그 variant의 alpha가 가장 큰 effect의 값을 쓰고 `effect` column을 더한다. `pip`는 `pip_from_alpha`의 값이다. `m5_loci`에 `ld_z_lambda`와 2회 실행에서 후보 밖에 남은 alpha의 effect별 최댓값을 더하고, 그 값이 0.05를 넘으면 `coverage_low`다.
- 이 경로의 locus에는 `single_signal_assumed`를 붙이지 않는다.
- susieR의 인자와 반환값 이름(`prior_weights`, `lbf_variable`, `alpha`, `V`, 불일치 진단 함수)은 susieR 문서로 확인한다(미확인).

* [ ] **Step 1: 실패하는 test를 쓴다**

```python
def test_effect_ledger_identity():
    rng = np.random.default_rng(0); lbf, s = rng.normal(size=(3, 50)) * 5, rng.normal(size=50)
    la, lz = effect_ledger(lbf, s)
    assert np.abs(np.exp(la).sum(1) - 1).max() <= 1e-9 and np.abs(la - (lbf + s - lz[:, None])).max() <= 1e-9
    assert np.allclose(effect_ledger(lbf, s + 3.0)[0], la, atol=1e-9)


def test_single_effect_matches_abf_path():
    z, v, w = np.array([6.0, 5.5, 1.0]), np.full(3, 4e-4), 0.04; s = np.array([0.0, 1.0, 0.0])
    la, _ = effect_ledger(log_abf(z, v, w)[None, :], s)
    assert np.allclose(la[0], log_posterior(log_abf(z, v, w), s)[0], atol=1e-12)


def test_pip_from_alpha():
    a = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert pip_from_alpha(a, np.array([True, True])).tolist() == pytest.approx([0.92, 0.82])
    assert pip_from_alpha(a, np.array([True, False])).tolist() == pytest.approx([0.9, 0.1])


def test_credible_set_purity():
    r = np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]])
    cs = effect_credible_sets(np.array([[0.5, 0.46, 0.04], [0.5, 0.05, 0.45]]), r)
    assert (cs[0]["members"], cs[0]["purity"], cs[0]["kept"]) == ([0, 1], pytest.approx(0.9), True)
    assert (cs[1]["members"], cs[1]["purity"], cs[1]["kept"]) == ([0, 2], pytest.approx(0.1), False)


def test_align_flips_sign_and_counts_drops():
    v = frame(variant_id=["a", "b", "c", "d"], z=[5.0, 4.0, 3.0, 2.0], ea_is_alt=[True, False, None, True])
    out, sub, n = align_to_ld(v, ["b", "a", "c"], np.eye(3, dtype=np.float32), lead_variant="a", max_drop_frac=1.0)
    assert out["variant_id"].to_list() == ["b", "a"] and out["z_alt"].to_list() == [-4.0, 5.0] and sub.shape == (2, 2)
    assert n == {"no_ld": 1, "no_direction": 1}
    with pytest.raises(LdCoverageError):
        align_to_ld(v, ["b", "c"], np.eye(2, dtype=np.float32), lead_variant="a")


@pytest.mark.susie
def test_two_signals_with_real_susier():
    x, z, causal = two_signal_locus(n=5000, m=200, seed=0)               # 서로 상관이 낮은 causal 둘
    fit = susie_rss(z, np.corrcoef(x.T), 5000, np.full(200, 1 / 200))
    la, _ = effect_ledger(fit.lbf, np.zeros(200)); keep = fit.prior_var > 1e-9
    assert np.abs(np.exp(la) - fit.alpha).max() <= 1e-6 and (pip_from_alpha(np.exp(la), keep)[causal] > 0.9).all()
```

- [ ] **Step 2: 실패를 확인한다.** Run: `uv run pytest tests/m1/test_susie_path.py -q`. Expected: FAIL.
- [ ] **Step 3: 구현한다.** `susie` marker는 `pyproject.toml`에 등록하고 CI에서는 돌리지 않는다.
- [ ] **Step 4: 통과를 확인한다.** Expected: PASS. R이 있는 Linux에서 `uv run --extra susie pytest -m susie tests/m1/test_susie_r.py -q`도 PASS.
- [ ] **Step 5: Commit한다.**

### Task 35: Reference workload 실측과 release 준비 `[desktop]`, `[dev]`

**Files:**

- Create: `design/v2/measurements/reference_run.md`, `design/v2/measurements/acceptance.md`, `CHANGELOG.md`, `CITATION.cff`, `tests/test_release.py`
- Modify: `README.md`, `LICENSE`, `pyproject.toml`, `.github/workflows/ci.yml`(package job), `src/epispectra/bundle/fetch.py`(기본 record)

**Interfaces:**

- Consumes: 모든 command, bundle `2.0.0-rc2`(Task 22), V1 \~ V5의 결과(Task 31 \~ 33), `v6_table`(Task 32).
- Produces: `acceptance.md`(A1 \~ A13마다 판정, 근거 file, commit), bundle `2.0.0`의 upload용 directory, release 후보 commit.

* [ ] **Step 1: 사용자의 desktop에서 reference workload를 실행한다.** Run: `uv run epispectra doctor CONFIG`, `uv run epispectra run CONFIG --dry-run`, `uv run epispectra run CONFIG` 순이다. 형질은 Task 4에서 확인한 reference workload, bundle은 `2.0.0-rc2`, `prior.mode`는 `fixed`다. Expected: exit code 0. 중간에 멈추면 `--resume`으로 잇는다.
* [ ] **Step 2: 실측값을 `reference_run.md`에 적는다.** `manifest.json`에서 stage별 시간, 최대 memory, locus 수, 후보 수, 조회 수, cache 적중 수, 실패 수, card 수를 옮긴다. 판정: 전체 시간 24시간 이하(A3), 최대 memory 24 GB 이하이고 GPU 미사용(A10), M5 진단의 ledger 잔차 최댓값 1e-9 이하(A2). 24시간을 넘으면 spec의 “측정 결과가 가정과 다를 때” 표대로 조치하고 사용자에게 알린다.
* [ ] **Step 3: V6을 계산한다.** Run: `uv run --extra dev epispectra validate --which v6 --spec design/v2/validation/validate.yaml --out design/v2/validation/out`. Expected: `fixed_vs_uniform`의 구간과 A7 판정.
* [ ] **Step 4: `acceptance.md`를 쓴다.** A1 \~ A13을 한 행씩, 판정과 근거(CI 실행, file, commit hash)를 적는다. A12는 git 이력으로 확인한다. `git log --follow` 로 `theta_frozen.json`과 `ag_transform.json`이 Task 22의 commit 뒤에 바뀌지 않았는지 본다. A13은 `bundle verify`와 bundle 안의 `panel_report.md`, `panel_traits.tsv`로 확인한다.
* [ ] **Step 5: 사용자에게 `acceptance.md`를 보이고 확정을 받는다.** A4가 실패면 release하지 않는다. A7이 실패면 release 여부를 사용자와 정한다(spec).
* [ ] **Step 6: 확정 뒤에 holdout을 한 번 계산한다.** Run: `uv run --extra dev epispectra validate --which v1,v3,v6 --holdout --spec design/v2/validation/validate.yaml --out design/v2/validation/holdout`. 결과를 보고서에 따로 적는다. 이 결과로 가중치나 annotation을 고치지 않는다.
* [ ] **Step 7: Release test를 쓰고 통과시킨다**

```python
def test_version_and_entry_point(cli):
    assert epispectra.__version__ == "2.0.0" and cli(["--help"]).exit_code == 0
    assert {"init", "doctor", "bundle", "run", "report", "validate", "panel"} <= set(command_names())


def test_wheel_contains_package_data(built_wheel):
    names = set(zipfile.ZipFile(built_wheel).namelist())
    assert {"epispectra/m6/templates/card.md.j2", "epispectra/m6/templates/locus_report.md.j2", "epispectra/m6/templates/summary.md.j2",
            "epispectra/templates/config.template.yaml"} <= names
    assert not any(n.startswith(("tests/", "design/", "docs/")) or n.endswith((".env", ".sqlite", ".parquet")) for n in names)


def test_readme_sections():
    text = Path("README.md").read_text(encoding="utf-8")
    for heading in ("## Install", "## Quick start", "## Bundle", "## Config", "## Reading a mechanism card", "## What the numbers do not say",
                    "## AlphaGenome terms", "## Limits", "## Citation"):
        assert heading in text
    assert "ALPHAGENOME_API_KEY" in text and "pip install" not in text
```

- [ ] **Step 8: README와 release 문서를 쓴다.** README는 설치(uv), 5분 quick start(`init`, `bundle fetch`, `doctor`, `run --dry-run`, `run`), bundle, config 표, card 읽는 법, spec의 “이 수치가 말하지 않는 것”, AlphaGenome 약관과 key 취급, 한계(single signal, LD 미사용, 묶음 선택의 영향), 인용을 다룬다. License는 T3의 답대로 `LICENSE`와 `pyproject.toml`을 맞춘다. CI에 package job을 더한다. `uv build` 뒤에 wheel만 넣은 격리 환경에서 `epispectra init`과 합성 자료 실행이 Windows와 Linux에서 통과해야 한다(uv의 flag는 Context7로 확인).
- [ ] **Step 9: Bundle 2.0.0을 조립한다.** Run: `uv run --extra bundle-build epispectra bundle build ... --version 2.0.0` 다음에 `uv run epispectra bundle verify DIR`. Expected: 문제 0건. Zenodo용 metadata(제목, 설명, 저자, license 목록, 관련 DOI)를 `design/v2/bundle/zenodo_metadata.json`으로 쓴다.
- [ ] **Step 10: 사용자에게 넘긴다.** Zenodo 공개는 되돌릴 수 없으므로 사용자가 직접 draft에 올리고 공개한다. DOI가 나오면 `bundle/fetch.py`의 기본 record와 README에 넣고 `bundle fetch`가 실제 record에서 받은 bundle이 `verify`를 통과하는지 확인한다. Tag `v2.0.0`과 pull request는 사용자가 요청할 때 만든다.

**Gate 7 (release):** `acceptance.md`의 A1 \~ A13이 모두 통과이거나, 통과하지 못한 항목에 대해 사용자의 결정이 기록되어 있다. Bundle DOI가 code에 들어갔다. 사용자가 release를 승인했다.

## Spec 대응표

Spec의 test, 검증, acceptance 항목마다 그것을 구현하거나 판정하는 task가 있다. Task가 없는 요구사항은 아래 “v2.0에서 만들지 않는 것”의 항목뿐이다.

### 통계 core test

| Spec test | 내용 | Task |
| --- | --- | --- |
| 1, 9 | ABF의 값, z 절댓값 40에서의 안정성 | 5 |
| 2, 4, 5 | theta 0, 두 variant 비교, 상수 annotation | 6. 4는 card의 비교 항에서 다시 확인한다(30) |
| 3 | Ledger 항등식과 alpha의 합 | 6, 16 |
| 6, 7 | Gradient, 추정값 회복 | 9 |
| 8 | 후보 coverage와 오차 상한 | 8, 16, 26 |
| 10 | 재실행과 thread 수에 대한 결정성 | 16, 17 |
| 11 | Secret | 24 |
| 12 | Locus의 비중첩과 배정 | 12 |
| 13 | `eb`가 lookup 가중치를 바꾸지 않음 | 9, 26 |
| 14 | `alpha_uniform`의 합과 `uniform_mass_outside` | 8, 12, 16 |
| 15 | Mechanism class의 유일성 | 29 |
| 16 | Local motif scan | 27 |
| 17 | 점수 없는 variant의 중앙값 대체 | 24 |
| 18, 19 | Panel 추정의 chromosome 제한, backend 호출 0건 | 21. 19는 24에서도 확인한다 |

### Acceptance와 검증

| 항목 | 판정 근거를 만드는 task |
| --- | --- |
| A1 | Gate 3, 5, 6의 CI. 최종 확인은 35 |
| A2 | 16(진단값), 35(reference workload 실측) |
| A3, A10 | 35 |
| A4 (V1) | 32 |
| A5, A6 (V2) | 31 |
| A7 (V6) | 32, 35 |
| A8 (V3) | 33. Cohort 쌍은 4에서 확정한다 |
| V4 | 33. Acceptance 기준이 없는 보고 항목이다 |
| A9 (V5) | 33. 사용자가 판정한다 |
| A11 | 24(secret), 30(고지) |
| A12 | 22(고정 commit), 31(holdout 사용 기록), 35(git 이력 확인) |
| A13 | 22, 35 |

### Spec의 나머지 부분

| Spec의 부분 | Task |
| --- | --- |
| M0, M1 | 11, 12, 16 |
| M2 | 23 \~ 28 |
| M3, M4 | 14, 15 |
| M5 | 16, 24(중앙값 대체), 26 |
| M6과 신뢰도 표지 13개 | 27, 29, 30. 표지의 원천은 11, 15, 16, 24, 28이다 |
| M7 | 31 \~ 33 |
| Bundle | 13, 18 \~ 20, 35 |
| Panel 추정 | 4, 21, 22 |
| CLI | `init`과 `run`은 17, `bundle`은 18 \~ 20, `panel fit`은 21, `doctor`는 25, `report`는 30, `validate`는 31 |
| 선택 경로 `susie_rss` | 34 |
| Reference workload와 release | 35 |

### v2.0에서 만들지 않는 것

- 선택 annotation `conservation`. Spec에서 기본이 꺼져 있는 선택 항목이다. Annotation은 다섯 개로 고정한다.
- `shell`의 v2 대응. Spec이 v2.0 범위 밖으로 뒀다(P9).
- Atlas의 AVI feature importance와 model 기반 motif의 저장. Task 2가 Atlas에서 제공된다고 확인한 경우에만 Task 24에 더한다.
- A/B compartment table. Task 3에서 가공된 공개 자료를 찾은 경우에만 만든다.
- Spec의 non-goals 전부.

### Spec을 읽은 방식

Spec의 문장만으로 정해지지 않아 계획에서 읽는 법을 정한 곳은 넷이다. P4(card file 이름), P8(coding과 splice site의 정의), P18(묶음이 없는 실행의 `splicing` 판정), P19(`direction_conflict`의 크기 조건)다. 이유는 "이 계획에서 정한 것" 표에 있다. 다르게 읽어야 하는 것이 있으면 spec을 먼저 고치고 계획을 맞춘다.

## 사용자에게 필요한 것

구현은 대부분 개발 환경에서 끝나지만, API key가 필요한 실행과 되돌릴 수 없는 결정은 사용자에게 있다.

| 시점 | 필요한 것 | 기다리는 동안 진행하는 것 |
| --- | --- | --- |
| 시작 전 | 이 계획의 검토와 실행 방식 선택. Repo에 branch `v2`와 tag `v1-final`을 push할 수 있는 연결 | 없음 |
| Task 2 | Desktop에서 본인 API key로 `probe_atlas.py` 실행. Key는 환경 변수로만 넣고 chat이나 file에 적지 않는다 | Task 5 \~ 17 |
| Task 3 | Bundle을 만들 곳(T2). Desktop의 WSL2인지 Linux server인지 정한다. 필요한 disk와 시간은 조사 결과로 알린다 | Task 5 \~ 17 |
| Task 4 | Panel GWAS 목록과 형질별 묶음(T5), reference workload 형질과 그 묶음, V3 cohort 쌍의 확인 | Task 5 \~ 17 |
| Task 19, 22 | 실측이 가정과 다를 때의 결정. 파생 table이 2 GB를 넘거나 panel이 조건을 어긴 경우다 | 해당 없음 |
| Task 25, 28 | Desktop에서 `live` test 둘과 `doctor` 실행 | FakeBackend로 하는 나머지 step |
| Gate 6 | 합성 card 3장과 summary의 형식 확인 | Task 31의 code |
| Task 32, 33 | Desktop에서 V1 조회(초당 1.5개 기준 약 2시간), V3의 두 실행, V5의 locus 4개 실행. V5의 일치 여부 판정(A9) | Task 34 |
| Task 35 | Desktop에서 reference workload 실행, `acceptance.md` 확정, license 선택(T3), Zenodo 공개, release 승인 | 없음 |

- Zenodo 공개는 되돌릴 수 없어서 사용자가 직접 한다. Tag `v2.0.0`과 pull request는 요청이 있을 때만 만든다.
- DeepMind에 약관을 문의할지(T4)는 구현을 막지 않는다. 문의처는 alphagenome@google.com이다.

## 실행 방식

실행 방식은 둘이고, 어느 쪽이든 `[desktop]`과 `[build]` step은 사용자의 desktop이나 build host에서 돈다.

| 방식 | 진행 | 비용 |
| --- | --- | --- |
| Subagent-driven | Task마다 새 subagent가 구현하고 다른 reviewer가 점검한 뒤 다음 task로 간다. 끝에 branch 전체를 review한다 | 가장 꼼꼼하다. Task와 review마다 새 context의 비용이 든다 |
| Native | 한 session이 task를 순서대로 구현한다. 끝에 reviewer 하나가 branch 전체를 점검한다 | 가장 싸고 빠르다. 독립 review가 끝에만 있다 |

추천은 Native다. Task들이 `LocusBatch`, `Theta`, stage의 parquet schema 같은 interface를 촘촘히 공유해서 한 session이 이어서 구현할 때 어긋남이 적다. Subagent 비용도 task 35개만큼 늘지 않는다. 독립 점검이 끝에만 있다는 약점은 Gate 0 \~ 7에서 멈춰 결과를 보고하는 것으로 줄인다.

## 실행 기록 (2027-01-02)

이 절은 계획을 실행한 결과다. 위의 task 본문은 실행 전에 쓴 그대로 두었다. 본문과 이 절이 다르면 이 절이 맞고, 설계 수준에서 달라진 것은 design spec의 “구현 후 정정 기록”에 있다.

### 상태

- Task 35개와 실행 중에 더한 보완 task 5개(10m, 10n, 22a, CI-1, OD-1)의 code 쪽 작업은 모두 구현했고 task마다 독립 점검을 거쳤다. Branch는 `v2`다.
- 전체 branch 점검(2027-01-02)의 판정은 “수정 후 병합 가능”이었다. 치명적 0건, 중요 6건, 사소 20건이 나왔고, 중요 6건 전부와 사소 15건을 한 번의 수정으로 고쳤다. 재점검에서 21개 묶음이 모두 해결로 판정됐고 새 사소 3건이 남았다.
- 수정 뒤 전체 test는 Linux에서 2267개 통과, 3개 skip이다. CI는 ubuntu와 windows, Python 3.11과 3.12, 설치 꾸러미 검사로 돈다.
- Gate 1 ~ 3은 통과했다. Gate 0과 Gate 4 ~ 7은 code 쪽 조건만 충족했고, 아래의 실행과 실측이 끝나야 닫힌다.

### 이 환경에서 실행하지 못한 것

| 항목 | 해당 task | 필요한 것 |
| --- | --- | --- |
| Atlas probe 재실행, `live` test, `doctor` | 2, 25, 28 | 사용자 desktop과 AlphaGenome key |
| 원자료 조사 script 실행 | 3 | 외부 network가 열린 machine |
| 실제 bundle build, panel fit, bundle 검증 | 18 ~ 22 | Build host (T2) |
| Reference workload 실행과 A2, A3, A10 실측 | 35 | 사용자 desktop, bundle |
| V1, V3 ~ V6의 실제 실행과 holdout 실행 | 31 ~ 33, 35 | 위의 실행 결과, MPRA table, cohort 쌍 확정 |
| 여러 signal 경로의 R script와 test 2개 | 34 | Linux 또는 WSL2의 R과 susieR |
| Zenodo 공개, DOI 반영, tag | 35 | 사용자의 직접 실행 또는 승인 |

명령과 순서는 `design/v2/measurements/acceptance.md`, `design/v2/bundle/BUILD.md`, `design/v2/panel/PANEL.md`, `design/v2/susie_rss.md`에 있다. Bundle build 명령은 이 계획의 Task 18 ~ 20 본문이 아니라 `BUILD.md`를 따른다.

### 계획과 다르게 실행한 것

| Task | 달라진 점 | 이유 |
| --- | --- | --- |
| 2 | Probe script를 두 번 고쳤다. 어떤 단계가 실패해도 보고서를 쓰고, 가벼운 scorer로 variant를 찾은 뒤 worker 수별 처리율을 잰다 | 사용자 desktop의 첫 실행이 처리율 없이 끝났다 |
| 3, 4 | 조사를 web 도구로 했다. Script는 사용자 machine용으로 쓰고 여기서는 실행하지 않았다 | Cloud 환경이 ENCODE, UCSC, EBI, Zenodo에 닿지 않는다 |
| 10m (추가) | M0의 Python loop를 없애 memory를 줄였다 | Task 21의 측정에서 5백만 행에 7 GB를 넘었다 |
| 10n (추가) | 잘못된 genome build를 멈추는 strand 검사를 M0에 넣었다 | Panel fit에서 찾은 같은 결함이 일반 실행에도 있었다 |
| 19 | 신호를 bigWig가 아니라 ENCODE cCRE 신호 행렬 4개에서 만든다. pyBigWig는 쓰지 않는다 | bigWig 경로는 4 TB를 넘는다 |
| 20 | 20a(assemble, verify), 20b(record 형식, pack, fetch), 20c(build 조정)로 나눠 실행했다 | 점검자가 한쪽만 거부할 수 있는 크기였다 |
| 22a (추가) | Panel 입력을 받아 준비하는 `panel fetch`와 안내서를 더했다 | 계획의 Task 22가 실행만 다뤘다 |
| CI-1 (추가) | CI에서만 실패하던 test 쪽 결함 3건을 고쳤다 | Windows와 Linux의 차이 |
| OD-1 (추가) | 사용자 결정 두 건(ENCODE 유래 행, panel 목록 24행)을 반영했다 | 2027-01-02의 결정 |
| 24 | 두 부분으로 나눠 실행했다. Spec의 항목 5(AVI feature importance)는 넣지 않았다 | 크기. 항목 5는 Atlas 제공 여부가 미확인이다 |
| 26 | EB 추정의 범위와 holdout 규칙을 바꿨다 | Spec의 “Empirical Bayes 추정” 참고. 사용자 확인 |
| 27 | `test_reverse_strand_hit`의 allele을 ref A, alt T로 고쳤다 | 계획의 test 값이 설명과 맞지 않았다 |
| 28 | 두 부분으로 나눠 실행했다. Live fill은 자체 cache 식별자를 쓴다 | 크기. Cache key가 backend마다 다르다 |
| 29, 30 | Card와 report의 고정 문장을 English로 썼다. Backend를 쓴 실행의 모든 산출물에 고지를 붙인다 | Repo의 글은 English라는 사용자 규칙. 약관의 고지 조건 |
| 31 ~ 33 | Two-step 통계량, 사전 고정 기록의 hash 점검, holdout 사용 기록, V3의 bootstrap 묶음과 A8의 `not evaluable`을 더했다 | Spec의 “검증”과 “구현 후 정정 기록” 참고 |
| 34 | R script와 `susie` test는 쓰기만 하고 실행하지 못했다. 나머지는 Python 대역 fit으로 test했다 | 환경에 R이 없다 |
| 35 | Step 1, 3, 5, 6, 9, 10은 사용자 몫으로 남겼다. 실측을 옮겨 적는 대신 `scripts/v2/reference_run_report.py`가 판정한다. `acceptance.md`의 판정은 모두 `open`이다 | 실측과 공개는 이 환경에서 할 수 없다 |

### 남은 항목

전체 branch 점검이 “나중”으로 분류한 항목과 재점검에서 남은 사소 3건, 그리고 실행 중에 내린 판단 전체는 구현 기록(project 공유 폴더의 `epispectra-v2/final/rulings_and_deferred.md`)에 있다. 사용자 확인이 필요한 것은 `acceptance.md`의 release checklist와 design spec의 “사용자 확인이 필요한 것”에 있다.
