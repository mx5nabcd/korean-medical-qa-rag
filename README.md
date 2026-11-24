# Medical SLM RAG

한국어 내과 객관식 시험에서 작은 언어 모델이 유사한 의학 문답을 참고하면 정답을 더 잘 고를 수 있을까? Gemma 3 4B에 검색 문서 3개를 제공하고 정답 번호만 요청했을 때, 논문 평가에서 정확도가 **63.12%에서 68.34%로 5.22%p 높아졌다.**

유영준·김웅식(건양대학교)의 논문 **「의료 도메인 SLM 성능 향상을 위한 RAG 시스템 구축 및 평가」**에 사용한 실험을 정리한 저장소다. 연구 당시 저장한 예측으로 산출한 결과와, 같은 조건을 실행할 수 있도록 정리한 Python 코드를 제공한다.

## 실험 설계

AI Hub의 **필수의료 의학지식 데이터**에서 내과 문답 9,299건을 검색 대상으로 사용했다. 전처리한 질문과 정답을 한 문서로 묶고 BGE-m3-ko로 임베딩했다. 평가 시에는 **선택지를 포함한 질문**으로 FAISS 인덱스를 검색하고, 상위 문서와 원래 질문을 Ollama에서 구동하는 Gemma 3 4B에 함께 전달했다. 기준 실험에는 같은 모델과 질문을 사용했다. [데이터셋](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71875) · [임베딩 모델](https://huggingface.co/dragonkue/BGE-m3-ko) · [생성 모델](https://ollama.com/MHKetbi/Unsloth_gemma3-4b-it)

| 검색 문서 수 | 요청한 출력 | 정답 / 채점 가능 문항 | 정확도 |
| ---: | --- | ---: | ---: |
| 0 | 정답 번호 | 628 / 995 | 63.12% |
| 1 | 정답 번호 | 643 / 996 | 64.56% |
| **3** | **정답 번호** | **680 / 995** | **68.34%** |
| 5 | 정답 번호 | 673 / 995 | 67.64% |
| 3 | 정답 번호와 근거 | 666 / 995 | 66.93% |

각 실험은 같은 998문항을 평가했다. 당시 채점 스크립트는 정답과 모델 출력에서 각각 처음 등장하는 연속된 숫자를 추출해 비교하고, 한쪽이라도 숫자가 없으면 분모에서 제외했다. 문서 수를 3개에서 5개로 늘렸을 때 정확도는 0.70%p, 문서 3개에서 근거까지 요청했을 때는 1.41%p 낮았다. [실험별 집계와 원본 실행 파일명](results/summary.csv)

## 예제로 실행하기

아래 명령은 Linux와 Python 3.10 기준이다. 저장소의 `examples/`에는 실행 확인용으로 새로 작성한 학습 문답 3건과 평가 문항 1건이 들어 있다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ollama를 설치하고 로컬 서버를 실행한다. 서버가 이미 실행 중이면 모델 다운로드부터 진행한다. 임베딩 모델은 첫 인덱스 구축 시 내려받는다. [Ollama 설치](https://ollama.com/download)

```bash
# 별도 터미널에서 서버 시작
ollama serve
```

```bash
ollama pull MHKetbi/Unsloth_gemma3-4b-it:latest
python -m medical_rag.prepare --input examples/train --output runs/example-train
python -m medical_rag.index --train-dir runs/example-train --index-dir runs/example-index

python -m medical_rag.evaluate --test-dir examples/test --output runs/baseline.csv
python -m medical_rag.evaluate --test-dir examples/test --index-dir runs/example-index \
  --top-k 3 --output runs/rag.csv
python -m medical_rag.score --input runs/rag.csv
```

전처리와 인덱스 구축에는 새 출력 디렉터리를 지정한다. 생성 결과는 CSV에 저장된다. 채점 명령은 Python 표준 라이브러리만 사용하므로 기존 결과의 `gt_answer`, `pred_answer` 열만 있어도 실행할 수 있다.

## 논문 데이터로 실행하기

1. AI Hub에서 데이터를 받아 내과 라벨링 파일 `TL_내과.zip`과 `VL_내과.zip`을 각각 별도 디렉터리에 푼다. 입력은 문항마다 하나의 JSON 파일이고, `question`과 `answer`는 문자열이다. 평가 문항은 질문 안에 다섯 선택지가 있고, 정답은 선택지 번호로 시작한다.
2. 아래 명령으로 당시의 검색용·평가용 분할을 복원한다. 학습 원본 10,299개에서 당시 따로 둔 1,000개를 제외한다. 평가 원본 1,248개에서는 정답 표기가 객관식 번호로 시작하는 998개를 고른다.
3. 검색용 문답의 질문에 물음표(`?`)가 있으면 첫 물음표까지 남기고 정답 앞의 `숫자)`를 제거한다. 이는 당시 보기를 제거하는 데 사용한 규칙이다. 평가 질문은 선택지를 유지한다.

```bash
python -m medical_rag.prepare --paper-split train --input data/TL --output runs/paper-train
python -m medical_rag.prepare --paper-split test --input data/VL --output runs/paper-test
python -m medical_rag.index --train-dir runs/paper-train --index-dir runs/paper-index
python -m medical_rag.evaluate --test-dir runs/paper-test --output runs/paper-baseline.csv

for k in 1 3 5; do
  python -m medical_rag.evaluate --test-dir runs/paper-test --index-dir runs/paper-index \
    --top-k "$k" --output "runs/paper-k$k.csv"
done
python -m medical_rag.evaluate --test-dir runs/paper-test --index-dir runs/paper-index \
  --top-k 3 --prompt rationale --output runs/paper-rationale.csv
python -m medical_rag.score --input runs/paper-k3.csv
```

소량으로 먼저 실행하려면 평가 명령에 `--limit 5`를 추가한다. 임베딩 장치는 `--device cpu` 또는 `--device cuda`로 지정할 수 있다. 연구 당시와 같이 Ollama의 기본 생성 설정을 사용하므로 재실행 결과는 달라질 수 있다. 공개본은 문서와 질의 벡터를 정규화한 뒤 내적으로 검색하며, 문서 본문은 JSON으로 저장한다. 모델 가중치, 실제 문항과 개별 예측은 각자의 로컬 환경에서 준비한다.
