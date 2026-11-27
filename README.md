# 한국어 내과 객관식 문항을 위한 소형 언어모델 RAG

검색한 의학 문답의 수와 답변 형식이 Gemma 3 4B의 정답률에 어떤 영향을 주는지 비교했습니다. 한국인공지능융합기술학회 춘계학술대회(2026)에서 발표한 「의료 도메인 SLM 성능 향상을 위한 RAG 시스템 구축 및 평가」의 실험입니다.

## 실험 결과

AI Hub의 내과 문답 9,299건을 질문과 정답 단위로 임베딩했습니다. 평가 질문과 보기를 함께 검색해 유사한 문답을 모델에 전달하고, 같은 998문항에서 검색 문서 수와 출력 형식을 바꿔 평가했습니다.

| 검색 문서 수 | 요청한 출력 | 정답 / 채점 가능 문항 | 정답률 |
| ---: | --- | ---: | ---: |
| 0 | 정답 번호 | 628 / 995 | 63.12% |
| 1 | 정답 번호 | 643 / 996 | 64.56% |
| **3** | **정답 번호** | **680 / 995** | **68.34%** |
| 5 | 정답 번호 | 673 / 995 | 67.64% |
| 3 | 정답 번호와 근거 | 666 / 995 | 66.93% |

![정답 번호만 요청한 네 가지 검색 조건과 문서 3개에서 근거를 함께 요청한 조건의 정답률](results/accuracy-by-retrieval.png)

문서 3개를 제공하고 정답 번호만 요청했을 때 정답률이 검색 없는 기준보다 **5.22%p** 높았습니다. 문서를 5개로 늘리면 0.70%p, 문서 3개를 유지하고 답변 근거까지 요청하면 1.41%p 낮아졌습니다.

채점은 정답과 모델 출력에서 처음 등장하는 숫자를 각각 추출해 비교했습니다. 한쪽이라도 숫자가 없는 문항을 제외해 조건별 분모가 다릅니다. [실험별 채점 결과 CSV](results/summary.csv)

## 예제 실행

Python 3.10과 Ollama를 사용합니다. 아래 명령은 Linux 기준입니다. 예제에는 검색용 문답 3건과 평가 문항 1건이 들어 있습니다. [Ollama 설치](https://ollama.com/download)

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ollama 서버를 실행한 뒤 다른 터미널에서 모델을 내려받고 예제를 실행합니다.

```bash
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

[검색 모듈](medical_rag/index.py)은 [BGE-m3-ko](https://huggingface.co/dragonkue/BGE-m3-ko)로 벡터를 정규화한 뒤 FAISS 내적 검색을 수행합니다. [평가 모듈](medical_rag/evaluate.py)은 [Gemma 3 4B](https://ollama.com/MHKetbi/Unsloth_gemma3-4b-it)에 질문과 검색 결과를 전달합니다. 전처리와 인덱스 생성에는 새 출력 디렉터리를 지정합니다.

<details>
<summary>논문과 동일한 데이터 분할로 전체 실험하기</summary>


[AI Hub 필수의료 의학지식 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=71875)의 내과 라벨링 파일 `TL_내과.zip`과 `VL_내과.zip`을 각각 `data/TL`, `data/VL`에 풉니다. 전처리는 학습 원본 10,299건 중 검색용 문답 9,299건을 선택하고, 검증 원본 1,248건에서 정답이 선택지 번호로 시작하는 998건을 평가용으로 추립니다.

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

</details>
