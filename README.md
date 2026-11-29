# RFP 검색·요약 RAG 에이전트

공공 입찰 RFP(제안요청서) 100건을 대상으로, 질문에 근거와 함께 답하고 조건에 맞는 공고를 찾고 공고의 핵심 내용을 요약해 주는 LangGraph 기반 RAG 에이전트입니다.

![Python](https://img.shields.io/badge/Python_3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?style=for-the-badge&logo=uv&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3C3C?style=for-the-badge&logo=langgraph&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-30A2FF?style=for-the-badge)
![Google Cloud](https://img.shields.io/badge/GCP_L4_GPU-4285F4?style=for-the-badge&logo=googlecloud&logoColor=white)
![Chroma](https://img.shields.io/badge/Chroma-FF6446?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

## 링크

- 📄 최종 보고서 [PDF](https://drive.google.com/file/d/11Lju5IaIBiJq4Xph9xsiLIfmzXsZlsB9/view?usp=sharing),   [Google docs](https://docs.google.com/document/d/1zSuG8QXw9C3RRXdkzldr19Ij-xSSlL29KL5MOr27yIc/edit?tab=t.0#heading=h.ez07vf8d91ly)
- 📝 [협업일지](https://app.notion.com/p/68e0e4c599d44e95a1f3b26ea0e50af4)
- 🏛️ [팀 노션](https://app.notion.com/p/413232ca6c7b812099f3f7e9436693d2) (회의록, 실험 로그, 의사결정 로그)

## 프로젝트 개요

- **데이터**: 실제 공공 RFP 100건(HWP·HWPX·PDF) + 메타데이터 CSV
- **기간**: 2026.11.09 ~ 2026.11.30 (3주)
- **주요 기능**
  - **본문 검색** (`search_rfp`): 질문과 비슷한 청크를 찾아 출처와 함께 답변
  - **조건 검색** (`filter_rfp_by_metadata`): 발주기관·사업 금액·마감일 조건으로 공고 찾기
  - **공고 요약** (`summarize_rfp`): 공고 1건을 발주기관·예산·사업기간 등 11개 항목으로 요약
  - **후속 질문 대화**: 이전 대화와 보고 있던 공고를 기억해 이어서 질문
- **LLM 교체**: 설정 파일만 바꿔 OpenAI(gpt-5-mini)와 GCP L4 위 오픈소스 모델(Ollama·vLLM)을 비교

### 전체 흐름

![전체 파이프라인](docs/images/architecture.png)

1. **색인 (오프라인)**: 문서 파싱(HWP·HWPX는 syhwp, PDF는 Docling) → 청킹(1000자 / 겹침 200) → 임베딩(text-embedding-3-small) → Chroma 벡터DB
2. **질의응답 (온라인)**: Streamlit UI → FastAPI → LangGraph ReAct 에이전트가 세 도구를 골라 쓰며 답이 나올 때까지 반복(질문당 도구 최대 15회)
3. **평가**: `eval/questions.jsonl` 50문항(7유형)으로 Hit@5 · MRR · Recall · LLM judge 채점

## 실행 방법

```bash
# 1. 설치 (uv 필요: https://docs.astral.sh/uv/)
git clone https://github.com/yulesn/rfp-agent-part3-team1.git
cd rfp-agent-part3-team1
uv sync

# 2. API 키: .env 에 OPENAI_API_KEY 입력
cp .env.example .env

# 3. 데이터: RFP 원본과 메타데이터 CSV 를 data/raw/ 에 넣기 (git 제외)

# 4. 벡터DB 생성 (최초 1회)
uv run python scripts/build_index.py
```

```bash
uv run python scripts/ask.py "질문"                          # 터미널에서 질문
uv run python scripts/ask.py --chat                          # 후속 질문 대화
uv run streamlit run app/streamlit_app.py                    # 데모 UI
uv run uvicorn rfp_agent.api.main:app --port 8000            # API 서버 (문서: localhost:8000/docs)
uv run python scripts/evaluate.py --llm-judge                # 평가
```

모델을 바꿀 때는 `--config` 로 설정 파일을 지정합니다. 기본은 OpenAI(`configs/default.yaml`)이고, `configs/ollama.yaml`(gemma4:12b)·`configs/vllm.yaml`(gemma4 12B FP8)은 GCP VM 의 모델 서버가 필요합니다.

```bash
uv run python scripts/ask.py "질문" --config configs/ollama.yaml
```

## 프로젝트 구조

```
├── configs/              # 실험 설정 (default=OpenAI, ollama, vllm)
├── data/                 # raw/, processed/, vectorstore/ (git 제외)
├── src/rfp_agent/
│   ├── ingest/           # 문서 파싱·메타데이터·청킹
│   ├── retrieval/        # 임베딩·Chroma·검색
│   ├── agent/            # LangGraph 에이전트 (graph, nodes, prompts, state)
│   │   └── tools/        #   search_rfp, filter_metadata, summarize_rfp
│   ├── api/              # FastAPI 서버
│   ├── evaluation/       # 평가 지표
│   └── llm.py            # LLM 생성 (OpenAI / Ollama / vLLM 전환)
├── scripts/              # build_index, ask, evaluate
├── eval/questions.jsonl  # 평가셋 50문항
├── app/streamlit_app.py  # 데모 UI
└── tests/
```

## 팀원

| 이름 | 역할 | GitHub |
| --- | --- | --- |
| 신유정 | 팀장(PM), 클라우드 인프라·오픈소스 모델, LLM·에이전트 | [@yulesn](https://github.com/yulesn) |
| 원재민 | 문서 처리 (파싱·메타데이터·청킹) | [@JaeMinW](https://github.com/JaeMinW) |
| 김원태 | RAG (임베딩·벡터DB·검색) | [@andyKim0313](https://github.com/andyKim0313) |
| 조영권 | 프론트·백엔드·평가 (UI·API·평가 지표) | [@Young9won](https://github.com/Young9won) |
