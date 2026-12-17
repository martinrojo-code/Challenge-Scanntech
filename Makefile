# Uso: make help
export PYTHONPATH := src
RAG := uv run python -m rag.cli
.DEFAULT_GOAL := help
# Ningún target es un archivo (hay una carpeta eval/ que si no "satisface" `make eval`)
.PHONY: help up ingest eval logs down install build api eval-retrieval eval-ragas test

help: ## Lista de comandos
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-15s\033[0m %s\n",$$1,$$2}'

# ---------- Docker (recomendado) ----------
up: ## Levanta chroma + api (http://localhost:8000/docs)
	@test -f .env || (echo "Falta .env: corré 'cp .env.example .env' y pegá tu OPENAI_API_KEY" && exit 1)
	mkdir -p data/processed data/indexes eval/results
	docker compose up -d --build chroma api

ingest: ## Construye el índice dentro de Docker (PDF → chunks → embeddings OpenAI → Chroma + BM25)
	docker compose run --rm ingest
	docker compose restart api

eval: ## Evaluación dentro de Docker (recuperación + RAGAS)
	docker compose run --rm eval

logs: ## Logs de la API
	docker compose logs -f api

down: ## Baja todo
	docker compose --profile jobs down

# ---------- desarrollo sin Docker ----------
install: ## Instala dependencias (uv)
	uv sync --all-groups

build: ## ingest + index en Chroma embebido (data/chroma)
	$(RAG) build

api: ## API local con recarga en :8000
	uv run uvicorn rag.api.app:app --reload --port 8000

eval-retrieval: ## Ablación de recuperación
	$(RAG) eval retrieval

eval-ragas: ## RAGAS end-to-end
	$(RAG) eval ragas --name structural_hybrid

test: ## Tests
	uv run pytest -q -p no:warnings
