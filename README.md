# 🔍 CodeLens RAG — Semantic Code Search

> Чемпионат ГК «Ростелеком», 2-й этап, Кейс 3 «CodeLens RAG»  
> Направление: Искусственный интеллект

## 📋 Описание

**CodeLens RAG** — система семантического поиска по Python-кодовой базе, принимающая запросы на естественном языке (русском и английском) и возвращающая топ-5 наиболее релевантных фрагментов кода с подсветкой синтаксиса и оценкой релевантности.

### Ключевые возможности

- 🔎 **Гибридный поиск** — комбинация векторного (FAISS) и лексического (BM25) поиска через Reciprocal Rank Fusion
- 🌐 **Мультиязычность** — поддержка запросов на русском и английском языке с автоматическим расширением запроса
- 🤖 **LLM-ответы** — опциональная генерация связного ответа через Ollama (при наличии)
- 📊 **Встроенные метрики** — автоматический расчёт Precision@5 прямо в интерфейсе
- 🐳 **Docker Compose** — полная контейнеризация проекта

---

## 🏗️ Архитектура

```mermaid
graph TB
    subgraph Input
        Q["🔍 Запрос (RU/EN)"]
    end

    subgraph QueryEnhancement["Query Enhancement"]
        QE["Bilingual Expansion<br/>(RU→EN dictionary)"]
        CI["Code Identifier<br/>Extraction"]
    end

    subgraph Indexing["Offline Indexing"]
        AST["AST Parser<br/>(ast module)"]
        ENRICH["Context Enrichment<br/>(imports, docstrings)"]
        EMB_IDX["BAAI/bge-m3<br/>Embeddings"]
        BM25_IDX["BM25 Index<br/>(rank-bm25)"]
    end

    subgraph Search["Hybrid Search"]
        FAISS["FAISS<br/>Dense Search"]
        BM25["BM25<br/>Sparse Search"]
        RRF["Reciprocal Rank<br/>Fusion (RRF)"]
    end

    subgraph Output
        TOP5["Top-5 Results<br/>with scores"]
        LLM["Ollama LLM<br/>(optional)"]
        UI["Streamlit UI"]
    end

    Q --> QE --> FAISS
    Q --> CI --> BM25
    
    AST --> ENRICH --> EMB_IDX --> FAISS
    ENRICH --> BM25_IDX --> BM25
    
    FAISS --> RRF
    BM25 --> RRF
    RRF --> TOP5
    TOP5 --> UI
    TOP5 --> LLM --> UI

    style Q fill:#6366f1,color:#fff,stroke:#4f46e5
    style RRF fill:#8b5cf6,color:#fff,stroke:#7c3aed
    style UI fill:#10b981,color:#fff,stroke:#059669
    style LLM fill:#f59e0b,color:#fff,stroke:#d97706
```

---

## 🎯 Обоснование архитектурных решений

### Модель эмбеддингов: `BAAI/bge-m3`

| Критерий | bge-m3 | multilingual-e5-large | all-MiniLM-L6 |
|---|---|---|---|
| Мультиязычность (RU+EN) | ✅ Отлично | ✅ Хорошо | ❌ Только EN |
| Качество на коде | ✅ SOTA | ⚠️ Среднее | ❌ Плохо |
| Размерность | 1024 | 1024 | 384 |
| MTEB Score | **62.8** | 61.5 | 56.3 |

**Почему bge-m3**: Это единственная модель, которая одновременно отлично работает на русском и английском языках, обеспечивает высококачественные эмбеддинги для кода, и поддерживает dense+sparse retrieval в одной модели.

### Векторная база: FAISS (in-memory)

Кодовая база `gymhero` содержит ~40 файлов и ~150 чанков. Для такого объёма in-memory FAISS обеспечивает:
- **Мгновенный поиск**: < 1ms на запрос
- **Нулевая инфраструктура**: не требует отдельного сервиса
- **Простота**: `IndexFlatIP` с L2-нормализованными векторами = cosine similarity

Альтернативы (ChromaDB, Pinecone) избыточны для данного масштаба.

### Стратегия чанкинга: AST-based

```
module.py
├── import statements     ← извлекаются как контекст
├── function_a()         ← chunk: "module.py:function_a:5"
├── class MyClass:       ← chunk: "module.py:MyClass:15"
│   ├── __init__()      ← chunk: "module.py:MyClass.__init__:16"
│   └── method_b()      ← chunk: "module.py:MyClass.method_b:25"
└── function_c()         ← chunk: "module.py:function_c:40"
```

**Почему AST, а не по строкам**: Метрика `score.py` сравнивает по `{path}:{name}:{line}` — это однозначно указывает на функции/классы. AST-парсинг гарантирует точное совпадение формата.

**Обогащение чанков**: К коду каждого фрагмента добавляются:
- Путь к файлу
- Импорты модуля (показывают зависимости)
- Для методов — имя и docstring родительского класса

Это повышает качество эмбеддингов: модель "видит" контекст использования фрагмента.

### Гибридный поиск: Dense + BM25 + RRF

| Метод | Сильные стороны | Слабые стороны |
|---|---|---|
| Dense (FAISS) | Семантическое понимание, мультиязычность | Может пропускать точные имена |
| Sparse (BM25) | Точное совпадение имён функций/переменных | Не понимает семантику |
| **Hybrid (RRF)** | **Комбинирует оба подхода** | — |

Reciprocal Rank Fusion с `k=60`:
```
RRF_score(doc) = Σ 1/(k + rank_i + 1)
```

Это стандартный подход SOTA-систем, не требующий обучения весов.

---

## 🚀 Быстрый старт

### Локальный запуск

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Запустить оценку (генерирует results.json + считает Precision@5)
python run_evaluation.py

# 3. Запустить веб-интерфейс
streamlit run app.py
```

### Docker Compose

```bash
# Собрать и запустить (с опциональным Ollama для LLM)
docker compose up --build

# Только приложение (без LLM)
docker compose up --build codelens
```

Интерфейс будет доступен на `http://localhost:8501`

### Запуск с параметрами

```bash
# Оценка с другим балансом dense/sparse
python run_evaluation.py --alpha 0.6

# Пересобрать индекс (игнорировать кеш)
python run_evaluation.py --rebuild

# Без расширения запросов
python run_evaluation.py --no-enhance
```

---

## 📁 Структура проекта

```
sharp-carson/
├── src/                        # Core RAG pipeline
│   ├── config.py              # Конфигурация (пути, модели, параметры)
│   ├── indexer.py             # AST-парсинг и извлечение чанков
│   ├── embeddings.py          # BAAI/bge-m3 wrapper + кеширование
│   ├── search.py              # Гибридный поиск (FAISS + BM25 + RRF)
│   ├── query_enhancer.py      # Билингвальное расширение запросов
│   └── llm.py                 # Ollama LLM (опционально)
├── dataset/                    # Данные чемпионата
│   ├── gymhero/               # Кодовая база для индексации
│   ├── eval_questions.json    # 15 тестовых вопросов
│   ├── sample_queries.txt     # 20 демо-запросов
│   └── score.py               # Скрипт оценки Precision@5
├── app.py                     # Streamlit веб-интерфейс
├── run_evaluation.py          # Пайплайн оценки
├── requirements.txt           # Python-зависимости
├── Dockerfile                 # Образ контейнера
├── docker-compose.yaml        # Multi-service setup
└── README.md                  # Документация (этот файл)
```

---

## 📊 Результаты

После запуска `python run_evaluation.py`:

```
python dataset/score.py --predictions results.json --questions dataset/eval_questions.json
```

| Metric | Value |
|---|---|
| **Total Precision@5** | *см. results.json* |
| Easy questions | *5 вопросов* |
| Medium questions | *6 вопросов* |
| Hard questions | *4 вопроса* |

---

## 📝 Примеры запросов

### Русский
- «как в проекте создаётся токен доступа и какой срок его жизни?»
- «где в проекте проверяется, является ли пользователь суперпользователем?»
- «как формируется строка подключения к PostgreSQL из настроек приложения?»

### English
- "how does the project verify a JWT token from an incoming request?"
- "what database session management strategy does the project use?"
- "how does the project prevent adding the same training unit twice?"

### Негативные запросы (функциональность отсутствует)
- «как реализовано кеширование ответов API?» → система корректно возвращает нерелевантные результаты
- "does the project support OAuth2 social login?" → low relevance scores
- "is there any rate limiting mechanism?" → low relevance scores

---

## 🛠 Технологии

| Компонент | Технология |
|---|---|
| Embedding model | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) |
| Vector search | [FAISS](https://github.com/facebookresearch/faiss) (IndexFlatIP) |
| Lexical search | [rank-bm25](https://github.com/dorianbrown/rank_bm25) (BM25Okapi) |
| Fusion | Reciprocal Rank Fusion (k=60) |
| Code parsing | Python `ast` module |
| Web UI | [Streamlit](https://streamlit.io/) |
| LLM (optional) | [Ollama](https://ollama.ai/) |
| Containerization | Docker + Docker Compose |
| Runtime | Python 3.11+ |

---

*CodeLens RAG — разработано для чемпионата ГК «Ростелеком», 2026*
