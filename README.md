# RAG sobre *An Introduction to Statistical Learning with Python* (ISLP)

Sistema de preguntas y respuestas sobre el libro ISLP (613 páginas), hecho para el AICore AIE
Challenge. Responde solo con lo que dice el libro, cita la sección y la página de cada dato y,
si la pregunta no está en el libro, lo dice. Se le puede preguntar en español o en inglés.

Con RAGAS sobre 37 preguntas: Faithfulness 0,997, Answer Relevancy 0,814, Context Precision
0,833 y Context Recall 0,938. Las 3 preguntas fuera del libro las rechazó. El detalle está en
[Resultados](#resultados).

---

## Cómo levantarlo

Hace falta Docker Desktop y una API key de OpenAI. Los embeddings y las respuestas se generan con
la API de OpenAI, así que no hay que instalar Python ni bajar modelos.

### 1. Crear la API key de OpenAI

1. Crear una cuenta (o entrar) en [platform.openai.com](https://platform.openai.com).
2. Cargar saldo en *Settings › Billing*. Con unos USD 5 alcanza de sobra para este proyecto.
3. Opcional pero recomendable: poner un límite de gasto mensual bajo en *Settings › Limits*.
4. En *API keys*, crear una con *Create new secret key* y copiarla. OpenAI la muestra una sola vez.

Armar el índice usa unos 0,8 M tokens de embeddings (alrededor de USD 0,10) y cada pregunta unos
3.000 tokens. La evaluación completa genera 40 respuestas más las llamadas al juez; el costo
depende de los modelos que elijas ([precios](https://openai.com/api/pricing/)).

### 2. Configurar y levantar

```bash
cp .env.example .env
```

Abrir `.env`, pegar la key en `OPENAI_API_KEY=` y guardar. Después:

```bash
make up
make ingest
```

`make up` levanta ChromaDB y la API. `make ingest` lee el PDF y arma el índice; tarda unos 30
segundos y solo hace falta la primera vez.

Para probarlo, entrar a http://localhost:8000/docs y usar `POST /ask` desde ahí, o desde la
terminal:

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "¿Por qué el lasso puede dejar coeficientes exactamente en cero y ridge no?"}'
```

Los modelos se cambian en `.env` (`OPENAI_CHAT_MODEL`, `OPENAI_JUDGE_MODEL`, `OPENAI_EMBED_MODEL`).

### 3. Comandos

| Comando | Qué hace |
|---|---|
| `make up` | Levanta ChromaDB y la API en `localhost:8000` |
| `make ingest` | PDF → secciones → chunks → embeddings → ChromaDB + BM25, y reinicia la API |
| `make eval` | Corre la comparación de configuraciones de búsqueda y RAGAS; guarda todo en `eval/results/` |
| `make logs` | Muestra los logs de la API |
| `make down` | Baja los servicios (el índice queda guardado) |
| `make test` | Corre los tests; no consumen tokens porque usan un LLM falso |
| `make help` | Lista los comandos |

Sin Docker (hace falta [uv](https://docs.astral.sh/uv/)): `make install && make build && make api`.
En ese caso ChromaDB corre embebido y guarda los datos en `data/chroma`.

También hay una CLI. Para usarla contra el ChromaDB de Docker:

```bash
CHROMA_MODE=http PYTHONPATH=src uv run rag ask "¿Qué es el bootstrap?"
```

### 4. La API

| Endpoint | Qué hace |
|---|---|
| `POST /ask` | Recibe `{question, top_k?, filters?, include_contexts?}` y devuelve la respuesta, si se pudo responder (`answerable`), las citas con sección y páginas, el tiempo de cada etapa y los tokens usados |
| `POST /search` | Solo la búsqueda, sin LLM: devuelve los fragmentos ordenados con su puntaje. Útil para depurar |
| `GET /health` | Indica que el proceso está vivo |
| `GET /ready` | Indica si el índice y los clientes están listos; si falta la key, dice eso |
| `GET /config` | Muestra la configuración activa (modelos, colección, parámetros), sin secretos |

`filters` acepta `content_type` (`theory`, `lab`, `exercise`) y `chapter` (1 a 13). Por ejemplo,
`{"content_type": "lab"}` busca solo en los labs.

---

## Cómo funciona

```
                     ┌──────────── una vez (make ingest) ────────────┐
PDF ──► 1. Ingesta ──► 2. Chunking ──► 3. Indexado ──► ChromaDB (vectores) + BM25 (palabras)
                                                              │
pregunta ──────────────────────────────────────► 4. Búsqueda híbrida (RRF) ─► 6 fragmentos
                                                              │
                                                 5. Generación (OpenAI) ─► respuesta + citas
```

Las etapas 1 a 3 corren una vez, al armar el índice. La 4 y la 5 corren en cada pregunta.

### 1. Ingesta: limpiar el PDF ([pdf_parser.py](src/rag/ingestion/pdf_parser.py), [text.py](src/rag/ingestion/text.py))

Sacando el texto del PDF de corrido aparecen números de página, encabezados, los números de los
ejes de los gráficos, las notas al margen y palabras partidas al final de la línea (`asso-` /
`ciated`), todo mezclado. Como el libro usa siempre las mismas fuentes y márgenes, clasifiqué cada
pedazo de texto por su fuente y su posición en la página:

| Elemento | Cómo se reconoce | Qué se hace |
|---|---|---|
| Texto principal | Fuente `LMRoman10`, margen izquierdo | Se rearman los párrafos |
| Código de los labs | Fuentes monoespaciadas | Se guarda como bloque de código Python con su indentación |
| Notas al margen | Columna derecha (x ≥ 416) | Se guardan aparte como términos clave, porque resumen el tema del párrafo; se usan en la búsqueda por palabras |
| Encabezado de página | Franja superior (y < 45) | Se descarta |
| Texto dentro de figuras | Fuentes de los gráficos | Se descarta, salvo los epígrafes ("FIGURE 3.1…"), que describen la figura |
| Símbolos matemáticos | `ˆβ`, `¯x`, operadores grandes | Se convierten a `β̂`, `x̄`, `∑` |
| Palabras partidas | Guion al final de la línea | Se unen, salvo que el libro use esa palabra con guion en otro lugar (`bias-variance`) |

Para la estructura usé el índice interno del PDF, que tiene 309 entradas. Cada título se busca en
su página y el contenido de una sección es todo lo que hay hasta el título siguiente. Así salen
307 secciones, cada una con su capítulo, su tipo (`theory`, `lab` o `exercise`) y el número de
página impreso en el libro (que es el número de página del PDF menos 9).

Comparado con la extracción de corrido:

| Ruido | Extracción de corrido | Esta ingesta |
|---|---:|---:|
| Líneas que son solo números | 6.547 | 30 |
| Palabras partidas con guion | 1.471 | 0 |
| Encabezados de página | 296 | 0 |

Las ecuaciones grandes, de varias líneas, siguen saliendo desordenadas. El prompt le pide al
modelo que solo las reconstruya cuando el texto de alrededor deja claro qué dicen.

### 2. Chunking: cortar según la estructura del libro ([chunking.py](src/rag/ingestion/chunking.py))

Corté por subsección del libro (por ejemplo, "6.2.2 The Lasso") en vez de por tamaño fijo. Cada
subsección explica un tema completo, y cortando cada 500 tokens una explicación o un bloque de
código termina partido en dos.

- Si una subsección tiene más de 800 tokens, se divide en partes de unos 450. Cada parte repite
  las últimas oraciones de la anterior (unos 60 tokens) para no perder el contexto.
- Un bloque de código siempre queda en el mismo chunk que el párrafo que lo introduce.
- Cada chunk empieza con su ubicación en el libro, por ejemplo
  `[6 Linear Model Selection › 6.2 Shrinkage Methods › 6.2.2 The Lasso]`, para que la búsqueda
  sepa de qué trata aunque el fragmento no nombre el tema.
- Cada chunk guarda además la sección, el capítulo, el tipo, las páginas, los términos clave y si
  contiene código o fórmulas.

Quedan 943 chunks, con una mediana de unos 390 tokens y ningún bloque de código partido. El
chunking fijo de 500 tokens, que usé para comparar, genera 766 chunks y corta 97 veces en medio de
un bloque de código (el libro tiene 677).

### 3. Indexado: dos índices ([embeddings.py](src/rag/retrieval/embeddings.py), [index.py](src/rag/retrieval/index.py))

Cada chunk va a dos índices:

- Uno denso: embeddings de `text-embedding-3-large` guardados en ChromaDB, con distancia coseno.
  Encuentra textos que hablan de lo mismo aunque usen otras palabras, y también funciona entre
  idiomas (una pregunta en español encuentra el párrafo en inglés).
- Uno léxico con BM25, sobre el texto, la ubicación y los términos clave de las notas al margen.
  Sirve para nombres exactos como `sm.OLS()`, "LOOCV" o "Benjamini–Hochberg", que el embedding no
  siempre distingue.

Cada combinación de chunking y modelo de embeddings va en su propia colección
(`islp__<chunking>__<modelo>`), así puedo comparar configuraciones sin mezclar datos.

### 4. Búsqueda híbrida ([hybrid.py](src/rag/retrieval/hybrid.py))

Para cada pregunta traigo los 30 mejores de cada índice y los combino con Reciprocal Rank Fusion:
cada chunk suma `1 / (60 + posición)` por cada lista en la que aparece. Uso la posición y no el
puntaje porque los dos índices puntúan en escalas que no se pueden sumar. Los 6 primeros van al
modelo.

También dejé un reranker opcional ([rerankers.py](src/rag/retrieval/rerankers.py)): con
`RERANKER=bedrock`, los 20 primeros se reordenan con Cohere Rerank 3.5 en AWS Bedrock (USD 2 cada
1.000 consultas) y, si el mejor puntaje es muy bajo, responde que no está en el libro sin llamar
al LLM. Viene apagado porque necesita una cuenta de AWS.

### 5. Prompt y generación ([prompts.py](src/rag/generation/prompts.py), [llm.py](src/rag/generation/llm.py))

El modelo recibe dos mensajes. El primero es el prompt del sistema, siempre igual:

```text
You are a teaching assistant that answers questions about the textbook
"An Introduction to Statistical Learning with Applications in Python" (ISLP).

Rules:
1. Use ONLY the information inside the <sources> block. Do not add facts from
   your own knowledge, even if you know them.
2. If the sources do not contain the answer, set "answerable" to false and say
   briefly, in the user's language, that the book excerpts do not cover it.
3. Support every claim with citations like [1] or [2][3], where the number is
   the source id. List the ids you used in "cited_sources".
4. Answer in the same language as the question (questions may be in Spanish
   or English; the sources are in English). Keep technical terms recognizable.
5. Write formulas in LaTeX ($...$) using the book's notation. Formulas in the
   sources may be garbled by PDF extraction: reconstruct them only when the
   surrounding text makes the meaning unambiguous.
6. For questions about code, quote the relevant snippet from the labs as-is
   in a fenced code block.
7. Be concise and precise: lead with the direct answer, then the supporting
   explanation. No preamble.
```

El segundo lleva los 6 fragmentos, numerados y con su sección, páginas y tipo, y al final la
pregunta:

```xml
<sources>
<source id="1" section="6 Linear Model Selection… › 6.2.2 The Lasso" pages="243" type="theory">
…texto del fragmento…
</source>
… (6 fragmentos)
</sources>

<question>
¿Por qué el lasso puede dejar coeficientes exactamente en cero y ridge no?
</question>
```

El prompt está en inglés como el libro; la regla 4 se encarga de que la respuesta salga en el
idioma de la pregunta.

Para la salida uso *structured outputs* de la Responses API con un modelo de Pydantic, así el
modelo devuelve `{answer, answerable, cited_sources}` y no tengo que parsear texto para sacar las
citas. Los números de `cited_sources` se traducen a sección y páginas; si el modelo cita un número
que no existe, se descarta.

Una respuesta real de `POST /ask`:

> Porque sus restricciones tienen geometrías distintas. El lasso usa una penalización $\ell_1$,
> $\lambda\sum_j |\beta_j|$, cuya región de restricción tiene esquinas sobre los ejes. Al minimizar
> el RSS, sus contornos suelen tocar la región en una de esas esquinas; entonces uno o varios
> coeficientes quedan exactamente en cero, realizando selección de variables.[4][5]
>
> Ridge usa una penalización $\ell_2$, $\lambda\sum_j \beta_j^2$, cuya región es circular […] y no
> tiene esquinas. Por ello, el punto de contacto generalmente no está sobre un eje […].[4][5]

```json
"citations": [
  {"id": 4, "section": "6 Linear Model Selection and Regularization › 6.2 Shrinkage Methods › 6.2.2 The Lasso", "page_start": 245, "page_end": 246},
  {"id": 5, "section": "6 Linear Model Selection and Regularization › 6.2 Shrinkage Methods › 6.2.2 The Lasso", "page_start": 243, "page_end": 243}
],
"timings_ms": {"retrieve": 1072, "rerank": 0, "generate": 2634},
"usage": {"model": "gpt-5.6-sol", "input_tokens": 3015, "output_tokens": 204}
```

### 6. API y despliegue ([api/](src/rag/api/), [docker-compose.yml](docker-compose.yml))

La API, la CLI y la evaluación llaman a la misma función, `RAGPipeline.ask()`
([pipeline.py](src/rag/pipeline.py)), así que lo que se evalúa es el mismo código que responde en la
API. FastAPI carga el índice una vez al arrancar; si falta la key, arranca igual y `/ready` avisa.

En Docker Compose quedan levantados `chroma` y `api`, e `ingest` y `eval` corren como tareas que
terminan. Todo usa la misma imagen. La key vive solo en `.env`, que no se sube al repo ni entra en
la imagen.

---

## Estructura del repo

```
docs/challenge/          consigna (.docx y .md) y el PDF del libro (islp.pdf es el que lee la ingesta)
src/rag/
├── config.py            configuración (lee .env)
├── clients.py           clientes de OpenAI y AWS
├── domain.py            tipos compartidos: Chunk, Candidate
├── pipeline.py          RAGPipeline: search() y ask()
├── cli.py               rag ingest | index | build | push | search | ask | eval
├── ingestion/           etapas 1 y 2: text.py, pdf_parser.py, chunking.py
├── retrieval/           etapas 3 y 4: embeddings.py, index.py, hybrid.py, rerankers.py
├── generation/          etapa 5: prompts.py, llm.py
├── api/                 etapa 6: app.py, routes.py, schemas.py
└── evaluation/          testset.py, metrics.py, retrieval_eval.py, ragas_eval.py
eval/data/               las 40 preguntas de evaluación (testset_curated.jsonl)
eval/results/            resultados de la evaluación (CSV y JSON)
tests/                   21 tests: limpieza, chunking, búsqueda, pipeline, API y salida real de la ingesta
data/                    lo genera make ingest (no se sube al repo)
```

---

## Evaluación

### Cómo armé el set de preguntas ([testset_curated.jsonl](eval/data/testset_curated.jsonl))

Escribí 40 preguntas a mano y chequeé cada respuesta contra el texto del libro. 37 cubren los 13
capítulos y 3 no tienen respuesta en el libro (una receta, *transformers* y un dato económico),
para ver si el sistema se da cuenta. Hay 15 conceptuales, 13 factuales, 5 sobre código de los labs,
3 que cruzan dos secciones y 1 numérica; mitad en español y mitad en inglés.

Cada pregunta tiene una respuesta de referencia y las secciones del libro donde está la respuesta.
Con eso se puede medir la búsqueda sin necesidad de un LLM juez.

También hay un generador de preguntas sintéticas (`rag eval testset`), pero esas quedan marcadas
como `reviewed: false` y no las usé para los resultados.

### Qué se mide

`rag eval retrieval` mide solo la búsqueda: si trae fragmentos de la sección correcta. No usa LLM,
así que es barata y la usé para comparar configuraciones (ver
[Comparación de configuraciones de búsqueda](#comparación-de-configuraciones-de-búsqueda)).

`rag eval ragas` genera la respuesta completa para cada pregunta y un LLM juez calcula las cuatro
métricas de RAGAS, de 0 a 1:

| Métrica | Qué mide | Cómo la calcula RAGAS |
|---|---|---|
| Faithfulness | Si lo que dice la respuesta está respaldado por los fragmentos recuperados | Separa la respuesta en afirmaciones y verifica cada una contra los fragmentos |
| Answer Relevancy | Si la respuesta contesta lo que se preguntó | Genera preguntas a partir de la respuesta y mide cuánto se parecen a la pregunta original |
| Context Precision | Si los fragmentos útiles aparecen primero entre los 6 | Juzga cada fragmento como útil o no según la referencia y premia que los útiles estén arriba |
| Context Recall | Si los fragmentos cubren todo lo que dice la respuesta de referencia | Separa la referencia en afirmaciones y verifica si cada una se encuentra en los fragmentos |

Además cuento cuántas preguntas fuera del libro rechaza y cuántas válidas rechaza por error. El
juez (`gpt-5.6-luna`) es un modelo distinto del que responde (`gpt-5.6-sol`).

---

## Resultados

Con chunking estructural, búsqueda híbrida, 6 fragmentos y sin reranker. El detalle por pregunta
está en [eval/results/](eval/results/).

### RAGAS (37 preguntas con respuesta en el libro)

| Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---:|---:|---:|---:|
| 0,997 | 0,814 | 0,833 | 0,938 |

| Abstención | Resultado |
|---|---:|
| Preguntas fuera del libro rechazadas | 3 de 3 |
| Preguntas válidas rechazadas por error | 0 de 37 |

Faithfulness casi en 1 quiere decir que el modelo no agrega cosas que no estén en los fragmentos,
que era lo principal. Context Recall también da alto: casi siempre los 6 fragmentos tienen lo
necesario para la respuesta. Context Precision es más baja porque entre esos 6 suele colarse alguno
que no aporta, como otra sección que menciona el mismo tema.

La más baja es Answer Relevancy, sobre todo en las preguntas de código (0,709). Sospecho que es
porque esas respuestas traen el código más una explicación, pero no lo medí.

| Tipo | Cantidad | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| Conceptual | 15 | 0,996 | 0,818 | 0,932 | 0,922 |
| Factual | 13 | 1,000 | 0,824 | 0,800 | 0,989 |
| Código (labs) | 5 | 1,000 | 0,709 | 0,705 | 0,880 |
| Combina secciones | 3 | 0,985 | 0,901 | 0,820 | 0,877 |
| Numérica | 1 | 1,000 | 0,874 | 0,450 | 1,000 |

| Idioma | Cantidad | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| Español | 18 | 0,997 | 0,792 | 0,814 | 0,894 |
| Inglés | 19 | 0,998 | 0,834 | 0,850 | 0,981 |

Los grupos chicos (código, cruce de secciones, numérica) tienen entre 1 y 5 preguntas, así que un
solo caso mueve mucho su promedio.

En promedio cada pregunta usa unos 2.850 tokens de entrada y 215 de salida, y tarda unos 3,5 s
(0,7 s de búsqueda y 2,8 s de generación).

### Comparación de configuraciones de búsqueda

Para elegir cómo cortar el libro y cómo buscar, probé seis combinaciones (una ablación): chunking
fijo de 500 tokens o estructural, con búsqueda densa, BM25 o híbrida. Las seis con las mismas 37
preguntas y midiendo solo la búsqueda.

Un fragmento cuenta como acierto si es de alguna de las secciones anotadas para esa pregunta (la
del lasso, por ejemplo, es la 6.2.2). Lo mido por sección y no por chunk porque los dos chunkings
cortan el texto en lugares distintos, y la sección es lo que tienen en común.

Las métricas:

| Métrica | Qué responde | Ejemplo |
|---|---|---|
| Hit@1 | ¿El primer resultado es de la sección correcta? | 0,865 = en 32 de 37 preguntas, el primero era correcto |
| Hit@3 | ¿Hay alguno correcto entre los 3 primeros? | |
| Hit@6 | ¿Hay alguno correcto entre los 6 primeros? Son los 6 que recibe el modelo | 1,000 = en las 37 preguntas había al menos uno correcto |
| MRR@10 | En promedio, ¿qué tan arriba aparece el primer resultado correcto? Vale 1 si es el primero, 0,5 si es el segundo, 0,33 si es el tercero, y así hasta el décimo | 0,877 = el primer acierto suele estar en el primer lugar y a veces en el segundo |
| Precision@6 | De los 6 resultados, ¿qué fracción es de la sección correcta? | 0,536 = unos 3 de los 6 |

| Chunking | Búsqueda | Hit@1 | Hit@3 | Hit@6 | MRR@10 | Precision@6 |
|---|---|---:|---:|---:|---:|---:|
| Fijo (500 tokens) | Densa | 0,865 | 0,946 | 0,946 | 0,904 | 0,599 |
| Fijo (500 tokens) | BM25 | 0,514 | 0,676 | 0,811 | 0,611 | 0,374 |
| Fijo (500 tokens) | Híbrida | 0,757 | 0,946 | 0,973 | 0,859 | 0,532 |
| Estructural | Densa | 0,838 | 0,919 | 0,973 | 0,884 | 0,595 |
| Estructural | BM25 | 0,541 | 0,649 | 0,784 | 0,628 | 0,383 |
| Estructural (la que usa el sistema) | Híbrida | 0,811 | 0,919 | 1,000 | 0,877 | 0,536 |

BM25 solo queda bastante atrás. La mitad de las preguntas están en español y el libro en inglés,
y BM25 compara palabras: su Hit@6 es 0,95 en inglés pero 0,61 en español.

La búsqueda densa sola es la que más acierta en el primer puesto (32 de 37 con chunking fijo). Al
sumarle BM25 ese número baja, porque en español BM25 mete fragmentos que no sirven y alguno llega
arriba (con chunking fijo, el Hit@1 en español pasa de 0,889 a 0,722). A cambio, en inglés
encuentra secciones que la densa se perdía, y el Hit@6 en esas preguntas sube de 0,947 a 1,000.

Me quedé con híbrida y estructural porque es la única combinación que trae la sección correcta
entre los 6 primeros en las 37 preguntas. El modelo lee los 6 fragmentos, así que me importa más
que la respuesta esté ahí que el hecho de que salga primera.

Entre fijo y estructural la búsqueda queda prácticamente empatada. Elegí el estructural por lo que
estas métricas no miden: no parte código, cada fragmento tiene su página para la cita y cada uno
trata un solo tema. No corrí RAGAS con el chunking fijo, así que no sé cuánto cambia eso en las
respuestas.

Con 37 preguntas cada una vale 2,7 puntos, así que diferencias de menos de 5 puntos pueden ser una
o dos preguntas.

### Pendientes

1. Medir el reranker de Bedrock, que ya está implementado: `rag eval retrieval --rerankers none bedrock`.
2. Traducir la pregunta al inglés antes de buscar con BM25 cuando está en español.
3. Darle prioridad a los chunks de los labs cuando la pregunta pide código.
4. Ampliar el set de 40 a unas 100 preguntas revisando las sintéticas, para que cada pregunta pese
   menos en los promedios.

