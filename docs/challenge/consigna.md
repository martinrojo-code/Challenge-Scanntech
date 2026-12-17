# Challenge AI Engineer: Sistema RAG para responder preguntas sobre conocimiento interno

Los LLM permiten construir asistentes de preguntas y respuestas (Q&A) que contestan a partir de documentación propia de la empresa. El objetivo de este challenge es diseñar e implementar un sistema RAG (Retrieval-Augmented Generation) que responda preguntas de usuarios usando como base de conocimiento el documento **AICore AIE Challenge PDF.pdf**, que se entrega junto con esta consigna.

## Qué vamos a evaluar

- **Preprocesamiento de datos.** Describí y ejecutá los pasos para extraer, limpiar y preparar el contenido de AICore AIE Challenge PDF.pdf. Esto incluye la estrategia de chunking que elijas y por qué.
- **Embeddings y recuperación.** Convertí los fragmentos del documento en embeddings e implementá un mecanismo de recuperación que encuentre los fragmentos más relevantes para cada consulta.
- **Prompt y generación.** Armá el prompt que combina la consulta del usuario con los fragmentos recuperados para generar una respuesta coherente, precisa y basada en el documento.
- **Evaluación.** Medí el sistema con RAGAS e incluí al menos estas métricas: Fidelidad (Faithfulness), Relevancia de la respuesta (Answer Relevancy), Precisión del contexto (Context Precision) y Exhaustividad del contexto (Context Recall). Contá cómo armaste el set de preguntas de evaluación.

## Entregables

- Una solución construida sobre **AICore AIE Challenge PDF.pdf** como única fuente de conocimiento.
- Un repositorio o carpeta con el código y un README que explique cómo correrlo, las decisiones de diseño y los resultados de la evaluación.
- Una presentación de los resultados, en el formato que prefieras.
