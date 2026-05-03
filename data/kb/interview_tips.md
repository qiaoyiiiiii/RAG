# RAG Interview Tips

When presenting a RAG system in interviews, explain:
1. Why retrieval is needed (LLM knowledge is frozen and may hallucinate).
2. How chunks are created and why chunk size matters.
3. Why top-k retrieval and score thresholds affect precision and recall.
4. How you evaluate retrieval quality separately from generation quality.
5. How you would evolve from a local baseline to production architecture.

Strong demo pattern:
- Show ingestion logs.
- Ask a question whose answer is clearly in the documents.
- Display retrieved contexts and similarity scores.
- Show generated answer with source IDs.
