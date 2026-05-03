# Retrieval-Augmented Generation Overview

Retrieval-Augmented Generation (RAG) combines information retrieval with language generation.
The system first retrieves relevant passages from an external knowledge source, then uses them as context for a language model.

Benefits:
- Reduces hallucination by grounding answers in retrieved evidence.
- Allows updating knowledge without retraining the model.
- Provides source transparency for enterprise and compliance scenarios.

Typical pipeline:
1. Document ingestion and chunking.
2. Text embedding or sparse vectorization.
3. Similarity search for top-k chunks.
4. Prompt construction with retrieved context.
5. Generation and optional citation output.
