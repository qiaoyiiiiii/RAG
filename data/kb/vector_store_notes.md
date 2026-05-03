# Vector Store and Retrieval Notes

A vector store indexes embeddings for efficient nearest-neighbor search.
In prototype systems, TF-IDF with cosine similarity can provide a quick baseline retriever.

Production improvements:
- Use dense embeddings with ANN index (e.g., HNSW, IVF).
- Add metadata filters such as product, date, region, and permissions.
- Use re-ranking models to improve final top-k quality.

Evaluation metrics:
- Recall@k: Did we retrieve relevant chunks?
- MRR: How high is the first relevant chunk ranked?
- Answer faithfulness: Is the final answer grounded in retrieved evidence?
