# Python RAG 面试级 Demo

这是一个可直接运行、可直接讲解的 RAG（Retrieval-Augmented Generation）项目，适合用于：
- 面试 Demo 展示
- 个人学习 RAG 最小可行系统
- 后续扩展成生产架构的起点

## 1. 项目亮点（面试可讲）

1. **完整链路**：数据加载 -> 分块 -> 向量化检索 -> 生成回答。  
2. **双模式生成**：
   - Ollama 可用：本地模型生成真实答案（无云端 Key）。
   - Ollama 不可用：自动降级到离线演示答案。  
3. **可解释性**：输出 Top-K 检索结果和相似度分数。  
4. **简单评估**：提供 `evaluate.py` 做基础 retrieval hit rate 验证。  

## 2. 目录结构

```text
RAG/
├─ data/kb/                 # 示例知识库
├─ src/rag_system/
│  ├─ ingestion.py          # 文档加载和分块
│  ├─ retriever.py          # TF-IDF + cosine 检索
│  ├─ generator.py          # Ollama / 离线答案生成
│  ├─ pipeline.py           # RAG 组装
│  └─ schemas.py            # 数据结构
├─ main.py                  # 命令行问答入口
├─ evaluate.py              # 简单评估脚本
├─ requirements.txt
└─ .env.example
```

## 3. 系统完成思路（你是怎么做出来的）

这个项目不是“只跑通一个脚本”，而是按真实 RAG 工程拆分模块完成的，核心思路是：

1. **先做最小可行闭环（MVP）**  
   目标优先级是“可运行 + 可解释 + 可演示”，所以第一版选了：
   - 文档源：本地 `markdown` 文件
   - 检索：TF-IDF + cosine
   - 生成：Ollama（本地）+ 离线 fallback  
   这样能确保无外部服务依赖也能演示完整链路。

2. **按职责拆分代码，避免单文件脚本**  
   将系统拆成 ingestion / retriever / generator / pipeline / schema 五个层次。  
   好处是后续替换技术组件时，只改单模块，不影响整体流程。

3. **先保证“检索正确”，再谈“生成好看”**  
   RAG 的可靠性本质上取决于检索质量，所以先输出 top-k 和 score，保证“证据可见”。  
   生成层只在检索结果基础上回答，防止模型自由发挥。

4. **预留面向生产的升级路径**  
   从 Day-1 就把接口做成可替换：  
   - TF-IDF retriever 可替换为 embedding + vector DB  
   - CLI 入口可替换为 API 服务  
   - 简单评估可升级为标准评测集与监控平台

## 4. 系统逻辑（端到端流程）

你可以把系统逻辑讲成下面 6 步：

1. **加载知识库**  
   从 `data/kb/*.md` 读取文档。

2. **文本分块（Chunking）**  
   使用 `chunk_size=450`、`overlap=80`，兼顾上下文完整性和检索粒度。

3. **建立检索索引**  
   把 chunk 转成 TF-IDF 稀疏向量矩阵，作为“可查询索引”。

4. **查询检索（Top-K）**  
   对问题向量化后，与文档矩阵做 cosine similarity，取分数最高的前 `k` 个 chunk。

5. **构造提示词并生成**  
   将问题 + 检索片段（含 chunk_id/source/score）拼成上下文：
   - Ollama 可用：本地模型生成
   - Ollama 不可用：输出离线模板答案（仍附带检索证据）

6. **输出可解释结果**  
   最终打印：
   - 索引 chunk 数量
   - 检索命中列表（来源 + 分数）
   - 答案内容  
   这一步是面试里体现“工程可信度”的关键。

## 5. 关键设计取舍（为什么这么设计）

- **为什么用 Markdown 作为知识源**：简单、直观、便于你手动维护和演示。  
- **为什么先用 TF-IDF**：依赖少、运行快、结果可解释，适合面试现场稳定演示。  
- **为什么要有离线 fallback**：避免本地服务未启动或模型未拉取导致 Demo 翻车。  
- **为什么输出 score 和 source**：让答案“有证据可追溯”，突出 RAG 区别于纯 LLM 问答。  
- **为什么先做 retrieval eval**：定位问题更清晰，能区分“没检索到”还是“生成没组织好”。  

## 6. 安装与运行

### 6.1 创建环境并安装依赖

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 6.2 启用 Ollama 本地生成（无需 Key）

```bash
copy .env.example .env
```

1) 安装并启动 Ollama（本地）
```bash
ollama serve
```

2) 拉取模型（示例）
```bash
ollama pull qwen2.5:7b
```

3) 创建 `.env` 并配置：
- `OLLAMA_HOST=http://127.0.0.1:11434`
- `OLLAMA_MODEL=qwen2.5:7b`

如果 Ollama 未启动或模型不存在，系统会自动降级到离线演示模式。

### 6.3 运行问答

```bash
python main.py --question "RAG 的核心优势是什么？"
```

你会看到：
- Indexed chunks 数量
- 检索到的 chunk 列表（含 score）
- 最终答案

### 6.4 运行简单评估

```bash
python evaluate.py
```

## 7. 面试演示脚本（建议）

你可以按下面顺序讲，3-5 分钟足够完整：

1. **问题背景**：LLM 可能幻觉，知识更新慢。  
2. **解决方案**：RAG 先检索外部知识，再生成答案。  
3. **实现细节**：
   - 分块策略：`chunk_size=450`、`overlap=80`
   - 检索方案：TF-IDF + cosine（快速 baseline）
   - 生成策略：Ollama（本地）或 fallback（离线）  
4. **可解释性**：展示检索来源和分数。  
5. **评估思路**：先评检索命中，再评答案质量。  
6. **生产扩展方向**：
   - Dense embedding + 向量数据库
   - Rerank
   - Metadata filtering
   - 观测与评测平台

## 8. 常见追问答案（面试高频）

### Q1：为什么先用 TF-IDF，不直接上向量数据库？
- A：面试 Demo 先强调最小可行闭环，TF-IDF 无外部依赖、稳定且易解释。后续可无缝替换 retriever。

### Q2：怎么减少幻觉？
- A：限制模型“只能依据检索上下文作答”，并输出证据来源；若上下文不足则显式拒答。

### Q3：如何评估？
- A：拆成两层：检索层看 Recall@K / MRR，生成层看 Faithfulness / Answer Relevance。

---

如果你要，我还可以继续帮你升级成“更像生产系统”的版本（例如：FAISS、rerank、FastAPI 服务化、前端页面、Docker 化、LangSmith/LlamaIndex 评测集成）。
