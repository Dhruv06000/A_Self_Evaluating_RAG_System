# Research Evaluation Guide for Self-Evaluating RAG

To effectively evaluate this system and compare your results with existing research papers (e.g., RAGAS, RECALL, or RGB benchmarks), follow these steps.

## 1. Metric Definitions
Research papers typically look at the following metrics, which are now integrated into this system:

| Metric | Category | Description |
| :--- | :--- | :--- |
| **Faithfulness** | Generation | Measures how grounded the answer is in the retrieved context. High score = No hallucinations. |
| **Answer Relevancy** | Generation | Measures how well the answer addresses the actual question asked. |
| **Contextual Precision** | Retrieval | Measures if the most relevant chunks are ranked at the top. |
| **Contextual Recall** | Retrieval | Measures if the system retrieved all necessary info to answer the ground truth. |
| **F1-Score** | Factual | Measures token-level overlap between the answer and the ground truth. |
| **Exact Match (EM)** | Factual | Binary metric for strictly identical answers (after normalization). |

## 2. Standard Benchmarks
To compare with papers, you should evaluate on these standard datasets:
*   **MS-MARCO**: For technical passage retrieval.
*   **HotpotQA**: For multi-hop reasoning (where the answer is spread across multiple documents).
*   **SQuAD**: For reading comprehension.
*   **RGB (Retrieval-Augmented Generation Benchmark)**: Specifically designed to test RAG robustness.

## 3. How to Generate Your Results
1.  **Ingest Data**: Ensure your vector database is populated with the technical documentation.
    ```bash
    python -m src.ingestion.ingestion_pipeline
    ```
2.  **Run Baseline**: Establish the "standard" RAG performance.
    ```bash
    python -m src.evaluation.run_baseline_evaluation
    ```
3.  **Run Advanced Eval**: Run the Self-Evaluating RAG pipeline.
    ```bash
    python -m src.evaluation.run_evaluation
    ```
4.  **Generate Report**: Create the comparative table.
    ```bash
    python src/evaluation/generate_research_report.py
    ```

## 4. Comparing with Other Papers
When reading a research paper, look for their "Baseline" (usually a simple Dense Retrieval RAG) and their "Proposed Method". You can compare:
*   **Improvement Delta**: Instead of raw scores (which depend on the LLM used), compare the % improvement from Baseline to Advanced.
*   **Latency Trade-off**: Many papers sacrifice speed for accuracy. Document your system's latency increase to show a realistic engineering trade-off.
*   **Ablation Study**: You can disable components (like Reranking or BM25) in `src/config.py` and run evaluations to show the "Ablation" impact of each feature.

## 5. Recommended Evaluator
For research-grade results, using a stronger model as the "Judge" is recommended. While `mistral` via Ollama is used for local development, consider:
*   **Llama-3-70B** or **GPT-4o** for the final benchmark runs to ensure the evaluation is more accurate than the generation.
