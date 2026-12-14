
# Employee Policy Assistant Using Retrieval-Augmented Generation (RAG)

## 1. Project Overview

This project developed and evaluated an employee policy assistant
using 12 synthetic company policy documents for Apex Technologies Pvt. Ltd.

The objective was to compare:
1. Small LLM without RAG
2. Small LLM with RAG
3. Large LLM without RAG

## 2. Dataset

- Policy documents: 12
- Policy chunks: 71
- Development questions: 12
- Held-out test questions: 45
- Answerable test questions: 40
- Unanswerable test questions: 5

## 3. Experimental Configuration

- Small model: Qwen2.5-1.5B-Instruct
- Large model: Qwen2.5-7B-Instruct
- Embedding model: all-MiniLM-L6-v2
- Chunk size: 500
- Chunk overlap: 100
- Retrieval top-k: 3
- Large model quantization: 4-bit NF4

Model configurations were frozen before final held-out testing.

## 4. Final Test Results

| configuration         |   responses |   mean_semantic_similarity |   correct_abstention_rate_percent |   average_latency_seconds |   average_response_words |   citation_presence_percent |
|:----------------------|------------:|---------------------------:|----------------------------------:|--------------------------:|-------------------------:|----------------------------:|
| Small LLM without RAG |          45 |                     0.647  |                             77.78 |                     3.611 |                    78.02 |                         nan |
| Small LLM with RAG    |          45 |                     0.5455 |                             97.78 |                     2.548 |                   260.84 |                         100 |
| Large LLM without RAG |          45 |                     0.6721 |                             44.44 |                     6.054 |                    63.58 |                         nan |

## 5. Retrieval Evaluation

- Answerable test questions: 40
- Correct source retrieved in top 3: 38
- Recall@3: 95.0%

The retriever found at least one expected policy source for
38 out of 40 answerable test questions.

## 6. Key Findings

- Small LLM with RAG achieved the highest correct abstention rate.
- Small LLM with RAG had the lowest average response latency.
- Large LLM without RAG achieved the highest semantic similarity.
- Retrieval Recall@3 was 95%.
- RAG responses were longer on average than responses without RAG.
- Citation presence does not independently establish citation correctness.

## 7. Evaluation Limitations

The final held-out comparison uses automated semantic similarity,
abstention-pattern checks, latency, response length, and citation
presence. These metrics are not equivalent to human-verified factual
accuracy or citation correctness.

Human evaluation was conducted on the development set. The final
held-out test results should therefore be interpreted separately.

## 8. Conclusion

The experiments demonstrate the value of retrieval grounding for
employee policy question answering, particularly for abstention
behavior and access to relevant policy sources.

The small model with RAG provided the strongest correct abstention
rate and fastest response time in this experiment. However, semantic
similarity alone does not establish factual correctness, and further
human evaluation of held-out answers would strengthen the findings.

---
Generated: 2026-12-14 10:25
