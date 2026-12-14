# Employee Policy Assistant Using Retrieval-Augmented Generation (RAG)

An experimental employee-policy question-answering system that compares **small and large language models, with and without Retrieval-Augmented Generation (RAG)**. The project uses a synthetic company policy knowledge base for Apex Technologies Pvt. Ltd. and evaluates answer similarity, abstention behavior, retrieval quality, response latency, response length, and citation presence.

> **Project type:** Research / learning prototype implemented in Google Colab  
> **Domain:** Employee policy question answering  
> **Primary objective:** Study whether retrieving relevant policy passages helps a language model answer policy questions more responsibly.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Problem Statement](#2-problem-statement)
- [3. Objectives](#3-objectives)
- [4. Solution Approach](#4-solution-approach)
- [5. RAG Architecture](#5-rag-architecture)
- [6. Knowledge Base and Evaluation Dataset](#6-knowledge-base-and-evaluation-dataset)
- [7. Models and Technology Stack](#7-models-and-technology-stack)
- [8. Experimental Design](#8-experimental-design)
- [9. Evaluation Methodology](#9-evaluation-methodology)
- [10. Final Held-Out Test Results](#10-final-held-out-test-results)
- [11. Retrieval Evaluation](#11-retrieval-evaluation)
- [12. Development-Set Human Evaluation](#12-development-set-human-evaluation)
- [13. Key Findings and Interpretation](#13-key-findings-and-interpretation)
- [14. Project Structure](#14-project-structure)
- [15. How to Explore and Reproduce the Project](#15-how-to-explore-and-reproduce-the-project)
- [16. Limitations and Responsible Use](#16-limitations-and-responsible-use)
- [17. Future Improvements](#17-future-improvements)
- [18. Conclusion](#18-conclusion)

---

## 1. Project Overview

Employees often need quick answers about organizational policies, such as leave, attendance, workplace conduct, information security, expenses, and other internal procedures. Finding the correct clause in multiple policy documents can take time. A language model can make these documents easier to query, but a model answering from its pretrained knowledge may produce unsupported or outdated information.

This project investigates that problem through three controlled configurations:

1. **Small LLM without RAG** – answers using the language model without retrieving company policy passages.
2. **Small LLM with RAG** – retrieves relevant policy passages and supplies them as context to the small model.
3. **Large LLM without RAG** – answers without retrieval, using a larger language model as a comparison baseline.

The knowledge base represents a fictional organization, **Apex Technologies Pvt. Ltd.** All policy documents are synthetic and intended for experimentation; they are not official policies of a real organization.

The project is implemented as a Google Colab notebook. It builds a semantic retrieval index, generates responses for development and held-out test questions, evaluates the outputs, and produces a final technical report.

## 2. Problem Statement

A conventional language model does not automatically know the current internal rules of a particular organization. When asked questions about a company's policies, it may:

- Give a plausible answer that is not supported by the policy documents.
- Confuse general workplace practices with the organization's actual rules.
- Answer a question even when the required information is unavailable.
- Provide an answer without a verifiable policy source.

The central question explored in this project is:

**Does retrieving relevant policy information improve the reliability and behavior of employee-policy question answering compared with relying on a language model alone?**

The experiment also examines the trade-offs between model size, retrieval grounding, response time, answer similarity, and abstention.

## 3. Objectives

- Create a structured synthetic knowledge base containing 12 employee policy documents.
- Convert policy documents into smaller text chunks suitable for semantic retrieval.
- Generate vector embeddings and build a FAISS similarity-search index.
- Compare a small model with and without RAG.
- Compare the small model without RAG against a larger model without RAG.
- Separate development questions from held-out test questions.
- Freeze model configurations before final held-out evaluation.
- Evaluate retrieval quality independently from answer generation.
- Measure automated answer similarity, abstention behavior, latency, response length, and citation presence.
- Conduct human evaluation on the development responses.
- Document findings, limitations, and opportunities for improvement.

## 4. Solution Approach

The project follows a retrieval-and-generation workflow.

### Without RAG

The question is sent directly to the selected language model. The model generates a response without being supplied with retrieved passages from the synthetic company policy collection.

### With RAG

The question is converted into an embedding. FAISS searches the policy index for semantically similar chunks. The top retrieved passages are then included as context for the language model, which generates a response based on that context.

RAG does not retrain or fine-tune the language model. It supplies relevant external information at inference time.

### Why compare all three configurations?

| Configuration | What it helps investigate |
|---|---|
| Small LLM without RAG | Baseline behavior of a smaller model without policy retrieval |
| Small LLM with RAG | Effect of adding retrieved policy context to the same small-model family |
| Large LLM without RAG | Whether a larger model alone changes the baseline behavior |

This design helps separate the effect of retrieval from the effect of model size. It is an experimental comparison, not proof that one configuration will be best for every organization or dataset.

## 5. RAG Architecture

The RAG pipeline used in this project can be represented as follows:

```text
                 POLICY DOCUMENTS
                        |
                        v
              Text preprocessing
                        |
                        v
                Text chunking
             (size 500, overlap 100)
                        |
                        v
             Sentence embeddings
           all-MiniLM-L6-v2 (384-D)
                        |
                        v
                FAISS index
                        |
                        |
USER QUESTION            |
      |                  |
      v                  |
Question embedding       |
      |                  |
      +-------> Similarity search
                        |
                        v
              Top-3 policy chunks
                        |
                        v
             Context + user question
                        |
                        v
             Qwen2.5-1.5B-Instruct
                        |
                        v
                Generated answer
                        |
                        v
          Answer with source references
```

### Pipeline stages

1. **Document preparation:** The synthetic policy documents are loaded and preprocessed.
2. **Chunking:** Documents are divided into smaller passages so that relevant sections can be retrieved independently.
3. **Embedding generation:** Each chunk is converted into a numerical vector using the sentence-transformer embedding model.
4. **Index creation:** The vectors are stored in a FAISS index for similarity search.
5. **Question embedding:** A user's question is encoded using the same embedding model.
6. **Retrieval:** The index returns the three most relevant policy chunks.
7. **Context construction:** Retrieved passages are supplied to the small language model along with the question.
8. **Response generation:** The model generates a response using the supplied context and the configured instructions.

**Important:** Retrieval quality and answer quality are different. A relevant passage can be retrieved while the model still misinterprets it; similarly, a model may produce a semantically similar answer without having retrieved the correct policy source.

## 6. Knowledge Base and Evaluation Dataset

### 6.1 Synthetic policy knowledge base

The knowledge base contains **12 synthetic employee policy documents** created for the fictional organization Apex Technologies Pvt. Ltd.

The documents cover employee and organizational policy topics, including HR procedures, workplace expectations, information security, data handling, expenses, travel, budgeting, and invoice/payment processes.

The documents contain:

- **12** policy documents
- **312** numbered policy rules
- **26,293** total characters before chunking
- **71** generated text chunks

The documents are synthetic examples. They must not be treated as legally reviewed, organization-approved, or applicable to a real employer.

### 6.2 Chunking configuration

| Parameter | Value |
|---|---:|
| Chunk size | 500 |
| Chunk overlap | 100 |
| Number of chunks | 71 |
| Embedding dimensions | 384 |
| Retrieval top-k | 3 |

Chunk overlap preserves some surrounding context between adjacent passages. The top-3 setting means the retriever returns up to three candidate chunks for a query.

### 6.3 Evaluation questions

The evaluation dataset contains **57 questions**:

| Split | Number of questions | Purpose |
|---|---:|---|
| Development | 12 | Inspect behavior, compare configurations, and support development-stage evaluation |
| Held-out test | 45 | Final comparison after configuration freeze |
| **Total** | **57** | |

The held-out test set contains:

- 40 answerable questions
- 5 unanswerable questions

The policy documents are used as the retrieval knowledge source. Evaluation questions and reference answers are kept separate from the policy index so that the retriever is evaluated against policy content rather than retrieving the expected answers themselves.

## 7. Models and Technology Stack

### Language models

| Role | Model |
|---|---|
| Small model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Large model | `Qwen/Qwen2.5-7B-Instruct` |

The small model is used for both the no-RAG baseline and the RAG configuration. The larger model is used as a no-RAG comparison.

### Retrieval and supporting technologies

| Component | Technology / configuration | Purpose |
|---|---|---|
| Development environment | Google Colab | Notebook execution and experiment management |
| Programming language | Python | Data processing, retrieval, inference, and evaluation |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Convert text into 384-dimensional vectors |
| Vector search | FAISS `IndexFlatIP` | Similarity search over policy chunks |
| Chunking | 500 characters, 100 overlap | Prepare passages for retrieval |
| Retrieval | Top-3 | Select candidate policy passages |
| Large-model quantization | 4-bit NF4 | Reduce memory requirements for large-model inference |
| Compute | NVIDIA Tesla T4 GPU | Model inference and embedding workflow |

The recorded Colab GPU environment was a Tesla T4 with approximately 14.56 GB total GPU memory. The large model was loaded using 4-bit NF4 quantization for the experiment.

## 8. Experimental Design

The experiment compares three configurations on the same held-out question set.

| Experiment | Language model | Policy retrieval | Purpose |
|---|---|---|---|
| A | Qwen2.5-1.5B-Instruct | No | Small-model baseline |
| B | Qwen2.5-1.5B-Instruct | Yes | Small model with retrieved policy context |
| C | Qwen2.5-7B-Instruct | No | Larger-model baseline |

### Development and held-out testing

The development set contains 12 questions and was used for development-stage comparison and human evaluation.

After the model configurations were frozen, the 45 held-out questions were used for final automated testing. Each of the three configurations generated 45 responses, giving:

[
45 	imes 3 = 135 	ext{ held-out responses}
]

This separation is important: development results are not mixed with held-out test results, and the held-out test set is not used as a source of tuning feedback.

### Frozen model configurations

The project saved the frozen configuration files in:

- `outputs/small_model_frozen_config.json`
- `outputs/large_model_frozen_config.json`

These files preserve the recorded model settings used for the final comparison.

## 9. Evaluation Methodology

The project evaluates different parts of the system separately.

### 9.1 Retrieval evaluation

Retrieval evaluation checks whether the expected policy source appears among the top three retrieved chunks for an answerable question.

**Recall@3** is calculated as:

[
Recall@3 =
rac{	ext{Answerable questions with an expected source in top 3}}
{	ext{Total answerable questions}}
	imes 100
]

### 9.2 Automated answer evaluation

The final held-out comparison includes:

- **Mean semantic similarity:** Measures semantic resemblance between the generated response and the reference answer. It is not a direct factual-accuracy score.
- **Correct abstention rate:** A heuristic measure that checks whether the response appears to abstain appropriately for questions that cannot be answered from the available policy information.
- **Average response latency:** Average time recorded to generate a response.
- **Average response words:** Average number of words in generated responses.
- **Citation presence:** Checks whether a response contains a citation/reference marker. Presence alone does not verify whether the cited source supports the answer.

### 9.3 Human evaluation

Human evaluation was conducted on the 12-question development set. The evaluation dimensions included:

- Factual accuracy
- Completeness
- Handling of unsupported claims
- Abstention behavior
- Citation quality, where applicable

The development human-evaluation scores and held-out automated metrics are reported separately. The 45 held-out responses per configuration were generated and evaluated using automated measures; they should not be described as having completed human factual-accuracy scoring.

## 10. Final Held-Out Test Results

Each configuration generated 45 responses for the held-out test set.

| Metric | Small LLM without RAG | Small LLM with RAG | Large LLM without RAG |
|---|---:|---:|---:|
| Responses generated | 45 | 45 | 45 |
| Mean semantic similarity | 0.6470 | 0.5455 | **0.6721** |
| Correct abstention rate | 77.78% | **97.78%** | 44.44% |
| Average latency | 3.611 sec | **2.548 sec** | 6.054 sec |
| Average response words | 78.02 | 260.84 | 63.58 |
| Citation presence | N/A | 100% | N/A |

### Reading the results correctly

- The **large model without RAG** recorded the highest mean semantic similarity (0.6721) in this test.
- The **small model with RAG** recorded the highest heuristic correct abstention rate (97.78%).
- The **small model with RAG** also had the lowest average response latency (2.548 seconds).
- The RAG configuration produced longer responses on average (260.84 words).
- Citation presence was 100% for the RAG configuration, but this does not establish citation correctness or factual support.

These are observed results for this particular synthetic dataset, model setup, and evaluation procedure. They should not be generalized as universal model rankings.

## 11. Retrieval Evaluation

The held-out retrieval evaluation was conducted on the 40 answerable test questions.

| Retrieval measure | Result |
|---|---:|
| Answerable test questions | 40 |
| Questions with an expected source in top 3 | 38 |
| Recall@3 | **95.0%** |

The retriever found at least one expected policy source in the top three results for 38 of the 40 answerable questions.

This is a retrieval result. It does **not** mean that 95% of generated answers were factually correct. The language model's interpretation and use of retrieved passages must be evaluated separately.

Detailed results are saved in `outputs/held_out_test_retrieval_evaluation.csv`.

## 12. Development-Set Human Evaluation

Human evaluation was performed on the 12 development questions. The reported mean scores below are on a 0–2 scale.

| Evaluation dimension | Small LLM without RAG | Small LLM with RAG | Large LLM without RAG |
|---|---:|---:|---:|
| Factual accuracy | 0.25 | **1.667** | 0.4167 |
| Completeness | 0.25 | **1.583** | 0.4167 |
| Unsupported-claim handling | 1.833 | **1.917** | 1.25 |
| Abstention | 0.333 | **2.000** | 0.500 |
| Citation quality | N/A | 1.250 | N/A |

The development human-evaluation results indicate that, in this evaluation, the small model with RAG performed better across the listed dimensions than the two no-RAG configurations. Citation quality was assessed for the RAG configuration because the no-RAG configurations did not use retrieved policy citations.

These scores are development-set human judgments. They are not the same as the automated held-out metrics in the previous section.

## 13. Key Findings and Interpretation

### Finding 1 — Retrieval improved policy-source access

The retriever achieved 95.0% Recall@3 on the 40 answerable held-out questions. This indicates that the expected source was usually present among the retrieved candidates.

### Finding 2 — RAG showed stronger abstention behavior in this experiment

The small model with RAG achieved a 97.78% heuristic correct abstention rate, compared with 77.78% for the small model without RAG and 44.44% for the large model without RAG.

This suggests that retrieval context and the associated answer instructions helped the small model avoid answering some unanswerable questions. The measure is heuristic, so it should not be treated as a human-verified abstention judgment.

### Finding 3 — RAG was fastest in the recorded test

The small model with RAG had an average response latency of 2.548 seconds, lower than the small no-RAG baseline (3.611 seconds) and large no-RAG baseline (6.054 seconds).

These latency values are specific to the recorded environment and run; they are not guaranteed performance benchmarks.

### Finding 4 — A higher semantic-similarity score does not prove factual correctness

The large model without RAG had the highest semantic similarity score. However, it also had the lowest correct abstention rate. This illustrates why one metric cannot describe the complete behavior of a question-answering system.

### Finding 5 — Citation presence is not citation verification

The RAG responses contained citation markers, but a marker alone does not prove that the cited passage supports every statement. Citation faithfulness needs a separate source-support evaluation.

## 14. Project Structure

The repository is organized into a main notebook, source knowledge base, evaluation data, retrieval artifacts, and experiment outputs.

```text
Employee-Policy-Assistant-using-RAG/
│
├── Employee_Policy_Assistant_RAG.ipynb
│   └── Main Google Colab notebook for the complete workflow
│
├── README.md
│   └── Project documentation
│
├── knowledge_base/
│   └── Employee_Policy_Assistant_RAG_Policies/
│       ├── README.txt
│       └── 12 synthetic policy documents
│
├── evaluation/
│   └── Employee_Policy_RAG_Evaluation_Dataset/
│       ├── evaluation_questions.csv
│       ├── evaluation_questions.jsonl
│       └── README_Evaluation_Instructions.txt
│
├── vector_store/
│   ├── FAISS index
│   ├── chunk metadata
│   └── embedding configuration
│
├── models/
│   └── Reserved for model artifacts
│
├── app/
│   └── Reserved for a future application interface
│
└── outputs/
    ├── Final_Project_Report.md
    ├── Final_Project_Report.pdf
    ├── final_test_automated_comparison.csv
    ├── held_out_test_retrieval_evaluation.csv
    ├── small_llm_without_rag_test.csv
    ├── small_llm_with_rag_test.csv
    ├── large_llm_without_rag_test.csv
    ├── development comparison and evaluation files
    └── frozen model configuration files
```

The `app/` and `models/` directories are reserved for future extensions; this repository's implemented workflow is notebook-based.

## 15. How to Explore and Reproduce the Project

### Recommended environment

- A Google account with access to Google Colab
- Google Drive for persistent project storage
- A GPU runtime for practical model inference (the recorded experiment used a Tesla T4)
- Access to the Hugging Face model repositories used in the notebook
- The Python packages installed by the notebook's setup cells

### Open the notebook

1. Open the repository: [Employee Policy Assistant using RAG](https://github.com/Madhukunchala99/Employee-Policy-Assistant-using-RAG).
2. Open `Employee_Policy_Assistant_RAG.ipynb`.
3. Select **Open in Colab** if the GitHub/Colab option is available, or download the notebook and upload it to Google Colab.
4. Connect Google Drive when prompted so project artifacts can be stored persistently.
5. Select a GPU runtime where available.
6. Read the notebook's setup and configuration cells, then execute the workflow in order.

### Review the generated results

The `outputs/` directory contains the final report, held-out responses, automated comparison, retrieval evaluation, and frozen configuration files. Review the report alongside the CSV files rather than relying on a single headline metric.

**Reproducibility note:** Exact outputs, latency, and model behavior can vary with library versions, hardware, model revisions, runtime availability, and generation settings. The notebook and saved artifacts document the recorded experiment; rerunning it may require downloading model weights and rebuilding runtime resources.

## 16. Limitations and Responsible Use

This is an experimental educational prototype, not a production HR decision system.

1. **Synthetic policies:** The documents are fictional examples and are not official company policies or legal guidance.
2. **Limited dataset:** The knowledge base contains 12 documents and the held-out test set contains 45 questions. Results may change with larger or more diverse datasets.
3. **Automated semantic similarity:** Similarity is not equivalent to factual accuracy, policy compliance, or correctness.
4. **Heuristic abstention:** Phrase-based or heuristic abstention checks can misclassify responses.
5. **Citation presence:** The presence of a citation marker does not verify that the source supports the generated claim.
6. **Incomplete held-out human scoring:** Human evaluation was conducted on the development set. The held-out test comparison is automated and should be interpreted accordingly.
7. **Hardware and latency:** Performance measurements are specific to the Colab runtime and model-loading configuration used in the experiment.
8. **No production interface:** The implemented deliverable is a notebook-based workflow; the reserved app directory does not represent a deployed employee-facing application.
9. **No real employee data:** The synthetic dataset should not be interpreted as a validated or secure system for processing confidential employee records.

For real organizational use, policy owners would need to approve and maintain the source documents. The system would also require security controls, access management, audit logging, robust evaluation, human review for consequential decisions, and ongoing monitoring.

## 17. Future Improvements

Potential next steps include:

- Expand the policy knowledge base and add document versioning.
- Add more development and held-out questions, including paraphrases and multi-policy questions.
- Evaluate retrieval using additional metrics such as Precision@k, MRR, and nDCG.
- Add reranking to improve the ordering of retrieved passages.
- Evaluate citation correctness by checking whether each cited passage directly supports the associated claim.
- Conduct human evaluation on a representative sample of held-out responses.
- Use a structured answer format with source IDs and explicit uncertainty.
- Compare additional embedding models, chunk sizes, and retrieval strategies.
- Test prompt variations and generation settings under a controlled protocol.
- Build an employee-facing interface with authentication, role-based access, and secure document administration.
- Add automated regression tests so changes to documents, prompts, or models can be evaluated consistently.

## 18. Conclusion

This project developed a notebook-based employee policy assistant and compared three language-model configurations using a synthetic company policy knowledge base.

The experiment demonstrated how semantic retrieval can connect a user question to relevant policy passages and how RAG can be evaluated alongside no-RAG language-model baselines. In the recorded held-out test, the small model with RAG achieved the highest heuristic correct abstention rate and the lowest average latency. The large model without RAG achieved the highest mean semantic similarity. Retrieval Recall@3 was 95.0% on the answerable test questions.

The results also show why responsible evaluation must use multiple measures. Retrieval success, semantic similarity, abstention, latency, and citation presence each describe a different part of system behavior. None should be presented alone as proof of factual correctness.

Overall, the project provides a structured foundation for understanding, implementing, and evaluating a retrieval-augmented question-answering workflow for employee policy documents.

---

## Project Links

- **GitHub Repository:** https://github.com/Madhukunchala99/Employee-Policy-Assistant-using-RAG
- **Main Notebook:** [Employee_Policy_Assistant_RAG.ipynb](Employee_Policy_Assistant_RAG.ipynb)
- **Final Report (PDF):** [Final_Project_Report.pdf](outputs/Final_Project_Report.pdf)
- **Final Report (Markdown):** [Final_Project_Report.md](outputs/Final_Project_Report.md)

## Author

**Madhu Kunchala**

