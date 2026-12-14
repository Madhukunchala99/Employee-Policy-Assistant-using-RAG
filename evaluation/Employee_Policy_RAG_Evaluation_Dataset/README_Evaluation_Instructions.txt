EMPLOYEE POLICY ASSISTANT USING RAG
Evaluation Dataset – Version 1.0

Contents: evaluation_questions.csv, evaluation_questions.jsonl, and this README.

Dataset: 57 questions total; 12 development questions for tuning and 45 held-out test questions.
Coverage: direct facts, procedures, exceptions, multi-passage questions and unanswerable questions.
Each question has a verified reference answer, supporting SYN source IDs and answerability.

Evaluation protocol:
1. Tune retrieval, chunking and prompts using ONLY the development split.
2. Keep held_out_test sealed until tuning and system design are complete.
3. Reference answers were prepared from the synthetic policies, not model responses.
4. NEVER add evaluation questions or reference answers to the document collection or vector index.
5. Index only the 12 SYN-01 to SYN-12 policy documents.
6. Run the same held-out questions against each model configuration with comparable instructions.
7. Record model outputs, retrieved source IDs, latency, correctness and unsupported claims separately.
8. For unanswerable questions, the expected behaviour is to say the policy collection does not specify the information, not to invent an answer.

Answerability:
- answerable: enough information exists in the policy collection.
- unanswerable: the requested fact is absent. A related source ID may be listed if the policy discusses the topic but omits that detail.

All documents and questions are fictional and for educational experimentation only.
