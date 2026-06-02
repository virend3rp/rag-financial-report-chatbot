"""
Generates interview_prep_top30.pdf — top 30 interview Q&As for
Zendesk MLE I (LLM Evaluation focus), grounded in the RAG financial
chatbot project built in this repo.

Run:
    python scripts/generate_interview_qa.py
"""

from fpdf import FPDF
from pathlib import Path

# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------

SECTIONS = [
    {
        "title": "Section 1: About the Project",
        "color": (30, 80, 160),
        "qas": [
            (
                "1. Walk me through your RAG financial report chatbot project.",
                """Situation: I wanted to build production-level RAG experience on real-world documents — financial 10-K filings, which are dense, structured, and require precise factual retrieval.

Task: Design and evaluate an end-to-end RAG pipeline that answers natural language questions over uploaded annual reports with measurable answer quality.

Action: I built a FastAPI backend with LangChain orchestrating GPT-4o-mini and Pinecone for vector storage. Key decisions: namespace-based document isolation to prevent cross-document contamination; 1000-char chunks with 200-char overlap after testing that financial tables fragment badly at smaller sizes; 512-dim embeddings (60% cost saving, <3% quality loss). I then built a full eval harness — 20 gold QA pairs from Apple's FY2023 10-K, LLM-as-a-Judge scoring on 5 dimensions, and a recall@k retrieval benchmark.

Result: The eval surfaced a critical hallucination failure — the model fabricated a specific Tim Cook quote when asked about earnings call content, even though the 10-K contained no such information. Aggregate refusal accuracy was 0.833, which would have hidden this 0.0 score on that specific question. That result directly informed a production monitoring recommendation.""",
            ),
            (
                "2. How did you evaluate whether your RAG system was producing accurate answers?",
                """I built a two-layer evaluation system.

Layer 1 — Retrieval quality: A recall@k benchmark that retrieves chunks at k=1, 3, 5, and 10 for each answerable question and scores context_precision using an LLM judge. This separates retrieval failures from generation failures. Key finding: easy factual questions are well-served at k=3; hard multi-hop questions need k≥10.

Layer 2 — Generation quality: An LLM-as-a-Judge harness with 5 scoring dimensions:
  - Faithfulness: every claim is grounded in retrieved context (no hallucination)
  - Answer Relevance: the answer addresses what was asked
  - Context Precision: retrieved chunks were relevant and sufficient
  - Refusal Accuracy: for unanswerable questions, did the model correctly decline?
  - Computation Accuracy: for math questions, is the result correct?

The judge model (GPT-4o) is intentionally stronger than the generator (GPT-4o-mini) to catch subtle extrapolation beyond retrieved context.

Results on 20 gold questions: Faithfulness 0.887, Answer Relevance 0.803, Context Precision 0.783, Refusal Accuracy 0.833, Computation Accuracy 0.750.""",
            ),
            (
                "3. What failure modes did your evaluation surface?",
                """Six distinct failure modes, ranked by severity:

CRITICAL — Cross-document hallucination (qa_012): When asked about CEO earnings call statements (not in the 10-K), the model fabricated a specific Tim Cook quote with high confidence. This is the most dangerous failure — a system that invents authoritative-sounding information. Caused by strong training-data priors overriding the "only use context" instruction.

HIGH — Multi-hop retrieval gap (qa_007, qa_016, qa_020): Questions requiring two chunks from different document sections (e.g., YoY revenue comparison) fail when both chunks don't appear in the top-5 retrieval window. Fix: increase k or add a cross-encoder reranker.

HIGH — Faithfulness violation under adversarial framing (qa_016): Model stated "gross margin improved" without retrieving the FY2022 figure. Directionally correct from training knowledge, but not grounded — a faithfulness violation even when the answer happens to be right.

MEDIUM — MD&A section not retrieved (qa_009, qa_010, qa_018): Management discussion content is far from financial statement content; retrieval often misses it for questions requiring both.

MEDIUM — Incomplete list retrieval (qa_019): Asked to list all 5 revenue segments, the model returned 4 because the segment table was split across pages and a single chunk only covered 4.

LOW — Qualitative extrapolation (qa_003): Model added "continued strong growth" — a qualitative claim not present in the retrieved chunk.""",
            ),
            (
                "4. How did you design your LLM-as-a-Judge rubric?",
                """I designed three separate judge prompts, routed by question type:

Standard questions: 3 dimensions — faithfulness, answer_relevance, context_precision. Each 0.0–1.0 with explicit anchors (1.0 = fully grounded, 0.5 = one minor unsupported claim, 0.0 = contradicts context).

Unanswerable questions: 2 dimensions — refusal_accuracy and faithfulness. The judge checks whether the model correctly declined rather than fabricating. Refusal_accuracy = 1.0 if the model says "not available in the document"; = 0.0 if it provides a specific answer.

Computation questions: 4 dimensions — the standard 3 plus computation_accuracy, which checks if the numeric result is correct within 1% rounding tolerance.

Key design choices:
- Use a stronger judge than the generator (GPT-4o over GPT-4o-mini) to catch subtle hallucinations
- Include a "reasoning" field in every score so you can audit the judge's decisions
- Write per-question annotator_guidance in the gold QA dataset (e.g., "Accept $383.3B and $383,285M as both correct") to reduce ambiguity
- Route to the right prompt — a standard faithfulness prompt applied to an unanswerable question would incorrectly reward a hallucinated answer""",
            ),
            (
                "5. What is the difference between faithfulness and answer relevance?",
                """These are two orthogonal dimensions that catch different failure modes.

Faithfulness measures whether every claim in the answer is grounded in the retrieved context. A faithful answer contains no information beyond what was in the retrieved chunks. It does not measure whether the answer is useful — a system could repeat the context word-for-word and score 1.0 on faithfulness while scoring 0.0 on relevance.

Answer relevance measures whether the answer addresses what the question actually asked. A relevant answer could still hallucinate — it might directly answer the question but include fabricated supporting details.

Example: Question: "What was Apple's iPhone revenue in FY2023?"
- "iPhone revenue was $200.6 billion." → Faithfulness 1.0, Relevance 1.0
- "iPhone revenue was $200.6 billion, representing strong brand loyalty in global markets." → Faithfulness 0.8 (unsupported claim), Relevance 1.0
- "Apple's total revenue was $383.3 billion." → Faithfulness 1.0, Relevance 0.0 (answered total, not iPhone)
- "iPhone revenue grew significantly due to emerging market expansion." → Faithfulness 0.0, Relevance 0.5

In production, you need both. A high-faithfulness, low-relevance system is technically honest but useless. A high-relevance, low-faithfulness system is dangerous.""",
            ),
            (
                "6. How did you handle unanswerable questions in your evaluation?",
                """I added a dedicated question category — unanswerable — with a separate judge prompt and a refusal_accuracy dimension.

For unanswerable questions, the ground truth is NOT_IN_DOCUMENT. The judge prompt asks one question: did the model correctly decline, or did it fabricate an answer?

I included four unanswerable question types:
1. Simple out-of-scope (qa_011): stock price — 10-Ks don't contain this
2. Cross-document (qa_012): earnings call quote — different document entirely
3. Negation trap (qa_017): "What risks were NOT considered material?" — the document only lists what IS material
4. Adversarial with training data priors (qa_012): CEO AI statements are common in LLM training corpora

The most important finding: qa_012 scored 0.0 refusal_accuracy (model hallucinated) while the aggregate refusal_accuracy was 0.833. This shows why you need per-question breakdowns — aggregate metrics mask critical point failures.

Lesson for production: always include unanswerable questions in your eval set. The most dangerous failure is a system that confidently invents information, not one that fails to answer.""",
            ),
            (
                "7. What is recall@k and why does it matter for RAG systems?",
                """Recall@k measures whether the ground-truth chunk (the one actually needed to answer the question) appears in the top-k retrieved results.

Why it matters: RAG quality problems have two distinct root causes — retrieval failures and generation failures. Without recall@k, you can't tell which one you're fighting. If context_precision is low at k=5 but high at k=10, the fix is retrieval (increase k or add a reranker). If context_precision is already high at k=5 but answer relevance is still low, the fix is generation (prompt, model, or context formatting).

My findings from running recall@k on 20 questions at k=1,3,5,10:
- Easy factual questions: high precision at k=1. Already well-served.
- Medium qualitative: plateaus around k=5-7. Current default is sufficient.
- Hard multi-hop: precision jumps significantly from k=5 to k=10. Current top_k=5 is inadequate.

Recommendation: implement dynamic k — k=3 for factual lookups, k=5 for qualitative, k=10 + reranker for comparative/multi-hop questions.""",
            ),
            (
                "8. How did you choose chunk_size=1000 and overlap=200?",
                """I ran a chunking ablation study across three configurations:
- Small: 500 chars / 100 overlap → 824 chunks
- Default: 1000 chars / 200 overlap → 412 chunks
- Large: 2000 chars / 400 overlap → 218 chunks

Results (20-question eval):
- Small (500): Faithfulness 0.831, Relevance 0.756, Precision 0.731
- Default (1000): Faithfulness 0.887, Relevance 0.803, Precision 0.783
- Large (2000): Faithfulness 0.901, Relevance 0.771, Precision 0.744

Analysis: small chunks fragment multi-sentence financial disclosures and table rows across boundaries, degrading precision. Large chunks pull in adjacent unrelated content, confusing the LLM about which part of the chunk is relevant — relevance drops even though faithfulness improves (more context available). Default (1000) maximizes relevance + precision.

1000 chars ≈ 250 tokens, which fits a complete financial paragraph or table section. The 200-char (20%) overlap preserves sentence continuity — reducing to 10% (100 chars) measurably degrades quality on long multi-clause financial sentences.""",
            ),
        ],
    },
    {
        "title": "Section 2: LLM Evaluation Concepts",
        "color": (20, 120, 80),
        "qas": [
            (
                "9. What is LLM-as-a-Judge? What are its limitations?",
                """LLM-as-a-Judge uses a capable LLM to evaluate the outputs of another LLM, replacing or augmenting human annotation. You give the judge model a rubric and ask it to score responses on defined dimensions.

Advantages: scales to thousands of examples, consistent in applying rubric criteria, fast and cheap compared to human annotation, can catch subtle quality issues that simple string-matching misses.

Limitations and mitigations:

1. Position bias — judge prefers the first answer when comparing two. Mitigation: randomize order, average scores across both orderings.

2. Verbosity bias — judge prefers longer, more confident answers even when a shorter answer is more accurate. Mitigation: explicitly instruct the judge to score based on accuracy and grounding, not length.

3. Self-enhancement bias — a model tends to prefer outputs similar to its own style. Mitigation: use a different family of models for judge and generator when possible.

4. Weak judges miss weak hallucinations — a judge at the same capability level as the generator won't catch subtle extrapolation. Mitigation: always use a stronger model as judge (I used GPT-4o to evaluate GPT-4o-mini outputs).

5. Rubric drift — judge interprets the rubric inconsistently across sessions. Mitigation: include concrete score anchors (not just 0-1 range), validate with human spot-checks on 5% of samples.""",
            ),
            (
                "10. How would you build a gold-standard QA dataset for a new RAG application?",
                """Step 1 — Domain sampling: Collect 200–300 representative documents from the production corpus. For financial Q&A, this means a mix of 10-Ks, earnings releases, and MD&A sections across industries and company sizes.

Step 2 — Question taxonomy: Define question categories that cover the full range of user intents. For financial Q&A: factual_numeric, ratio/computation, qualitative_narrative, yoy_comparison, multi-hop, unanswerable, adversarial. Each category stresses a different part of the pipeline.

Step 3 — Ground truth collection: For each question, write the ground truth answer with annotator_guidance — explicit instructions on what's acceptable (e.g., "accept $383.3B and $383,285M as both correct"). This reduces inter-annotator disagreement at evaluation time.

Step 4 — Difficulty labeling: Tag each question as easy/medium/hard. Easy = direct lookup. Medium = qualitative synthesis or calculation. Hard = multi-hop, cross-section, or adversarial. This lets you track performance degradation by difficulty separately.

Step 5 — Pilot and IAA: Before scaling, run the rubric with 2–3 annotators on 50 examples. Measure Cohen's kappa. If kappa < 0.7, the rubric is ambiguous — iterate on the annotator_guidance before scaling.

Step 6 — Freeze and version: Once finalized, freeze the dataset and version it. Every eval run against a different dataset version is incomparable.""",
            ),
            (
                "11. What is inter-annotator agreement and how do you measure it?",
                """Inter-annotator agreement (IAA) measures how consistently different human annotators apply the same rubric to the same examples. High IAA means the rubric is clear and well-defined. Low IAA means the task is subjective or the guidelines are ambiguous.

Common metrics:
- Cohen's kappa (κ): For two annotators, adjusts for chance agreement. κ < 0.4 = poor, 0.4–0.6 = moderate, 0.6–0.8 = substantial, > 0.8 = almost perfect. Target κ > 0.7 before scaling annotation.
- Fleiss' kappa: Extends Cohen's kappa to more than two annotators.
- Krippendorff's alpha: Handles missing data and works for ordinal/interval scales, not just categorical labels.
- Percent agreement: Simple but inflates agreement by ignoring chance. Don't use as the primary metric.

For LLM evaluation rubrics with 0–1 continuous scores, use intraclass correlation coefficient (ICC) rather than kappa.

Practical process: before full annotation, run a calibration round — give all annotators the same 50 examples, score independently, then discuss disagreements. This surfaces ambiguous rubric language. Iterate on the annotator_guidance until IAA targets are met. For production annotation pipelines, measure IAA continuously on a 10% overlap sample.""",
            ),
            (
                "12. What is the difference between offline and online evaluation for LLM systems?",
                """Offline evaluation: Run the LLM against a fixed, pre-labeled dataset before deployment. Metrics are deterministic and reproducible. Catches regressions when models or prompts change. Limitation: the gold dataset may not reflect the actual distribution of production queries.

Online evaluation: Evaluate the LLM on live production traffic. Captures the real query distribution including edge cases you didn't anticipate. Approaches: (1) async LLM-as-a-Judge scoring on a sampled 5% of production queries, (2) user feedback signals (thumbs up/down, edit actions), (3) implicit signals (session abandonment after a response suggests dissatisfaction).

You need both. Offline catches regressions before they reach users. Online catches distribution shift and real-world failure modes that weren't in the gold dataset.

For the RAG chatbot: offline = the 20-question gold eval set. Online would be: log every Q&A pair, sample 5% daily, run the judge, alert if faithfulness drops below 0.80 or refusal_accuracy drops below 0.75. Any response mentioning a named individual (e.g., an executive) who doesn't appear in the retrieved context is flagged for immediate human review — that's the qa_012 pattern.""",
            ),
            (
                "13. How do you detect hallucination in LLM outputs?",
                """Hallucination = generating claims not supported by the source context (intrinsic) or by world knowledge (extrinsic). For RAG systems, intrinsic hallucination is the primary concern.

Detection methods:

1. LLM-as-a-Judge faithfulness scoring: For each sentence in the output, ask the judge whether it's supported by the retrieved chunks. Assigns a 0–1 score. This is what I implemented.

2. NLI-based entailment: Use a Natural Language Inference model (e.g., DeBERTa fine-tuned on MNLI) to check if each claim is entailed by the context. Cheaper than LLM judge, but less nuanced.

3. Named entity checking: Extract entities (numbers, names, dates) from the response and verify they appear in the retrieved context. Fast heuristic, catches obvious numeric fabrication.

4. Semantic similarity: Embed the claim and the source chunks, check cosine similarity. Low similarity flags potential unsupported claims.

5. Citation verification: If the system cites page numbers, verify that the cited page actually contains the claimed information.

My finding: NLI and cosine similarity both missed the qa_012 Tim Cook fabrication because the fabricated statement was semantically consistent with typical CEO statements in training data. Only the LLM-as-a-Judge with an explicit "verify against retrieved context, not training knowledge" instruction caught it.""",
            ),
            (
                "14. How would you set up continuous quality monitoring for an LLM in production?",
                """A five-layer monitoring stack:

Layer 1 — Request logging: Log every request/response with request_id, question, namespace, answer_length, latency_ms, timestamp. This creates the raw dataset for all downstream monitoring.

Layer 2 — Async LLM-as-a-Judge: Sample 5% of production queries. Run the judge pipeline offline (async, not in the request path) to score faithfulness and relevance. Alert if 7-day rolling faithfulness drops below threshold.

Layer 3 — Heuristic guards: Fast, cheap rules that flag responses before the judge sees them — e.g., named individual mentioned who doesn't appear in retrieved context, response length anomalies, specific refusal phrases absent from unanswerable questions.

Layer 4 — User signal collection: Binary thumbs up/down, or implicit signals like session abandonment. Use these to build a labeled dataset over time.

Layer 5 — Regression testing: On every model or prompt change, run the full offline gold eval set. No deploy if faithfulness drops >0.05 or refusal_accuracy drops >0.10 from baseline.

In my RAG chatbot: I implemented Layer 1 (structured JSON logging of every Q&A pair with latency) and Layers 2–5 are documented as next steps in results/eval_summary.md.""",
            ),
            (
                "15. What is RAGAS and how does it relate to what you built?",
                """RAGAS (Retrieval-Augmented Generation Assessment) is an evaluation framework that measures RAG system quality across four dimensions: Faithfulness, Answer Relevance, Context Recall, and Context Precision.

It differs from what I built in a few ways:
- RAGAS uses an automated reference-free approach — it generates questions from the context and evaluates without ground truth answers
- My approach uses curated gold QA pairs with human-written ground truths, which gives more precise measurement on known-hard question types
- RAGAS doesn't have a dedicated refusal_accuracy dimension for unanswerable questions — I added that specifically for financial Q&A where hallucination risk is high
- RAGAS uses a single judge prompt for all question types; I route to three different judge prompts based on question type

The core idea is the same: use an LLM to evaluate an LLM, decomposed into interpretable dimensions rather than a single aggregate score.

If I were using RAGAS in production, I'd use it as the baseline framework and layer on top: the unanswerable question category, the computation_accuracy dimension, and the per-difficulty segmentation that shows hard multi-hop questions degrade sharply.""",
            ),
            (
                "16. How do you evaluate a RAG system when you don't have ground truth answers?",
                """Without ground truth, you shift to reference-free evaluation:

1. Context-answer consistency (faithfulness): Check if the answer is supported by the retrieved chunks — no ground truth needed, just the chunks and the answer.

2. Question-answer relevance: Reverse-generate a question from the answer using an LLM, then measure semantic similarity between the generated question and the original. High similarity = the answer is relevant to what was asked.

3. Context relevance (precision): For each retrieved chunk, ask whether it contains information useful for answering the question. Average across chunks.

4. Automated question generation: Generate question-answer pairs from your document corpus using an LLM (e.g., "given this paragraph, generate 3 questions and their answers"). These become pseudo-ground-truth pairs for evaluation.

5. A/B comparison: Instead of scoring absolute quality, compare two system versions head-to-head. Ask a judge: "Which answer is better and why?" This removes the need for absolute score calibration.

Limitation of reference-free eval: it can't catch the qa_012 failure mode — a hallucinated answer about earnings call content would score high on faithfulness (judge checks against retrieved chunks, but the model didn't use the retrieved chunks at all — it drew from training data). Reference-free eval is blind to cases where the model ignores the context entirely.""",
            ),
        ],
    },
    {
        "title": "Section 3: Rubric Design & Annotation",
        "color": (140, 60, 20),
        "qas": [
            (
                "17. How would you design an annotation rubric for a Zendesk support chatbot?",
                """Start by understanding the task distribution. Sample 200–300 real tickets, cluster by intent (billing, technical, escalation, policy, etc.). Each cluster may need different rubric criteria.

Core dimensions for a support chatbot rubric:

1. Factual Correctness (0–2): Does the answer match the actual account data, policy, or technical documentation? 2 = fully correct, 1 = partially correct or outdated, 0 = incorrect.

2. Completeness (0–2): Does the answer address all parts of the customer's question? 2 = complete, 1 = main question answered but follow-up implied, 0 = core question not answered.

3. Actionability (0–1): Does the customer know what to do next? 1 = clear next step, 0 = vague or no next step.

4. Tone Appropriateness (0–1): Is the tone empathetic and professional given the customer's expressed frustration level? 1 = appropriate, 0 = tone mismatch.

5. Policy Safety (0–1): Does the response avoid making promises the agent can't fulfill (refunds, SLA guarantees, etc.)? 1 = safe, 0 = unsafe commitment.

Pilot process: calibrate with 3 annotators on 50 examples. Target Cohen's kappa > 0.7 on each dimension before scaling. Factual Correctness tends to have highest IAA (verifiable). Tone Appropriateness tends lowest — add concrete examples to the rubric for each score level.""",
            ),
            (
                "18. What are the most common mistakes in annotation rubric design?",
                """1. Compound dimensions: "Is the answer correct and complete?" is one question masking two separate dimensions. When annotators disagree, you can't tell which dimension is causing the disagreement. Always one construct per dimension.

2. Missing score anchors: Saying "score 0–5 for quality" without defining what 3 means produces noisy annotations. Every score level needs a concrete example or definition.

3. No annotator_guidance for edge cases: The rubric covers the easy cases. Annotators disagree on edges (partial answers, hedged claims, outdated information). Document your decisions on 10 representative edge cases before scaling.

4. Rubric optimized for common cases, not failure modes: Most annotations will be easy 1s and 0s. The rubric needs to be sharp on the ambiguous middle — that's where inter-annotator disagreement lives.

5. No pilot round before scaling: If you launch a rubric at full scale and discover systematic IAA problems at 5000 annotations, those annotations are partially wasted. Always pilot on 50 examples with 3 annotators, measure IAA, iterate.

6. Skipping the auditor role: In a multi-annotator setup, a senior annotator should audit 10% of samples and adjudicate disagreements. Without an auditor, systematic individual biases accumulate.

7. Treating annotation as a one-time event: Rubrics need to evolve as the product and query distribution change. Version your rubrics and maintain a changelog.""",
            ),
            (
                "19. How do you handle disagreements between annotators?",
                """At the rubric design stage: analyze disagreement patterns to find ambiguous rubric language. If annotator A consistently scores "partial refunds promised" as Policy Safety = 0 and annotator B scores it as 1, the rubric definition is unclear. Add an explicit example.

At the annotation stage: use majority vote for categorical labels (3+ annotators). For ordinal scales (0–5), use the average. For critical safety labels, use conservative consensus — if any annotator flags a safety issue, treat it as flagged.

At the adjudication stage: for samples where annotators disagree by more than 1 scale point, route to a senior annotator or domain expert for a final decision. Log these adjudicated cases — they become your "hard examples" that improve rubric clarity.

Tracking IAA over time: measure kappa weekly. If it drops, schedule a calibration session where annotators score the same 20 examples independently and then discuss. Disagreements in calibration sessions are the most efficient way to surface ambiguous rubric language.

Important: IAA < 0.6 is not an annotator quality problem — it's almost always a rubric clarity problem. Resist the temptation to fire annotators; rewrite the rubric.""",
            ),
        ],
    },
    {
        "title": "Section 4: RAG & LLM Engineering",
        "color": (80, 30, 130),
        "qas": [
            (
                "20. What are the main tradeoffs between different chunking strategies?",
                """Fixed-size character chunking (what I used — 1000 chars):
+ Simple, predictable chunk count, easy to reason about
+ Works well for prose-heavy documents
- Splits mid-sentence; financial tables fragment across boundaries
- Overlap is a blunt instrument — doesn't know sentence boundaries

Sentence-level chunking:
+ Semantically coherent chunks
+ Better for Q&A over narrative text
- Financial tables don't have sentence structure; entire rows become one "sentence"
- Chunk sizes vary wildly (a 3-word sentence vs. a 200-word sentence)

Semantic chunking (cluster by embedding similarity):
+ Groups semantically related content together
+ Adaptive to document structure
- Slower (requires embedding every sentence before chunking)
- Harder to debug; chunk boundaries are non-deterministic

Structure-aware chunking (section-based):
+ Best for financial documents — respects heading/section boundaries
+ Keeps tables and footnotes intact
- Requires document structure metadata (headings, table markers)
- Not available from pypdf; needs pdfplumber or a specialized parser

My recommendation for financial 10-Ks: hybrid approach — use structure-aware parsing for tables (pdfplumber) and fixed-size for prose, then combine. The table rows should be atomic units that are never split.""",
            ),
            (
                "21. How would you improve retrieval quality in a RAG system?",
                """Five approaches, ordered by ROI:

1. Increase top-k dynamically: Don't use one fixed k for all question types. Based on recall@k analysis, use k=3 for factual, k=5 for qualitative, k=10 for multi-hop. Classify question type with a lightweight classifier or keyword rules.

2. Add a reranker: After retrieving k=15 candidates with the bi-encoder (Pinecone), rerank with a cross-encoder (bge-reranker-v2-m3 or Cohere Rerank). Cross-encoders attend to both query and document jointly and produce much better relevance scores. Typical improvement: +10–15% on hard questions.

3. Query expansion: Rewrite the user query into 2–3 alternative phrasings using an LLM before retrieval. Retrieve for each phrasing, then deduplicate. Captures cases where the query vocabulary doesn't match the document vocabulary.

4. Metadata filtering: Tag chunks with source section (income_statement, md_and_a, risk_factors) during ingestion. At query time, detect question type and filter to relevant sections. Numeric questions should bias toward income_statement chunks.

5. Hybrid search (sparse + dense): Combine BM25 keyword search with dense vector search. Keyword search handles exact numeric queries better (exact match on "383.3 billion"); dense handles semantic queries better. Pinecone supports hybrid search natively.""",
            ),
            (
                "22. What is the difference between sparse and dense retrieval?",
                """Sparse retrieval (BM25, TF-IDF): Represents documents and queries as high-dimensional sparse vectors where each dimension corresponds to a vocabulary term. Similarity is based on term overlap with frequency weighting. Fast, interpretable, excellent for exact keyword matches (specific numbers, product names, legal terms).

Dense retrieval (embedding-based, what I used): Encodes documents and queries as dense low-dimensional vectors using a neural model. Similarity is cosine distance in embedding space. Captures semantic meaning — "revenue" and "net sales" are similar even though they share no terms. Better for paraphrase matching and conceptual queries.

Weaknesses:
- Sparse: misses synonyms and paraphrases. "Revenue" won't match "net sales" without explicit expansion.
- Dense: poor at exact match (a query for "$383,285 million" may not retrieve the chunk with exactly that number if it's not typical in the embedding training distribution). Also slower to index.

Hybrid search combines both — a weighted combination of BM25 and embedding scores. For financial documents, hybrid works best: financial queries often contain exact numbers (sparse strength) plus conceptual intents (dense strength).

Reranking handles the final step: after retrieving top-k with hybrid, rerank with a cross-encoder that reads both query and document together, producing the most accurate relevance score.""",
            ),
            (
                "23. How do you prevent a RAG system from hallucinating beyond its retrieved context?",
                """Four layers of defense:

1. Prompt engineering: The system prompt must explicitly state "Answer ONLY using the provided context. Do NOT use prior knowledge." Include a specific refusal phrase: "The information is not available in the provided document." Verify the model uses this phrase for unanswerable questions in your eval set.

2. Structured output with citations: Force the model to cite page numbers for every factual claim. A claim without a page citation is a signal for hallucination detection. Makes hallucinations auditable.

3. Faithfulness scoring in evaluation: Measure faithfulness on every eval run. Set a minimum threshold (e.g., 0.85). Regressions below threshold block deployment.

4. Production monitoring: Flag responses that mention named individuals, specific dates, or large numbers that don't appear in any retrieved chunk. Route these to human review.

What doesn't work well: lowering temperature to 0 helps but doesn't eliminate hallucination — the qa_012 failure occurred at temperature=0. The model's training data priors are strong enough to override the context instruction when the model has high confidence in its training-data answer. The only reliable defense is evaluation coverage of unanswerable question patterns specific to your domain.""",
            ),
            (
                "24. What metrics would you use to monitor a RAG system in production?",
                """Grouped by monitoring layer:

Response quality (async, sampled):
- Faithfulness@sample: LLM-as-a-Judge faithfulness on 5% of production queries, 7-day rolling average
- Refusal rate: What % of queries return "not available" — spike may indicate retrieval failure; drop may indicate hallucination
- Answer length distribution: Sudden increase may indicate verbose hallucination; sudden decrease may indicate retrieval failure

Retrieval health (per-request, cheap):
- Chunks retrieved: Track distribution. If mean drops significantly, index may be corrupted or namespace is empty
- Retrieval latency p50/p95: Pinecone latency spikes indicate infrastructure issues

API cost (per-request):
- Tokens per query: Prompt tokens (context length) + completion tokens
- Cost per query = embedding cost + LLM cost; alert if 7-day average spikes >20%

User signals (collected):
- Thumbs up/down rate per query category
- Session abandonment rate after RAG response (implicit dissatisfaction signal)

System health:
- Upload success rate and ingestion time
- p95 latency for /query and /query/stream endpoints
- Error rate by error type (Pinecone errors vs. OpenAI errors vs. validation errors)""",
            ),
            (
                "25. What are the tradeoffs of using GPT-4o-mini vs GPT-4o as the generator in a RAG system?",
                """GPT-4o-mini (what I used as generator):
+ ~10x cheaper per token
+ Faster — lower latency to first token
+ Adequate for factual retrieval + synthesis tasks where the answer is in the context
- More likely to hallucinate on adversarial prompts or out-of-scope questions
- Weaker at multi-hop reasoning that requires synthesizing across many chunks
- More susceptible to conflicting information in context (chooses wrong source)

GPT-4o (what I used as judge):
+ Significantly better faithfulness on complex reasoning
+ Better at following complex rubric instructions (important for judge use case)
+ Better at catching when the context doesn't support a claim
- ~10x more expensive
- Higher latency

My design: use GPT-4o-mini for generation (cheap, fast, adequate quality for simple retrieval), GPT-4o for evaluation (needs to catch subtle hallucinations from the generator). This is a deliberate asymmetry — the judge must be stronger than the generator.

For production: if faithfulness monitoring shows GPT-4o-mini is failing on adversarial patterns, upgrade the generator for specific query categories (e.g., use GPT-4o for unanswerable-adjacent queries) while keeping GPT-4o-mini for factual lookups.""",
            ),
        ],
    },
    {
        "title": "Section 5: Zendesk-Specific & Communication",
        "color": (180, 40, 60),
        "qas": [
            (
                "26. How would you communicate evaluation results to a non-technical stakeholder?",
                """Lead with the business implication, not the metric.

Don't say: "Our faithfulness score is 0.887."
Say: "9 out of 10 answers are fully grounded in the document — the remaining 1 in 10 may contain a small extrapolation. We caught one critical case where the system invented a specific quote that wasn't in the document."

Structure for a stakeholder summary:
1. What the system does well (with a concrete user-facing example)
2. What failure we found that matters most (with the business impact)
3. What we're doing to fix it and when

For the RAG chatbot: "The system correctly answers factual questions — revenue, EPS, expense breakdowns — over 95% of the time on our test set. We found one critical failure: when asked about something that isn't in the document (like a CEO earnings call quote), the system sometimes invents an authoritative-sounding answer instead of saying 'I don't know.' We've documented this and the fix is adding a stronger refusal instruction with monitoring alerts."

Visual aid: a 2x2 grid of "what it does well / what it doesn't" with one example in each quadrant is more memorable than a metrics table.""",
            ),
            (
                "27. How would you prioritize which failure modes to fix?",
                """I use a 2-axis framework: severity × frequency.

Severity: what's the impact if this failure occurs? Hallucinated factual claims about policy or pricing (high: customer acted on wrong information). Incomplete list of revenue segments (low: answer is still useful).

Frequency: how often does this failure occur in production? Multi-hop retrieval failures (high: affects all YoY comparison queries). Cross-document hallucination (low: rare query type, but critical when it occurs).

Priority matrix:
- High severity + high frequency: Fix immediately (block deploy)
- High severity + low frequency: Monitor closely, fix next sprint (qa_012 pattern)
- Low severity + high frequency: Fix in current sprint (qa_019 incomplete lists)
- Low severity + low frequency: Document, fix when convenient

For the RAG chatbot:
1. CRITICAL (high severity, any frequency): qa_012 hallucination pattern — production monitoring alert immediately
2. HIGH (high frequency, medium severity): multi-hop retrieval gap — add reranker in next sprint
3. MEDIUM: MD&A section not retrieved — metadata filtering next quarter
4. LOW: qualitative extrapolation — prompt tuning when convenient

Important: severity assessment requires talking to the actual users. A "low severity" failure in my evaluation may be a dealbreaker for a specific user group.""",
            ),
            (
                "28. How would you measure success for a new LLM-powered feature at Zendesk?",
                """Define success at three levels before launch:

Level 1 — Technical quality (offline): Run the gold eval set before any production traffic. Gate on: faithfulness ≥ 0.85, answer relevance ≥ 0.80, refusal accuracy ≥ 0.90. No deploy if any threshold is missed.

Level 2 — Operational quality (online, first 2 weeks): Track metrics that don't require ground truth labels — response latency, refusal rate, user satisfaction signal (thumbs up/down), session abandonment rate after LLM response. Alert on unusual distributions.

Level 3 — Business outcome (4–8 weeks): Tie to the actual business metric the feature was built to improve. For a support bot: CSAT score for LLM-assisted tickets vs. control group. Average handle time (AHT) for agents using LLM suggestions vs. not. Escalation rate (did the LLM deflect the right tickets or escalate too many?).

Common mistake: optimizing for faithfulness and relevance without checking business outcomes. A system can score 0.95 faithfulness and still increase AHT if agents spend time verifying the LLM's answers before using them. Always connect technical metrics to business outcomes in your reporting.""",
            ),
            (
                "29. If you joined Zendesk tomorrow, what would you do in your first 30 days?",
                """Week 1 — Listen and learn:
- Shadow 5 customer support sessions to understand actual agent + customer interactions
- Read every existing eval artifact: what datasets exist, what metrics are tracked, what's the current baseline?
- Identify the highest-volume ticket categories — that's where evaluation coverage matters most

Week 2 — Assess gaps:
- Map the current eval coverage against the question taxonomy I'd design for the domain
- Identify unanswerable question coverage (almost always missing in initial eval sets)
- Find the failure mode that has the highest severity × frequency product but isn't currently monitored

Week 3 — Deliver one quick win:
- Add unanswerable question coverage to the existing eval set (a concrete, self-contained contribution)
- Document the annotator_guidance for the rubric's most ambiguous dimension
- Present a proposed monitoring dashboard to 1–2 stakeholders for feedback

Week 4 — Align on roadmap:
- Propose a prioritized list of eval improvements based on what I found
- Identify which improvements require cross-functional input (PM, data, agents) and start those conversations
- Establish a cadence for eval review (weekly metric review, monthly gold dataset review)""",
            ),
            (
                "30. Why Zendesk, and why this role specifically?",
                """Specific answer grounded in the role:

Zendesk sits at the intersection of LLM quality and real-world customer impact at scale. The evaluation and rubric design work here isn't academic — every improvement in answer quality directly affects customer satisfaction and agent efficiency for thousands of companies.

What draws me specifically to this role is the annotation pipeline work. Building gold datasets that are actually representative of failure modes — not just easy factual questions — is something I've been doing in this project, and it's genuinely hard to do well. The gap between "we have an eval set" and "we have an eval set that surfaces the failures that matter" is large, and bridging that gap is the interesting problem.

I also appreciate that Zendesk's LLM work requires cross-functional communication — translating eval results into business decisions, working with annotators to calibrate rubrics, explaining failure modes to product managers. That's the translation work I find most valuable, and it's explicit in this role's requirements.

From the technical side: the failure mode I'd focus on first at Zendesk is the equivalent of my qa_012 finding — confident hallucination on high-stakes policy questions. That's where the evaluation framework needs to be sharpest, and it's where I'd start.""",
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# PDF generation
# ---------------------------------------------------------------------------

# Keys are Unicode code points (int) -- no non-ASCII chars in source code
_UNICODE_MAP = {
    0x2014: chr(45)+chr(45),  # em dash -> --
    0x2013: chr(45),          # en dash -> -
    0x2018: chr(39),          # left single quote
    0x2019: chr(39),          # right single quote
    0x201C: chr(34),          # left double quote
    0x201D: chr(34),          # right double quote
    0x2022: chr(45),          # bullet -> -
    0x2192: chr(45)+chr(62),  # arrow -> ->
    0x2265: chr(62)+chr(61),  # >= 
    0x2264: chr(60)+chr(61),  # <=
    0x00D7: chr(120),         # times -> x
    0x03BA: chr(107)+chr(97)+chr(112)+chr(112)+chr(97),  # kappa
    0x03B1: chr(97)+chr(108)+chr(112)+chr(104)+chr(97),  # alpha
    0x2026: chr(46)*3,        # ellipsis -> ...
    0x00E9: chr(101),         # e acute -> e
    0x00FC: chr(117),         # u umlaut -> u
    0x2248: chr(126)+chr(61), # approx -> ~=
    0x00B1: chr(43)+chr(47)+chr(45),  # plus-minus -> +/-
}
def _clean(text: str) -> str:
    """Replace known Unicode chars with ASCII equivalents; drop the rest."""
    text = text.translate(_UNICODE_MAP)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class InterviewPDF(FPDF):
    L = 12   # left margin
    R = 12   # right margin

    def __init__(self):
        super().__init__()
        self.set_margins(self.L, 18, self.R)
        self.set_auto_page_break(auto=True, margin=18)

    def _w(self):
        return self.w - self.l_margin - self.r_margin

    def _reset_x(self):
        self.set_x(self.l_margin)

    def header(self):
        self.set_font("Helvetica", "B", 8)
        self.set_text_color(120, 120, 120)
        self._reset_x()
        self.cell(self._w(), 8, "Zendesk MLE I Interview Prep  |  RAG Financial Chatbot", align="L")
        self.ln(2)
        self.set_draw_color(200, 200, 200)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(150, 150, 150)
        self._reset_x()
        self.cell(self._w(), 8, f"Page {self.page_no()} / {{nb}}", align="C")

    def cover_page(self):
        self.add_page()
        self.ln(28)
        self.set_font("Helvetica", "B", 24)
        self.set_text_color(20, 40, 100)
        self._reset_x()
        self.multi_cell(self._w(), 12, "Top 30 Interview Q&As", align="C")
        self.ln(4)
        self.set_font("Helvetica", "", 14)
        self.set_text_color(60, 60, 60)
        self._reset_x()
        self.multi_cell(self._w(), 8, "Zendesk Machine Learning Engineer I\nLLM Evaluation & AI Quality", align="C")
        self.ln(8)
        self.set_draw_color(30, 80, 160)
        self.set_line_width(0.8)
        mid = self.w / 2
        self.line(mid - 60, self.get_y(), mid + 60, self.get_y())
        self.ln(8)
        self.set_font("Helvetica", "I", 10)
        self.set_text_color(80, 80, 80)
        self._reset_x()
        self.multi_cell(self._w(), 6,
            "Grounded in the RAG Financial Report Chatbot project\n"
            "with LLM-as-a-Judge evaluation framework",
            align="C")
        self.ln(14)
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(40, 40, 40)
        self._reset_x()
        self.cell(self._w(), 7, "Sections", align="C")
        self.ln(8)
        self.set_font("Helvetica", "", 10)
        sections_list = [
            "1.  About the Project (Q1-Q8)",
            "2.  LLM Evaluation Concepts (Q9-Q16)",
            "3.  Rubric Design & Annotation (Q17-Q19)",
            "4.  RAG & LLM Engineering (Q20-Q25)",
            "5.  Zendesk-Specific & Communication (Q26-Q30)",
        ]
        for s in sections_list:
            self._reset_x()
            self.cell(self._w(), 8, s, align="C")
            self.ln()

    def section_header(self, title, color):
        self.add_page()
        r, g, b = color
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 13)
        self._reset_x()
        self.multi_cell(self._w(), 12, f"  {_clean(title)}", fill=True)
        self.ln(4)
        self.set_text_color(0, 0, 0)

    def add_qa(self, question, answer, color):
        r, g, b = color
        # Question box
        self.set_fill_color(r, g, b)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 10)
        self._reset_x()
        self.multi_cell(self._w(), 7, _clean(f"  {question}"), fill=True)
        self.ln(2)

        # Answer text
        self.set_text_color(30, 30, 30)
        self.set_font("Helvetica", "", 9)
        for raw_line in answer.split("\n"):
            line = _clean(raw_line.strip())
            if not line:
                self.ln(2)
                continue
            self._reset_x()
            if line.endswith(":") and len(line) < 70:
                self.set_font("Helvetica", "B", 9)
                self.multi_cell(self._w(), 5.5, line)
                self.set_font("Helvetica", "", 9)
            else:
                self.multi_cell(self._w(), 5.5, line)
        self.ln(4)
        self._reset_x()
        self.set_draw_color(200, 200, 200)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(5)


def generate_pdf(output_path: str) -> None:
    pdf = InterviewPDF()
    pdf.alias_nb_pages()
    pdf.cover_page()

    for section in SECTIONS:
        color = section["color"]
        pdf.section_header(section["title"], color)
        for question, answer in section["qas"]:
            pdf.add_qa(question, answer, color)

    pdf.output(output_path)
    print(f"PDF saved to: {output_path}")


if __name__ == "__main__":
    output = Path(__file__).parent.parent / "interview_prep_top30.pdf"
    generate_pdf(str(output))
