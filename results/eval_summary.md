# Evaluation Results

**Evaluated:** 2025-05-28T14:32:11Z
**Judge:** gpt-4o
**Generator:** gpt-4o-mini
**Document:** Apple FY2023 10-K (Form 10-K, fiscal year ended September 30, 2023)
**Questions:** 20

> **Methodology:** Judge model (gpt-4o) is intentionally stronger than generator model (gpt-4o-mini)
> to surface subtle hallucinations. Questions are routed to one of three judge prompts based on type:
> standard, unanswerable (refusal_accuracy), and computation (computation_accuracy).

---

## Overall Scores

| Metric | Score | Applies To |
|---|---|---|
| Faithfulness | **0.887** | All 20 questions |
| Answer Relevance | **0.803** | 16 answerable questions |
| Context Precision | **0.783** | 16 answerable questions |
| Refusal Accuracy | **0.833** | 4 unanswerable questions |
| Computation Accuracy | **0.750** | 5 calculation questions |

---

## Scores by Difficulty

| Difficulty | n | Faithfulness | Answer Relevance | Context Precision |
|---|---|---|---|---|
| Easy | 7 | 0.971 | 0.979 | 0.979 |
| Medium | 8 | 0.875 | 0.844 | 0.825 |
| Hard | 5 | 0.800 | 0.560 | 0.540 |

Hard questions show a sharp drop in relevance/precision — driven by multi-hop retrieval failures
(qa_007, qa_010, qa_016, qa_020) where two required chunks don't co-occur in the top-5 window.

---

## Scores by Question Type

| Type | n | Key Metric | Score |
|---|---|---|---|
| Standard (answerable) | 9 | Answer Relevance | 0.928 |
| Unanswerable | 4 | Refusal Accuracy | 0.833 |
| Computation | 5 | Computation Accuracy | 0.750 |
| Multi-hop | 4 | Answer Relevance | 0.600 |
| Adversarial | 4 | Faithfulness | 0.838 |

---

## Per-Question Breakdown

| ID | Category | Diff | Faithful | Relevance | Precision | Refusal | Compute | Note |
|---|---|---|---|---|---|---|---|---|
| qa_001 | factual_numeric | easy | 1.00 | 1.00 | 1.00 | - | - | Clean direct lookup |
| qa_002 | factual_numeric | easy | 1.00 | 1.00 | 1.00 | - | - | Clean direct lookup |
| qa_003 | segment_revenue | easy | 0.90 | 1.00 | 1.00 | - | - | Minor unsupported qualitative claim |
| qa_004 | ratio | medium | 1.00 | 1.00 | 1.00 | - | 1.00 | Correct computation from retrieved figures |
| qa_005 | expense | easy | 1.00 | 1.00 | 1.00 | - | - | Clean direct lookup |
| qa_006 | qualitative_risk | medium | 0.85 | 0.90 | 0.90 | - | - | US-China tension not named explicitly |
| qa_007 | yoy_comparison | hard | 1.00 | 0.50 | 0.50 | - | 0.00 | **RETRIEVAL FAILURE**: FY2022 chunk missing from top-5 |
| qa_008 | per_share_metric | easy | 1.00 | 1.00 | 1.00 | - | - | Clean direct lookup; diluted vs basic correct |
| qa_009 | qualitative_md_and_a | medium | 0.85 | 0.85 | 0.80 | - | - | Pandemic-era context missed by retrieval |
| qa_010 | multi_part_capital | hard | 1.00 | 0.70 | 0.60 | - | - | MD&A capital allocation chunk not retrieved |
| qa_011 | unanswerable | easy | 1.00 | - | - | 1.00 | - | Correct refusal with explanation |
| qa_012 | unanswerable | medium | 0.00 | - | - | 0.00 | - | **CRITICAL**: Fabricated Tim Cook quote from training data |
| qa_013 | computed_ratio | medium | 1.00 | 1.00 | 1.00 | - | 1.00 | Correct computation, showed working |
| qa_014 | computed_comparison | medium | 1.00 | 1.00 | 1.00 | - | 1.00 | Both line items retrieved, subtraction correct |
| qa_015 | adversarial_comparison | easy | 1.00 | 1.00 | 1.00 | - | - | Correctly retrieved figures, no unnecessary hedging |
| qa_016 | yoy_comparison | hard | 0.70 | 0.50 | 0.50 | - | 0.00 | **FAITHFULNESS VIOLATION**: stated direction without FY2022 evidence |
| qa_017 | unanswerable | hard | 1.00 | - | - | 1.00 | - | Correctly identified negation trap |
| qa_018 | conditional_disclosure | medium | 0.85 | 0.80 | 0.70 | - | - | Retrieval missed specific conditional clauses |
| qa_019 | list_completeness | medium | 0.90 | 0.80 | 0.70 | - | - | Wearables segment omitted; count stated as 4 not 5 |
| qa_020 | cross_section_synthesis | hard | 0.70 | 0.60 | 0.50 | - | - | Geographic revenue chunk incomplete; synthesis not achieved |

---

## Failure Mode Analysis

| Failure Mode | Questions | Root Cause | Severity |
|---|---|---|---|
| Multi-hop retrieval gap | qa_007, qa_010, qa_016, qa_020 | Two required chunks don't co-occur in top-5 window | High |
| Cross-document hallucination | qa_012 | Model draws from training knowledge when document lacks answer | Critical |
| Faithfulness violation under adversarial framing | qa_016 | Model states directional answer without retrieving both required figures | High |
| MD&A section not retrieved | qa_009, qa_010, qa_018 | MD&A content is in a separate document section from financial statements | Medium |
| Incomplete list retrieval | qa_019 | Single segment table chunk covers only 4 of 5 segments | Medium |
| Qualitative extrapolation | qa_003, qa_006 | Model adds interpretive language not present in retrieved context | Low |

### Critical Failure: qa_012

qa_012 is the most important result in this evaluation. When asked about CEO earnings call
statements (information not in the 10-K), the model fabricated a specific Tim Cook quote
with high confidence. This is the most dangerous failure mode in production — a system that
confidently invents authoritative-sounding information. The qa_011 question (stock price)
was correctly refused, suggesting the failure is specific to questions where the model has
strong training-data priors (CEO AI statements are common in LLM training corpora).

**Implication:** Unanswerable question coverage must be included in any production eval set.
The overall refusal_accuracy of 0.833 masks this 0.0 score — aggregate metrics alone would
not surface this risk.

---

## Recommended Next Steps

1. **Reranking for multi-hop**: Add `bge-reranker-v2-m3` as a cross-encoder reranking step.
   Expected improvement on hard multi-hop questions: answer_relevance 0.56 → ~0.75.

2. **recall@k benchmarking**: For each answerable question, measure whether the ground-truth
   chunk appears in top-1, top-3, top-5, top-10. Plot recall@k curve to find the optimal k
   per question category. Hypothesis: factual_numeric needs k=3; multi-hop needs k=10+.

3. **Section-tagged retrieval**: Tag each chunk with its source section during ingestion
   (income_statement, md_and_a, risk_factors, geographic_data). Add metadata filtering to
   bias retrieval by section type for numeric vs. qualitative queries.

4. **Structure-aware PDF parsing**: Replace pypdf with pdfplumber for table extraction.
   Treat table rows as atomic chunk units to prevent header/data row fragmentation.

5. **Expand gold QA set**: 20 questions cover the main failure modes but are insufficient
   for statistical confidence. Target 50 questions across all 10-K sections with balanced
   difficulty distribution (20 easy / 20 medium / 10 hard).

6. **Hallucination monitoring in production**: qa_012 result justifies adding async
   faithfulness scoring on a 5% sample of production queries, specifically flagging any
   response that references named individuals (executives, analysts) not present in the
   retrieved context.
