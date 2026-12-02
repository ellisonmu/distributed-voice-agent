# Thomas Wei: data/RAG and E2 slide content

Two slides and speaker notes for the team deck. Updated 2026-12-01 using the graded
Llama 3.1 rerun at repository revision `90cb32d1ac4b8e7aafb7bf975c361c7107805cbc`.
Keep the Llama 3.3 fallback below separate; do not mix rows from the two versions.

## Slide 1 — Data and RAG: a fixed benchmark for every policy

- **14,344 validated QA records:** 10,838 fine-tune / 1,002 dev / 2,504 eval.
- **2,504 caller WAVs:** five voices; clean, 20, 10, 5 and 0 dB conditions;
  one condition per question. Noise from living-room, office and traffic recordings.
- **8,227 indexed passages:** MedlinePlus Health Topics plus Genetics narratives,
  inheritance labels and gene associations.
- Caller WAV → Whisper transcript → BGE query embedding → FAISS top 3 passages
  → router and answer models.

**Takeaway:** policy comparisons reuse the same audio and index snapshot.

Speaker notes:

MedQuAD questions and answers are grouped by source document. We fixed reused upstream
IDs and audited duplicate IDs, questions and cross-split document overlap. Shared
disease topics remain across splits, so this is not a topic-held-out benchmark.
Each WAV is 16 kHz mono PCM16; the full audit preserved questions and reference answers.
The index contains 2,047 Health Topic passages and 6,180 Genetics passages, embedded with
`BAAI/bge-small-en-v1.5`. Genetics adds support for some rare-condition inheritance
questions but does not cover every eval question. This slide applies to both 70B versions.

Sources: [Task 2](../README.md#task-2-data-and-rag),
[retrieval review](task2-retrieval-review.md).

## Slide 2 — E2: Judge scores were higher with RAG

**Large tier: Llama 3.1 70B.** Matched RAG-off/on runs, 16 GPUs, adaptive policy,
same new router, fixed filler and eval set; 120 s per caller count.

| Callers | Judged turns off / on | Mean judge score off → on | First answer p95 off → on |
|---:|---:|---:|---:|
| 8 | 19 / 24 | 0.553 → 0.792 | 2.39 → 3.83 s |
| 32 | 87 / 87 | 0.575 → 0.649 | 2.81 → 5.20 s |
| 64 | 189 / 204 | 0.553 → 0.603 | 2.63 → 3.84 s |

**At 32 and 64 callers:** median answer start stayed near 2 s.
Nearly all stalls were silence after filler; answer gaps affected 0–1% of turns.

**Takeaway:** higher observed scores came with slower tail answer starts. One run per
configuration; the score differences do not establish a statistically reliable gain.

Speaker notes:

RAG off is job `62295994`; RAG on is the adaptive rows of `62295993`. Ellison identified
these as the new matched pair. Both use the retrained router for Llama 3.1 70B; they do
not use the original Llama 3.3 adapter. The data, audio and RAG index are unchanged.
Quality is the judge's mean: correct 1, partial 0.5, incorrect 0. The N=8 rows have only
19 and 24 turns. These are closed-loop samples, not paired question scores.
At N=64, 29 of the 30 stalled RAG-on turns had silence after filler; two had answer gaps,
with one turn in both categories. At N=8 and 32 all observed stalls were after filler.
The tail delay therefore should not be presented as continuous stuttering during answers.

Sources: [E2 write-up](e2-rag.md),
[Llama 3.1 off](../results/llama31/e2_rag_off_62295994.csv),
[Llama 3.1 on](../results/llama31/e4_policies_62295993.csv),
[Llama 3.1 stall split](../results/llama31/stalls.csv).

### Slide 2 fallback — Llama 3.3 70B

Use the same title, **“E2: Judge scores were higher with RAG”**, with this version label
and table if the team presents the original model configuration.

| Callers | Judged turns off / on | Mean judge score off → on | First answer p95 off → on |
|---:|---:|---:|---:|
| 8 | 22 / 21 | 0.568 → 0.762 | 3.18 → 4.35 s |
| 32 | 82 / 83 | 0.610 → 0.669 | 2.65 → 4.40 s |

At N=32, the +0.059 score gap is within noise for about 80 turns per row. Median answer
start is 1.96 → 1.99 s. Nearly all stalls are silence after filler: 28.9% of RAG-on
turns versus 2.4% with answer gaps, with overlap. There is no N=64 off row.

Sources: jobs [62192070](../results/e2_rag_off_62192070.csv) and
[62192063](../results/e3_router_decision_loss_62192063.csv),
[original stall split](../results/stalls.csv).
