# Thomas Wei: data/RAG and E2 slide content

Two slides for the team deck. Analysis checked against main revision
`131c390851f048be05b2df1cb55c50dc18cd27a7`; E2 configuration confirmed by Ellison
in the team chat on 2026-11-30.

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
questions but does not cover every eval question.

Sources: [Task 2](../README.md#task-2-data-and-rag),
[retrieval review](task2-retrieval-review.md).

## Slide 2 — E2: RAG raised judge scores, with slower tail answers

Same 16-GPU layout, adaptive policy, decision-loss router, fixed filler, eval set and
seed; 120 s per caller count. Only retrieval is intentionally changed.

| Callers | Judged turns off / on | Mean judge score off → on | First answer p95 off → on |
|---:|---:|---:|---:|
| 8 | 22 / 21 | 0.568 → 0.762 | 3.18 → 4.35 s |
| 32 | 82 / 83 | 0.610 → 0.669 | 2.65 → 4.40 s |

**At 32 callers:** quality +0.059; median answer start 1.96 → 1.99 s;
stalling turns 20.7% → 30.1%.

**Takeaway:** keep RAG as the default based on these runs; present the quality benefit
alongside the higher tail latency. These are descriptive, single-run results.

Speaker notes:

RAG off is job `62192070`; RAG on is `62192063`. Ellison confirmed the same adapter,
filler, eval set, duration and seed. Code differs by one unrelated config addition.
Quality is the 405B judge's mean: correct 1, partial 0.5, incorrect 0. It is not
human-verified accuracy or a statistically established gain. There is no off run at 64
callers, and these are closed-loop samples rather than paired question scores.
Ellison reported retrieval itself at about 0.2 ms off versus 32 ms on. That is much
smaller than the 1.75 s p95 answer-start difference at 32 callers: prompt processing,
route changes, queueing and playback also contribute. The 8B answer share changes
from 30.5% off to 45.8% on; the CSVs cannot isolate which mechanism caused the delay.

Sources: [E2 write-up](e2-rag.md),
[RAG-off CSV](../results/e2_rag_off_62192070.csv),
[RAG-on CSV](../results/e3_router_decision_loss_62192063.csv).
