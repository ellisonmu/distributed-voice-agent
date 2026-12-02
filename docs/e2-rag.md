# E2: Retrieval on vs. off

**Owner:** Thomas Wei. **Status:** updated 2026-12-01 with the graded Llama 3.1 70B rerun and review feedback. The original Llama 3.3 70B comparison is preserved below as the fallback.

## What changed

E2 compares the adaptive policy with FAISS retrieval enabled and with `RAG_KIND=none`. Retrieval uses the ASR transcript to find up to three MedlinePlus passages and supplies them to both the router and answer models. Disabling retrieval can therefore change both the answers and the routing mix.

The new comparison uses **Llama 3.1 70B** for the large tier: RAG-off job `62295994` versus the `adaptive` rows of RAG-on job `62295993`. Ellison identified these as the matched pair in the team chat on 2026-11-30: the same newly trained router and fixed filler, at **8, 32 and 64 callers**. The eval set, audio and index are unchanged. Each configuration runs for 120 s on the 16-GPU layout.

The new pair must be compared within this version. The original pair below used Llama 3.3 70B and its earlier router; comparing an old off row against a new on row would change more than retrieval.

## Llama 3.1 70B results

Source tables: [RAG off, job 62295994](../results/llama31/e2_rag_off_62295994.csv) and [RAG on, job 62295993](../results/llama31/e4_policies_62295993.csv), checked at repository revision `90cb32d1ac4b8e7aafb7bf975c361c7107805cbc`. Use only the adaptive rows and shared caller counts. All these rows have zero errors, and every completed turn has a judge score. The RAG-on N=1 row has no RAG-off counterpart and is excluded.

Each cell lists **RAG off → RAG on**.

| Callers | Judged turns | Mean judge score | TTFA p95 | TTSA p50 | TTSA p95 | Turns with stalls |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 19 → 24 | 0.553 → 0.792 | 0.66 → 0.88 s | 2.03 → 2.45 s | 2.39 → 3.83 s | 15.8% → 45.8% |
| 32 | 87 → 87 | 0.575 → 0.649 | 0.93 → 1.13 s | 2.04 → 2.00 s | 2.81 → 5.20 s | 19.5% → 28.7% |
| 64 | 189 → 204 | 0.553 → 0.603 | 0.93 → 1.20 s | 1.99 → 1.99 s | 2.63 → 3.84 s | 8.5% → 14.7% |

The judge score averages correct = 1, partial = 0.5 and incorrect = 0. TTFA is time to first audio, which can be filler. TTSA is time to first answer audio, including any filler still playing. These scores are not human-verified accuracy.

## Findings

- **Judge scores were higher with RAG in the observed runs.** The differences are +0.239, +0.075 and +0.050 at 8, 32 and 64 callers. These are descriptive differences, not statistically established gains. The N=8 rows have only 19 and 24 judged turns, and there is one run per configuration.
- **Median answer start stayed near 2 s at 32 and 64 callers, while the tail was slower with RAG.** TTSA p95 was higher by 2.39 s at 32 callers and 1.21 s at 64. At 8 callers, the median and p95 were higher by 0.42 s and 1.44 s. The summaries do not isolate prompt processing, routing, queueing or playback as the cause.
- **Routing changed as well as answer quality.** At 32 callers, the 8B share was 21.8% off versus 43.7% on, and the 405B share was 51.7% versus 37.9%. Since the router also sees retrieved passages, this is a system-level retrieval comparison rather than a fixed-tier answer test.

## Stalls: mainly silence after filler

The [new stall breakdown](../results/llama31/stalls.csv) separates waiting after filler ends from gaps between answer clips. Percentages below use all successful turns in the row as the denominator.

| Callers | Any stall off → on | Silence after filler off → on | Gap inside answer off → on |
|---:|---:|---:|---:|
| 8 | 15.8% → 45.8% | 15.8% → 45.8% | 0% → 0% |
| 32 | 19.5% → 28.7% | 19.5% → 28.7% | 0% → 0% |
| 64 | 8.5% → 14.7% | 8.5% → 14.2% | 0% → 1.0% |

Nearly all stalled turns are the silence after the short filler, not gaps inside the answer. At N=64 with RAG on, 30 of 204 turns stalled: 29 had post-filler silence and two had an answer gap, with one turn in both groups. The categories overlap, so their percentages need not sum to the overall stalled fraction. The split uses the recovery method described in [E3](e3-router-filler.md), not independently recorded filler-end timestamps.

## Fallback: Llama 3.3 70B

Preserve this original pair for the fallback presentation: [RAG off, job 62192070](../results/e2_rag_off_62192070.csv) versus [RAG on, job 62192063](../results/e3_router_decision_loss_62192063.csv). Ellison confirmed the same `router-fsdp-decision` adapter, configuration, filler mode, eval set, 120 s duration and seed; the code differs by one unrelated configuration-file addition. The older E4 run `62103919` is not the matched baseline because it used a different router and generated filler.

| Callers | Judged turns off → on | Mean judge score off → on | TTFA p95 off → on | TTSA p50 off → on | TTSA p95 off → on | Stalled off → on |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 22 → 21 | 0.568 → 0.762 | 0.75 → 0.81 s | 2.00 → 2.41 s | 3.18 → 4.35 s | 22.7% → 57.1% |
| 32 | 82 → 83 | 0.610 → 0.669 | 0.91 → 1.19 s | 1.96 → 1.99 s | 2.65 → 4.40 s | 20.7% → 30.1% |

The +0.059 score difference at N=32 is within noise for roughly 80 turns per row; it should not be described as a demonstrated quality improvement. The [original stall breakdown](../results/stalls.csv) likewise shows mainly post-filler silence: at N=8 all stalls are post-filler waits; at N=32, RAG-on post-filler stalls are 28.9% of turns versus 2.4% with answer gaps, with overlap. RAG off has no answer gaps at either load. There is no N=64 RAG-off row in this version.

For this original pair, Ellison reported retrieval-stage times of about 0.2 ms off versus 32 ms on from his log inspection. Those figures are not in the summary CSVs and are not measurements of the Llama 3.1 rerun.

## Interpretation and limits

The two model versions both show higher observed judge scores with retrieval and slower tail answer starts. The single-run, closed-loop samples need not contain identical completed questions, even with a shared eval set and seed. No paired significance test or repeat-run uncertainty is available from these summaries. Present the scores, delays and stall split together; do not claim that RAG guarantees a quality gain or that the two versions isolate the effect of changing the 70B alone.

The [Task 2 retrieval review](task2-retrieval-review.md) records why the 8,227-passage Genetics + metadata index was packaged as the default: it supplied inheritance evidence on two dev probes while several symptoms and treatment probes still lacked support. Those probes are separate from the judged E2 answer results. The data/RAG slide stays the same because both experiment versions use the same data, audio and index.
