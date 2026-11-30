# E2: Retrieval on vs. off

**Owner:** Thomas Wei. **Status:** analysis completed 2026-11-30 from the graded Perlmutter run summaries; run configuration confirmed by Ellison Murray in the team chat.

## Run

E2 asks whether retrieval changes answer quality and response latency under the adaptive policy. Job `62192070` used `RAG_KIND=none` at 8 and 32 concurrent callers. In the [16-GPU configuration](../configs/cluster_16gpu.yaml), FAISS retrieves up to three passages from the ASR transcript. The passages are available to the router and answering models. Turning retrieval off removes that context from both, so it can also change which tier answers.

RAG on is job `62192063`, the [16-GPU decision-loss router run](e3-router-filler.md) with short fixed filler. Ellison confirmed on 2026-11-30 that both jobs used the same configuration, `router-fsdp-decision` adapter, filler mode, eval set, duration (120 s) and seed. Their code revisions differ by one commit adding an unrelated configuration file. The README's older suggestion to compare E2 with E4 should be replaced: E4 used the earlier router and generated filler.

Ellison also confirmed retrieval was disabled in `62192070`: the retrieval step took approximately **0.2 ms off vs. 32 ms on**. These timing figures are his reported inspection of the run logs; the summary CSVs do not contain retrieval-stage timings. The direct retrieval overhead is much smaller than the observed changes in end-to-end answer latency, which also includes model processing, routing, queueing and playback.

## Results

Use only the `adaptive` rows at the two shared caller counts. Each cell lists **RAG off → RAG on**. The source tables are [job `62192070`](../results/e2_rag_off_62192070.csv) and [job `62192063`](../results/e3_router_decision_loss_62192063.csv), checked at repository revision `131c390851f048be05b2df1cb55c50dc18cd27a7`. Both have zero errors in these rows and all completed turns were judged. There is no RAG-off run at 64 callers.

| Callers | Judged turns | Mean quality | TTFA p95 | TTSA p50 | TTSA p95 | Turns with stalls |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 22 → 21 | 0.568 → 0.762 | 0.75 → 0.81 s | 2.00 → 2.41 s | 3.18 → 4.35 s | 22.7% → 57.1% |
| 32 | 82 → 83 | 0.610 → 0.669 | 0.91 → 1.19 s | 1.96 → 1.99 s | 2.65 → 4.40 s | 20.7% → 30.1% |

Quality is the mean score from the [405B judge](../results/README.md): 1 for correct, 0.5 for partial, 0 for incorrect. TTFA is time to first audible output, which can be filler. TTSA is time to first answer audio and includes any filler still playing. Stalls are the fraction of successful turns with at least one recorded playback stall.

## Findings and limitations

- **Higher judge scores, slower tail response with RAG on in these runs.** Mean quality was higher by 0.194 at 8 callers and 0.059 at 32. The p95 time to first answer audio was higher by 1.17 s and 1.75 s, respectively. At 32 callers, the median answer start changed by only 0.03 s, so the p95 change describes the slower turns rather than a typical delay.
- **Tier mix changed, too.** At 32 callers, the 8B share rose from 30.5% to 45.8% and the 405B share fell from 54.9% to 36.1%. Retrieval context is visible to both router and answer model. These summaries cannot isolate search time, prompt processing time or downstream routing effects.
- **Treat the differences as descriptive.** There is one run per configuration, with about 20 turns in each 8-caller row. The closed-loop runs need not complete the same sequence of questions, and the CSVs do not establish per-question pairing or statistical significance. There is no 64-caller RAG-off row. The quality numbers are judge scores, not human-verified accuracy.

**Conclusion:** the observed tradeoff supports keeping RAG as the default for this system: it scored higher at both tested loads, while the typical answer start at 32 callers stayed near 2 s. Report the higher tail latency and stall rate alongside quality. The small single-run samples do not establish how reliably the quality difference would reproduce.

The [Task 2 retrieval review](task2-retrieval-review.md) records why the 8,227-passage Genetics + metadata index was packaged as the default: it supplied explicit inheritance evidence on two dev probes, while several symptoms and treatment probes still lacked support. The dev probes and E2 answer scores measure different things.
