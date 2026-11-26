# Task 3: Router dataset

**Owner:** Ellison Murray. **Status:** done 2026-11-25 (jobs `61952413`, `61979670`).

**Done when:** `train.jsonl` / `val.jsonl` exist in `$DATA_DIR/distill` with usable label counts,
and 20 filler lines have been spot-checked for medical claims.

## What the dataset is

The 8B routes each turn by the first word it writes: `ANSWER` (it answers), `ESCALATE` (the 70B
answers) or `EXPERT` (the 405B answers). MedQuAD has no difficulty labels, so a question's label
comes from how the models actually do on it:

| 8B answer | 70B answer | Label |
|---|---|---|
| correct | — | `ANSWER` |
| partial / wrong | correct | `ESCALATE` |
| partial / wrong | partial / wrong | `EXPERT` |

"Correct" is decided by an LLM judge that compares each spoken answer with MedQuAD's expert
reference answer, using the rubric `JUDGE_SYSTEM` in `voiceagent/analysis/judge.py`.
`EXPERT` means "beyond the 70B". The 405B's own answers are not generated here.

## Pilots (200 questions each, 70B as judge)

**Pilot 1 (strict prompt, job `61879739`).** The serving prompt then said "answer only from the
reference passages". The 70B declined 100 of 200 questions ("the passages don't cover this"), so
labels measured retrieval misses rather than question difficulty. Kept as
`distill-pilot-strict/`.

**Prompt change (commit `6cd4a00`).** Models now answer from the passages when they cover the
question, and otherwise from general medical knowledge, saying it is general information.
**The report must say that answers can come from model knowledge when retrieval misses.**

**Pilot 2 (loosened prompt, job `61887127`).** Kept as `distill-pilot-loose/`.

| | Pilot 1 (strict) | Pilot 2 (loose) |
|---|---|---|
| 70B declines | 100 / 200 | 38 / 200 |
| 8B correct / partial / wrong | 64 / 49 / 87 | 72 / 88 / 40 |
| 70B correct / partial / wrong | 17 / 36 / 83 | 20 / 84 / 24 |
| ANSWER / ESCALATE / EXPERT | 64 / 17 / 119 | 72 / 20 / 108 |

Most answers in pilot 2 were graded "partial", which pushes questions up a tier, so EXPERT stayed
above half.

## Is the judge trustworthy? Second-judge check

**Concern:** with the 70B as judge, the 70B grades its own answers (self-preference bias).

**Check:** in place of a hand check, a second, stronger judge regraded both answers for 100
random pilot-2 questions (seed 0), using the same rubric at temperature 0
(`training/crosscheck_labels.py`, `slurm/crosscheck_405b.sbatch`, job `61901991`).

| Second judge | |
|---|---|
| Model | `hugging-quants/Meta-Llama-3.1-405B-Instruct-AWQ-INT4` |
| Revision | `1954fc5977cde8271bd7fd3e9bbb827a7bdd3bcd` |
| Serving | vLLM 0.34.0, TP=4 × PP=2 on 2 nodes |
| Judge prompt SHA-256 | `56b7b0d5ffe8cacfcad0a36618ba3484037d15a3cb94f0250f2f21782e425dcc` |

| Answers graded | Rows | Exact agreement | Cohen's kappa |
|---|---|---|---|
| 8B | 100 | 84 % | 0.74 |
| 70B (its own) | 65 | 71 % | 0.48 |

70B judge (rows) vs. 405B judge (columns), on the 70B's answers:

| | correct | partial | incorrect |
|---|---|---|---|
| correct | 10 | 0 | 0 |
| partial | 14 | 30 | 0 |
| incorrect | 0 | 5 | 6 |

- Every disagreement is one step apart. The judges never split correct vs. incorrect.
- The 70B was *harsher* on its own answers than the 405B, never more lenient. The bias we
  worried about did not appear; the opposite did.
- 20 of 100 labels change under the 405B, mostly `EXPERT` → `ESCALATE` (11).
- Counting "partial" as correct would make 87 % of labels `ANSWER`, which would teach the router
  never to escalate. The rule stays as it is.

**Decision:** the full run uses the 405B as judge (`slurm/distill_label_405b.sbatch`). It never
grades its own answers, and agreement with the 70B judge was weakest exactly where the 70B
graded itself.

**Limitations to state in the report.** This is an AI cross-check, not a human one. Both judges
are Llama models, so they may share blind spots. Agreement between them is evidence of
consistency, not of correctness.

## Full run

`LIMIT=4000`, judge = 405B. The judge's model, revision and prompt hash are written to
`$DATA_DIR/distill/label_meta.json`; a resumed label stage refuses to mix judges.

Answers: job `61952413` (25 min, 1 node). Labels: job `61979670` (2 nodes), resuming the 474
labels left by job `61952414`. That job crashed when one long reference exceeded the 405B's
4,096-token context. Since then the judge sees at most the first 8,000 characters of a reference
(55 of 4,000 are longer), and one rejected request no longer stops the job. The 5 earlier labels
with long references were redone so every label used the same cap.

| | Count | Share |
|---|---|---|
| 8B correct / partial / wrong | 1,782 / 1,722 / 496 | |
| 70B correct / partial / wrong (when the 8B wasn't correct) | 546 / 1,415 / 257 | |
| `ANSWER` | 1,782 | 44.6 % |
| `ESCALATE` | 546 | 13.7 % |
| `EXPERT` | 1,672 | 41.8 % |
| Dropped (escalated, no filler passed the medical-claim check in 3 tries) | 31 | 0.8 % |
| Judge failures (no verdict) | 0 | |

`assemble` wrote **3,771 train / 198 val** rows (3,969 examples) to `$DATA_DIR/distill`. No label
is above 80 %, so no rebalancing was needed. `ESCALATE` is the smallest class; check per-class
routing accuracy in Task 4.

Recorded judge (`label_meta.json`): 405B AWQ INT4, revision `1954fc59…bcd`, vLLM 0.34.0, prompt
SHA-256 `56b7b0d5…5dcc`, temperature 0, `max_reference_chars` 8,000.

**Filler spot-check (20 random lines, seed 1): all pass.** Each names the topic and says the
assistant is looking it up. None states a symptom, cause, treatment or risk. Typical lines: "I'm
looking up information on Pyelonephritis for you." and "I'm checking the latest information on
centronuclear myopathy for you." The most specific one, "I'm checking on the diagnostic approaches
for Pityriasis lichenoides chronica.", still only names the topic.

## Reproduce

```bash
j=$(LIMIT=4000 sbatch --parsable -A $NERSC_ACCOUNT slurm/distill.sbatch)                # answers, 1 node
sbatch -A $NERSC_ACCOUNT --dependency=afterok:$j slurm/distill_label_405b.sbatch        # labels, 2 nodes
WORK=$DATA_DIR/distill-pilot-loose sbatch -A $NERSC_ACCOUNT slurm/crosscheck_405b.sbatch  # judge check
```

Both jobs are resumable: resubmit the same command after a time-out.
