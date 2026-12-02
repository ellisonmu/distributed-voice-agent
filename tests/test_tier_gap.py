"""E8's paired 70B vs. 405B pipeline, run end to end against the mock OpenAI-compatible server."""
import asyncio
import json

from tests.test_offline import URL, with_llm
from voiceagent.analysis import tier_gap


def test_sign_test():
    assert tier_gap.sign_test(0, 0) == 1.0
    assert tier_gap.sign_test(5, 5) == 1.0
    assert abs(tier_gap.sign_test(10, 0) - 2 / 1024) < 1e-12


def test_paired_counts_wins_and_rescues():
    s = {"large": {"a": 0.0, "b": 1.0, "c": 0.5}, "turbo": {"a": 1.0, "b": 1.0, "c": 0.0}}
    p = tier_gap.paired(s, ["a", "b", "c", "missing"])
    assert p["n"] == 3 and (p["turbo_better"], p["turbo_worse"], p["tie"]) == (1, 1, 1)
    assert p["large_wrong"] == 1 and p["turbo_on_large_wrong"] == 1.0


def test_end_to_end(tmp_path):
    src = tmp_path / "retrieved.jsonl"
    src.write_text("".join(json.dumps({
        "key": f"q{i}", "question": "What is asthma?", "answer": "Asthma is a chronic lung disease.",
        "passages": [{"title": "Asthma", "text": "A lung disease.", "score": i / 10}]}) + "\n" for i in range(9)))
    work = tmp_path / "e8"
    tier_gap.sample(work, str(src), 6, seed=0)

    async def go():
        for tier in tier_gap.TIERS:
            for rag in tier_gap.RAG:
                await tier_gap.answer(work, tier, rag, URL, tier, concurrency=4)
        await tier_gap.judge(work, "405b", URL, "j1", concurrency=4)
        await tier_gap.judge(work, "70b", URL, "j2", concurrency=4)

    asyncio.run(with_llm(go()))
    assert len(open(work / "judgments_405b.jsonl").readlines()) == 24
    rep = tier_gap.report(work, ["405b", "70b"])
    assert rep["n_questions"] == 6 and set(rep["judges"]) == {"405b", "70b"}
    assert rep["judges"]["405b"]["rag_on"]["n"] == 6
    assert sum(t["n"] for t in rep["judges"]["405b"]["rag_on_by_retrieval_tercile"]) == 6
    assert rep["judge_agreement"]["n"] == 24
    tier_gap.print_report(rep)
