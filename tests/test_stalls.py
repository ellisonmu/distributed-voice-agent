from voiceagent.analysis.stalls import filler_lengths, split_turn, summarize


def turn(filler, lead, stall_count, stall_total, tier="turbo"):
    return {"filler_text": filler, "t_first_audio": 1.0, "t_first_answer_audio": 1.0 + lead,
            "stall_count": stall_count, "stall_total_s": stall_total, "llm_model": tier,
            "t_start": 0.5, "error": None}


def test_post_filler_gap_is_separated_from_mid_answer_stalls():
    recs = [turn("One moment.", 1.5, 0, 0.0), turn("One moment.", 1.5, 0, 0.0),
            turn("One moment.", 3.5, 2, 2.4),  # 2.0 s after the line, then a 0.4 s pause mid-answer
            turn("", 0.0, 1, 0.3, tier="small"),  # no filler: every stall is mid-answer
            turn("Unique generated line.", 4.0, 1, 2.5)]  # length unknown
    lengths = filler_lengths(recs)
    assert lengths == {"One moment.": 1.5}
    post, mid_n, mid_s = split_turn(recs[2], lengths)
    assert abs(post - 2.0) < 1e-9 and mid_n == 1 and abs(mid_s - 0.4) < 1e-9
    assert split_turn(recs[3], lengths) == (None, 1, 0.3)
    assert split_turn(recs[4], lengths) == (None, 0, 0.0)

    row = summarize({"policy": "adaptive", "n_callers": 4, "warmup_s": 0, "duration_s": 10}, recs, lengths)
    assert row["split_turns"] == 4 and row["filler_turns"] == 3
    assert row["post_filler_stalled"] == 0.25 and row["mid_answer_stalled"] == 0.5
