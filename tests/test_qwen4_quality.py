"""Protect paired scores and the historical fixture selection without model access."""
import hashlib
import json
from pathlib import Path

import pytest


def test_top1_hits_and_reference_agreement_are_distinct():
    import numpy as np
    from tools.flash_next.qwen4_logits import score

    # Both runs prefer token 0 everywhere, including the row with no next label.
    rows = np.array([[2.0, 1.0]] * 3, dtype=np.float32)
    result = score([1, 1, 0], rows, rows.copy())
    assert result["top1_agreement"] == 1.0
    assert result["next_token_hits"] == 1 and result["next_tokens"] == 2
    assert result["next_token_accuracy"] == 0.5


@pytest.fixture
def quality(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "bench/n1x"))
    import qwen4_quality
    return qwen4_quality


def test_tool_scoring(quality, monkeypatch):
    task = next(t for t in quality.tasks() if t[0] == "tool1")

    def run(args, stop):
        def reply(url, body):
            msg = {"content": task[3]}
            if "tool_choice" in body:
                msg = {"tool_calls": [{"id": "a", "function": {"name": "stock", "arguments": json.dumps(args)}}]}
            else:
                assert body["messages"][-1]["tool_call_id"] == "a"
            return dict(model="m", usage=dict(completion_tokens=2, prompt_tokens=10),
                        choices=[dict(message=msg, finish_reason=stop)])
        monkeypatch.setattr(quality, "request", reply)
        return quality.evaluate("local", "m", task, 11)

    ok = run(task[4], "stop")
    assert ok["success"] and ok["completion_tokens"] == 4
    wrong = run({}, "stop")
    assert wrong["invalid_call"] and not wrong["success"]
    truncated = run(task[4], "length")
    assert truncated["truncated"] and not truncated["success"]


def test_pairing_keeps_seeds_together(quality, tmp_path):
    import qwen4_paired as paired
    spec = quality.SPEC
    path = tmp_path / "scores"
    rows = [dict(version=spec["version"], suite="pilot", model="a", task=t, seed=s, success=False,
                 category="test", truncated=False, invalid_call=False, completion_tokens=5)
            for t in spec["pilot"] for s in spec["seeds"]]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    a = paired.load(path)
    b = {key: dict(r, model="b", success=key[0] == spec["pilot"][0]) for key, r in a.items()}
    result = paired.compare(a, b)["all"]
    assert result["improved"] == 1 and result["delta_success"] == pytest.approx(1 / len(spec["pilot"]))
    assert result["baseline"]["tokens_per_success"] is None
    rows[-1] = rows[0]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="duplicated"):
        paired.load(path)


def test_reasoning_diagnostic_requires_complete_answer(quality):
    from qwen4_paired import reasoning_content
    base = dict(task="reason2", truncated=False, invalid_call=False)
    assert reasoning_content([base]) is None
    rows = [dict(base, final_answer=x) for x in ("4/7", "**4/7**", "possibly 4/7", "**3/7**")]
    rows.append(dict(base, final_answer="4/7", truncated=True))
    assert reasoning_content(rows) == dict(successes=2, attempts=5)


def test_retry_rejects_changed_prompt(quality, tmp_path, monkeypatch):
    import qwen4_retry as retry
    lcb = retry.lcb
    monkeypatch.setattr(retry, "CASES", (0,))
    monkeypatch.setattr(retry, "HISTORY", tmp_path / "stock.csv")
    retry.HISTORY.write_text("index,id,arm,prompt_sha256,tests\n0,control,stock," +
                             hashlib.sha256(b"question").hexdigest() + ",1\n")
    lcb.save(tmp_path / "plan.json", dict(data_revision=lcb.DATA_REVISION, data_sha256=lcb.DATA_SHA,
                                         request=lcb.REQUEST, deadline_s=lcb.DEADLINE, tasks=[dict(id="control")]))
    fixture = dict(prompt="question", tests=dict(inputs=["1"], outputs=["2"]))
    lcb.save(tmp_path / "task-00.json", fixture)
    assert next(retry.fixtures(tmp_path))[2] == fixture
    lcb.save(tmp_path / "task-00.json", dict(fixture, prompt="changed"))
    with pytest.raises(ValueError, match="Fixture mismatch"):
        list(retry.fixtures(tmp_path))
