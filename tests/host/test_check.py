"""tools/check.py's verdicts and request bodies, on runs written in the test."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tools import check
from tools.check import (
    QUICK,
    Client,
    Run,
    against_a,
    apart,
    draft_acceptance,
    drift,
    far_apart,
    gain,
    past_stored,
    quick_stop,
    reference_body,
    run_scenario,
    slower,
)

ROOT = Path(__file__).resolve().parents[2]


def run(arm: str, seconds: dict[str, float], swapped: int = 0) -> Run:
    r = Run(1, arm, "deployed", tuple(seconds), swapped_pages=swapped)
    r.requests = [{"scenario": s, "seconds": t, "ttft": t / 10, "decode_tps": 50.0} for s, t in seconds.items()]
    return r


def test_apart_needs_every_run_of_one_arm_to_beat_every_run_of_the_other():
    assert apart([10.0, 10.2, 10.1, 10.3], [9.8, 9.9, 9.7, 9.9]) == 1
    assert apart([9.8, 9.9], [10.0, 10.1]) == -1
    assert apart([10.0, 10.2, 10.1, 10.3], [9.8, 10.1, 9.7, 9.9]) == 0


def test_far_apart_takes_ten_times_the_larger_range():
    assert far_apart([133.4, 133.5], [129.0, 129.1]) == 1
    assert far_apart([133.4, 133.5], [133.0, 133.2]) == 0  # 0.35 s apart, under 10 x 0.2 s
    assert far_apart([129.0, 129.0], [133.4, 133.4]) == -1


def test_gain_wants_one_faster_and_none_slower():
    assert gain({"short": 1, "four": 0, "mixed": 0})
    assert not gain({"short": 1, "four": -1, "mixed": 0})
    assert not gain({"short": 0, "four": 0, "mixed": 0})


def test_quick_stop_flags_a_scenario_slower_than_twice_its_spread():
    a1 = run("A", {"short": 6.3, "four": 12.8, "mixed": 16.5})
    assert quick_stop(a1, run("B", {"short": 6.4, "four": 14.0, "mixed": 17.2})) == []  # four's spread is wide
    slow = quick_stop(a1, run("B", {"short": 6.3, "four": 12.8, "mixed": 18.0}))
    assert len(slow) == 1
    assert slow[0].startswith("mixed")
    assert set(QUICK) == {"short", "four", "mixed"}


def test_against_a_fails_twice_the_time_and_a_gib_more_swap():
    a = run("A", {"short": 6.3, "four": 12.8}, swapped=14_499)
    assert against_a(a, run("B", {"short": 6.3, "four": 12.9}, swapped=0)) == []
    assert len(against_a(a, run("B", {"short": 13.0, "four": 12.9}))) == 1
    assert len(against_a(a, run("B", {"short": 6.3, "four": 12.9}, swapped=14_499 + (1 << 18) + 1))) == 1


def test_against_a_leaves_out_a_scenario_a_failed_run_did_not_reach():
    a = run("A", {"short": 6.3, "four": 12.8, "mixed": 16.5})
    b = run("B", {"short": 6.3, "four": 12.9})
    b.scenarios = ("short", "four", "mixed")
    assert against_a(a, b) == []
    assert against_a(b, a) == []


def test_reference_body_tags_the_first_message_and_wraps_tool_calls():
    rows = [json.loads(x) for x in (ROOT / "reference/messages.jsonl").read_text().splitlines() if x.strip()]
    messages = {r["id"]: r for r in rows}
    body = reference_body(messages, "agent-turn2", "four", 512)
    assert body["messages"][0]["content"].startswith("Request four.\n")
    assert body["max_tokens"] == 512
    messages_out: list[dict[str, Any]] = body["messages"]
    calls: list[dict[str, Any]] = []
    for m in messages_out:
        calls += m.get("tool_calls") or []
    assert calls
    assert all(c["type"] == "function" and "function" in c for c in calls)
    assert messages["agent-turn2"]["messages"][0]["content"] in body["messages"][0]["content"]


def test_slower_needs_every_b_run_slower_than_every_a_run():
    a = [run("A", {"short": 6.2, "four": 13.1}), run("A", {"short": 6.2, "four": 13.2})]
    b = [run("B", {"short": 6.4, "four": 12.0}), run("B", {"short": 6.5, "four": 13.5})]
    assert slower(a, b, ("short", "four")) == ["short"]


def test_drift_lets_small_moves_stand_and_names_large_ones():
    then = {
        "mem_avail_gib": 56.0,
        "swap_used_gib": 3.0,
        "cpu_busy": 0.02,
        "governor": "powersave",
        "card0_free_gib": 23.9,
    }
    assert drift(then, then | {"mem_avail_gib": 52.0, "cpu_busy": 0.1}) == []
    moved = drift(then, then | {"card0_free_gib": 1.3, "governor": "performance", "cpu_busy": 0.6})
    assert len(moved) == 3
    assert moved[0].startswith("card0_free_gib")


def test_a_stored_run_gives_the_same_verdict_inputs():
    a = run("A", {"short": 6.2, "four": 13.1}, swapped=7)
    back = Run.from_stored(json.loads(json.dumps(a.stored())))
    assert back.seconds("four") == 13.1
    assert back.first_token("short") == a.first_token("short")
    assert back.swapped_pages == 7


def test_past_stored_allows_the_scenario_spread_for_drift():
    stored = [
        run("A", {"short": 6.19, "four": 12.2, "mixed": 16.4}),
        run("A", {"short": 6.23, "four": 12.6, "mixed": 16.8}),
    ]
    level = [
        run("B", {"short": 6.28, "four": 12.9, "mixed": 16.8}),
        run("B", {"short": 6.26, "four": 12.0, "mixed": 16.9}),
    ]
    assert past_stored(stored, level) == []
    slow = [
        run("B", {"short": 6.40, "four": 12.9, "mixed": 16.8}),
        run("B", {"short": 6.38, "four": 12.0, "mixed": 16.9}),
    ]
    assert past_stored(stored, slow) == ["short"]


def test_draft_acceptance_uses_only_this_scenarios_verified_tokens():
    before = {"layer_drafts": 100, "layer_accepted": 70, "lookup_drafts": 9, "lookup_accepted": 6}
    after = before | {"layer_drafts": 104, "layer_accepted": 71}
    snapshots = iter([(200, {"core": before}), (200, {"core": after})])
    rows: list[dict[str, Any]] = []
    client = Client(0, run("B", {}), rows.append)
    with patch.object(client, "get", side_effect=snapshots) as get, patch.object(client, "send") as send:
        run_scenario("short", client, {"gpqa-1": {"messages": [{"content": "hello"}]}}, ROOT)
    assert get.call_count == 2
    send.assert_called_once()
    assert rows[0]["scenario"] == "short"
    assert rows[0]["draft_acceptance"] == {
        "layer": {"verified": 4, "accepted": 1, "rate": 0.25},
        "lookup": {"verified": 0, "accepted": 0, "rate": None},
    }
    assert draft_acceptance(after, before) is None
    assert draft_acceptance({}, after) is None


def parse_check(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *args: str) -> check.Check:
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(
        sys, "argv", ["check.py", "--a", str(tmp_path), "--model", "model.gguf", "--out", str(tmp_path / "out"), *args]
    )
    with (
        patch.object(check.Check, "main", autospec=True, return_value=0) as run_check,
        pytest.raises(SystemExit) as exc,
    ):
        check.main()
    assert exc.value.code == 0
    return run_check.call_args.args[0]  # type: ignore[reportAny]


def test_qwen4_profile_selects_gpu_and_edge_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--test-profile", "qwen4")
    with patch.object(runner, "ctest", return_value="passed") as ctest, patch.object(runner, "served"):
        runner.step2()
        runner.step5({"same-tokens", "long", "long-two", "one-card"})

    assert [call.args[:2] for call in ctest.call_args_list] == [
        (
            "gpu",
            [
                "-L",
                "gpu",
                "-R",
                "^(ze_smoke|moe|step_rows|topk|gemm|qgemm|swiglu_limit|dflash_attn|attn|"
                "yarn_kernel|qwen4_features|qwen4_qsa_selection|qwen4_dflash_provider_gpu|qwen4_dflash|"
                "qwen4_mtp_provider_gpu|qwen4_kl)_test$",
            ],
        ),
        ("matvec", ["-L", "gpu", "-R", "^matvec_test$"]),
        ("edges", ["--no-tests=error", "-R", "^(qwen4_api|qwen4_encoder)_test$"]),
    ]
    assert ctest.call_args_list[1].kwargs == {"extra_env": {"FLASH_MODEL": str(ROOT / "model.gguf")}}


def test_flash_next_profile_excludes_qwen4_gpu_tests(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path)
    with patch.object(runner, "ctest", return_value="passed") as ctest, patch.object(runner, "served"):
        runner.step2()
        runner.step5({"same-tokens", "long", "long-two", "one-card"})

    assert [call.args[:2] for call in ctest.call_args_list] == [
        ("gpu", ["-L", "gpu", "-E", "^(api|vision|encoder|qwen4_.*)_test$"]),
        ("edges", ["-R", "^(api|vision|encoder)_test$"]),
    ]


def test_qwen4_profile_passes_model_and_drafter_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(
        monkeypatch,
        tmp_path,
        "--test-profile",
        "qwen4",
        "--qwen4-dflash-dir",
        "draft-dflash",
        "--qwen4-mtp-dir",
        "draft-mtp",
    )
    with patch.object(check.subprocess, "run", return_value=check.subprocess.CompletedProcess([], 0)) as spawn:
        runner.ctest("gpu", ["-L", "gpu"])
    env = spawn.call_args.kwargs["env"]
    assert env["ENGINE_EXPECT_GPUS"] == "2"
    assert env["QWEN4_35B_GGUF"] == str(ROOT / "model.gguf")
    assert env["QWEN4_DFLASH_DIR"] == str(ROOT / "draft-dflash")
    assert env["QWEN4_MTP_DIR"] == str(ROOT / "draft-mtp")


def test_engine_args_go_to_both_arms_and_separate_their_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--engine-arg=--no-draft", "--engine-arg=--hugepages")
    default = parse_check(monkeypatch, tmp_path)
    assert runner.key != default.key
    assert runner.store is None

    with (
        patch.object(check.subprocess, "Popen") as spawn,
        patch.object(check, "client_ready", return_value=None),
        patch.object(check, "stop_tree"),
        patch.object(check.time, "sleep"),
        patch.object(runner, "summary"),
    ):
        spawn.return_value.poll.return_value = 1
        for arm in ("A", "B"):
            runner.served(arm, "deployed", ())
    assert spawn.call_count == 2
    for call in spawn.call_args_list:
        cmd = call.args[0]
        assert cmd[-2:] == ["--engine-arg=--no-draft", "--engine-arg=--hugepages"]
    assert spawn.call_args_list[0].kwargs["cwd"] == tmp_path
    assert spawn.call_args_list[1].kwargs["cwd"] == ROOT


def test_qwen4_profile_runs_qwen4_kl_ab_with_rounding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    runner = parse_check(monkeypatch, tmp_path, "--test-profile", "qwen4", "--rounding")
    assert runner.args.rounding is True
    results: list[check.subprocess.CompletedProcess[str]] = [
        check.subprocess.CompletedProcess[str]([], 0),
        check.subprocess.CompletedProcess[str]([], 0),
        check.subprocess.CompletedProcess[str]([], 0, stdout="ab: 0.0\n", stderr=""),
    ]
    with patch.object(check.subprocess, "run", side_effect=results) as spawn:
        step = runner.kl_ab()
    assert step.verdict == "ab: 0.0"
    assert [call.args[0][0] for call in spawn.call_args_list] == [
        str(tmp_path / "build/core/tests/qwen4_kl_test"),
        str(ROOT / "build/core/tests/qwen4_kl_test"),
        str(ROOT / "build/core/tests/qwen4_kl_test"),
    ]
    assert spawn.call_args_list[0].args[0][2] == str(ROOT / "reference/qwen4-kl-base-bf16.bin")
