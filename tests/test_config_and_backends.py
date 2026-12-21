"""Model profiles, suites, backends, capability matrix, replica pool."""

import asyncio

import pytest

from evalkit.backends import get_backend
from evalkit.backends.replica_pool import ReplicaPool
from evalkit.capabilities import check_tasks
from evalkit.config import list_config_names, load_model_profile, load_suite
from evalkit.errors import CapabilityError, ConfigError


def test_every_shipped_suite_and_profile_loads():
    for name in list_config_names("suites"):
        assert load_suite(name).entries
    assert load_model_profile("mock").base_urls


def test_unknown_profile_lists_available():
    with pytest.raises(ConfigError, match="Available"):
        load_model_profile("does-not-exist")


def test_unknown_key_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nbackend: vllm\nbase_url: http://x\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown keys"):
        load_model_profile(str(bad))


def test_vllm_completions_maps_to_evalkit_model():
    profile = load_model_profile("mock")
    model_type, args = get_backend("vllm").lm_eval_model(profile, None)
    assert model_type == "evalkit-completions"
    assert args["tokenized_requests"] is True and args["batch_size"] == 1


def test_chat_endpoint_cannot_run_loglikelihood():
    profile = load_model_profile("mock")
    profile.endpoint = "chat"
    check_tasks(profile, {"gsm8k": "GEN"})
    with pytest.raises(CapabilityError, match="arc_easy"):
        check_tasks(profile, {"arc_easy": "LL", "gsm8k": "GEN"})


def test_replica_pool_respects_per_replica_limit():
    pool = ReplicaPool(["a", "b"], per_replica=2)
    peak = {"a": 0, "b": 0}
    active = {"a": 0, "b": 0}

    async def one():
        async with pool.slot() as url:
            active[url] += 1
            peak[url] = max(peak[url], active[url])
            await asyncio.sleep(0.01)
            active[url] -= 1

    async def many():
        await asyncio.gather(*(one() for _ in range(20)))

    asyncio.run(many())
    assert peak == {"a": 2, "b": 2}


def test_tokenizer_found_from_served_model_name(tmp_path):
    from evalkit.tokenizers import find_tokenizer

    for repo in ("Qwen/Qwen3-8B", "Qwen/Qwen3.5-27B", "plain-folder"):
        (tmp_path / repo).mkdir(parents=True)
        (tmp_path / repo / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    found = {name: find_tokenizer(name, tmp_path) for name in (
        "Qwen/Qwen3-8B", "Qwen/Qwen3-8B-FP8", "qwen3-8b", "Qwen/Qwen3.5-27B-GPTQ-Int4", "Plain-Folder", "other")}
    assert found["Qwen/Qwen3-8B"] == found["Qwen/Qwen3-8B-FP8"] == found["qwen3-8b"] == tmp_path / "Qwen/Qwen3-8B"
    assert found["Qwen/Qwen3.5-27B-GPTQ-Int4"] == tmp_path / "Qwen/Qwen3.5-27B"
    assert found["Plain-Folder"] == tmp_path / "plain-folder" and found["other"] is None


def test_profile_without_tokenizer_uses_shipped_one(tmp_path):
    from evalkit import paths

    if not (paths.TOKENIZERS_DIR / "Qwen" / "Qwen3-8B").is_dir():
        pytest.skip("Qwen tokenizers not downloaded")
    profile_file = tmp_path / "q.yaml"
    profile_file.write_text("name: q\nbackend: vllm\nserved_model_name: Qwen/Qwen3-8B-AWQ\n"
                            "base_urls: [http://x/v1]\n", encoding="utf-8")
    assert load_model_profile(str(profile_file)).tokenizer.replace("\\", "/").endswith("Qwen/Qwen3-8B")
    profile_file.write_text("name: q\nbackend: vllm\nserved_model_name: x\ntokenizer: nowhere/none\n"
                            "base_urls: [http://x/v1]\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="neither a folder"):
        load_model_profile(str(profile_file))


def test_exclude_patterns_match_leaf_or_entry():
    from evalkit.runner.plan import _excluded

    assert _excluded("leaderboard_gpqa_main", "leaderboard", ["*gpqa*"])
    assert not _excluded("leaderboard_bbh_navigate", "leaderboard", ["*gpqa*"])
    assert _excluded("mmlu_anatomy", "mmlu", ["mmlu"]) and not _excluded("x", "y", None)


def test_chat_extra_body_is_sent(monkeypatch):
    from evalkit.chat_client import ChatClient

    profile = load_model_profile("mock")
    profile.chat_extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
    sent = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr("requests.post", lambda url, json, **kw: sent.update(json) or Reply())
    assert ChatClient(profile).chat([{"role": "user", "content": "hi"}], 0.0, 5).text == "ok"
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_suite_exclude_and_missing_data_message():
    from evalkit.runner.plan import _is_missing_local_data

    assert load_suite("all").exclude == ["*gpqa*"] and load_suite("leaderboard_v2").exclude == ["*gpqa*"]
    hub_error = ConnectionError("Couldn't reach 'Idavidrein/gpqa' on the Hub (OfflineModeIsEnabled)")
    try:
        try:
            raise hub_error
        except ConnectionError as inner:
            raise ValueError("task build failed") from inner
    except ValueError as outer:
        assert _is_missing_local_data(outer)
    assert not _is_missing_local_data(KeyError("doc_to_text"))


def test_stop_sequences_are_capped_for_the_server_and_applied_locally():
    from evalkit.backends.lm_models import MAX_SERVER_STOP, cut_at_stops

    stops = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]  # HumanEval: 5 > the server's limit of 4
    assert MAX_SERVER_STOP == 4
    assert cut_at_stops("    return x\nprint(f())\nif y:", stops) == "    return x"
    assert cut_at_stops("    return x", stops) == "    return x"


def test_chat_template_args_sent_to_chat_endpoints(monkeypatch):
    from evalkit.chat_client import ChatClient

    profile = load_model_profile("mock")
    profile.chat_template_args = {"enable_thinking": False}
    sent = {}

    class Reply:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr("requests.post", lambda url, json, **kw: sent.update(json) or Reply())
    ChatClient(profile).chat([{"role": "user", "content": "hi"}], 0.0, 5)
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_qwen35_template_renders_non_thinking_prompt():
    from evalkit import paths

    folder = paths.TOKENIZERS_DIR / "Qwen" / "Qwen3.5-4B"
    if not folder.is_dir():
        pytest.skip("Qwen3.5 tokenizer not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(folder)
    msgs = [{"role": "user", "content": "hi"}]
    default = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    off = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert default.endswith("<think>\n") and off.endswith("<think>\n\n</think>\n\n")


def test_output_limit_must_fit_context_window():
    from lm_eval.api.instance import Instance

    from evalkit.backends import register_lm_eval_models
    from evalkit.runner.lm_factory import build_lm

    profile = load_model_profile("mock")
    profile.max_length = 100  # lm-eval keeps max_length - max_gen_toks prompt tokens: must stay > 0
    register_lm_eval_models()
    import tempfile
    from pathlib import Path

    lm = build_lm(profile, Path(tempfile.mkdtemp()))
    request = Instance("generate_until", {}, ("prompt", {"until": ["\n"], "max_gen_toks": 200}), 0)
    # Since 2026-12-21: refused BEFORE anything is sent, with the budget that fits (the runner
    # then retries with it, see test_runner_e2e); max_length 100 -> lm-eval keeps 99 tokens.
    from evalkit.backends.lm_models import AnswerBudgetTooLarge

    with pytest.raises(AnswerBudgetTooLarge) as info:
        lm.generate_until([request])
    assert info.value.requested == 200 and info.value.fitting == 99 - info.value.longest_prompt > 0


def test_sampling_task_with_forced_greedy_profile_is_refused():
    import tempfile
    from pathlib import Path

    from lm_eval.api.instance import Instance

    from evalkit.backends import register_lm_eval_models
    from evalkit.runner.lm_factory import build_lm

    register_lm_eval_models()
    lm = build_lm(load_model_profile("mock"), Path(tempfile.mkdtemp()))
    # e.g. humaneval_64 (do_sample true, temperature 0.2) after a profile override of temperature 0
    request = Instance("generate_until", {}, ("p", {"until": ["\n"], "do_sample": True, "temperature": 0.0,
                                                   "max_gen_toks": 8}), 0)
    with pytest.raises(ValueError, match="identical"):
        lm.generate_until([request])


def test_sampling_tasks_keep_their_own_decoding():
    from evalkit.runner.executor import profile_gen_kwargs_for
    from evalkit.runner.plan import PlannedTask

    profile = load_model_profile("mock")
    profile.gen_kwargs = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}
    greedy = PlannedTask("humaneval", "humaneval", 0, "EXEC", 164, "d")
    sampled = PlannedTask("humaneval_64", "humaneval_64", 0, "EXEC", 164, "d", sampling=True, repeats=64,
                          task_gen_keys=("do_sample", "max_gen_toks", "temperature", "top_p", "until"))
    assert profile_gen_kwargs_for(greedy, profile) == {**profile.gen_kwargs, "do_sample": False}
    assert profile_gen_kwargs_for(sampled, profile) == {"repetition_penalty": 1.0}  # task's T/top_p/top_k stay


def test_each_repeat_of_a_sampled_prompt_gets_its_own_seed():
    import tempfile
    from pathlib import Path

    from evalkit.backends import register_lm_eval_models
    from evalkit.runner.lm_factory import build_lm

    register_lm_eval_models()
    lm = build_lm(load_model_profile("mock"), Path(tempfile.mkdtemp()))
    sampled = {"do_sample": True, "temperature": 0.2}
    seeds = [lm._request_seed([1, 2, 3], sampled, True) for _ in range(3)]
    assert seeds == [1234, 1235, 1236]
    assert lm._request_seed([1, 2, 3], {"temperature": 0.0}, True) == 1234  # greedy: lm-eval's seed


def test_per_task_settings_precedence():
    from evalkit.generation import task_overrides

    profile = {"temperature": 0.0, "top_p": 1.0, "top_k": -1}
    # suite entry (benchmark protocol) beats the profile default and turns sampling on
    protocol = task_overrides("humaneval_instruct", "humaneval_instruct", False, (),
                              {"temperature": 0.2, "top_p": 0.95}, profile, {})
    assert protocol == {"temperature": 0.2, "top_p": 0.95, "top_k": -1, "do_sample": True}
    # a profile rule matching the task name (glob) comes last
    rule = task_overrides("aime24", "aime24", False, (), None, profile, {"aime*": {"max_gen_toks": 4096}})
    assert rule["max_gen_toks"] == 4096 and rule["temperature"] == 0.0
    assert task_overrides("gsm8k", "gsm8k", False, (), None, profile, {"aime*": {"max_gen_toks": 4096}}) == {
        **profile, "do_sample": False}



def test_task_gen_kwargs_beat_the_suite_and_later_rules_win():
    from evalkit.generation import task_overrides

    profile = {"temperature": 0.0, "top_p": 1.0}
    rules = {"aime*": {"top_p": 0.9, "max_gen_toks": 32768}, "aime24": {"top_p": 0.8}}
    result = task_overrides("aime24", "aime", False, (), {"temperature": 0.6, "top_p": 0.95}, profile, rules)
    # profile < suite entry < task_gen_kwargs; two matching rules apply in file order
    assert result == {"temperature": 0.6, "top_p": 0.8, "max_gen_toks": 32768, "do_sample": True}
    # a rule can match the suite entry (group) instead of the leaf task
    assert task_overrides("aime24", "aime", False, (), None, profile, {"aim?": {"top_p": 0.5}})["top_p"] == 0.5


def test_suite_entry_gen_kwargs_replace_the_suite_defaults(tmp_path):
    suite = tmp_path / "s.yaml"
    suite.write_text("name: s\ndefaults: {gen_kwargs: {temperature: 0.0, top_p: 1.0}}\n"
                     "tasks:\n  - gsm8k\n  - {name: aime24, gen_kwargs: {max_gen_toks: 512}}\n", encoding="utf-8")
    entries = {e.name: e for e in load_suite(str(suite)).entries}
    assert entries["gsm8k"].gen_kwargs == {"temperature": 0.0, "top_p": 1.0}
    assert entries["aime24"].gen_kwargs == {"max_gen_toks": 512}  # replaced as a whole, not merged


def test_settings_for_evalkit_evaluations_are_reported_as_ignored():
    from evalkit.generation import ignored_settings

    note = ignored_settings("mt_bench", "mt_bench", {"temperature": 0.0}, {"mt_*": {"max_gen_toks": 10}})
    assert "suite gen_kwargs" in note and "task_gen_kwargs 'mt_*'" in note and "ignored" in note
    assert ignored_settings("mt_bench", "mt_bench", None, {"aime*": {}}) is None

def test_several_answers_per_problem_require_sampling():
    from evalkit.generation import check_repeats_sample, is_greedy

    task = {"do_sample": True, "temperature": 0.2, "top_p": 0.95}  # humaneval_64 / mbpp_instruct_64
    assert check_repeats_sample("humaneval_64_instruct", 64, task, {}) is None             # task's sampling kept
    assert check_repeats_sample("humaneval_64_instruct", 64, task, {"temperature": 0.0, "do_sample": False})
    assert check_repeats_sample("humaneval_64_instruct", 64, task, {"top_k": 1})            # top_k 1 = greedy
    assert check_repeats_sample("humaneval", 1, {"do_sample": False}, {"temperature": 0.0}) is None  # 1 answer: fine
    assert is_greedy({"temperature": 0.0}) and is_greedy({}) and is_greedy({"do_sample": True, "temperature": 0})
    assert not is_greedy({"do_sample": True, "temperature": 0.2, "top_k": -1})


@pytest.mark.skipif(not __import__("evalkit").paths.TOKENIZERS_DIR.is_dir(), reason="no tokenizers")
def test_check_sampling_against_the_mock_server():
    import socket

    from evalkit.mock_server import MockServer
    from evalkit.sampling_check import check_sampling

    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8765)) == 0:
            pytest.skip("port 8765 busy")
    server = MockServer(port=8765).start()
    try:
        results = check_sampling("mock")
    finally:
        server.stop()
    assert [r.ok for r in results] == [True, True, True, True], [(r.name, r.distinct) for r in results]


def test_job_warns_when_gen_kwargs_name_an_evalkit_evaluation(caplog):
    from evalkit.runner.executor import _check_decoding
    from evalkit.runner.plan import PlannedTask

    profile = load_model_profile("mock")
    task = PlannedTask("simpleqa", "simpleqa", None, "GEN", 10, "d", entry_gen_kwargs={"temperature": 0.0})
    with caplog.at_level("WARNING"):
        _check_decoding([task], profile)
    assert any("simpleqa: suite gen_kwargs" in r.getMessage() and "ignored" in r.getMessage() for r in caplog.records)
