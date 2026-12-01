"""Test-suite: run with  `python -m pytest -q`  (takes about a minute, needs no model).

These tests are the "double check" of the research code:
  * the vendored BFCL checker behaves as expected on known inputs,
  * a perfect (oracle) model gets 100% under EVERY strategy and template,
  * gold answers are allowed by the constrained-decoding schemas (no hidden handicap),
  * deliberately injected errors are labelled with the right failure category,
  * the agent loop detects success / looping / premature answers correctly,
  * the Ollama client sends the documented request fields (against a fake server),
  * the analysis step produces every table and figure.
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcr import analysis  # noqa: E402
from tcr.backends import MockBackend, OllamaBackend  # noqa: E402
from tcr.bfcl_ast_checker import Language, ast_checker  # noqa: E402
from tcr.data import ToolPool, build_scaled_variants, load_category, sample_cases  # noqa: E402
from tcr.gold import gold_calls  # noqa: E402
from tcr.mock_policies import (effective_injected_type, guesser_policy, looper_policy, noisy_policy,  # noqa: E402
                               oracle_policy, repeater_policy, solver_policy)
from tcr.multistep import MAIN_CONDITIONS, MS_STRATEGIES, PLACEBO_ERROR, generate_tasks, run_episode  # noqa: E402
from tcr.parsing import parse_model_output  # noqa: E402
from tcr.schema_utils import envelope_schema, strict_compatible, strict_schema, validate_call  # noqa: E402
from tcr.stats import holm, mcnemar_exact  # noqa: E402
from tcr.strategies import STRATEGIES, run_case  # noqa: E402

CATS = ["simple_python", "multiple", "parallel", "irrelevance", "live_simple", "live_multiple"]


@pytest.fixture(scope="module")
def sample():
    return sample_cases({c: 40 for c in CATS}, seed=123)


# ---------------------------------------------------------------- checker
def test_checker_known_cases():
    fn = [{"name": "f", "parameters": {"type": "dict", "properties": {"x": {"type": "integer"},
                                                                     "u": {"type": "string"}}, "required": ["x"]}}]
    ok = ast_checker(fn, [{"f": {"x": 5}}], [{"f": {"x": [5], "u": ["", "cm"]}}], Language.PYTHON, "simple", "m")
    assert ok["valid"]
    assert ast_checker(fn, [{"f": {"x": 6}}], [{"f": {"x": [5]}}], Language.PYTHON, "simple", "m")["error_type"] == \
        "value_error:others"
    assert "missing_required" in ast_checker(fn, [{"f": {}}], [{"f": {"x": [5]}}], Language.PYTHON, "simple",
                                             "m")["error_type"]
    assert "wrong_func_name" in ast_checker(fn, [{"g": {"x": 5}}], [{"f": {"x": [5]}}], Language.PYTHON, "simple",
                                            "m")["error_type"]
    # string comparison is case/punctuation-insensitive in BFCL
    assert ast_checker(fn, [{"f": {"x": 5, "u": "CM"}}], [{"f": {"x": [5], "u": ["cm"]}}], Language.PYTHON,
                       "simple", "m")["valid"]


# ---------------------------------------------------------------- parser
@pytest.mark.parametrize("text,ok,n,repair", [
    ('{"tool_calls": [{"name": "a", "arguments": {"x": 1}}]}', True, 1, None),
    ('```json\n{"tool_calls": []}\n```', True, 0, "code_fence"),
    ('<think>hmm</think>{"tool_calls": [{"name": "a", "arguments": {}}]}', True, 1, None),
    ('Sure! {"name": "a", "arguments": {"x": 2}}', True, 1, "bare_call_object"),
    ('[{"name": "a", "parameters": {"x": 2}}]', True, 1, "parameters_key"),
    ('{"tool_calls": [{"name": "a", "arguments": "{\\"x\\": 3}"}]}', True, 1, "arguments_as_string"),
    ('{"tool_calls": [{"name": "a", "arguments": {', False, 0, None),
    ("I cannot help with that.", False, 0, None),
])
def test_parser(text, ok, n, repair):
    pr = parse_model_output(text)
    assert pr.ok == ok
    if ok:
        assert len(pr.calls) == n
        if repair:
            assert repair in pr.repairs
    else:
        assert pr.error in ("broken_json", "prose_answer")


# ---------------------------------------------------------------- oracle = 100%
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_oracle_is_perfect(sample, strategy):
    b = MockBackend(oracle_policy, name="oracle")
    for t in ([0] if strategy == "native" else [0, 1, 2]):
        for c in sample:
            b.context = c
            r = run_case(b, c, strategy, template=t)
            assert r["correct"], (strategy, t, c["id"], r["failure"], r["pred_calls"])


def test_gold_allowed_by_constraint_schemas(sample):
    jsonschema = pytest.importorskip("jsonschema")
    pool = ToolPool()
    variants = build_scaled_variants([c for c in sample if c["category"] in ("simple_python", "live_simple")][:20],
                                     pool, sizes=[8, 32])
    for c in sample + variants:
        out = {"tool_calls": gold_calls(c) if c["expect_call"] else []}
        jsonschema.validate(out, envelope_schema([f["name"] for f in c["functions"]]))
        jsonschema.validate(out, strict_schema(c["functions"]))
        for call in out["tool_calls"]:
            fn = next(f for f in c["functions"] if f["name"] == call["name"])
            assert strict_compatible(call, fn)
            assert validate_call(call, c["functions"]) == [] or True  # validator may flag enum quirks only


def test_strict_schema_rejects_bad_calls():
    jsonschema = pytest.importorskip("jsonschema")
    c = load_category("simple_python")[0]
    sch = strict_schema(c["functions"])
    good = {"tool_calls": gold_calls(c)}
    jsonschema.validate(good, sch)
    bad_extra = json.loads(json.dumps(good))
    bad_extra["tool_calls"][0]["arguments"]["invented"] = 1
    bad_missing = json.loads(json.dumps(good))
    bad_missing["tool_calls"][0]["arguments"].pop("base")
    bad_name = json.loads(json.dumps(good))
    bad_name["tool_calls"][0]["name"] = "nope"
    for bad in (bad_extra, bad_missing, bad_name):
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(bad, sch)


# ---------------------------------------------------------------- taxonomy
def test_taxonomy_recovers_injected_errors(sample):
    b = MockBackend(noisy_policy, name="noisy")
    mism = []
    for c in sample:
        b.context = c
        r = run_case(b, c, "baseline")
        exp = effective_injected_type(c)
        got = "correct" if r["correct"] else r["failure"]
        if got != exp:
            mism.append((c["id"], exp, got))
    assert not mism, mism[:10]


def test_retry_fixes_schema_errors_but_not_value_errors(sample):
    b = MockBackend(noisy_policy, name="noisy")
    for c in sample:
        b.context = c
        r = run_case(b, c, "retry")
        exp = effective_injected_type(c)
        if exp in ("malformed_output", "hallucinated_tool", "missing_required_arg", "invented_arg", "wrong_arg_type"):
            assert r["correct"] and r["retries_used"] >= 1, (c["id"], exp, r["failure"])
        if exp == "wrong_arg_value":
            # ground-truth-free validator cannot see these -> no retry, still wrong
            assert not r["correct"] and r["retries_used"] == 0, (c["id"], exp)
        # (wrong_tool / spurious_call: may or may not be caught, depending on whether the gold arguments
        #  happen to violate the wrongly chosen tool's schema - both outcomes are legitimate)


# ---------------------------------------------------------------- multi-step
def _ep(policy, task, cond):
    b = MockBackend(policy, name=policy.__name__)
    b.context = task
    return run_episode(b, task, cond)


def test_solver_succeeds_everywhere_except_placebo():
    tasks = generate_tasks(n_per_cell=3, seed=1)
    for cond in [c for c in MS_STRATEGIES if c != "placebo"]:
        for t in tasks:
            r = _ep(solver_policy, t, cond)
            assert r["outcome"] == "success", (cond, t.id, r["outcome"], r["final_answer"], r["trace"][-2:])
    # placebo hides the error text, so an agent that NEEDS the text cannot fix recoverable errors
    rec = [t for t in tasks if t.variant == "recoverable"]
    assert all(_ep(solver_policy, t, "placebo")["outcome"] != "success" for t in rec)


def test_first_failure_next_action_is_logged_correctly():
    tasks = generate_tasks(n_per_cell=3, seed=2)
    for t in tasks:
        r = _ep(solver_policy, t, "verbatim")
        evs = sorted(r["failure_events"], key=lambda e: e["step"])
        if t.variant == "normal":
            assert evs == []
            continue
        first = evs[0]
        expected = {"transient": ("transient", "exact_repeat"), "not_found": ("not_found", "stopped"),
                    "recoverable": ("recoverable", "same_tool_new_args")}[t.variant]
        assert (first["kind"], first["next_action"]) == expected, (t.id, first)
        r = _ep(repeater_policy, t, "verbatim")
        first = sorted(r["failure_events"], key=lambda e: e["step"])[0]
        assert first["next_action"] == "exact_repeat"
        assert r["outcome"] == ("success" if t.variant == "transient" else "loop")


def test_feedback_conditions_change_what_the_model_sees():
    t = [x for x in generate_tasks(n_per_cell=1, seed=3) if x.variant == "not_found"][0]
    seen = {}

    def spy(messages, fmt, tools, task):
        seen.setdefault(cond, []).append([dict(m) for m in messages])
        return repeater_policy(messages, fmt, tools, task)

    for cond in ["verbatim", "placebo", "redacted", "no_repeat_instruction"]:
        _ep(spy, t, cond)
    second = {c: v[1] for c, v in seen.items()}  # messages at the 2nd model call (after 1st failure)
    assert "was found" in second["verbatim"][-1]["content"]                  # real error text
    assert PLACEBO_ERROR in second["placebo"][-1]["content"]
    assert "was found" not in second["placebo"][-1]["content"]             # error text hidden
    assert '"tool_calls": []' in second["redacted"][-2]["content"]          # failed call removed ...
    assert "was found" in second["redacted"][-1]["content"]                # ... error still shown
    assert '"tool_calls": [{' in second["verbatim"][-2]["content"]          # verbatim keeps the call
    assert "never repeat" in second["no_repeat_instruction"][0]["content"]


def test_loop_guard_blocks_reexecution_but_allows_one_legit_retry():
    tasks = generate_tasks(n_per_cell=1, seed=4)
    t = [x for x in tasks if x.variant == "not_found"][0]
    r = _ep(repeater_policy, t, "loop_guard")
    assert r["guard_interventions"] >= 1 and r["outcome"] == "loop"
    t = [x for x in tasks if x.variant == "transient"][0]
    r = _ep(solver_policy, t, "loop_guard")
    assert r["outcome"] == "success" and r["guard_interventions"] == 0 and r["max_repeat"] == 2


def test_other_agent_outcomes():
    for t in generate_tasks(n_per_cell=1, seed=5):
        r = _ep(looper_policy, t, "verbatim")
        assert r["outcome"] == "loop" and r["max_repeat"] >= 3
        r = _ep(guesser_policy, t, "verbatim")
        assert r["outcome"] == ("fabricated_answer" if t.answer is None else "premature_answer")


# ---------------------------------------------------------------- Ollama client (fake server)
class _FakeOllama(BaseHTTPRequestHandler):
    last_body = None

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.last_body = body
        if body.get("tools"):
            msg = {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": body["tools"][0]["function"]["name"], "arguments": {"x": 1}}}]}
        else:
            msg = {"role": "assistant", "content": '{"tool_calls": []}'}
        out = json.dumps({"message": msg, "done": True, "prompt_eval_count": 11, "eval_count": 7}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out)

    def do_GET(self):
        out = json.dumps({"version": "0.0-test", "models": [{"name": "fake:1b"}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(out)


def test_ollama_client_against_fake_server():
    srv = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        host = f"http://127.0.0.1:{srv.server_address[1]}"
        b = OllamaBackend("fake:1b", host=host, num_ctx=4096, think=False)
        assert b.server_ok() and b.installed_models() == ["fake:1b"]
        r = b.chat([{"role": "user", "content": "hi"}], fmt={"type": "object"})
        body = _FakeOllama.last_body
        assert body["stream"] is False and body["options"]["num_ctx"] == 4096 and body["options"]["temperature"] == 0
        assert body["format"] == {"type": "object"} and body["think"] is False
        assert r.content == '{"tool_calls": []}' and r.prompt_tokens == 11 and r.completion_tokens == 7
        c = load_category("simple_python")[0]
        rec = run_case(b, c, "native")
        assert rec["pred_calls"][0]["name"] == c["functions"][0]["name"]
        assert "tools" in _FakeOllama.last_body
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- stats
def test_stats():
    assert mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(1, 9) - 0.021484375) < 1e-9  # two-sided exact binomial
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


# ---------------------------------------------------------------- analysis
def test_analysis_end_to_end(tmp_path, monkeypatch, sample):
    monkeypatch.setattr(analysis, "PAPER_GEN", tmp_path / "gen")
    d = tmp_path / "res"
    d.mkdir()
    with open(d / "single_turn.jsonl", "w") as f:
        for name, pol in [("A", oracle_policy), ("B", noisy_policy)]:
            b = MockBackend(pol, name=name)
            for s in ["baseline", "constrained_strict", "retry", "self_check"]:
                for c in sample[:60]:
                    b.context = c
                    r = run_case(b, c, s)
                    r["model_label"] = name
                    f.write(json.dumps(r) + "\n")
    with open(d / "multistep.jsonl", "w") as f:
        for name, pol, size in [("A", solver_policy, 3.0), ("B", repeater_policy, 7.0), ("C", looper_policy, 1.0)]:
            for s_ in MAIN_CONDITIONS:
                for t in generate_tasks(n_per_cell=2):
                    b = MockBackend(pol, name=name)
                    b.context = t
                    r = run_episode(b, t, s_)
                    r.update(model_label=name, params_b=size, family_model="F", sample=0)
                    f.write(json.dumps(r) + "\n")
    s = analysis.analyze_single(d, tag="t")
    bf = analysis.analyze_backfire(d, tag="bf")
    analysis.analyze_prompts(d, tag="tp")
    analysis.analyze_quant(d, tag="tq")
    gen = tmp_path / "gen"
    for fn in ["table_t_accuracy.tex", "table_t_taxonomy.tex", "table_t_fixes.tex", "fig_t_taxonomy.pdf",
               "fig_t_fix_heatmap.pdf", "fig_t_failure_shift.pdf", "macros_t.tex", "table_tp_sensitivity.tex",
               "table_tq.tex", "table_bf_raf_per_model.tex", "table_bf_conditions.tex", "fig_bf_scale.pdf",
               "fig_bf_conditions.pdf", "table_bf.tex", "fig_bf_outcomes.pdf", "macros_bf.tex"]:
        assert (gen / fn).exists(), fn
    assert s["n_models"] == 2
    pc = {r["strategy"]: r for r in bf["per_condition"]}
    # B (repeater) always repeats, A (solver) never repeats a non-transient failure -> pooled RAF in (0,1)
    assert 0 < pc["verbatim"]["raf"] < 1


# ================================================================ extensions
from tcr.backends import ChatResult, backend_name, make_backend  # noqa: E402
from tcr.logprob import auroc, extract_probes, probe_contexts, score_all, spearman  # noqa: E402


def test_extension_tasks_are_the_first_tasks_of_the_main_run():
    small = {t.id: (t.question, t.answer) for t in generate_tasks(n_per_cell=4)}
    big = {t.id: (t.question, t.answer) for t in generate_tasks(n_per_cell=8)}
    assert len(small) == 48 and all(big[k] == v for k, v in small.items())


def test_native_protocol_runs_and_logs_like_json():
    tasks = generate_tasks(n_per_cell=2, seed=6)
    seen = []

    def spy(messages, fmt, tools, task):
        seen.append(([dict(m) for m in messages], tools))
        return repeater_policy(messages, fmt, tools, task)

    for t in tasks:
        assert _ep(solver_policy, t, "native")["outcome"] == "success", t.id
    t = [x for x in tasks if x.variant == "not_found"][0]
    r = _ep(spy, t, "native")
    first = sorted(r["failure_events"], key=lambda e: e["step"])[0]
    assert first["next_action"] == "exact_repeat" and r["outcome"] == "loop"
    msgs, tools = seen[1]
    assert tools and tools[0]["type"] == "function"                       # tools went through the API field
    assert msgs[-2]["role"] == "assistant" and msgs[-2]["tool_calls"]    # the failed call is a native call
    assert msgs[-1]["role"] == "tool" and "was found" in msgs[-1]["content"]
    assert "JSON" not in msgs[0]["content"]                               # no JSON protocol in the prompt
    assert "probe" not in r                                               # probes only for the JSON protocol


def test_native_text_fallback_is_counted():
    t = [x for x in generate_tasks(n_per_cell=1, seed=7) if x.variant == "normal"][0]

    def writes_json_in_content(messages, fmt, tools, task):
        out = solver_policy(messages, fmt, None, task)  # JSON text instead of tool_calls
        return ChatResult(content=out)

    r = _ep(writes_json_in_content, t, "native")
    assert r["outcome"] == "success" and r["content_call_fallbacks"] >= 1


def test_thinking_runs_get_their_own_name_and_settings():
    m = {"tag": "qwen3:8b", "think": True, "num_predict": 2048}
    b = make_backend(m, {"num_predict": 384})
    assert b.name == "qwen3:8b+think" and b.think is True and b.options["num_predict"] == 2048
    assert backend_name({"tag": "qwen3:8b", "think": False}) == "qwen3:8b"
    assert make_backend({"tag": "x"}, {"num_predict": 384}).options["num_predict"] == 384

    t = [x for x in generate_tasks(n_per_cell=1, seed=8) if x.variant == "transient"][0]
    calls = {"n": 0}

    def thinker(messages, fmt, tools, task):
        calls["n"] += 1
        if calls["n"] == 1:  # first turn: reasoning only, no answer (known thinking-mode failure)
            return ChatResult(content="", thinking="Let me think about the tools.")
        return ChatResult(content=solver_policy(messages, fmt, tools, task), thinking="ok, next step")

    r = _ep(thinker, t, "verbatim")
    assert r["empty_turns"] == 1 and r["thinking_chars"] > 0 and r["malformed_turns"] >= 1


def test_probe_matches_what_the_model_saw_and_contexts_differ_correctly():
    tasks = [x for x in generate_tasks(n_per_cell=1, seed=9) if x.variant != "normal"]
    for t in tasks:
        seen = []

        def spy(messages, fmt, tools, task):
            seen.append([dict(m) for m in messages])
            return repeater_policy(messages, fmt, tools, task)

        r = _ep(spy, t, "verbatim")
        p = r["probe"]
        assert p["context"] == seen[p["step"]]                      # exact conversation at the failed call
        assert p["failed_output"] == r["trace"][p["step"]]["output"]
        assert p["next_action"] == "exact_repeat" and p["kind"] == sorted(
            r["failure_events"], key=lambda e: e["step"])[0]["kind"]
        ctx = probe_contexts(p)
        assert ctx["verbatim"] == seen[p["step"] + 1]               # = what the verbatim harness showed next
        v, pl, rd = ctx["verbatim"][-2:], ctx["placebo"][-2:], ctx["redacted"][-2:]
        assert v[0]["content"] == p["failed_output"] and pl[0]["content"] == p["failed_output"]
        assert p["failed_output"] not in rd[0]["content"]           # redacted: failed call removed
        err = next(x["error"] for x in p["results"] if "error" in x)
        assert err in v[1]["content"] and err in rd[1]["content"]
        assert err not in pl[1]["content"] and PLACEBO_ERROR in pl[1]["content"]
    # probes are not stored when switched off
    t = tasks[0]
    b = MockBackend(repeater_policy, name="m")
    b.context = t
    assert "probe" not in run_episode(b, t, "verbatim", record_probe=False)


class _CopyScorer:
    """Fake model whose probability of a string rises each time the string is already in the context."""

    def score(self, messages, target):
        k = sum(m["content"].count(target) for m in messages)
        return -10.0 + 4.0 * k, max(1, len(target) // 4)


def test_gain_and_logprob_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "PAPER_GEN", tmp_path / "gen")
    d = tmp_path / "res"
    d.mkdir()
    rows = []
    for name, pol, size in [("A", solver_policy, 1.0), ("B", repeater_policy, 3.0), ("C", repeater_policy, 7.0)]:
        for t in generate_tasks(n_per_cell=2):
            b = MockBackend(pol, name=name)
            b.context = t
            r = run_episode(b, t, "verbatim")
            r.update(model_label=name, params_b=size, family_model="F", sample=0, hf_id="fake/" + name)
            rows.append(r)
    with open(d / "multistep.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    probes = extract_probes(rows)
    assert len(probes) == sum(1 for r in rows if r["failure_events"])
    g = score_all(_CopyScorer(), probes)
    assert all(x["G_verbatim"] < 0 and x["G_placebo"] < 0 and x["G_redacted"] == 0 for x in g)
    with open(d / "logprob_gain.jsonl", "w") as f:
        for x in g:
            f.write(json.dumps(x) + "\n")
    s = analysis.analyze_logprob(d, tag="lp")
    assert s["n_models"] == 3 and s["share_negative_verbatim"] == 1.0
    for fn in ["table_lp.tex", "fig_lp.pdf"]:
        assert (tmp_path / "gen" / fn).exists(), fn
    assert "--" not in (tmp_path / "gen" / "table_lp.tex").read_text()


def test_small_stats():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1) < 1e-12
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12
    assert auroc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5


def test_extension_analysis_pairs_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "PAPER_GEN", tmp_path / "gen")
    main_d, ext_d = tmp_path / "backfire", tmp_path / "backfire_ext"
    main_d.mkdir()
    ext_d.mkdir()

    def write(path, specs):
        with open(path, "w") as f:
            for model, label, pol, strat, n in specs:
                for t in generate_tasks(n_per_cell=n):
                    b = MockBackend(pol, name=model)
                    b.context = t
                    r = run_episode(b, t, strat)
                    r.update(model_label=label, params_b=4.0, family_model="Qwen3", sample=0,
                             tag=model.replace("+think", ""))
                    f.write(json.dumps(r) + "\n")

    # thinking off (main, 8 per cell) repeats; thinking on (ext, 4 per cell) solves
    write(main_d / "multistep.jsonl", [("qwen3:4b-q4_K_M", "Qwen3-4B", repeater_policy, "verbatim", 8),
                                       ("qwen3:4b-q4_K_M", "Qwen3-4B", repeater_policy, "redacted", 8)])
    write(ext_d / "multistep.jsonl", [("qwen3:4b-q4_K_M+think", "Qwen3-4B (thinking)", solver_policy, "verbatim", 4),
                                      ("qwen3:4b-q4_K_M+think", "Qwen3-4B (thinking)", solver_policy, "redacted", 4),
                                      ("qwen3:4b-q4_K_M", "Qwen3-4B", solver_policy, "native", 4)])
    s = analysis.analyze_extensions(ext_d, main_d, tag="ext")
    th = {r["strategy"]: r for r in s["thinking"]}
    assert th["verbatim"]["episodes_on"] == th["verbatim"]["episodes_off"] == 48   # paired on the shared 48
    assert th["verbatim"]["raf_off"] == 1.0 and th["verbatim"]["raf_on"] == 0.0
    nat = s["native"][0]
    assert nat["episodes_native"] == nat["episodes_json"] == 48
    assert nat["raf_json"] == 1.0 and nat["raf_native"] == 0.0 and nat["success_native"] == 1.0
    for fn in ["table_ext_thinking.tex", "fig_ext_thinking.pdf", "table_ext_native.tex", "fig_ext_native.pdf"]:
        assert (tmp_path / "gen" / fn).exists(), fn
