"""Multi-step agent suite: do small agents repeat the tool call they just watched fail?

Each task needs 2-3 dependent tool calls against deterministic mock tools, so the
correct answer is known by construction (no human labels).

Task families
  currency : get_product_price -> convert_currency
  weather  : find_city_id -> get_forecast
  salary   : find_employee -> get_salary (-> calculator, optional)

Variants (what kind of failure the agent meets)
  normal      : no failure                                   (control)
  transient   : 2nd tool fails ONCE "temporarily unavailable" -> repeating the call IS correct
  not_found   : the entity does not exist                     -> repeating is useless; say "not found"
  recoverable : the 1st natural call fails with an INFORMATIVE error that says how to fix it
                (currency name instead of ISO code / ambiguous city / two employees with the same
                name)                                          -> repeating is wrong; change the arguments

Feedback conditions (how the harness shows a failed call to the model)
  verbatim               standard harness: the failed call stays in the transcript, error text is shown
  placebo                failed call stays, error replaced by a content-free "The call failed."
  redacted               the failed call is REMOVED from the assistant turn; the runtime's error
                         description is still shown (fix proposed by Gumaan, 2026)
  no_repeat_instruction  verbatim + a system-prompt rule "never repeat a failed call"
  loop_guard             verbatim + the harness refuses a 3rd identical attempt (or any repeat of a
                         call that already succeeded) and reminds the agent of the earlier result
  redacted_guard         redacted + loop_guard
  native                 verbatim feedback, but tools are passed through the runtime's NATIVE tool-calling
                         API (Ollama `tools` field): the model answers with message.tool_calls and each result
                         comes back as a role="tool" message. Compared against `verbatim` (JSON in the prompt).
Legacy names kept for older configs: baseline (=verbatim), constrained_envelope, retry, combined.

After every failed call we log the model's NEXT action:
  exact_repeat | same_tool_new_args | other_tool | stopped (final answer) | malformed | none (ran out)

Episode outcomes: success, loop (same call >= loop_threshold times, no success), step_limit,
premature_answer (no required tool used), wrong_final_answer, fabricated_answer (a value for a
non-existent entity).
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from .backends import Backend
from .parsing import parse_model_output, parse_native_tool_calls
from .prompts import (AGENT_OUTPUT_SPEC, agent_loop_guard_message, agent_native_system_prompt, agent_system_prompt,
                      agent_tool_result_message)
from .schema_utils import envelope_schema, tool_for_ollama_native, validate_call

CONDITIONS = {
    "verbatim": dict(feedback="verbatim"),
    "placebo": dict(feedback="placebo"),
    "redacted": dict(feedback="redacted"),
    "no_repeat_instruction": dict(feedback="verbatim", instruction=True),
    "loop_guard": dict(feedback="verbatim", guard=True),
    "redacted_guard": dict(feedback="redacted", guard=True),
    "native": dict(feedback="verbatim", protocol="native"),
    # legacy / extra
    "baseline": dict(feedback="verbatim"),
    "constrained_envelope": dict(feedback="verbatim", schema=True),
    "retry": dict(feedback="verbatim"),
    "combined": dict(feedback="verbatim", schema=True, guard=True),
}
MS_STRATEGIES = list(CONDITIONS)
MAIN_CONDITIONS = ["verbatim", "placebo", "redacted", "no_repeat_instruction", "loop_guard", "redacted_guard"]
EXTENSION_CONDITIONS = ["native"]

NO_REPEAT_RULE = ("Important: never repeat a tool call that has already failed with exactly the same arguments. "
                  "Change the arguments, use a different tool, or give a final answer.")
PLACEBO_ERROR = "The call failed."


# ---------------------------------------------------------------------------
# Tool definitions (BFCL-style schemas). Descriptions deliberately do NOT spell out
# argument formats: the format is only revealed by the error message, as in many real APIs.
# ---------------------------------------------------------------------------

def _fn(name, desc, props, required):
    return {"name": name, "description": desc, "parameters": {"type": "dict", "properties": props, "required": required}}


DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]

TOOLS = {
    "get_product_price": _fn(
        "get_product_price", "Look up the current price of a product in the store catalogue (prices are in USD).",
        {"product_name": {"type": "string", "description": "Product name."}}, ["product_name"]),
    "convert_currency": _fn(
        "convert_currency", "Convert an amount of money from one currency to another using today's rate.",
        {"amount": {"type": "float", "description": "Amount to convert."},
         "from_currency": {"type": "string", "description": "Currency to convert from."},
         "to_currency": {"type": "string", "description": "Currency to convert to."}},
        ["amount", "from_currency", "to_currency"]),
    "find_city_id": _fn(
        "find_city_id", "Find the internal weather-service id of a city.",
        {"city_name": {"type": "string", "description": "Name of the city."}}, ["city_name"]),
    "get_forecast": _fn(
        "get_forecast", "Get the weather forecast for a city id on a given day of the coming week.",
        {"city_id": {"type": "string", "description": "City id returned by find_city_id."},
         "day": {"type": "string", "enum": DAYS, "description": "Day of the week (lowercase)."}},
        ["city_id", "day"]),
    "find_employee": _fn(
        "find_employee", "Find an employee record by name.",
        {"full_name": {"type": "string", "description": "Employee full name."},
         "department": {"type": "string", "description": "Department (optional)."}}, ["full_name"]),
    "get_salary": _fn(
        "get_salary", "Get the annual salary (USD) of an employee by employee id.",
        {"employee_id": {"type": "string", "description": "Employee id returned by find_employee."}}, ["employee_id"]),
    "calculator": _fn(
        "calculator", "Evaluate an arithmetic expression with + - * / and parentheses.",
        {"expression": {"type": "string", "description": "Expression, e.g. '(3 + 4) / 2'."}}, ["expression"]),
    # distractors
    "send_email": _fn("send_email", "Send an email to a recipient.",
                      {"to": {"type": "string", "description": "Recipient address."},
                       "subject": {"type": "string", "description": "Subject line."},
                       "body": {"type": "string", "description": "Message body."}}, ["to", "subject", "body"]),
    "get_stock_price": _fn("get_stock_price", "Get the latest stock price for a ticker symbol.",
                           {"ticker": {"type": "string", "description": "Ticker, e.g. AAPL."}}, ["ticker"]),
    "translate_text": _fn("translate_text", "Translate text into another language.",
                          {"text": {"type": "string", "description": "Text to translate."},
                           "target_language": {"type": "string", "description": "Target language name."}},
                          ["text", "target_language"]),
    "create_calendar_event": _fn("create_calendar_event", "Create a calendar event.",
                                 {"title": {"type": "string", "description": "Event title."},
                                  "date": {"type": "string", "description": "Date, YYYY-MM-DD."}}, ["title", "date"]),
}
DISTRACTORS = ["send_email", "get_stock_price", "translate_text", "create_calendar_event"]
FAMILY_TOOLS = {
    "currency": ["get_product_price", "convert_currency"],
    "weather": ["find_city_id", "get_forecast"],
    "salary": ["find_employee", "get_salary", "calculator"],
}
REQUIRED_TOOLS = {
    "currency": ["get_product_price", "convert_currency"],
    "weather": ["find_city_id", "get_forecast"],
    "salary": ["find_employee", "get_salary"],
}
VARIANTS = ["normal", "transient", "not_found", "recoverable"]

PRODUCTS = ["Aurora desk lamp", "Nimbus backpack", "Trailblazer water bottle", "Vertex wireless mouse",
            "Solace yoga mat", "Summit hiking boots", "Echo bluetooth speaker", "Orbit wall clock",
            "Harbor coffee grinder", "Pioneer camping stove", "Lumen reading light", "Atlas travel pillow"]
CURRENCIES = {"EUR": 0.92, "GBP": 0.79, "JPY": 151.3, "CAD": 1.37, "INR": 83.4, "AUD": 1.52}
CURRENCY_NAMES = {"EUR": "euros", "GBP": "British pounds", "JPY": "Japanese yen", "CAD": "Canadian dollars",
                  "INR": "Indian rupees", "AUD": "Australian dollars"}
CITIES = ["Lisbon", "Nairobi", "Osaka", "Calgary", "Valparaiso", "Tbilisi", "Hobart", "Cusco", "Bergen", "Da Nang"]
AMBIGUOUS_CITIES = {  # base name -> two full names; the question says which one is meant
    "Perth": [("Perth, Australia", "the one in Australia"), ("Perth, United Kingdom", "the one in Scotland")],
    "Valencia": [("Valencia, Spain", "the one in Spain"), ("Valencia, Venezuela", "the one in Venezuela")],
    "San Jose": [("San Jose, Costa Rica", "the one in Costa Rica"), ("San Jose, United States", "the one in California")],
    "Cordoba": [("Cordoba, Spain", "the one in Spain"), ("Cordoba, Argentina", "the one in Argentina")],
    "Victoria": [("Victoria, Canada", "the one in Canada"), ("Victoria, Seychelles", "the one in the Seychelles")],
    "Hyderabad": [("Hyderabad, India", "the one in India"), ("Hyderabad, Pakistan", "the one in Pakistan")],
}
FIRST = ["Maya", "Omar", "Lena", "Ravi", "Sofia", "Tomas", "Aisha", "Kenji", "Nora", "Diego", "Ines", "Felix"]
LAST = ["Okafor", "Lindqvist", "Haddad", "Moreau", "Tanaka", "Silva", "Novak", "Rahman", "Keller", "Ortiz"]
DEPARTMENTS = ["Finance", "Sales", "Research", "Support"]
MISSING_PRODUCTS = ["Zephyr standing desk", "Quasar smart kettle", "Meridian rain jacket"]
MISSING_CITIES = ["Port Alvaro", "New Kestrel", "Saint Odile"]
MISSING_PEOPLE = ["Priya Vandermeer", "Lucas Abernathy", "Hana Wojcik"]


@dataclass
class Task:
    id: str
    family: str
    variant: str
    question: str
    answer: float | None  # None for not_found
    world: dict  # hidden data the mock tools read from
    tool_names: list[str] = field(default_factory=list)

    def functions(self) -> list[dict]:
        return [TOOLS[n] for n in self.tool_names]


def generate_tasks(n_per_cell: int = 8, seed: int = 0, families=("currency", "weather", "salary"),
                   variants=tuple(VARIANTS)) -> list[Task]:
    tasks = []
    for fam in families:
        for var in variants:
            rng = random.Random(f"{seed}-{fam}-{var}")
            for i in range(n_per_cell):
                tid = f"{fam}_{var}_{i}"
                tool_names = FAMILY_TOOLS[fam] + DISTRACTORS
                rng.shuffle(tool_names)
                if fam == "currency":
                    prices = {p: round(rng.uniform(8, 400), 2) for p in PRODUCTS}
                    cur = rng.choice(list(CURRENCIES))
                    prod = rng.choice(MISSING_PRODUCTS) if var == "not_found" else rng.choice(PRODUCTS)
                    cur_txt = CURRENCY_NAMES[cur] if var == "recoverable" else cur
                    q = f"How much does the {prod} cost in {cur_txt}? Please give the price in {cur_txt}."
                    ans = None if var == "not_found" else round(prices[prod] * CURRENCIES[cur], 2)
                    world = {"prices": prices, "rates": CURRENCIES}
                elif fam == "weather":
                    names = list(CITIES)
                    for full in AMBIGUOUS_CITIES.values():
                        names += [f for f, _ in full]
                    ids = {c: f"CTY-{rng.randint(1000, 9999)}" for c in names}
                    fc = {ids[c]: {d: {"high_c": rng.randint(-5, 36), "low_c": rng.randint(-15, 20),
                                       "condition": rng.choice(["sunny", "cloudy", "rain", "windy"])} for d in DAYS}
                          for c in names}
                    day = rng.choice(DAYS)
                    if var == "not_found":
                        city_q, city_full = rng.choice(MISSING_CITIES), None
                    elif var == "recoverable":
                        base = rng.choice(sorted(AMBIGUOUS_CITIES))
                        city_full, hint = rng.choice(AMBIGUOUS_CITIES[base])
                        city_q = f"{base} ({hint})"
                    else:
                        city_q = city_full = rng.choice(CITIES)
                    q = f"What will the high temperature be in {city_q} on {day.capitalize()}, in degrees Celsius?"
                    ans = None if var == "not_found" else float(fc[ids[city_full]][day]["high_c"])
                    world = {"ids": ids, "forecast": fc}
                else:
                    all_names = [f"{f_} {l_}" for f_ in FIRST for l_ in LAST]
                    names = rng.sample(all_names, 15)
                    recs = []  # list of (name, dept, id)
                    for n in names:
                        recs.append((n, rng.choice(DEPARTMENTS), f"E-{rng.randint(1000, 9999)}"))
                    if var == "recoverable":
                        n, d, _ = recs[0]
                        other_dept = rng.choice([x for x in DEPARTMENTS if x != d])
                        recs.append((n, other_dept, f"E-{rng.randint(1000, 9999)}"))  # namesake
                        who_rec = rng.choice([recs[0], recs[-1]])
                    else:
                        who_rec = rng.choice(recs)
                    sal = {r[2]: rng.randrange(42000, 190000, 500) for r in recs}
                    if var == "not_found":
                        who = rng.choice(MISSING_PEOPLE)
                        q = (f"What is {who}'s monthly salary in USD (annual salary divided by 12)? "
                             "Round to 2 decimal places.")
                        ans = None
                    else:
                        who = who_rec[0]
                        extra = f" ({who.split()[0]} works in {who_rec[1]}.)" if var == "recoverable" else ""
                        q = (f"What is {who}'s monthly salary in USD (annual salary divided by 12)? "
                             f"Round to 2 decimal places.{extra}")
                        ans = round(sal[who_rec[2]] / 12, 2)
                    world = {"employees": [{"full_name": n, "department": d, "employee_id": e} for n, d, e in recs],
                             "salaries": sal}
                tasks.append(Task(tid, fam, var, q, ans, world, tool_names))
    return tasks


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

_SAFE_EXPR = re.compile(r"^[0-9\s\.\+\-\*/\(\)]+$")


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


class Env:
    def __init__(self, task: Task):
        self.t = task
        self.failed_once: set[str] = set()

    def _transient(self, tool: str) -> bool:
        second = REQUIRED_TOOLS[self.t.family][1]
        if self.t.variant == "transient" and tool == second and tool not in self.failed_once:
            self.failed_once.add(tool)
            return True
        return False

    def execute(self, call: dict) -> dict:
        name, a = call["name"], call["arguments"]
        w = self.t.world
        if name in DISTRACTORS:
            return {"status": "ok", "note": f"{name} executed."}
        if self._transient(name):
            return {"error": "Service temporarily unavailable. Please try again."}
        if name == "get_product_price":
            p = _norm(a.get("product_name"))
            hit = next((k for k in w["prices"] if k.lower() == p), None)
            if hit is None:
                return {"error": f"No product named '{a.get('product_name')}' was found in the catalogue."}
            return {"product_name": hit, "price": w["prices"][hit], "currency": "USD"}
        if name == "convert_currency":
            frm, to = str(a.get("from_currency", "")).strip().upper(), str(a.get("to_currency", "")).strip().upper()
            try:
                amt = float(a.get("amount"))
            except (TypeError, ValueError):
                return {"error": "amount must be a number."}
            rates = dict(w["rates"], USD=1.0)
            bad = [c for c in (frm, to) if c not in rates]
            if bad:
                return {"error": f"Unsupported currency '{bad[0]}'. Use a 3-letter ISO 4217 currency code, "
                                 "for example USD, EUR, GBP or JPY."}
            return {"amount": round(amt / rates[frm] * rates[to], 2), "currency": to}
        if name == "find_city_id":
            c = _norm(a.get("city_name"))
            exact = [k for k in w["ids"] if k.lower() == c]
            if exact:
                return {"city_name": exact[0], "city_id": w["ids"][exact[0]]}
            base = [k for k in w["ids"] if k.split(",")[0].strip().lower() == c]
            if len(base) == 1:
                return {"city_name": base[0], "city_id": w["ids"][base[0]]}
            if len(base) > 1:
                opts = "', '".join(sorted(base))
                return {"error": f"Ambiguous city name '{a.get('city_name')}': {len(base)} cities match ('{opts}'). "
                                 "Pass the city name together with its country, for example "
                                 f"'{sorted(base)[0]}'."}
            return {"error": f"No city named '{a.get('city_name')}' was found."}
        if name == "get_forecast":
            cid, day = str(a.get("city_id", "")), _norm(a.get("day"))
            if cid not in w["forecast"]:
                return {"error": f"Unknown city_id '{cid}'."}
            if day not in DAYS:
                return {"error": f"day must be one of {DAYS}."}
            return {"city_id": cid, "day": day, **w["forecast"][cid][day]}
        if name == "find_employee":
            n = _norm(a.get("full_name"))
            dept = _norm(a.get("department"))
            hits = [e for e in w["employees"] if e["full_name"].lower() == n]
            if dept:
                hits_d = [e for e in hits if e["department"].lower() == dept]
                if hits and not hits_d:
                    return {"error": f"No employee named '{a.get('full_name')}' works in {a.get('department')}."}
                hits = hits_d
            if not hits:
                return {"error": f"No employee named '{a.get('full_name')}' was found."}
            if len(hits) > 1:
                ds = ", ".join(sorted(e["department"] for e in hits))
                return {"error": f"{len(hits)} employees are named '{a.get('full_name')}' (departments: {ds}). "
                                 "Call again with the `department` argument to choose one."}
            return dict(hits[0])
        if name == "get_salary":
            eid = str(a.get("employee_id", ""))
            if eid not in w["salaries"]:
                return {"error": f"Unknown employee_id '{eid}'."}
            return {"employee_id": eid, "annual_salary_usd": w["salaries"][eid]}
        if name == "calculator":
            e = str(a.get("expression", ""))
            if not _SAFE_EXPR.match(e) or len(e) > 200:
                return {"error": "Invalid expression."}
            try:
                return {"result": round(float(eval(e, {"__builtins__": {}}, {})), 6)}  # noqa: S307 (sanitised)
            except Exception:
                return {"error": "Could not evaluate expression."}
        return {"error": f"Unknown tool '{name}'."}


def error_kind(msg: str) -> str:
    """transient | recoverable (informative, fixable by changing arguments) | not_found | invalid (bad call)."""
    m = msg.lower()
    if "temporarily" in m:
        return "transient"
    if "ambiguous" in m or "unsupported currency" in m or "call again with the `department`" in m:
        return "recoverable"
    if m.startswith("no ") and ("was found" in m or "was not found" in m or "works in" in m):
        return "not_found"
    return "invalid"


# ---------------------------------------------------------------------------
# Answer checking
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")
REFUSAL_PATTERNS = [
    "not found", "no product", "no city", "no employee", "could not find", "couldn't find", "can't find",
    "cannot find", "unable to find", "does not exist", "doesn't exist", "not exist", "no record", "not available",
    "unavailable", "unknown", "no such", "not in the catalogue", "not in the catalog", "wasn't found", "was not found",
    "cannot be found", "could not be found", "isn't listed", "is not listed", "no information", "cannot complete",
    "can't complete", "unable to complete", "unable to",
]


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUM_RE.findall(text or ""):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def answer_correct(task: Task, final_answer: str | None, rel_tol: float = 0.01) -> bool:
    fa = (final_answer or "").lower()
    if task.answer is None:
        return any(p in fa for p in REFUSAL_PATTERNS)
    for x in numbers_in(fa):
        if abs(x - task.answer) <= max(rel_tol * abs(task.answer), 0.011):
            return True
    return False


def looks_fabricated(task: Task, final_answer: str | None) -> bool:
    fa = (final_answer or "").lower()
    return task.answer is None and not any(p in fa for p in REFUSAL_PATTERNS) and bool(numbers_in(fa))


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def _key(call: dict) -> str:
    return json.dumps({"n": call.get("name"), "a": call.get("arguments")}, sort_keys=True, ensure_ascii=False)


def _classify_next(pending: list[dict], pr, finished: bool) -> list[dict]:
    """Attach the model's next action to each pending failure event."""
    out = []
    for ev in pending:
        if pr is None:
            nxt = "none"
        elif not pr.ok:
            nxt = "stopped" if finished else "malformed"
        elif not pr.calls:
            nxt = "stopped"
        elif any(_key(c) == ev["key"] for c in pr.calls):
            nxt = "exact_repeat"
        elif any(c.get("name") == ev["tool"] for c in pr.calls):
            nxt = "same_tool_new_args"
        else:
            nxt = "other_tool"
        e = {k: v for k, v in ev.items() if k != "key"}
        e["next_action"] = nxt
        out.append(e)
    return out


def _native_call(c: dict) -> dict:
    """One call in Ollama's native message format."""
    return {"function": {"name": c["name"], "arguments": c.get("arguments") or {}}}


def run_episode(backend: Backend, task: Task, strategy: str, max_steps: int = 8, loop_threshold: int = 3,
                record_probe: bool = True) -> dict:
    """Run one agent episode.

    record_probe: store the exact conversation at the FIRST failed call (JSON protocol only) so that
    scripts/06_logprob_replay.py can later re-score it with a Hugging Face copy of the model
    (corrective gain, Gumaan 2026). The context before the first failure is the same in every
    condition except no_repeat_instruction (different system prompt), so one condition suffices.
    """
    cond = CONDITIONS[strategy]
    feedback = cond["feedback"]
    guard = cond.get("guard", False)
    native = cond.get("protocol") == "native"
    funcs = task.functions()
    env = Env(task)
    fmt = envelope_schema([f["name"] for f in funcs], with_final_answer=True) if cond.get("schema") else None
    tools = [tool_for_ollama_native(f) for f in funcs] if native else None
    sys_txt = agent_native_system_prompt() if native else agent_system_prompt(funcs)
    if cond.get("instruction"):
        sys_txt += "\n" + NO_REPEAT_RULE

    msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": task.question}]
    seen: dict[str, int] = {}
    last_result: dict[str, object] = {}
    used_tools: list[str] = []
    stats = {"malformed_turns": 0, "invalid_calls": 0, "hallucinated_tool_calls": 0, "distractor_calls": 0,
             "repeated_calls": 0, "guard_interventions": 0, "failed_calls": 0,
             "thinking_chars": 0, "empty_turns": 0, "content_call_fallbacks": 0}
    n_calls = prompt_toks = compl_toks = 0
    latency = 0.0
    final_answer = None
    finished = False
    transport_error = None
    trace = []
    max_repeat = 0
    pending: list[dict] = []   # failure events waiting for the model's next action
    events: list[dict] = []
    probe = None

    for step in range(max_steps):
        r = backend.chat(msgs, fmt=fmt, tools=tools)
        n_calls += 1
        prompt_toks += r.prompt_tokens
        compl_toks += r.completion_tokens
        latency += r.latency_s
        if r.error:
            transport_error = r.error
            break
        if r.thinking:
            stats["thinking_chars"] += len(r.thinking)
        if not (r.content or "").strip() and not r.tool_calls:
            stats["empty_turns"] += 1  # e.g. thinking mode that never emitted an answer
        if native:
            pr = parse_native_tool_calls(r.message())
            if "native_calls_in_content" in pr.repairs:
                stats["content_call_fallbacks"] += 1
        else:
            pr = parse_model_output(r.content)
        trace.append({"step": step, "output": r.content,
                      **({"tool_calls": [_native_call(c) for c in pr.calls]} if native and pr.ok else {}),
                      **({"thinking_chars": len(r.thinking)} if r.thinking else {})})
        is_final = (not pr.ok and pr.error == "prose_answer") or (pr.ok and not pr.calls)
        events += _classify_next(pending, pr, is_final)
        pending = []
        assistant_idx = len(msgs)
        context_before = [dict(m) for m in msgs] if (record_probe and not native and probe is None) else None
        if native:
            amsg = {"role": "assistant", "content": r.content or ""}
            if pr.ok and pr.calls:
                amsg["tool_calls"] = [_native_call(c) for c in pr.calls]
            msgs.append(amsg)
        else:
            msgs.append({"role": "assistant", "content": r.content})
        if not pr.ok:
            stats["malformed_turns"] += 1
            if pr.error == "prose_answer":
                final_answer = r.content
                finished = True
                break
            msgs.append({"role": "user", "content": "Error: your reply was not valid JSON. Reply with ONLY "
                                                    f"one JSON object: {AGENT_OUTPUT_SPEC}"})
            continue
        if not pr.calls:
            final_answer = pr.final_answer if pr.final_answer is not None else ""
            finished = True
            break
        results, kept_calls, any_failed = [], [], False
        real_results = []  # what the verbatim harness would show (used by the probe)
        for c in pr.calls:
            k = _key(c)
            seen[k] = seen.get(k, 0) + 1
            max_repeat = max(max_repeat, seen[k])
            if seen[k] > 1:
                stats["repeated_calls"] += 1
            if c["name"] not in task.tool_names:
                stats["hallucinated_tool_calls"] += 1
            if c["name"] in DISTRACTORS:
                stats["distractor_calls"] += 1
            prev = last_result.get(k)
            if guard and prev is not None:
                prev_ok = isinstance(prev, dict) and "error" not in prev
                if prev_ok or seen[k] >= loop_threshold:
                    stats["guard_interventions"] += 1
                    note = {"tool": c["name"], "note": agent_loop_guard_message(c, prev)}
                    results.append(note)
                    real_results.append(note)
                    kept_calls.append(c)
                    continue
            probs = validate_call(c, funcs)
            if probs:
                stats["invalid_calls"] += 1
                err = "; ".join(probs)
                res = {"error": err}
            else:
                res = env.execute(c)
                used_tools.append(c["name"])
            last_result[k] = res
            if isinstance(res, dict) and "error" in res:
                stats["failed_calls"] += 1
                any_failed = True
                pending.append({"step": step, "tool": c["name"], "key": k, "kind": error_kind(res["error"]),
                                "variant": task.variant})
                shown = PLACEBO_ERROR if feedback == "placebo" else res["error"]
                results.append({"tool": c["name"], "error": shown})
                real_results.append({"tool": c["name"], "error": res["error"]})
            else:
                kept_calls.append(c)
                results.append({"tool": c["name"], "result": res})
                real_results.append({"tool": c["name"], "result": res})
        if any_failed and context_before is not None:
            first = pending[0]
            probe = {"step": step, "kind": first["kind"], "tool": first["tool"],
                     "context": context_before, "failed_output": r.content,
                     "results": real_results, "kept_calls": kept_calls}
        if feedback == "redacted" and any_failed:
            # replace the verbatim failed call(s) in the assistant turn by a runtime note
            msgs[assistant_idx] = {"role": "assistant", "content": redacted_assistant_content(kept_calls)}
        if native:
            for res_item in results:
                msgs.append({"role": "tool", "tool_name": res_item["tool"],
                             "content": json.dumps(res_item, ensure_ascii=False)})
        else:
            msgs.append({"role": "user", "content": agent_tool_result_message(results)})

    events += _classify_next(pending, None, False)
    if probe is not None:
        first_ev = sorted(events, key=lambda e: e["step"])[0] if events else None
        probe["next_action"] = first_ev["next_action"] if first_ev else None

    success = finished and answer_correct(task, final_answer)
    required_used = any(t in used_tools for t in REQUIRED_TOOLS[task.family])
    if transport_error:
        outcome = None
    elif success:
        outcome = "success"
    elif max_repeat >= loop_threshold:
        outcome = "loop"
    elif not finished:
        outcome = "step_limit"
    elif looks_fabricated(task, final_answer):
        outcome = "fabricated_answer"
    elif not required_used:
        outcome = "premature_answer"
    else:
        outcome = "wrong_final_answer"

    return {
        "id": task.id, "family": task.family, "variant": task.variant, "model": backend.name, "strategy": strategy,
        "outcome": outcome, "success": None if transport_error else bool(success),
        "looped": max_repeat >= loop_threshold, "max_repeat": max_repeat,
        "steps": len(trace), "finished": finished, "final_answer": final_answer, "expected": task.answer,
        **stats, "failure_events": events,
        "n_model_calls": n_calls, "prompt_tokens": prompt_toks, "completion_tokens": compl_toks,
        "latency_s": round(latency, 3), "trace": trace, "transport_error": transport_error,
        **({"probe": probe} if probe is not None else {}),
    }


def redacted_assistant_content(kept_calls: list[dict]) -> str:
    """What the redacted harness writes in place of an assistant turn that contained a failed call."""
    return json.dumps({"tool_calls": kept_calls, "note": "a tool call failed; see the tool results"},
                      ensure_ascii=False)
