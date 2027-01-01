"""Offline tests for TRACE-X's token-free parts (no model, no evaluator)."""
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import types
import zipfile

import httpx2 as httpx  # the HTTP library of the pinned openai version
import openai
import pytest
from openai.types.chat import ChatCompletion

os.environ.setdefault("MODEL_NAME", "gemini-4-hydrogen")
os.environ.setdefault("OPENAI_API_KEY", "offline-test")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness as serve  # noqa: E402


class LocalSession:
  """Runs checker commands on this machine instead of a task container."""

  workdir = "/"

  async def exec(self, command, timeout_sec=120):
    p = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=timeout_sec)
    return {"exit_code": p.returncode, "output": p.stdout + p.stderr}

  async def log(self, text):
    pass


def test_manifest_from_plan_json():
  plan = 'Plan...\n```json\n{"deliverables": [{"path": "/app/out/calc.xlsx", "format": "xlsx"}], "hard_constraints": ["deflection < L/360"]}\n```'
  d, c = serve.parse_manifest(plan, "")
  assert d == [{"path": "/app/out/calc.xlsx", "format": "xlsx"}]
  assert c == ["deflection < L/360"]


def test_manifest_falls_back_to_instruction_paths():
  d, _ = serve.parse_manifest("no json here", "Write `/app/files/x/memo.pdf` and /app/files/x/schedule.csv.")
  assert [x["path"] for x in d] == ["/app/files/x/memo.pdf", "/app/files/x/schedule.csv"]


def test_checker_flags_missing_empty_and_bad_format():
  with tempfile.TemporaryDirectory() as tmp:
    good_pdf = os.path.join(tmp, "good.pdf"); open(good_pdf, "wb").write(b"%PDF-1.7\n...")
    bad_pdf = os.path.join(tmp, "bad.pdf"); open(bad_pdf, "w").write("not a pdf")
    empty = os.path.join(tmp, "empty.md"); open(empty, "w").close()
    bad_json = os.path.join(tmp, "x.json"); open(bad_json, "w").write("{oops")
    ifc = os.path.join(tmp, "m.ifc"); open(ifc, "w").write("ISO-10303-21;\nHEADER;")
    d = [{"path": p, "format": p.rsplit(".", 1)[-1]} for p in (good_pdf, bad_pdf, empty, bad_json, ifc)]
    d.append({"path": os.path.join(tmp, "missing.docx"), "format": "docx"})
    issues = asyncio.run(serve.deterministic_check(LocalSession(), d))
    got = {os.path.basename(i["deliverable"]): i["root_cause"] for i in issues}
    assert got == {
        "bad.pdf": "wrong_path_or_format",
        "empty.md": "missing_deliverable",
        "x.json": "wrong_path_or_format",
        "missing.docx": "missing_deliverable",
    }


def test_parse_verdict_json_and_fallbacks():
  assert serve.parse_verdict('{"verdict": "PASS", "issues": []}') == []
  assert serve.parse_verdict("**PASS**") == []
  issues = serve.parse_verdict('Here: {"verdict": "FAIL", "issues": [{"deliverable": "/app/a.pdf", "problem": "Load factor 1.2 used, ASCE 7 needs 1.6 for live load", "root_cause": "Wrong Code Clause", "severity": "hard"}]}')
  assert issues[0]["root_cause"] == "wrong_code_clause" and issues[0]["severity"] == "hard"
  assert serve.parse_verdict("1. The memo is missing section 3")[0]["root_cause"] == "other"


def test_recovery_prompt_groups_by_root_cause():
  text = serve.recovery_prompt([
      {"deliverable": "/a", "problem": "p1", "root_cause": "unit_error", "severity": "hard"},
      {"deliverable": "/b", "problem": "p2", "root_cause": "missing_deliverable", "severity": "hard"},
  ])
  assert text.index("missing deliverable") < text.index("unit error")
  assert "Fix only these items" in text


def test_call_budget_caps_roles_and_reserve(monkeypatch):
  monkeypatch.setattr(serve, "MAX_CALLS", 10)
  monkeypatch.setattr(serve, "PLAN_MAX_CALLS", 3)
  run = serve.Run.__new__(serve.Run)
  run.tokens, run.role_calls, run.reserve = {"calls": 0}, {}, 0
  run.role_calls["planner"] = 2
  assert run.capped("planner")  # the next planner call is its wrap-up
  run.role_calls["planner"] = 1
  assert not run.capped("planner")
  run.tokens["calls"], run.reserve = 5, 4
  assert run.capped("worker")  # leaves 4 calls for checking and fixing
  run.reserve = 0
  assert not run.capped("worker")
  run.tokens["calls"] = 9
  assert run.capped("verifier") and run.calls_left() == 1


# ---------------------------------------------------------------- low-quota providers

GROQ_TOO_LARGE = (
    "GroqException - Request too large for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
    "Limit {limit}, Requested {requested}, please reduce your message size and try again."
)
GROQ_BAD_TOOL = (
    "GroqException - Tool call validation failed: attempted to call tool 'JSON' which was not in "
    "request.tools (code: tool_use_failed)"
)


def api_error(cls, status, text):
  return cls(text, response=httpx.Response(status, request=httpx.Request("POST", "http://model")), body=None)


def reply(content=None, tool=None):
  calls = tool and [{"id": tool[0], "type": "function", "function": {"name": tool[1], "arguments": json.dumps(tool[2])}}]
  return ChatCompletion.model_validate({
      "id": "x", "object": "chat.completion", "created": 0, "model": "m",
      "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "stop",
                   "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
      "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
  })


class FakeSession:
  """An in-memory task session: canned files and bash output, recorded log."""

  workdir, instruction, mcp_servers, final_message = "/w", "Write /w/out/memo.md", [], ""

  def __init__(self, files=None, output="ok"):
    self.files, self.output, self.lines = files or {}, output, []

  def time_left(self):
    return None

  async def log(self, text):
    self.lines.append(text)

  async def usage(self, *args):
    pass

  async def exec(self, command, timeout_sec=120):
    return {"exit_code": 0, "output": self.output}

  async def read_file(self, path):
    return self.files[path]


class FakeModel:
  """Stands in for the OpenAI client: `answer(messages)` returns a reply or raises."""

  def __init__(self, answer):
    self.seen = []

    async def create(**kwargs):
      self.seen.append(json.loads(json.dumps(kwargs["messages"])))
      return answer(kwargs["messages"])

    self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


def use_model(monkeypatch, answer):
  model = FakeModel(answer)
  monkeypatch.setattr(serve, "client", model)
  monkeypatch.setattr(serve, "MIN_CALL_INTERVAL_SEC", 0)
  slept = []

  async def sleep(sec):
    slept.append(sec)

  monkeypatch.setattr(serve.asyncio, "sleep", sleep)
  return model, slept


def assert_valid_history(messages):
  """Every tool result answers a call of the assistant turn before it, with JSON arguments."""
  open_calls = set()
  for m in messages:
    if m["role"] == "tool":
      assert m["tool_call_id"] in open_calls
      open_calls.discard(m["tool_call_id"])
    else:
      assert not open_calls, "a tool call was left without its result"
      for c in m.get("tool_calls") or []:
        json.loads(c["function"]["arguments"])
        open_calls.add(c["id"])


def history(turns, result="r" * 1500, arguments=None):
  messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "TASK"}]
  for n in range(turns):
    call = {"id": f"c{n}", "type": "function", "function": {"name": "bash", "arguments": json.dumps(arguments or {"command": f"step-{n}"})}}
    messages += [{"role": "assistant", "tool_calls": [call]}, {"role": "tool", "tool_call_id": f"c{n}", "content": result}]
  return messages


def test_request_over_the_per_minute_limit_is_shortened_not_waited_out(monkeypatch):
  limit = 6000  # characters here; the provider counts tokens

  def answer(messages):
    size = len(json.dumps(messages))
    if size > limit:
      raise api_error(openai.RateLimitError, 429, GROQ_TOO_LARGE.format(limit=limit, requested=size))
    return reply("done")

  _, slept = use_model(monkeypatch, answer)
  run = serve.Run(FakeSession())
  messages = history(3, result="r" * 7000)
  assert asyncio.run(run.agent(messages, "worker", 0)) == "done"
  assert slept == [] and run.rate_limited == 0
  assert_valid_history(messages)


def test_ordinary_rate_limit_is_still_waited_out(monkeypatch):
  errors = [api_error(openai.RateLimitError, 429, "Rate limit reached: Limit 8000, Used 6106, Requested 2033. Try again in 1s")]

  def answer(messages):
    if errors:
      raise errors.pop()
    return reply("done")

  _, slept = use_model(monkeypatch, answer)
  run = serve.Run(FakeSession())
  messages = history(1, result="r" * 7000)
  assert asyncio.run(run.agent(messages, "worker", 0)) == "done"
  assert slept == [serve.RATE_LIMIT_WAIT_SEC]
  assert messages[3]["content"] == "r" * 7000


def test_request_that_cannot_be_shortened_fails_at_once(monkeypatch):
  def answer(messages):
    raise api_error(openai.RateLimitError, 429, GROQ_TOO_LARGE.format(limit=10, requested=5000))

  _, slept = use_model(monkeypatch, answer)
  run = serve.Run(FakeSession())
  with pytest.raises(openai.RateLimitError):
    asyncio.run(run.agent(history(0), "worker", 0))
  assert slept == []


def test_shorten_keeps_the_newest_result_and_cuts_older_ones():
  run = serve.Run(FakeSession())
  messages = history(3, result="r" * 5000)
  assert asyncio.run(run.shorten(messages, 0.6))
  assert messages[-1]["content"] == "r" * 5000
  assert len(messages[3]["content"]) < 2000


def test_shorten_cuts_long_old_tool_arguments():
  run = serve.Run(FakeSession())
  messages = history(2, result="ok", arguments={"path": "/w/a.py", "content": "x" * 9000})
  before = len(json.dumps(messages))
  assert asyncio.run(run.shorten(messages, 0.6))
  assert len(json.dumps(messages)) <= before * 0.6
  assert_valid_history(messages)
  assert json.loads(messages[-2]["tool_calls"][0]["function"]["arguments"])["content"] == "x" * 9000


def test_shorten_drops_oldest_turns_when_nothing_is_long():
  run = serve.Run(FakeSession())
  messages = history(20)
  before = len(json.dumps(messages))
  assert asyncio.run(run.shorten(messages, 0.5))
  assert len(json.dumps(messages)) <= before * 0.5
  assert_valid_history(messages)
  assert [m["content"] for m in messages[:2]] == ["SYSTEM", "TASK"]
  assert messages[-2]["tool_calls"][0]["id"] == "c19"
  assert "step-0" in json.dumps(messages[2])  # a note still says which steps were taken


def test_shorten_repeatedly_always_shrinks_then_gives_up():
  run = serve.Run(FakeSession())
  messages, sizes = history(12, result="r" * 5000), []
  while asyncio.run(run.shorten(messages, 0.7)):
    sizes.append(len(json.dumps(messages)))
    assert_valid_history(messages)
    assert len(sizes) < 60
  assert sizes == sorted(set(sizes), reverse=True)


def test_read_file_refuses_binary_files():
  files = {"/w/a.xlsx": b"PK\x03\x04\x14\x00\x00\x00" + bytes(range(256)) * 40, "/w/b.pdf": b"%PDF-1.7\n1 0 obj", "/w/c.csv": "load,°C\n1,2".encode()}
  run = serve.Run(FakeSession(files))

  def read(path):
    return asyncio.run(run.run_tool({"name": "read_file", "arguments": json.dumps({"path": path})}, "planner"))

  assert read("/w/a.xlsx").startswith("error:") and len(read("/w/a.xlsx")) < 400
  assert read("/w/b.pdf").startswith("error:")
  assert read("/w/c.csv") == "load,°C\n1,2"


@pytest.mark.parametrize("error", [
    GROQ_BAD_TOOL,
    "GroqException - Failed to parse tool call arguments as JSON (code: tool_use_failed)",
    "GroqException - Parsing failed. The model generated output that could not be parsed. (code: output_parse_failed)",
])
def test_reply_the_provider_cannot_parse_is_retried_with_a_hint(monkeypatch, error):
  errors = [api_error(openai.BadRequestError, 400, error)]

  def answer(messages):
    if errors:
      raise errors.pop()
    return reply('{"verdict": "PASS", "issues": []}')

  model, _ = use_model(monkeypatch, answer)
  run = serve.Run(FakeSession())
  assert serve.parse_verdict(asyncio.run(run.agent(history(1), "verifier", 0))) == []
  hint = model.seen[1][-1]["content"]
  assert "plain text" in hint and "bash" in hint and "python tool" in hint


def test_other_bad_requests_still_fail(monkeypatch):
  def answer(messages):
    raise api_error(openai.BadRequestError, 400, "unknown parameter: foo")

  use_model(monkeypatch, answer)
  with pytest.raises(openai.BadRequestError):
    asyncio.run(serve.Run(FakeSession()).agent(history(1), "worker", 0))


def reports(session):
  return [json.loads(l.removeprefix("TRACEX_REPORT ")) for l in session.lines if l.startswith("TRACEX_REPORT ")]


def test_report_is_logged_when_the_task_fails(monkeypatch):
  def answer(messages):
    raise api_error(openai.AuthenticationError, 401, "bad key")

  use_model(monkeypatch, answer)
  session = FakeSession()
  with pytest.raises(openai.AuthenticationError):
    asyncio.run(serve.solve(session))
  [report] = reports(session)
  assert "AuthenticationError" in report["error"] and report["stages"][0][0] == "plan"


def test_report_is_logged_once_without_error_when_the_task_succeeds(monkeypatch):
  monkeypatch.setattr(serve, "VERIFY", False)
  use_model(monkeypatch, lambda messages: reply("All done"))
  session = FakeSession()
  assert asyncio.run(serve.solve(session)) == "All done"
  [report] = reports(session)
  assert report["error"] is None and report["deliverables"] == ["/w/out/memo.md"]


BIG_PLAN = "| row | " + "- check every zone \u2022 " * 900 + '\n```json\n{"deliverables": [{"path": "/w/out/a.xlsx", "format": "xlsx"}]}\n```'


def role_of(messages):
  return next(r for r, p in (("planner", "You plan"), ("worker", "You are an expert"), ("verifier", "You independently")) if messages[0]["content"].startswith(p))


def test_long_plan_is_capped_for_the_worker_but_keeps_task_and_manifest(monkeypatch):
  monkeypatch.setattr(serve, "PLAN_CHARS", 5000)
  monkeypatch.setattr(serve, "VERIFY", False)
  model, _ = use_model(monkeypatch, lambda m: reply(BIG_PLAN if role_of(m) == "planner" else "All done"))
  session = FakeSession()
  asyncio.run(serve.solve(session))
  planner, worker = model.seen
  assert "5000 characters" in planner[0]["content"]
  assert len(worker[1]["content"]) < 5200 + len(session.instruction)
  assert worker[1]["content"].startswith(session.instruction) and "/w/out/a.xlsx" in worker[1]["content"]
  assert reports(session)[0]["deliverables"] == ["/w/out/a.xlsx", "/w/out/memo.md"]  # the plan's file, then the task's


def test_plan_is_untouched_without_a_cap(monkeypatch):
  monkeypatch.setattr(serve, "PLAN_CHARS", 0)
  monkeypatch.setattr(serve, "VERIFY", False)
  model, _ = use_model(monkeypatch, lambda m: reply(BIG_PLAN if role_of(m) == "planner" else "All done"))
  asyncio.run(serve.solve(FakeSession()))
  assert BIG_PLAN in model.seen[1][1]["content"] and "characters" not in model.seen[0][0]["content"]


def lean_env(name="lean_settings.txt"):
  """submission.yaml's settings with a dev settings file on top, as dev/run_dev.sh runs them."""
  root = os.path.dirname(serve.__file__)
  env = dict(re.findall(r'^  ([A-Z_]+): "(\d+)"', open(os.path.join(root, "submission.yaml")).read(), re.M))
  lean = dict(re.findall(r"^([A-Z_]+)=(\d+)$", open(os.path.join(root, "dev", name)).read(), re.M))
  assert lean and set(lean) <= set(env)  # the script can only change settings submission.yaml lists
  return {k: int(v) for k, v in {**env, **lean}.items()}


def test_lean_settings_fit_a_whole_task_under_8000_tokens_per_minute(monkeypatch):
  """Plan, work, verify and fix with the lean caps, long plans and long tool output."""
  env = lean_env()
  for name in ("PLAN_CHARS", "REVIEW_CHARS", "MAX_CALLS", "PLAN_MAX_CALLS", "VERIFY_MAX_CALLS", "FIX_MAX_CALLS", "MAX_FIX_ROUNDS"):
    monkeypatch.setattr(serve, name, env[name])
  monkeypatch.setattr(serve.clip, "__defaults__", (env["RESULT_CHARS"],))
  room = (8000 - 1800) * 3.6  # characters left beside the output reserve and tool schemas
  count, verdicts = {}, ['{"verdict": "FAIL", "issues": [{"deliverable": "", "problem": "p", "root_cause": "unit_error", "severity": "hard"}]}', '{"verdict": "PASS", "issues": []}']

  def answer(messages):
    size = len(json.dumps(messages, ensure_ascii=False))
    if size > room:
      raise api_error(openai.RateLimitError, 429, GROQ_TOO_LARGE.format(limit=8000, requested=int(size / 3.6) + 1800))
    assert_valid_history(messages)
    assert "TASK-START" in messages[1]["content"] and "TASK-END" in messages[1]["content"]
    role = role_of(messages)
    n = count[role] = count.get(role, 0) + 1
    if messages[-1] == serve.WRAP_UP or n % 25 == 0:
      return reply(verdicts.pop(0) if role == "verifier" else {"planner": BIG_PLAN, "worker": "S" * 1500}[role])
    return reply(tool=(f"{role}{n}", "bash", {"command": f"cat {n}"}))

  _, slept = use_model(monkeypatch, answer)
  session = FakeSession(output="12.5 kip \u2022 " * 2000)
  session.instruction = "TASK-START " + "t" * 7900 + " TASK-END"
  asyncio.run(serve.solve(session))
  [report] = reports(session)
  assert report["error"] is None and report["fix_rounds"] == 1
  assert [s for s, _ in report["stages"]] == ["plan", "work", "check0", "verify0", "fix1", "check1", "verify1"]
  assert report["tokens"]["calls"] <= env["MAX_CALLS"] and slept == []


# ---------------------------------------------------------------- unfinished work


class DiskSession(LocalSession, FakeSession):
  """A session whose commands and writes hit a real temporary folder."""

  def __init__(self, folder):
    FakeSession.__init__(self)
    self.workdir = self.folder = str(folder)
    self.target = os.path.join(self.folder, "memo.md")
    self.instruction = "Summarise the loads."

  log = FakeSession.log

  async def write_file(self, path, content):
    with open(path, "w") as f:
      return f.write(content)


def script(monkeypatch, session, worker):
  """Runs a task with a plan for one file and the given worker replies (the last one repeats)."""
  plan = '```json\n' + json.dumps({"deliverables": [{"path": session.target, "format": "md"}]}) + '\n```'
  worker = list(worker)

  def answer(messages):
    role = role_of(messages)
    if role != "worker":
      return reply(plan if role == "planner" else '{"verdict": "PASS", "issues": []}')
    return worker.pop(0) if len(worker) > 1 else worker[0]

  model, _ = use_model(monkeypatch, answer)
  final = asyncio.run(serve.solve(session))
  return final, [m for m in model.seen if role_of(m) == "worker"], reports(session)[0]


def test_worker_that_stops_before_its_files_exist_is_sent_back(monkeypatch, tmp_path):
  session = DiskSession(tmp_path)
  final, seen, report = script(monkeypatch, session, [
      reply("I have listed the folder. The next step is to create the file."),
      reply(tool=("c1", "write_file", {"path": session.target, "content": "12.5 kip"})),
      reply("Wrote the memo."),
  ])
  assert final == "Wrote the memo." and open(session.target).read() == "12.5 kip"
  assert session.target in seen[1][-1]["content"]
  assert report["sent_back"] == 1 and report["fix_rounds"] == 0 and report["error"] is None


def test_worker_with_finished_files_is_not_sent_back(monkeypatch, tmp_path):
  session = DiskSession(tmp_path)
  write = reply(tool=("c1", "write_file", {"path": session.target, "content": "12.5 kip"}))
  final, seen, report = script(monkeypatch, session, [write, reply("Done.")])
  assert final == "Done." and len(seen) == 2 and report["sent_back"] == 0


def test_worker_that_never_starts_is_not_sent_back_forever(monkeypatch, tmp_path):
  monkeypatch.setattr(serve, "MAX_FIX_ROUNDS", 0)
  _, seen, report = script(monkeypatch, DiskSession(tmp_path), [reply("Next I will create the file.")])
  assert len(seen) == 1 + serve.IDLE_SEND_BACKS and report["sent_back"] == serve.IDLE_SEND_BACKS


def test_baseline_without_checks_is_not_sent_back(monkeypatch, tmp_path):
  monkeypatch.setattr(serve, "VERIFY", False)
  final, seen, report = script(monkeypatch, DiskSession(tmp_path), [reply("Next I will create the file.")])
  assert len(seen) == 1 and report["sent_back"] == 0


def test_worker_out_of_calls_is_not_sent_back(monkeypatch, tmp_path):
  monkeypatch.setattr(serve, "MAX_CALLS", 6)
  monkeypatch.setattr(serve, "VERIFY_MAX_CALLS", 2)
  monkeypatch.setattr(serve, "FIX_MAX_CALLS", 2)
  _, seen, report = script(monkeypatch, DiskSession(tmp_path), [reply("Next I will create the file.")])
  assert report["tokens"]["calls"] <= 6


def test_manifest_adds_output_files_named_in_the_task():
  plan = '```json\n{"deliverables": [{"path": "/w/output/calc.pdf", "format": "pdf"}]}\n```'
  task = "Read `/w/input/brief.md` first; write your deliverable to `/w/output/submission.zip`. Save /w/output/calc.pdf too."
  d, _ = serve.parse_manifest(plan, task)
  assert d == [{"path": "/w/output/calc.pdf", "format": "pdf"}, {"path": "/w/output/submission.zip", "format": "zip"}]


# ---------------------------------------------------------------- python tool


def test_python_tool_runs_code_for_every_role(tmp_path):
  run = serve.Run(DiskSession(tmp_path))
  code = "import os\nfor word in ('it\\'s', \"$HOME\", '`x`'):\n  print(word)\nopen(%r, 'w').write('made')" % str(tmp_path / "a.txt")
  for role in ("planner", "worker", "verifier"):
    assert "python" in [t["function"]["name"] for t in run.tools(role)]
    out = asyncio.run(run.run_tool({"name": "python", "arguments": json.dumps({"code": code})}, role))
    assert out == "exit code 0\nit's\n$HOME\n`x`\n"
  assert (tmp_path / "a.txt").read_text() == "made"


def test_python_tool_accepts_raw_code_as_arguments(tmp_path):
  call = {"name": "python", "arguments": "import math\nprint(math.floor(2.5))"}
  assert asyncio.run(serve.Run(DiskSession(tmp_path)).run_tool(call, "worker")) == "exit code 0\n2\n"
  assert json.loads(call["arguments"])["code"].startswith("import math")  # the history stays valid JSON
  broken = {"name": "python", "arguments": '{"code": "print(1)'}
  assert "not a JSON object" in asyncio.run(serve.Run(DiskSession(tmp_path)).run_tool(broken, "worker"))


def test_python_tool_returns_the_traceback(tmp_path):
  out = asyncio.run(serve.Run(DiskSession(tmp_path)).run_tool({"name": "python", "arguments": '{"code": "1/0"}'}, "worker"))
  assert out.startswith("exit code 1\n") and "ZeroDivisionError" in out


# ---------------------------------------------------------------- blank templates

HEADERS = {"Zones": ["id", "plf"], "Cost": ["item", "usd"]}


def workbook(path, rows=None):
  """Writes a workbook with HEADERS and the given rows per sheet."""
  openpyxl = pytest.importorskip("openpyxl")
  path.parent.mkdir(parents=True, exist_ok=True)
  wb = openpyxl.Workbook()
  wb.remove(wb.active)
  for name, header in HEADERS.items():
    ws = wb.create_sheet(name)
    for row in [header] + (rows or {}).get(name, []):
      ws.append(row)
  wb.save(path)
  return path


FILLED = {"Zones": [["Z1", 410]], "Cost": [["deck", 9000]]}


def template_issues(tmp_path, *names, **kwargs):
  """Checks files in tmp_path/output; returns {file name: problem}."""
  session = DiskSession(tmp_path)
  files = [{"path": str(tmp_path / "output" / n), "format": n.rsplit(".", 1)[-1]} for n in names]
  issues = asyncio.run(serve.deterministic_check(session, files, **kwargs))
  assert all(i["root_cause"] == "incomplete" and i["severity"] == "hard" for i in issues)
  return {os.path.basename(i["deliverable"]): i["problem"] for i in issues}


def old(path):
  """Dates a file back to before the run, like the task's own files."""
  os.utime(path, (1_700_000_000, 1_700_000_000))
  return path


def test_checker_flags_copied_and_resaved_templates(tmp_path):
  blank = old(workbook(tmp_path / "templates" / "schedule_template.xlsx"))
  drawing = tmp_path / "templates" / "plan_template.dxf"
  drawing.write_text("0\nSECTION\n0\nEOF\n")
  old(drawing)
  out = tmp_path / "output"
  out.mkdir()
  (out / "copy.xlsx").write_bytes(blank.read_bytes())
  workbook(out / "resaved.xlsx")
  workbook(out / "partly.xlsx", {"Zones": FILLED["Zones"]})
  workbook(out / "done.xlsx", FILLED)
  (out / "plan.dxf").write_bytes(drawing.read_bytes())
  (tmp_path / "a_template.xlsx").symlink_to(tmp_path / "gone")  # unreadable files do not stop the check
  found = template_issues(tmp_path, "copy.xlsx", "resaved.xlsx", "partly.xlsx", "done.xlsx", "plan.dxf")
  assert set(found) == {"copy.xlsx", "resaved.xlsx", "partly.xlsx", "plan.dxf"}
  assert "schedule_template.xlsx" in found["copy.xlsx"] and "schedule_template.xlsx" in found["resaved.xlsx"]
  assert "Cost" in found["partly.xlsx"] and "Zones" not in found["partly.xlsx"]


def test_checker_looks_inside_a_zip(tmp_path):
  blank = old(workbook(tmp_path / "templates" / "schedule_template.xlsx"))
  out = tmp_path / "output"
  workbook(out / "schedule.xlsx", FILLED)
  (out / "notes.md").write_text("final")

  def pack(name, schedule, notes):
    with zipfile.ZipFile(out / name, "w") as z:
      z.writestr("schedule.xlsx", schedule)
      z.writestr("notes.md", notes)

  pack("blank.zip", blank.read_bytes(), "final")
  pack("stale.zip", (out / "schedule.xlsx").read_bytes(), "draft")
  pack("good.zip", (out / "schedule.xlsx").read_bytes(), "final")
  found = template_issues(tmp_path, "schedule.xlsx", "notes.md", "blank.zip", "stale.zip", "good.zip")
  assert set(found) == {"blank.zip", "stale.zip"}
  assert "schedule.xlsx" in found["blank.zip"] and "template" in found["blank.zip"]
  assert "notes.md" in found["stale.zip"]


@pytest.mark.parametrize("sep", ["!", "!/", "/", "::"])
def test_files_named_inside_a_zip_are_checked_in_the_zip(tmp_path, sep):
  archive = tmp_path / "output" / "pack.zip"
  archive.parent.mkdir()
  entries = [{"path": f"{archive}{sep}{n}", "format": n[-3:]} for n in ("a.pdf", "b.dxf")]
  plan = "```json\n" + json.dumps({"deliverables": entries}) + "\n```"
  deliverables, _ = serve.parse_manifest(plan, f"Write `{archive}`.")
  assert [d["path"] for d in deliverables] == [str(archive)]

  def check(*names):
    with zipfile.ZipFile(archive, "w") as z:
      for n in names:
        z.writestr(f"pack/{n}", "x")
    return asyncio.run(serve.deterministic_check(DiskSession(tmp_path), deliverables))

  assert check("a.pdf", "b.dxf") == []
  [issue] = check("a.pdf")
  assert issue["deliverable"] == str(archive) and "b.dxf" in issue["problem"] and "a.pdf" not in issue["problem"]


def test_checker_accepts_templates_filled_in_place_and_copied_inputs(tmp_path):
  out = tmp_path / "output"
  filled = workbook(tmp_path / "templates" / "schedule_template.xlsx", FILLED)  # edited during the run
  drawing = tmp_path / "project" / "site.dxf"
  drawing.parent.mkdir()
  drawing.write_text("0\nSECTION\n0\nEOF\n")
  old(drawing)
  out.mkdir()
  (out / "schedule.xlsx").write_bytes(filled.read_bytes())
  (out / "site.dxf").write_bytes(drawing.read_bytes())
  assert template_issues(tmp_path, "schedule.xlsx", "site.dxf", elapsed=60) == {}


def test_worker_that_leaves_a_blank_template_is_sent_back(monkeypatch, tmp_path):
  blank = tmp_path / "templates" / "memo_template.md"
  blank.parent.mkdir()
  blank.write_text("# Memo\n")
  old(blank)
  session = DiskSession(tmp_path / "output")
  (tmp_path / "output").mkdir()
  final, seen, report = script(monkeypatch, session, [
      reply(tool=("c1", "bash", {"command": f"cp {blank} {session.target}"})),
      reply("All files are in place."),
      reply(tool=("c2", "write_file", {"path": session.target, "content": "# Memo\n12.5 kip"})),
      reply("Wrote the memo."),
  ])
  assert final == "Wrote the memo." and report["sent_back"] == 1 and report["fix_rounds"] == 0
  assert session.target in seen[2][-1]["content"] and "memo_template.md" in seen[2][-1]["content"]


# ---------------------------------------------------------------- source documents


def project(tmp_path):
  """A task folder with documents, a template, an app's hidden files and an empty output folder."""
  for name in ("project/10_loads/criteria_rev2.pdf", "project/10_loads/wind.csv", "library/code.txt", "templates/memo_template.md", ".app/state.json"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"text of {name}")
  (tmp_path / "output").mkdir(exist_ok=True)
  session = DiskSession(tmp_path)
  session.target = str(tmp_path / "output" / "memo.md")
  return session


def write_memo(session, n="w"):
  return reply(tool=(n, "write_file", {"path": session.target, "content": "12.5 kip"}))


def run_bash(command, n="b"):
  return reply(tool=(n, "bash", {"command": command}))


READ_ALL = "cat project/10_loads/criteria_rev2.pdf project/10_loads/wind.csv library/code.txt"


def in_folder(session):
  """Makes the session's commands run in its folder, as in a task container."""
  execute = session.exec

  async def exec_(command, timeout_sec=120):
    return await execute(f"cd {session.folder} && {{ {command}\n}}", timeout_sec)

  session.exec = exec_
  return session


def test_worker_is_told_which_files_the_task_supplies(monkeypatch, tmp_path):
  session = in_folder(project(tmp_path))
  _, seen, report = script(monkeypatch, session, [run_bash(READ_ALL), write_memo(session), reply("Done.")])
  prompt = seen[0][1]["content"]
  for name in ("criteria_rev2.pdf", "wind.csv", "code.txt"):
    assert name in prompt
  assert "state.json" not in prompt and "memo_template.md" not in prompt
  assert report["documents"] == {"supplied": 3, "opened": 3}


def test_worker_that_opens_no_document_is_sent_back(monkeypatch, tmp_path):
  session = in_folder(project(tmp_path))
  final, seen, report = script(monkeypatch, session, [
      run_bash("ls -R project library", "a"),  # a listing is not reading
      write_memo(session),
      reply("All values are in place."),
      run_bash(READ_ALL, "c"),
      reply("Done from the criteria."),
  ])
  assert final == "Done from the criteria."
  note = seen[3][-1]
  assert note["role"] == "user" and "criteria_rev2.pdf" in note["content"]
  assert report["documents"] == {"supplied": 3, "opened": 3}


def test_unread_documents_are_pointed_out_once(monkeypatch, tmp_path):
  session = in_folder(project(tmp_path))
  final, seen, report = script(monkeypatch, session, [
      run_bash("cat project/10_loads/criteria_rev2.pdf", "a"), write_memo(session), reply("Done."), reply("The rest does not matter."),
  ])
  assert final == "The rest does not matter." and len(seen) == 4
  note = seen[3][-1]["content"]
  assert "wind.csv" in note and "code.txt" in note and "criteria_rev2.pdf" not in note
  assert report["documents"] == {"supplied": 3, "opened": 1}


@pytest.mark.parametrize("call,opened", [
    (("bash", {"command": "for f in project/*/*; do echo \"$f\"; head -c 20 \"$f\"; done"}), 2),
    (("python", {"code": "import glob\nfor f in glob.glob('project/**/*.csv', recursive=True): print(f, open(f).read())"}), 1),
    (("bash", {"command": "find . -name '*.csv'"}), 0),
    (("bash", {"command": "find . -type f | head -n 50"}), 0),
    # citing a document in a file that is being written is not reading it
    (("python", {"code": "f = open('output/reg.txt', 'w')\nf.write('project/10_loads/criteria_rev2.pdf, clause 3.2')"}), 0),
    (("python", {"code": "import json\nopen('output/r.json', 'w'); rows = [['criteria_rev2.pdf', '3.2']]\njson.dump(rows, open('output/r.json', 'w'))"}), 0),
    (("bash", {"command": "cat > output/basis.md <<'EOF'\nSource: criteria_rev2.pdf\nEOF"}), 0),
    # text converted to another file, then read
    (("bash", {"command": "cp project/10_loads/criteria_rev2.pdf output/criteria_rev2.txt; cat output/criteria_rev2.txt"}), 1),
    (("bash", {"command": "find project -name '*.csv' | xargs grep -H wind"}), 1),
    (("bash", {"command": "cat project/10_loads/criteria_rev2.pdf; exit 1"}), 0),
])
def test_opened_documents_are_counted_from_commands(tmp_path, call, opened):
  session = in_folder(project(tmp_path))
  run = serve.Run(session)

  async def go():
    run.documents = await serve.find_documents(session)
    await run.run_tool({"name": call[0], "arguments": json.dumps(call[1])}, "worker")

  asyncio.run(go())
  assert len(run.opened) == opened


def test_documents_are_found_when_the_task_folder_is_under_a_hidden_one(tmp_path):
  session = project(tmp_path / ".cache")
  found = asyncio.run(serve.find_documents(session))
  assert [os.path.basename(d) for d in found] == ["code.txt", "criteria_rev2.pdf", "wind.csv"]


def test_planner_that_opens_no_document_is_sent_back(monkeypatch, tmp_path):
  session = in_folder(project(tmp_path))
  plan = reply('```json\n' + json.dumps({"deliverables": [{"path": session.target, "format": "md"}]}) + '\n```')
  steps = {"planner": [plan, run_bash(READ_ALL), plan], "worker": [write_memo(session), reply("Done.")]}
  model, _ = use_model(monkeypatch, lambda m: steps[role_of(m)].pop(0) if role_of(m) in steps else reply('{"verdict": "PASS", "issues": []}'))
  assert asyncio.run(serve.solve(session)) == "Done."
  assert "criteria_rev2.pdf" in model.seen[1][-1]["content"] and steps == {"planner": [], "worker": []}


def test_baseline_gets_no_file_list_and_no_source_check(monkeypatch, tmp_path):
  monkeypatch.setattr(serve, "VERIFY", False)
  final, seen, report = script(monkeypatch, in_folder(project(tmp_path)), [reply("Done.")])
  assert final == "Done." and len(seen) == 1 and "criteria_rev2.pdf" not in seen[0][1]["content"]


def test_placeholder_evidence_is_refused():
  run = serve.Run(FakeSession())

  def record(**entry):
    return asyncio.run(run.run_tool({"name": "record_evidence", "arguments": json.dumps({"item": "capacity", "value": "10 plf", "deliverable": "a.xlsx", **entry})}, "worker"))

  assert record(source="computed from placeholder values", method="assigned placeholder").startswith("error")
  assert record(source="", method="ASCE 7").startswith("error")
  assert run.ledger == []
  assert record(source="criteria_rev2.pdf p. 3", method="assumed uniform, clause 4.2").startswith("recorded")


def test_file_list_names_the_shared_folder_once():
  root = "/filesystem/a_long_task_folder_name__blind"
  text = serve.file_list([f"{root}/library/code.pdf", f"{root}/project/10_loads/criteria.pdf", f"{root}/project/10_loads/wind.csv", f"{root}/task.md"])
  assert text.count(root) == 1
  for line in ("library/: code.pdf", "project/10_loads/: criteria.pdf, wind.csv", "task.md"):
    assert line in text
  assert serve.file_list([f"{root}/task.md"]) == f"- {root}/: task.md"


def test_lean_mode_waits_out_the_daily_limit_within_the_task_time():
  """Groq's free tier refills its daily tokens all day, so waiting beats giving up."""
  assert 4 * 3600 <= lean_env()["RATE_LIMIT_PATIENCE_SEC"] < 6 * 3600


# ---------------------------------------------------------------- a small call budget


def small_budget(monkeypatch, calls=12):
  monkeypatch.setattr(serve, "MAX_CALLS", calls)
  for name in ("PLAN_MAX_CALLS", "VERIFY_MAX_CALLS", "FIX_MAX_CALLS"):
    monkeypatch.setattr(serve, name, 2)


def test_model_is_told_how_many_replies_it_has(monkeypatch, tmp_path):
  small_budget(monkeypatch)
  session = DiskSession(tmp_path)
  write = reply(tool=("c1", "write_file", {"path": session.target, "content": "12.5 kip"}))
  _, seen, _ = script(monkeypatch, session, [write, reply("Done.")])
  # 12 calls, 1 spent on the plan and 4 kept for the check and the fix
  assert "7 replies" in seen[0][-1]["content"] and seen[0][-1]["role"] == "user"


def test_model_is_told_to_finish_its_files_before_the_budget_ends(monkeypatch, tmp_path):
  small_budget(monkeypatch)
  session = DiskSession(tmp_path)
  reads = [run_bash("ls", f"c{i}") for i in range(20)]
  _, seen, _ = script(monkeypatch, session, reads)
  notes = [m["content"] for m in seen[6] if m["role"] == "user" and serve.FINISH_FILES.split("{")[0] in m["content"]]
  assert len(notes) == 1
  for messages in seen:
    assert_valid_history(messages)


def test_model_without_a_call_limit_is_told_nothing(monkeypatch, tmp_path):
  session = DiskSession(tmp_path)
  write = reply(tool=("c1", "write_file", {"path": session.target, "content": "12.5 kip"}))
  _, seen, _ = script(monkeypatch, session, [write, reply("Done.")])
  assert not any("replies" in str(m["content"]) for m in seen[0][1:])


def test_low_quota_modes_do_not_spend_calls_on_instant_retries():
  assert lean_env()["MODEL_RETRIES"] == 0
  assert lean_env("free_settings.txt")["MODEL_RETRIES"] == 0
  assert lean_env("free_settings.txt")["MAX_CALLS"] <= 45  # OpenRouter's free models: 50 requests a day


def plan_reply(session):
  return reply('```json\n' + json.dumps({"deliverables": [{"path": session.target, "format": "md"}]}) + '\n```')


def by_role(monkeypatch, session, **steps):
  """Runs a task with scripted replies per role; returns the model's requests and the report."""
  steps = {k: list(v) for k, v in steps.items()}

  def answer(messages):
    left = steps.get(role_of(messages))
    if not left:
      return reply('{"verdict": "PASS", "issues": []}')
    return left.pop(0) if len(left) > 1 else left[0]

  model, _ = use_model(monkeypatch, answer)
  asyncio.run(serve.solve(session))
  return model.seen, reports(session)[0]


def test_worker_can_keep_what_the_planner_read(monkeypatch, tmp_path):
  monkeypatch.setattr(serve, "KEEP_PLAN_READING", True)
  small_budget(monkeypatch, calls=14)
  session = in_folder(project(tmp_path))
  seen, _ = by_role(monkeypatch, session, planner=[run_bash(READ_ALL), plan_reply(session)], worker=[write_memo(session), reply("Done.")])
  first = next(m for m in seen if role_of(m) == "worker")
  text = json.dumps(first)
  assert "text of project/10_loads/criteria_rev2.pdf" in text  # the planner's tool result
  assert '\\"deliverables\\"' in text  # and its plan
  assert sum("replies for this step" in str(m.get("content")) for m in first) == 1  # the planner's own limit is gone
  assert serve.WRAP_UP not in first
  for messages in seen:
    assert_valid_history(messages)


def test_worker_starts_from_the_plan_alone_by_default(monkeypatch, tmp_path):
  session = in_folder(project(tmp_path))
  seen, _ = by_role(monkeypatch, session, planner=[run_bash(READ_ALL), plan_reply(session)], worker=[write_memo(session), reply("Done.")])
  assert "text of project/10_loads" not in json.dumps(next(m for m in seen if role_of(m) == "worker"))


def test_a_missing_file_goes_to_the_fixer_without_a_review(monkeypatch, tmp_path):
  small_budget(monkeypatch, calls=12)
  session = DiskSession(tmp_path)
  seen, report = by_role(monkeypatch, session, planner=[plan_reply(session)], worker=[run_bash("ls")] * 8 + [write_memo(session), reply("Done.")])
  stages = [s[0] for s in report["stages"]]
  assert stages[:4] == ["plan", "work", "check0", "fix1"]


def test_model_halfway_without_files_is_told_to_write_a_first_version(monkeypatch, tmp_path):
  small_budget(monkeypatch, calls=17)  # 12 replies for the worker
  session = DiskSession(tmp_path)
  seen, _ = by_role(monkeypatch, session, planner=[plan_reply(session)], worker=[run_bash("ls", f"c{i}") for i in range(30)])
  work = [m for m in seen if role_of(m) == "worker"]
  drafts = [n for n, m in enumerate(work) if any(serve.FIRST_VERSION.split("{")[0] in str(x.get("content")) for x in m)]
  assert drafts and drafts[0] == 6
  note = next(x["content"] for x in work[6] if serve.FIRST_VERSION.split("{")[0] in str(x.get("content")))
  assert session.target in note


def test_model_halfway_with_its_files_written_is_left_alone(monkeypatch, tmp_path):
  small_budget(monkeypatch, calls=17)
  session = DiskSession(tmp_path)
  seen, _ = by_role(monkeypatch, session, planner=[plan_reply(session)], worker=[write_memo(session)] + [run_bash("ls", f"c{i}") for i in range(30)])
  assert not any(serve.FIRST_VERSION.split("{")[0] in json.dumps(m) for m in seen)
