"""Offline tests for TRACE-X's token-free parts (no model, no evaluator)."""
import asyncio
import os
import subprocess
import sys
import tempfile

os.environ.setdefault("MODEL_NAME", "gemini-4-hydrogen")
os.environ.setdefault("OPENAI_API_KEY", "offline-test")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import harness as serve  # noqa: E402


class LocalSession:
  """Runs checker commands on this machine instead of a task container."""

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
