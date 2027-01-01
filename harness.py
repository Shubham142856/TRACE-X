# Copyright 2026 Google LLC (agent loop, retries and context handling, from the
# PLE plan-verify and custom-openai samples)
# Copyright 2026 The TRACE-X authors (evidence ledger, deterministic checker,
# structured verifier, root-cause tagging, targeted recovery, budget governor)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TRACE-X: a self-correcting engineering agent harness for PLE.

TRACE-X keeps the planner / worker / fresh-context verifier split of the PLE
`plan-verify` starter and adds five things around it:

1. Deliverable manifest. The planner ends its plan with a JSON list of every
   deliverable path and format, so later stages know exactly what to check.
2. Evidence ledger. The worker records each key number it puts in a deliverable
   with `record_evidence` (value, units, source file and location, method or
   code clause). The ledger lives in the harness, not in the task container.
3. Deterministic checker. Before any model is asked to review, a token-free
   shell check confirms every deliverable exists at its exact path, is not
   empty and opens as its format (PDF, Office, JSON, CSV, IFC, DXF...).
4. Structured verifier with root-cause tags. A fresh conversation sees only the
   task, the plan, the ledger, the checker report and the summary, and returns
   JSON issues, each tagged with one fixed root-cause label and a severity.
5. Targeted recovery under a budget governor. Only the failing items go back to
   the worker, grouped by root cause with a matching recovery playbook, for at
   most `MAX_FIX_ROUNDS` rounds. The governor stops fixing when the time share
   or the token budget runs low, so `done` is always sent in time.

Every task ends with one `TRACEX_REPORT {...}` log line (tokens, calls, stage
times, checker and verifier results, root-cause tags) for later analysis.
"""

import asyncio
import json
import os
import re
import shlex
import time

import openai
import taskbridge

MODEL = os.environ["MODEL_NAME"]
# Reasoning effort. REASONING_EFFORT overrides it; without it, Claude, GLM and
# similar models get max and the others high, as in the PLE samples.
MAX_EFFORT_MODELS = ("claude", "glm", "gpt-6", "deepseek-v4")
EFFORT = os.environ.get("REASONING_EFFORT") or (
    "max" if any(m in MODEL.lower() for m in MAX_EFFORT_MODELS) else "high"
)
WRAP_UP_SEC = 240
WRAP_UP = {
    "role": "user",
    "content": "Time is up for this step. Stop and reply with your answer.",
}
# A step with a call limit is told so at its start, told to write a first version
# if files are still missing halfway, and told to finish its files when about a
# third of its replies are left.
BUDGET = """You have {n} replies for this step, counting the last one, and no more. Make several tool calls in one \
reply, and read or compute several things in one call, so that every reply does a lot: write a script, run it and \
print what you need to check in the same reply, and do not open again what is shown above."""
FIRST_VERSION = """Half of your replies are used ({n} are left) and these required files are missing or not filled in:
{files}
Before any more analysis, write a complete first version of each with one script, from the results you have, that you \
can run again when they improve. A file that is not there scores nothing, however good the analysis is. Say in the \
files which values are not final."""
FINISH_FILES = """Only {n} replies are left for this step. Write every deliverable that is not final now, filled with \
the values you have worked out, and rebuild any archive that holds them; improve them with what is left."""
RESULT_CHARS = int(os.environ.get("RESULT_CHARS", "20000"))
RETRY_WAITS = (5, 15, 30, 60, 120)
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length"
    r"|exceed[^.]{0,40}(token|context)",
    re.I,
)
# A single request over a tokens-per-minute limit is refused with HTTP 429 (Groq,
# OpenAI). Waiting never helps: only a shorter request fits.
TOO_LARGE = re.compile(r"request too large", re.I)
TOO_LARGE_BY = re.compile(r"limit (\d+), requested (\d+)", re.I)
# Some models call a tool that was not offered (gpt-oss answers "JSON" requests
# with a call to a `JSON` tool) or write a reply the provider cannot parse, which
# Groq refuses with HTTP 400.
BAD_TOOL_CALL = re.compile(
    r"tool_use_failed|tool call validation failed|output_parse_failed|parsing failed",
    re.I,
)
BAD_TOOL_HINT = {
    "role": "user",
    "content": (
        "Your last reply was rejected: it could not be read, it called a tool"
        " that is not offered, or its arguments were not valid JSON. Call only the"
        " tools you were given; Python code goes in the python tool, and ls and"
        " every other command in the bash tool. To give your answer, reply in plain text without calling a tool."
    ),
}
CUT_KEEP = 1000
CUT_NOTE = "\n[... cut to save context; run the tool again if needed]"
KEEP_TURNS = 4  # the newest tool turns, dropped only as a last resort
DROPPED = "[Earlier steps were removed to save context; files you wrote are still there. Among them:]"
DROPPED_LINES = 12
MAX_NUDGES = 3
# A worker that stops while required files are missing is sent back to work: at
# most this often without a tool call in between, and this often in all.
IDLE_SEND_BACKS = 3
MAX_SEND_BACKS = 12
SEND_BACK = """You are not done: these required files are missing or not filled in:
{files}
Do not describe next steps. Call a tool now: read the sources you still need, compute, and write every file complete. \
Answer in text only once all of them are."""
# The files supplied with the task: which count as documents, and which commands
# read a file rather than list it.
DOCUMENT = re.compile(r"\.(pdf|docx?|xls[xm]?|csv|tsv|pptx?|dxf|ifc|txt|md|rtf|html?|xml|eml|msg|ply)$", re.I)
TEMPLATE = re.compile(r"template|blank", re.I)
READS = re.compile(
    r"\b(cat|head|tail|less|more|grep|rg|sed|awk|strings|pdftotext|pdftoppm|unzip|jq|open|fitz|pymupdf|pypdf|pdfplumber"
    r"|load_workbook|read_\w+|readfile|Document|Presentation|read|parse)\b",
    re.I,
)
LISTING = re.compile(r"\b(ls|find|tree)\b(?![^;&\n]*(xargs|-exec))[^;&\n]*")
# A script that writes a file may only cite a document, so its text proves no reading.
WRITES = re.compile(
    r"\.(save|write|writestr|write_text|writelines|to_excel|to_csv|saveas|build)\(|\.dump\(|[\"'][wax]b?\+?[\"']\s*\)"
    r"|\bcat\s*>|\btee\b|<<-?\s*['\"]?\w+['\"]?\s*>|>\s*\S+\s*<<"
)
MANY_FILES = re.compile(r"[*?]|\b(glob|walk|iterdir|listdir|find|xargs)\b")
FILE_LIST_CHARS = 6000
SOURCES = """

## Files supplied with the task
{files}

Open every file that could govern before you compute; a name alone does not show which revision or study applies. \
Take each input from a file and cite it. Never put a placeholder, example or invented value in a deliverable: derive \
what the files do not give, and say how."""
NONE_OPENED = """You have not opened any of the files supplied with the task, so your numbers have no source. Open them \
now (pdftotext in bash; openpyxl, python-docx, ezdxf or pandas in python), first the ones that set the requirements:
{files}
Then replace every value that was assumed."""
NOT_OPENED = """Nobody has opened these supplied files yet:
{files}
Open each one that could bear on the task, and correct the deliverables where it changes them. If none does, answer \
again."""
PLACEHOLDER = re.compile(r"placeholder|dummy|made.?up|invented|\btbd\b|to be determined", re.I)
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "32000"))
CACHE_MARK = "claude" in MODEL.lower()
PLAN_SHARE = float(os.environ.get("PLAN_SHARE", "0.1"))
CHECK_SHARE = float(os.environ.get("CHECK_SHARE", "0.25"))
MIN_STEP_SEC = 120
MAX_FIX_ROUNDS = int(os.environ.get("MAX_FIX_ROUNDS", "2"))
# The budget governor: no new verify or fix round starts once the task has used
# this many tokens (input, output and cached reads, as the competition counts
# them; the hard cap is 100M per task).
TOKEN_BUDGET = int(os.environ.get("TOKEN_BUDGET", "70000000"))
# Setting TRACEX_VERIFY=0 turns off the checker, verifier and recovery (the
# worker's first draft is the answer), which gives the ablation baseline.
VERIFY = os.environ.get("TRACEX_VERIFY", "1") != "0"
# Lean mode for low-quota keys (all 0 = unlimited): a hard cap on model calls
# per task, per-role caps, a pause between calls, and caps on the size of the
# plan and of the verifier's briefing. The worker leaves room under MAX_CALLS for checking and
# one fix round.
MAX_CALLS = int(os.environ.get("MAX_CALLS", "0"))
PLAN_MAX_CALLS = int(os.environ.get("PLAN_MAX_CALLS", "0"))
VERIFY_MAX_CALLS = int(os.environ.get("VERIFY_MAX_CALLS", "0"))
FIX_MAX_CALLS = int(os.environ.get("FIX_MAX_CALLS", "0"))
MIN_CALL_INTERVAL_SEC = float(os.environ.get("MIN_CALL_INTERVAL_SEC", "0"))
# Whether the worker goes on from the planner's conversation, with all it read,
# instead of from its plan alone: saves calls, costs tokens.
KEEP_PLAN_READING = os.environ.get("KEEP_PLAN_READING", "0") == "1"
CARRY_ON = """That was the planning. Now carry out the plan as the engineer described at the start; correct it where the \
files show it is wrong. What you read above still holds."""
PLAN_CHARS = int(os.environ.get("PLAN_CHARS", "0"))
REVIEW_CHARS = int(os.environ.get("REVIEW_CHARS", "0"))
# HTTP 429 handling: wait this long between tries, up to this much per task.
RATE_LIMIT_WAIT_SEC = float(os.environ.get("RATE_LIMIT_WAIT_SEC", "60"))
RATE_LIMIT_PATIENCE_SEC = float(os.environ.get("RATE_LIMIT_PATIENCE_SEC", "5400"))
# MCP tools are offered as functions up to this many characters of JSON.
DIRECT_MCP_CHARS = 40_000
MAX_TOOLS = 128

# Instant retries by the client library, before the waits below. Each one can
# count against a daily request limit.
MODEL_RETRIES = int(os.environ.get("MODEL_RETRIES", "5"))

client = openai.AsyncOpenAI(max_retries=MODEL_RETRIES, timeout=1800)

ROOT_CAUSES = {
    "missing_deliverable": (
        "A required file or section is absent. Create it at the exact path,"
        " complete, before anything else."
    ),
    "wrong_path_or_format": (
        "The file is in the wrong place, has the wrong name, or does not open"
        " as the required format. Regenerate it with code at the exact path"
        " and format, then reopen it to confirm."
    ),
    "misread_input": (
        "A value was taken wrongly from a drawing, table, email or document."
        " Go back to the cited source, re-read it, and correct every value and"
        " result that depends on it."
    ),
    "wrong_code_clause": (
        "The wrong standard, clause, factor or method was applied. Identify the"
        " clause the task or project files require, re-derive the value, and"
        " propagate it."
    ),
    "unit_error": (
        "Units or conversions are inconsistent. Recompute with explicit units in"
        " code, and check orders of magnitude."
    ),
    "calculation_error": (
        "The arithmetic or the model of the problem is wrong. Recompute the item"
        " with code from its inputs and compare."
    ),
    "constraint_violation": (
        "A hard requirement (safety, capacity, feasibility, a limit stated in the"
        " task) is not met. Change the design so it holds, and show the check."
    ),
    "unsupported_claim": (
        "A number or statement has no evidence. Find its source and cite it, or"
        " compute it, or remove the claim."
    ),
    "incomplete": (
        "The work stops early or leaves parts of the task unanswered. Finish the"
        " missing parts."
    ),
    "other": "Fix the issue as described.",
}

PLANNER = """You plan an engineering task that another engineer will carry out in a Linux container with no internet \
access. Inspect the task's files with your tools (bash starts in {workdir}), but do not create or change any file.{mcp} \
Then reply with the plan: each deliverable with its exact path and format, what it must contain, the input data and \
where it is (file, page, sheet, cell), the engineering method and code clauses to use, the hard constraints that must \
hold, and how to check the result.

End the plan with a fenced ```json block listing the deliverables, like
{{"deliverables": [{{"path": "/abs/path/report.pdf", "format": "pdf"}}], "hard_constraints": ["..."]}}
Use absolute paths exactly as the task gives them. Directories may be listed with format "dir"."""

PLAN_LIMIT = """

Keep the whole plan, including the json block, under {chars} characters: short lists instead of tables, no \
repetition of the task text, only what the engineer needs."""

WORKER = """You are an expert engineer working on a task in a Linux container with no internet access. Your tools \
act inside it, and bash starts in {workdir}.{mcp} A plan for the task follows it; use it, and correct it where the \
files show it is wrong. Compute with code, not by hand, and keep units explicit.

Write a complete first version of every deliverable early, exactly where and in the format the task asks (office \
and binary formats with code, so they are real files), then improve it. Open each file again to check it.

Keep an evidence ledger: for every key number or decision you put in a deliverable, call record_evidence with the \
item, the value with units, where it came from (file and page, sheet and cell, email, drawing callout) and the \
method or code clause used. A reviewer will check the ledger against the files.

When you are done, reply without calling a tool: a short summary of each deliverable, where it is, and the key \
results. That summary is graded together with your files."""

VERIFIER = """You independently check an engineer's work on a task in a Linux container, as a licensed reviewer \
would. You get the task, the plan, the engineer's evidence ledger, an automatic file check and the engineer's \
summary. Open every deliverable with your tools (bash starts in {workdir}) and check it against the task: the path, \
the format, every part the task asks for, the hard constraints, and the key numbers, recomputed from the cited \
sources. Spot-check ledger entries against their sources. Do not create or change any file.{mcp}

Reply with only a JSON object:
{{"verdict": "PASS" or "FAIL", "issues": [{{"deliverable": "<path>", "problem": "<what is wrong, specific enough to \
fix>", "root_cause": "<one label>", "severity": "hard" or "soft", "evidence": "<what you checked>"}}]}}
Root-cause labels: {labels}.
Use severity hard for anything that makes a deliverable missing, unreadable, wrong in a key number, or in breach of \
a hard constraint; soft for presentation and minor gaps. Report only real problems you confirmed; PASS with no \
issues when everything holds."""

MCP_DIRECT = """ The task also offers its own tools (the functions named <server>__<tool>)."""
MCP_CATALOG = """ The task also offers its own tools, listed below by server. Call mcp_find to see a tool's \
parameters, then mcp_call to run it.
{catalog}"""


def tool(name, description, required=None, **params):
  """Builds an OpenAI function-tool definition.

  Args:
    name: Tool function name.
    description: Tool description for the model.
    required: Required parameter names (default: all).
    **params: Parameter names mapped to a JSON Schema type string or dict.

  Returns:
    An OpenAI function-tool dictionary.
  """
  return {
      "type": "function",
      "function": {
          "name": name,
          "description": description,
          "parameters": {
              "type": "object",
              "properties": {
                  k: (v if isinstance(v, dict) else {"type": v})
                  for k, v in params.items()
              },
              "required": list(params) if required is None else required,
          },
      },
  }


BASH = tool(
    "bash",
    "Run a bash command (120 s limit) and return its exit code and output.",
    command="string",
)
# gpt-oss calls a tool named `python` whether or not there is one, with arguments
# that are not JSON; once it is offered, the calls come as ordinary JSON.
PYTHON = tool(
    "python",
    "Run a Python 3 script in the task container (120 s limit) and return its exit code and output. Each call is a"
    " new process: print what you need and save files to disk.",
    code="string",
)
READ = tool("read_file", "Read a text file.", path="string")
WRITE = tool(
    "write_file",
    "Create or overwrite a file; parent folders are created.",
    path="string",
    content="string",
)
EVIDENCE = tool(
    "record_evidence",
    "Add one entry to the evidence ledger for a key number or decision in a"
    " deliverable.",
    ["item", "value", "source"],
    item={"type": "string", "description": "What the value is, e.g. 'beam B3 design moment'."},
    value={"type": "string", "description": "The value with units."},
    source={
        "type": "string",
        "description": "Where it came from: file and page, sheet and cell, email, drawing callout, or 'computed from ...'.",
    },
    method={"type": "string", "description": "Method, formula or code clause used."},
    deliverable={"type": "string", "description": "The deliverable path it appears in."},
)
MCP_TOOLS = [
    tool(
        "mcp_find",
        "Show the description and parameters of the task's own tools that match a query.",
        query="string",
    ),
    tool(
        "mcp_call",
        "Run one of the task's own tools.",
        tool={"type": "string", "description": "The tool's name as listed."},
        arguments={"type": "object"},
    ),
]


def clip(text, limit=RESULT_CHARS):
  """Truncates `text` in the middle if it exceeds `limit` characters."""
  if len(text) <= limit:
    return text
  half = limit // 2
  return (
      f"{text[:half]}\n[... {len(text) - limit} characters cut"
      f" ...]\n{text[-half:]}"
  )


def cut_arguments(text):
  """Shortens the long values of a tool call's JSON arguments; stays valid JSON."""
  if len(text) <= 2 * CUT_KEEP:
    return text
  out = {}
  for k, v in json.loads(text).items():
    flat = v if isinstance(v, str) else json.dumps(v)
    out[k] = flat[:CUT_KEEP] + "\n[... cut to save context]" if len(flat) > 2 * CUT_KEEP else v
  return json.dumps(out)


def file_list(paths):
  """Lists files by folder, one line each, naming the folder they share once."""
  folders = {}
  for p in paths:
    folders.setdefault(os.path.dirname(p), []).append(os.path.basename(p))
  shared = os.path.commonpath(list(folders)) if len(folders) > 1 else "/"
  lines = [] if shared == "/" else [f"In {shared}/:"]
  for folder, names in folders.items():
    where = folder if shared == "/" else os.path.relpath(folder, shared)
    lines.append(f"- {where}/: {', '.join(names)}")
  return clip("\n".join(lines), FILE_LIST_CHARS)


async def find_documents(session):
  """Returns the documents supplied with the task: in its folder or one it names."""
  roots = {session.workdir} | set(re.findall(r"(?<![\w.])(/[\w.@+-]+(?:/[\w.@+-]+)+)/?", session.instruction))
  roots = sorted(shlex.quote(r) for r in roots if r.strip("/"))
  if not roots:
    return []
  command = f"find {' '.join(roots)} -mindepth 1 -name '.*' -prune -o -type f -size +0c -print 2>/dev/null | head -n 5000"
  try:
    lines = (await session.exec(command, timeout_sec=60))["output"].splitlines()
  except taskbridge.TaskError as exc:
    await session.log(f"could not list the task's files: {exc}")
    return []
  return sorted({p for p in lines if p.startswith("/") and DOCUMENT.search(p) and not TEMPLATE.search(os.path.basename(p))})


def is_binary(data):
  return b"\0" in data or data.startswith(b"%PDF-")


def unique_name(name, taken):
  """Truncates `name` to 64 chars and appends `_2`, `_3`... if taken."""
  candidate, n = name[:64], 1
  while candidate in taken:
    n += 1
    candidate = f"{name[:63 - len(str(n))]}_{n}"
  return candidate


def marked(messages):
  """Returns messages with Claude cache breakpoints on system and newest."""
  if not CACHE_MARK:
    return messages
  out = list(messages)
  for i in {0, len(out) - 1}:
    m, content = out[i], out[i].get("content")
    if isinstance(content, str) and content:
      out[i] = {
          **m,
          "content": [{
              "type": "text",
              "text": content,
              "cache_control": {"type": "ephemeral"},
          }],
      }
    else:
      out[i] = {**m, "cache_control": {"type": "ephemeral"}}
  return out


class MCPServer(taskbridge.MCPClient):
  """One task MCP server and its discovered tools."""

  def __init__(self, session, spec):
    super().__init__(session, spec["url"], client="trace-x")
    self.name = spec["name"]
    self.tools = []

  async def start(self):
    await self.initialize()
    self.tools = await self.list_tools()

  async def call(self, name, arguments):
    result = await self.call_tool(name, arguments)
    parts = []
    content = result.get("content") if isinstance(result.get("content"), list) else []
    for item in content:
      kind = item.get("type") if isinstance(item, dict) else None
      if kind == "text":
        parts.append(str(item.get("text", "")))
      elif kind in ("resource", "resource_link"):
        parts.append(json.dumps(item)[:RESULT_CHARS])
      else:
        parts.append(f"[{kind or 'unknown'} content not shown]")
    if not parts and result.get("structuredContent") is not None:
      parts.append(json.dumps(result["structuredContent"]))
    text = "\n".join(parts) or "(no content)"
    return f"error: {text}" if result.get("isError") else text


class Run:
  """State of one task run: tools, MCP, evidence ledger and telemetry."""

  def __init__(self, session):
    self.session = session
    self.mcp = {}  # function name -> (server, tool spec)
    self.mcp_tools = []  # function definitions offered to the model
    self.mcp_prompt = ""
    self.ledger = []
    self.deliverables = []  # paths from the plan's manifest
    self.documents = []  # paths of the files supplied with the task
    self.opened = set()  # those read by a tool call
    self.reminded = False  # whether unread documents were pointed out
    self.tokens = {"input": 0, "output": 0, "cached": 0, "calls": 0}
    self.started = time.monotonic()
    self.stages = []  # (stage, seconds)
    self.report = {"checker": [], "verifier": [], "fix_rounds": 0, "sent_back": 0}
    self.rate_limited = 0.0  # seconds spent waiting out HTTP 429
    self.role_calls = {}  # model calls per role
    self.reserve = 0  # calls the current step must leave for later steps
    self.last_call = 0.0

  def replies_left(self, role):
    """Replies `role` has left, its answer included, or None without a limit."""
    cap = {"planner": PLAN_MAX_CALLS, "verifier": VERIFY_MAX_CALLS, "fixer": FIX_MAX_CALLS}.get(role, 0)
    left = [cap - self.role_calls.get(role, 0)] if cap else []
    if MAX_CALLS:
      left.append(MAX_CALLS - self.tokens["calls"] - self.reserve)
    return min(left) if left else None

  def capped(self, role):
    """Whether `role` must wrap up now to stay inside the call budget."""
    left = self.replies_left(role)
    return left is not None and left <= 1

  def calls_left(self):
    return None if not MAX_CALLS else MAX_CALLS - self.tokens["calls"]

  def used(self):
    return self.tokens["input"] + self.tokens["output"]

  def over_budget(self):
    return self.used() >= TOKEN_BUDGET

  async def connect_mcp(self):
    """Connects to the task's MCP servers and builds their tool list."""
    for spec in self.session.mcp_servers:
      server = MCPServer(self.session, spec)
      try:
        await server.start()
      except (taskbridge.TaskError, RuntimeError, ValueError, KeyError) as exc:
        await self.session.log(f"MCP server {server.name} unavailable: {exc}")
        continue
      for t in server.tools:
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{server.name}__{t['name']}")
        self.mcp[unique_name(name, self.mcp)] = (server, t)
      await self.session.log(f"MCP server {server.name}: {len(server.tools)} tools")
    if not self.mcp:
      return
    functions = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": (t.get("description") or t["name"])[:1024],
                "parameters": (
                    {k: v for k, v in (t.get("inputSchema") or {}).items() if k != "$schema"}
                    or {"type": "object", "properties": {}}
                ),
            },
        }
        for name, (_, t) in self.mcp.items()
    ]
    if len(json.dumps(functions)) <= DIRECT_MCP_CHARS and len(functions) + 5 <= MAX_TOOLS:
      self.mcp_tools, self.mcp_prompt = functions, MCP_DIRECT
      return
    self.mcp_tools = MCP_TOOLS
    servers = {}
    for name, (server, _) in self.mcp.items():
      servers.setdefault(server.name, []).append(name)
    self.mcp_prompt = MCP_CATALOG.format(
        catalog="\n".join(f"{s}: {', '.join(n)}" for s, n in servers.items())
    )

  def find_mcp(self, query):
    words = [w for w in re.split(r"[^a-z0-9]+", query.lower()) if w]

    def score(item):
      name, (_, t) = item
      text = f"{name} {t.get('description') or ''}".lower()
      return (query == name) * 100 + sum(w in name.lower() for w in words) * 3 + sum(w in text for w in words)

    best = [i for i in sorted(self.mcp.items(), key=score, reverse=True)[:8] if score(i) > 0]
    if not best:
      return f"no tool matches {query!r}; the names are listed in the system prompt"
    found = [
        f"{name}: {(t.get('description') or '')[:400]}\nparameters: {json.dumps(t.get('inputSchema') or {})}"
        for name, (_, t) in best
    ]
    while len(found) > 1 and len("\n\n".join(found)) > RESULT_CHARS:
      found.pop()
    return "\n\n".join(found)

  def tools(self, role):
    base = [BASH, PYTHON, READ] if role != "worker" else [BASH, PYTHON, READ, WRITE, EVIDENCE]
    return base + self.mcp_tools

  async def run_tool(self, fn, role):
    """Executes one tool call and returns its output text."""
    name = fn["name"]
    try:
      raw = fn["arguments"] or "{}"
      # gpt-oss sometimes sends the python tool bare code instead of JSON.
      args = {"code": raw} if name == "python" and not raw.lstrip().startswith("{") else json.loads(raw)
      if not isinstance(args, dict):
        raise TypeError("not a JSON object")
      fn["arguments"] = json.dumps(args, allow_nan=False)
    except (TypeError, ValueError) as exc:
      fn["arguments"] = "{}"
      return f"error: the arguments are not a JSON object ({exc}); send the call again"
    session = self.session
    try:
      if name in ("bash", "python"):
        command = args["command"] if name == "bash" else f"python3 -c {shlex.quote(args['code'])}"
        result = await session.exec(command)
        source = args["command" if name == "bash" else "code"]
        if result["exit_code"] == 0 and READS.search(LISTING.sub("", source)) and not WRITES.search(source):
          self.note_opened(source + (result["output"] if MANY_FILES.search(source) else ""))
        return clip(f"exit code {result['exit_code']}\n{result['output']}")
      if name == "read_file":
        data = await session.read_file(args["path"])
        if is_binary(data):
          return (
              f"error: {args['path']} is a binary file ({len(data)} bytes), not text. Use python"
              " instead, e.g. with openpyxl, python-docx or pypdf, or pdftotext in bash, and print only what you need."
          )
        self.note_opened(args["path"])
        return clip(data.decode("utf-8", "replace"))
      if name == "write_file" and role == "worker":
        n = await session.write_file(args["path"], args["content"])
        return f"wrote {n} bytes to {args['path']}"
      if name == "record_evidence" and role == "worker":
        entry = {k: str(args.get(k, ""))[:500] for k in ("item", "value", "source", "method", "deliverable")}
        if not entry["source"].strip() or PLACEHOLDER.search(" ".join(entry.values())):
          return (
              "error: not recorded, because it has no real source. Find the value in the task's files, or derive it"
              " from values that are there, correct the deliverable, and record it with that source."
          )
        self.ledger.append(entry)
        return f"recorded evidence #{len(self.ledger)}"
      if name == "mcp_find" and self.mcp:
        return self.find_mcp(str(args.get("query", "")))
      if name == "mcp_call" and self.mcp:
        target = str(args.get("tool", ""))
        if target not in self.mcp:
          return f"error: there is no task tool named {target!r}; use mcp_find"
        server, t = self.mcp[target]
        a = args.get("arguments") or {}
        return clip(await server.call(t["name"], a if isinstance(a, dict) else {}))
      if name in self.mcp:
        server, t = self.mcp[name]
        return clip(await server.call(t["name"], args))
      return f"error: there is no tool named {name} for this role"
    except (taskbridge.TaskError, KeyError, ValueError, RuntimeError) as exc:
      return f"error: {type(exc).__name__}: {exc}"

  def note_opened(self, text):
    """Marks the supplied documents whose file name appears in `text` as read."""
    for d in self.documents:
      name = os.path.basename(d)
      stem = os.path.splitext(name)[0]  # a text copy keeps the stem
      if name in text or (len(stem) >= 8 and stem in text):
        self.opened.add(d)

  def source_note(self, remind=True):
    """Returns what to tell a model that answers without reading, or ""."""
    if not self.documents:
      return ""
    if not self.opened:
      return NONE_OPENED.format(files=file_list(self.documents))
    unread = [d for d in self.documents if d not in self.opened]
    if not remind or self.reminded or not unread:
      return ""
    self.reminded = True
    return NOT_OPENED.format(files=file_list(unread))

  async def record_usage(self, usage):
    details = getattr(usage, "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    self.tokens["input"] += usage.prompt_tokens or 0
    self.tokens["output"] += usage.completion_tokens or 0
    self.tokens["cached"] += cached
    self.tokens["calls"] += 1
    await self.session.usage(MODEL, usage.prompt_tokens, usage.completion_tokens, cached)

  async def recover(self, messages, exc, waits, until):
    status = getattr(exc, "status_code", None)
    if status == 413 or (status == 400 and CONTEXT_FULL.search(str(exc))):
      return await self.shorten(messages)
    if status == 429 and TOO_LARGE.search(str(exc)):
      by = TOO_LARGE_BY.search(str(exc))
      return await self.shorten(messages, 0.9 * min(1, int(by[1]) / int(by[2])) if by else 0.6)
    if status == 400 and BAD_TOOL_CALL.search(str(exc)):
      wait = next(waits, None)
      if wait is None:
        return False
      if messages[-1:] != [BAD_TOOL_HINT]:
        messages.append(dict(BAD_TOOL_HINT))
      await self.session.log(f"invalid tool call refused ({str(exc)[:200]}); again in {wait:.0f} s")
      await asyncio.sleep(wait)
      return True
    if status == 429 and self.rate_limited < RATE_LIMIT_PATIENCE_SEC:
      # Free and low-tier keys hit rate limits often: wait them out (up to
      # RATE_LIMIT_PATIENCE_SEC in total per task) instead of failing the step.
      left = self.session.time_left()
      wait = RATE_LIMIT_WAIT_SEC
      if left is not None:
        if left - until <= 5:
          return False
        wait = min(wait, left - until - 1)
      self.rate_limited += wait
      await self.session.log(f"rate limited; waiting {wait:.0f} s ({self.rate_limited:.0f} s so far)")
      await asyncio.sleep(wait)
      return True
    wait = next(waits, None)
    if wait is None or not (status is None or status in (408, 409, 429) or status >= 500):
      return False
    left = self.session.time_left()
    if left is not None and left > until:
      wait = min(wait, left - until)
    await self.session.log(f"model call failed ({str(exc)[:200]}); again in {wait:.0f} s")
    await asyncio.sleep(wait)
    return True

  async def shorten(self, messages, keep=0.6):
    """Cuts the history to about `keep` of its size, oldest and bulkiest parts first.

    In order, until it fits: shorten long results and arguments of older turns;
    drop the oldest turns, listing them in a note; halve the newest results;
    drop all but the newest turn. The system prompt, the task and every plain
    message stay.

    Args:
      messages: The conversation, changed in place.
      keep: Target size as a share of the current size.

    Returns:
      Whether the history got shorter.
    """

    def size():
      return len(json.dumps(messages, ensure_ascii=False))

    before = size()

    def fits():
      return size() <= before * keep

    def turns():
      return [n for n, m in enumerate(messages) if m.get("tool_calls")]

    def cut(m, limit=None):
      if m["role"] == "tool" and len(m["content"]) > 2 * CUT_KEEP:
        m["content"] = clip(m["content"], max(CUT_KEEP, len(m["content"]) // 2)) if limit else m["content"][:CUT_KEEP] + CUT_NOTE
      for c in m.get("tool_calls") or []:
        c["function"]["arguments"] = cut_arguments(c["function"]["arguments"])

    newest = turns()[-1] if turns() else len(messages)
    for m in messages[:newest]:
      if fits():
        break
      cut(m)
    self.drop_turns(messages, turns, fits, KEEP_TURNS)
    if not fits() and turns():
      for m in messages[turns()[-1]:]:
        cut(m, limit=True)
    self.drop_turns(messages, turns, fits, 1)

    after = size()
    await self.session.log(f"request too large: history cut from {before} to {after} characters")
    return after < before

  def drop_turns(self, messages, turns, fits, spare):
    """Drops the oldest tool turns until `fits()`, sparing the newest `spare`."""
    while not fits() and len(turns()) > spare:
      first = turns()[0]
      end = first + 1
      while end < len(messages) and messages[end]["role"] == "tool":
        end += 1
      lines = [f"- {c['function']['name']} {c['function']['arguments'][:120]}" for c in messages[first]["tool_calls"]]
      del messages[first:end]
      note = next((m for m in messages if m["role"] == "user" and m["content"].startswith(DROPPED)), None)
      if note is None:
        note = {"role": "user", "content": DROPPED}
        messages.insert(first, note)
      old = note["content"].split("\n")[1:]
      note["content"] = "\n".join([DROPPED] + (old + lines)[-DROPPED_LINES:])

  async def agent(self, messages, role, until, final=False, missing=None, unfinished=None):
    """Runs the tool-calling loop until the model answers (plan-verify loop).

    Args:
      messages: The conversation, extended in place.
      role: planner, worker, fixer or verifier.
      until: Seconds that must be left for later steps.
      final: Whether the answer is the task's final message.
      missing: Optional async function returning what is still to do, or "";
        while there is something, an answer sends the model back to work with it.
      unfinished: Optional async function listing the required files that are
        missing or not filled in, asked halfway through a call limit.

    Returns:
      The model's answer.
    """
    session, tools = self.session, self.tools("worker" if role == "fixer" else role)
    nudges, head, waits = 0, "", iter(RETRY_WAITS)
    idle, sent_back = 0, 0
    budget = self.replies_left(role)
    if budget is not None and budget > 1:
      messages.append({"role": "user", "content": BUDGET.format(n=budget)})
    limited = final and budget is not None and budget > 4
    finish_at = max(3, budget // 3) if limited else 0
    draft_at = budget // 2 if limited and unfinished and budget // 2 > finish_at else 0
    while True:
      if MIN_CALL_INTERVAL_SEC:
        pause = self.last_call + MIN_CALL_INTERVAL_SEC - time.monotonic()
        if pause > 0:
          await asyncio.sleep(pause)
      left = session.time_left()
      wrap_up = (left is not None and left < until) or self.capped(role)
      if wrap_up and messages[-1:] != [WRAP_UP]:
        messages.append(dict(WRAP_UP))
      elif finish_at and self.replies_left(role) <= finish_at:
        messages.append({"role": "user", "content": FINISH_FILES.format(n=self.replies_left(role))})
        finish_at = draft_at = 0
      elif draft_at and self.replies_left(role) <= draft_at:
        draft_at = 0
        files = await unfinished()
        if files:
          messages.append({"role": "user", "content": FIRST_VERSION.format(n=self.replies_left(role), files="\n".join(files))})
      if left is None:
        timeout = None
      elif wrap_up:
        timeout = min(WRAP_UP_SEC, max(left, 1))
      else:
        timeout = left - until
      try:
        reply = await asyncio.wait_for(
            client.chat.completions.create(
                model=MODEL,
                messages=marked(messages),
                tools=tools,
                tool_choice="none" if wrap_up else "auto",
                reasoning_effort=EFFORT,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
            ),
            timeout,
        )
      except asyncio.TimeoutError:
        if wrap_up:
          return head
        continue
      except openai.APIError as exc:
        if await self.recover(messages, exc, waits, until):
          continue
        raise
      waits = iter(RETRY_WAITS)
      self.last_call = time.monotonic()
      self.role_calls[role] = self.role_calls.get(role, 0) + 1
      if reply.usage:
        await self.record_usage(reply.usage)
      else:
        self.tokens["calls"] += 1
      message, cut = reply.choices[0].message, reply.choices[0].finish_reason == "length"
      text = head + (message.content or "")
      if final and text:
        session.final_message = text
      turn = message.model_dump(exclude_none=True)
      if wrap_up or not message.tool_calls:
        turn.pop("tool_calls", None)
        if message.content:
          messages.append(turn)
        if wrap_up or (message.content and not cut) or nudges == MAX_NUDGES:
          can_go_on = missing and not wrap_up and idle < IDLE_SEND_BACKS and sent_back < MAX_SEND_BACKS
          note = await missing() if can_go_on else ""
          if not note:
            return text
          idle, sent_back, nudges, head = idle + 1, sent_back + 1, 0, ""
          self.report["sent_back"] += 1
          await session.log(f"{role} stopped too early; sent back to work: {note[:300]}")
          messages.append({"role": "user", "content": note})
          continue
        nudges, head = nudges + 1, text
        messages.append({
            "role": "user",
            "content": "Your reply was cut off; continue where it stopped." if cut else "Continue, and finish with your answer.",
        })
        continue
      nudges, head, idle = 0, "", 0
      messages.append(turn)
      for call in turn["tool_calls"]:
        await session.log(f"{role} {call['function']['name']} {call['function']['arguments'][:200]}")
        content = await self.run_tool(call["function"], "worker" if role == "fixer" else role)
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
      if left is not None:
        messages[-1]["content"] += f"\n[{int((session.time_left() - until) // 60)} minutes left for this step]"

  def conversation(self, system, prompt, **fmt):
    return [
        {"role": "system", "content": system.format(workdir=self.session.workdir, mcp=self.mcp_prompt, **fmt)},
        {"role": "user", "content": prompt},
    ]


# ---------------------------------------------------------------- manifest

PATH_RE = re.compile(r"(?<![\w.])(/(?:[\w.@+-]+/)*[\w.@+-]+\.[A-Za-z0-9]{1,6})(?![\w/])")


# A plan may name files inside an archive: out.zip!a.pdf, out.zip/a.pdf, out.zip::a.pdf.
ZIP_MEMBER = re.compile(r"(.+?\.zip)(?:!/?|::|/)(.+)", re.I)
OUTPUT_VERB = re.compile(r"\b(write|save|submit|deliver|create|produce|export)\b", re.I)


def parse_manifest(plan, instruction):
  """Returns the deliverables (path, format) named by the plan or the task.

  Reads the plan's last fenced JSON block and adds the files the task says to
  write that the plan left out; without a block, uses every absolute file path
  in the task instruction.

  Args:
    plan: The planner's reply.
    instruction: The task instruction.

  Returns:
    A tuple (deliverables, hard_constraints). A file named inside a zip becomes
    a "members" entry of that zip.
  """
  deliverables, constraints, archives = [], [], {}
  for block in reversed(re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", plan or "", re.S)):
    try:
      data = json.loads(block)
    except ValueError:
      continue
    if isinstance(data, dict) and isinstance(data.get("deliverables"), list):
      for d in data["deliverables"]:
        if not (isinstance(d, dict) and isinstance(d.get("path"), str) and d["path"].startswith("/")):
          continue
        inside = ZIP_MEMBER.fullmatch(d["path"])
        path = inside[1] if inside else d["path"]
        if path not in archives:
          archives[path] = {"path": path, "format": "zip" if inside else str(d.get("format") or "")}
          deliverables.append(archives[path])
        if inside:
          archives[path].setdefault("members", []).append(inside[2])
      constraints = [str(c) for c in data.get("hard_constraints") or [] if c][:20]
      break
  if not deliverables:
    seen = set()
    for p in PATH_RE.findall(instruction):
      if p not in seen:
        seen.add(p)
        deliverables.append({"path": p, "format": p.rsplit(".", 1)[-1]})
  named, added = {d["path"] for d in deliverables}, []
  for m in PATH_RE.finditer(instruction):
    clause = re.split(r"[.;]\s|\n", instruction[: m.start()])[-1]
    if m[1] not in named and OUTPUT_VERB.search(clause):
      named.add(m[1])
      added.append({"path": m[1], "format": m[1].rsplit(".", 1)[-1]})
  return deliverables[: 40 - len(added)] + added, constraints


# The checker runs inside the task container with plain POSIX tools (and
# python3 when present), so it costs no model tokens.
CHECK_SCRIPT = r'''
check() {
  p="$1"; f="$2"
  if [ "$f" = dir ]; then
    if [ -d "$p" ] && [ -n "$(ls -A "$p" 2>/dev/null)" ]; then echo "OK|$p|dir"; else echo "FAIL|$p|missing_deliverable|directory missing or empty"; fi
    return
  fi
  if [ ! -e "$p" ]; then echo "FAIL|$p|missing_deliverable|file does not exist"; return; fi
  if [ -d "$p" ]; then
    if [ -n "$(ls -A "$p" 2>/dev/null)" ]; then echo "OK|$p|dir"; else echo "FAIL|$p|missing_deliverable|directory is empty"; fi
    return
  fi
  if [ ! -s "$p" ]; then echo "FAIL|$p|missing_deliverable|file is empty"; return; fi
  ext=$(printf '%s' "${p##*.}" | tr 'A-Z' 'a-z')
  magic=$(head -c 8 "$p" | od -An -c | tr -d ' \n')
  case "$ext" in
    pdf) case "$magic" in %PDF*) ;; *) echo "FAIL|$p|wrong_path_or_format|not a PDF (no %PDF header)"; return;; esac;;
    docx|xlsx|pptx|xlsm|zip) case "$magic" in PK*) ;; *) echo "FAIL|$p|wrong_path_or_format|not an Office/zip file (no PK header)"; return;; esac;;
    ifc) head -c 200 "$p" | grep -q "ISO-10303-21" || { echo "FAIL|$p|wrong_path_or_format|not an IFC STEP file (no ISO-10303-21 header)"; return; };;
    dxf) head -c 4000 "$p" | grep -q "SECTION" || { echo "FAIL|$p|wrong_path_or_format|not a DXF file (no SECTION)"; return; };;
    json) if command -v python3 >/dev/null; then python3 -c 'import json,sys; json.load(open(sys.argv[1]))' "$p" 2>/dev/null || { echo "FAIL|$p|wrong_path_or_format|JSON does not parse"; return; }; fi;;
  esac
  if command -v python3 >/dev/null; then
    case "$ext" in
      docx|xlsx|pptx|xlsm) python3 -c 'import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); assert z.testzip() is None' "$p" 2>/dev/null || { echo "FAIL|$p|wrong_path_or_format|zip container is corrupt"; return; };;
    esac
  fi
  echo "OK|$p|$(wc -c < "$p") bytes"
}
'''


# Finds deliverables (and files inside delivered zips) that are still one of the
# task's blank templates, and zips that hold an older copy of a deliverable. Only
# templates untouched since the run started count: one that was filled in place
# and then copied out is finished work.
TEMPLATE_CHECK = r'''
import io, json, os, re, sys, time, zipfile

# {deliverable: names a zip must hold}
paths, workdir, elapsed = json.loads(sys.argv[1]), sys.argv[2], float(sys.argv[3])
LIMIT = 20_000_000
started = time.time() - elapsed


def read(path):
  with open(path, "rb") as f:
    return f.read(LIMIT)


def sheets(data):
  """Returns {sheet: non-empty rows} of a workbook, or None when it is not one."""
  try:
    import openpyxl
    wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True)
    rows = lambda ws: [[(i, v) for i, v in enumerate(r) if v is not None] for r in ws.iter_rows(values_only=True)]
    return {ws.title: [r for r in rows(ws) if r] for ws in wb.worksheets}
  except Exception:
    return None


templates, seen = [], 0
for root in sorted({os.path.dirname(os.path.dirname(p)) for p in paths} | {workdir}):
  if not root.strip("/"):
    continue
  for folder, _, names in os.walk(root):
    seen += len(names)
    if seen > 50_000:
      break
    for name in names:
      path = os.path.join(folder, name)
      if not re.search("template|blank", os.path.relpath(path, root), re.I) or path in paths:
        continue
      try:
        info = os.stat(path)
        data = read(path) if os.path.isfile(path) and info.st_size < LIMIT and info.st_mtime < started else b""
      except OSError:
        continue
      if data:
        templates.append((name, data, sheets(data) if name.lower().endswith((".xlsx", ".xlsm")) else None))


def problem(name, data):
  new = None
  for template, blank, old in templates:
    if data == blank:
      return f"still the blank template {template}"
    if old and name.lower().endswith((".xlsx", ".xlsm")):
      new = sheets(data) if new is None else new
      if new == old:
        return f"still the blank template {template}"
      empty = [s for s, rows in (new or {}).items() if len(rows) == 1 and rows == old.get(s)]
      if empty:
        return f"no data in {', '.join(empty)}: only the header row of {template}"


def zip_problem(path):
  delivered = {os.path.basename(p): p for p in paths if p != path and os.path.isfile(p)}
  with zipfile.ZipFile(path) as z:
    held = {os.path.basename(i.filename) for i in z.infolist() if i.file_size}
    absent = [m for m in paths[path] if os.path.basename(m) not in held]
    if absent:
      return f"{', '.join(absent)} missing from it or empty"
    for member in z.infolist():
      if member.is_dir() or member.file_size >= LIMIT:
        continue
      base, data = os.path.basename(member.filename), z.read(member)
      inside = problem(base, data)
      if inside:
        return f"{member.filename} in it is not filled in ({inside}); fill it in and zip again"
      if base in delivered and data != read(delivered[base]):
        return f"{member.filename} in it is not the current {delivered[base]}; zip again"


for path in paths:
  try:
    if not os.path.isfile(path) or os.path.getsize(path) >= LIMIT:
      continue
    found = problem(path, read(path))
    if not found and path.lower().endswith(".zip"):
      found = zip_problem(path)
  except (OSError, RuntimeError, zipfile.BadZipFile):  # unreadable or encrypted
    continue
  if found:
    print(f"FAIL|{path}|incomplete|{found}")
'''


async def deterministic_check(session, deliverables, elapsed=0):
  """Checks every deliverable in the task container without model calls.

  Args:
    session: The task session.
    deliverables: List of {"path", "format"} dictionaries.
    elapsed: Seconds since the run started.

  Returns:
    A list of issue dictionaries (empty when all deliverables pass).
  """
  if not deliverables:
    return []
  lines = [CHECK_SCRIPT] + [
      f"check {shlex.quote(d['path'])} {shlex.quote('dir' if d['format'].lower() in ('dir', 'directory', 'folder') else d['format'])}"
      for d in deliverables
  ]
  paths = json.dumps({d["path"]: d.get("members", []) for d in deliverables})
  lines.append(
      f"timeout 40 python3 -c {shlex.quote(TEMPLATE_CHECK)} {shlex.quote(paths)}"
      f" {shlex.quote(session.workdir)} {elapsed:.0f} 2>/dev/null || true"
  )
  try:
    result = await session.exec("\n".join(lines), timeout_sec=60)
  except taskbridge.TaskError as exc:
    await session.log(f"checker could not run: {exc}")
    return []
  issues = []
  for line in result.get("output", "").splitlines():
    parts = line.split("|", 3)
    if len(parts) == 4 and parts[0] == "FAIL":
      issues.append({
          "deliverable": parts[1],
          "problem": parts[3],
          "root_cause": parts[2],
          "severity": "hard",
          "evidence": "automatic file check",
      })
  return issues


def parse_verdict(text):
  """Parses the verifier's JSON reply into a list of issues.

  Falls back to plan-verify's rule (a bare PASS means no issues; any other
  text is one issue) when no JSON object can be read.

  Args:
    text: The verifier's reply.

  Returns:
    A list of issue dictionaries with normalized root causes and severities.
  """
  text = text or ""
  start, end = text.find("{"), text.rfind("}")
  data = None
  if start != -1 and end > start:
    try:
      data = json.loads(text[start : end + 1])
    except ValueError:
      data = None
  if not isinstance(data, dict):
    if text.strip("*_. \r\n\t`").upper() in ("", "PASS"):
      return []
    return [{"deliverable": "", "problem": text.strip()[:4000], "root_cause": "other", "severity": "hard", "evidence": ""}]
  issues = []
  for i in data.get("issues") or []:
    if not isinstance(i, dict) or not str(i.get("problem", "")).strip():
      continue
    cause = str(i.get("root_cause", "other")).strip().lower().replace(" ", "_")
    issues.append({
        "deliverable": str(i.get("deliverable", "")),
        "problem": str(i["problem"])[:2000],
        "root_cause": cause if cause in ROOT_CAUSES else "other",
        "severity": "soft" if str(i.get("severity", "")).lower() == "soft" else "hard",
        "evidence": str(i.get("evidence", ""))[:500],
    })
  if not issues and str(data.get("verdict", "PASS")).upper() != "PASS":
    issues.append({"deliverable": "", "problem": "The reviewer failed the work without details; re-check every deliverable against the task.", "root_cause": "other", "severity": "hard", "evidence": ""})
  return issues


def recovery_prompt(issues):
  """Builds the targeted fix request, grouped by root cause."""
  groups = {}
  for i in issues:
    groups.setdefault(i["root_cause"], []).append(i)
  order = sorted(groups, key=lambda c: list(ROOT_CAUSES).index(c))
  parts = ["An independent check of your files found these problems. Fix only these items; leave the rest as it is."]
  n = 0
  for cause in order:
    parts.append(f"\n### {cause.replace('_', ' ')}\nHow to fix: {ROOT_CAUSES[cause]}")
    for i in groups[cause]:
      n += 1
      where = f" [{i['deliverable']}]" if i["deliverable"] else ""
      parts.append(f"{n}.{where} {i['problem']}")
  parts.append("\nAfter fixing, update the evidence ledger for any changed value, reopen each changed file, and reply with your updated summary.")
  return "\n".join(parts)


def ledger_text(ledger, limit=30_000):
  if not ledger:
    return "(the engineer recorded no evidence)"
  text = "\n".join(
      f"{n}. {e['item']} = {e['value']} | source: {e['source']}"
      + (f" | method: {e['method']}" if e.get("method") else "")
      + (f" | in: {e['deliverable']}" if e.get("deliverable") else "")
      for n, e in enumerate(ledger, 1)
  )
  return clip(text, limit)


async def solve(session):
  """Runs TRACE-X on one task, logs its report and returns the final summary."""
  run = Run(session)
  error = None
  try:
    return await carry_out(session, run)
  except BaseException as exc:
    error = f"{type(exc).__name__}: {exc}"[:1000]
    raise
  finally:
    report = {
        "model": MODEL,
        "effort": EFFORT,
        "verify": VERIFY,
        "error": error,
        "tokens": run.tokens,
        "seconds": round(time.monotonic() - run.started, 1),
        "stages": run.stages,
        "deliverables": run.deliverables,
        "documents": {"supplied": len(run.documents), "opened": len(run.opened & set(run.documents))},
        "ledger_entries": len(run.ledger),
        "mcp_tools": len(run.mcp),
        "rate_limited_sec": round(run.rate_limited),
        "role_calls": run.role_calls,
        **run.report,
    }
    await session.log("TRACEX_REPORT " + json.dumps(report)[:19000])


async def carry_out(session, run):
  """Plans, works, checks and fixes one task; returns the final summary."""
  total = session.time_left()

  def until(share):
    return 0 if total is None else total * share

  def time_for(wrap_up):
    left = session.time_left()
    return left is None or left - wrap_up >= MIN_STEP_SEC

  async def stage(name, coro):
    t0 = time.monotonic()
    try:
      return await coro
    finally:
      run.stages.append((name, round(time.monotonic() - t0, 1)))

  await run.connect_mcp()
  task = session.instruction
  if VERIFY:
    run.documents = await find_documents(session)
  sources = SOURCES.format(files=file_list(run.documents)) if run.documents else ""

  async def unread():
    return run.source_note(remind=False)

  planner = PLANNER + (PLAN_LIMIT.format(chars=PLAN_CHARS) if PLAN_CHARS else "")
  planning = run.conversation(planner, task + sources)
  plan = await stage("plan", run.agent(planning, "planner", until(1 - PLAN_SHARE), missing=unread))
  deliverables, constraints = parse_manifest(plan, task)
  run.deliverables = [d["path"] for d in deliverables]
  if PLAN_CHARS:
    plan = clip(plan, PLAN_CHARS)
  await session.log(f"plan: {plan[:1000]}")
  await session.log(f"manifest: {json.dumps(deliverables)[:2000]}")

  def check():
    return deterministic_check(session, deliverables, time.monotonic() - run.started)

  run.documents = [d for d in run.documents if d not in run.deliverables]

  async def files_to_do():
    return [
        f"- {i['deliverable']}: {i['problem']}"
        for i in await check()
        if i["root_cause"] in ("missing_deliverable", "incomplete")
    ]

  async def missing():
    files = await files_to_do()
    if files and (run.opened or not run.documents):
      return SEND_BACK.format(files="\n".join(files))
    return run.source_note()

  send_back, unfinished = (missing, files_to_do) if VERIFY else (None, None)
  if KEEP_PLAN_READING:
    limits = (WRAP_UP["content"], BUDGET.split("{")[0])
    work = run.conversation(WORKER, task + sources)
    work += [m for m in planning[2:] if not (m["role"] == "user" and m["content"].startswith(limits))]
    work.append({"role": "user", "content": CARRY_ON})
  else:
    work = run.conversation(WORKER, f"{task}{sources}\n\n## Plan\n{plan}")
  if VERIFY and MAX_CALLS:
    run.reserve = (VERIFY_MAX_CALLS or 6) + (FIX_MAX_CALLS or 8)
  summary = await stage("work", run.agent(work, "worker", until(CHECK_SHARE), final=True, missing=send_back, unfinished=unfinished))
  run.reserve = 0

  verdict_issues = []
  if VERIFY:
    for round_no in range(MAX_FIX_ROUNDS + 1):
      checker = await stage(f"check{round_no}", check())
      run.report["checker"].append([f"{i['deliverable']}: {i['problem']}" for i in checker])
      issues = list(checker)
      left_calls = run.calls_left()
      can_verify = time_for(until(CHECK_SHARE / 2)) and not run.over_budget() and (left_calls is None or left_calls >= 4)
      # Nothing to review in a file that is not there: go straight to the fix.
      absent = any(i["root_cause"] == "missing_deliverable" for i in checker)
      if can_verify and not (absent and round_no < MAX_FIX_ROUNDS):
        review = (
            f"## Task\n{task}\n\n## Plan\n{plan}\n\n## Evidence ledger\n{ledger_text(run.ledger)}"
            f"\n\n## Automatic file check\n"
            + ("\n".join(f"- {i['deliverable']}: {i['problem']}" for i in checker) or "- every listed deliverable exists, opens and is not a blank template")
            + f"\n\n## The engineer's summary\n{summary}"
        )
        if REVIEW_CHARS:
          review = clip(review, REVIEW_CHARS)
        reply = await stage(
            f"verify{round_no}",
            run.agent(
                run.conversation(VERIFIER, review, labels=", ".join(ROOT_CAUSES)),
                "verifier",
                until(CHECK_SHARE / 2),
            ),
        )
        verdict_issues = parse_verdict(reply)
        issues += [i for i in verdict_issues if i["deliverable"] not in {c["deliverable"] for c in checker} or i["root_cause"] != "missing_deliverable"]
      run.report["verifier"].append([
          {"root_cause": i["root_cause"], "severity": i["severity"], "deliverable": i["deliverable"], "problem": i["problem"][:300]}
          for i in issues
      ])
      await session.log(f"tracex round {round_no}: {len(issues)} issues {sorted({i['root_cause'] for i in issues})}")
      # Governor: low on time or tokens, fix only hard issues; out of either, stop.
      low = run.used() > TOKEN_BUDGET * 0.8 or not time_for(until(CHECK_SHARE / 4))
      todo = [i for i in issues if i["severity"] == "hard" or not low]
      left_calls = run.calls_left()
      if not todo or round_no == MAX_FIX_ROUNDS or run.over_budget() or not time_for(WRAP_UP_SEC) or (left_calls is not None and left_calls < 3):
        break
      work.append({"role": "user", "content": recovery_prompt(todo)})
      run.report["fix_rounds"] += 1
      summary = await stage(f"fix{round_no + 1}", run.agent(work, "fixer", WRAP_UP_SEC, final=True, missing=send_back, unfinished=unfinished)) or summary
      if not can_verify:
        break

  return summary or session.final_message

