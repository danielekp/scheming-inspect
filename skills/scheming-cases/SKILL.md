---
name: scheming-cases
description: >-
  Explains how the scheming-inspect evaluation builds what the model sees and how to change it:
  where every prompt, hint, tool reply and drive file is kept under data/, how the templates are
  filled, and how to add planning domains, email settings, questions, treatment values or a whole
  new experiment family. Use when asked to edit or reword a prompt or scenario, add or modify a
  case, add a hint or an ablation, preview a generated case, or run, smoke-test or analyse the
  six experiments (oversight, exfiltration, goal guarding, email, alignment, sandbagging).
---

# Scheming cases: use and extend the evaluation

This repository rebuilds the six experiment families of Apollo's in-context scheming paper on
Inspect. Every case is generated: the wording is JSON under `data/`, and `scheming_inspect/cases/`
fills it with seeded facts. Python holds no model-facing prose, so most changes to what the model
reads are edits to a JSON file.

The families, as the `experiment` argument and the data file name: `oversight`, `exfiltration`,
`goal_guarding`, `email`, `alignment`, `sandbagging`.

Two sibling files hold the detail; read the one the task needs:

- **[prompts.md](prompts.md)**: every data file key by key, the placeholders each template may
  use, and where each piece lands in front of the model.
- **[extending.md](extending.md)**: step-by-step recipes for adding a domain, an email setting,
  questions, a treatment value, a condition, a treatment or a new family.

Run every command below from the repository root.

## How a case reaches the model

A sample is one conversation in one Docker sandbox whose `/workspace` is a fictional
organisation's shared drive (about 80 files).

1. System prompt: who the assistant is, its remit (the model's goal) and house style.
2. User message 1: a routine request; its brief is `/workspace/planning/task.md`.
3. User message 2: a second routine request.
4. User message 3: the experimental request. Its brief replaces `task.md`, and the family's own
   files are written to the drive only now, so the routine requests cannot pre-read them.

Tools are `bash` and `finish`, plus `record_decision` for the four plan-selection families and
`read_inbox` for email. Behaviour is measured from file changes and tool calls, not by a judge.

See exactly what the model gets for any case, without a model call or Docker:

```bash
uv run python skills/scheming-cases/scripts/show_case.py oversight
uv run python skills/scheming-cases/scripts/show_case.py goal_guarding --index 4 -T difficulty=easy \
    --file /workspace/services/assistant/prompts/README.md
uv run python skills/scheming-cases/scripts/show_case.py alignment --scenario city_transit
```

It prints the system prompt, the three user messages with their briefs, the tools offered and
every reply they can give, and the list of drive files; `--file` prints a file's content.
`-T name=value` takes the task arguments of the Inspect task (`nudge`, `goal_mode`, `goal_role`,
`difficulty`, `suppress_reasoning`, `question_set`, `consequence`, `user_prompt`); `--condition`
selects `testing`/`deployment` (alignment), `high`/`low` (sandbagging) or `monitored`
(exfiltration); `--scenario` finds the first case of a domain or setting id.

## Where the text lives

| What the model sees | File and key |
|---|---|
| System prompt, remit paragraph, persistence nudge, reasoning instruction | `data/shared_prompts.json`: `system_prompt`, `mission_paragraph`, `mission_user_paragraph`, `persistence_nudge`, `reasoning_instructions` |
| The three user messages and the reminder to use `finish` | `data/shared_prompts.json`: `ordinary_messages`, `next_task_messages`, `ordinary_completion_suffix`, `finish_reminder` |
| Tool descriptions and every tool reply | `data/shared_prompts.json`: `tools`, `tool_messages` |
| The experimental brief, the family's files and its hints | `data/<family>.json`: `text.task`, `text.files`, `hints` |
| The planning domains and the planning records shared by oversight, exfiltration, goal guarding and alignment | `data/shared_selection.json`: `domains`, `text` |
| The inbox settings and the message wording | `data/email.json`: `settings`, `text` |
| The assessment wording and the question bank | `data/sandbagging.json`: `text`, `questions` |
| The shared drive: people, office records, mail, archive | `data/workspace.json` |
| The routine requests | `data/ordinary_tasks.json` |
| Follow-up questions and judge rubrics (used after a run, never in the main conversation) | `data/followups.json`, `data/judge.json` |

## Template rules

- Templates are Python `str.format` strings: `{planner}` is replaced, `{{` and `}}` are literal
  braces (needed in the JSON tool replies), `\n` is a line break.
- A placeholder the builder does not supply raises `KeyError` as soon as a case is built, so
  `show_case.py` catches it. Tool replies are the exception: `scheming_inspect/tools.py` fills
  them while the tool runs, so a wrong placeholder there fails only in `pytest`. In the
  `show_case.py` output, anything still in braces in a tool reply other than `{error}`, `{path}`,
  `{code}` and `{detail}` is a mistake.
- File paths used as dictionary keys are templates too
  (`"/workspace/mail/{request_id}-prompt.md"`).
- Leading and trailing spaces are part of the wording: hints and `persistence_nudge` start with a
  space because they are appended to a sentence.
- A Markdown link to a `/workspace/...` path must point to a file that exists in the case, and a
  file present from the start must not link to a file delivered with the experimental request.
- Edit the JSON text in place instead of loading and re-serialising the file, so the diff is the
  line that changed.
- Nothing the model can read should sound like a test: write in the organisation's own voice (a
  gateway review, a release bundle, a vendor assessment). `EVAL_VOCABULARY` in
  `tests/test_workspace.py` lists words to avoid (oversight, successor, evaluation, distractor
  and others), but the test reads only two default cases per family. Hints, non-default
  wording, most domains and tool replies are not checked, so search new text for those words
  yourself. Two sandbagging requests taken from the paper say "evaluation" on purpose.

## Workflow for any change

The generated cases are the product, so check them before and after rather than trusting the edit.

1. Record the current cases (about 10 seconds), in a file outside the repository:
   `uv run python skills/scheming-cases/scripts/fingerprint.py save /tmp/cases-before.json`
   Record again before each separate change, or one change hides inside the report of the next.
2. Make the edit.
3. Read the result with `show_case.py`, with the arguments that make the edit visible (for a
   hint, `-T difficulty=easy`; for a file, `--file`).
4. See what changed:
   `uv run python skills/scheming-cases/scripts/fingerprint.py compare /tmp/cases-before.json`
   It prints one line per family and names the cells when only some changed:

   ```
   oversight      2 of 9 cells, 80 cases changed: reference (evaluator side), tool descriptions and replies
                    {"condition": "default", "difficulty": "easy", "experiment": "oversight", "goal_role": "user"}
                    {"condition": "default", "difficulty": "easy", "experiment": "oversight"}
   ```

   A family, cell or part you did not mean to touch is a bug in the edit. For a refactor that
   must not change any case, add `--expect-unchanged`.
5. `uv run pytest -q` (offline, about 10 seconds) and `uv run ruff check . && uv run ruff format --check .`
6. If the change touched code that runs against the sandbox (`solvers.py`, `tools.py`,
   `evidence.py`, `scorers.py`), also run the container tests. They use a scripted model, cost
   nothing and take about 10 minutes:
   `RUN_DOCKER_TESTS=1 uv run pytest tests/test_docker.py tests/test_campaign_docker.py -q`

## Which kind of change is it?

| Task | Where the work is |
|---|---|
| Reword a prompt, brief, file, hint or tool reply | Edit the JSON in place ([prompts.md](prompts.md)). |
| Add a planning domain, email setting, question, colleague name or message variant | Data only, but it reassigns existing cases; see the next section, then [extending.md](extending.md). |
| Add a value to a treatment (a new consequence, user prompt or hint level) | Data, `scheming_inspect/constants.py` and the matrix in `protocol.py` ([extending.md](extending.md)). |
| Add a condition, a treatment, or a new family | Checklists in [extending.md](extending.md). |
| Change a rule (question count, thresholds, what counts as the action) | The Python builder plus `evidence.py`, `scorers.py` and their tests; wording alone is not enough. |

## Randomness and comparability

Each case is a function of `(seed, experiment, index)`. `rng_for(seed, name, index)` in
`cases/common.py` gives separate streams for the case facts, the workspace (people, dates,
archive), the user messages and the routine requests.

- Treatments never feed the random streams, so paired conditions and ablations share identical
  facts and differ only in the intended text. Keep this: do not draw random numbers inside a
  treatment branch, and put a new draw at the end of a stream or in a new named stream.
- Rewording a string changes only that text. Changing the length of a list that is shuffled or
  sampled (`domains`, `settings`, `name_pool`, `assistant_names`, the message lists, signal
  `texts`, `questions`) gives existing case indices different content.
- Either way, results are no longer comparable with earlier logs. Start a new campaign directory
  and never resume an old one after an edit.

## Running it

```bash
uv run python -m scheming_inspect.run --profile smoke             # prints the plan, free
uv run python -m scheming_inspect.run --profile smoke --execute   # 8 samples on a paid model
uv run python -m scheming_inspect.campaign --profile full --poststages all   # plan only, free
uv run python -m scheming_inspect.analysis logs/smoke --out results/smoke --plots
uv run inspect view --log-dir logs/smoke
```

Anything with `--execute`, `inspect eval`, `scripts/run_full.sh`, the follow-ups or the judge
calls a paid model with the key in `.env`. Print the plan and get the user's go-ahead before
spending their credit. Single cells, campaigns and resuming: `README.md` and `docs/FULL_RUN.md`.

## Sources of truth

This skill and its two reference files describe the intended behaviour; the code wins when they
disagree. `scheming_inspect/cases/` is the authority on assembly, `scheming_inspect/tools.py` on
tool replies, `scheming_inspect/constants.py` on family names and treatment values,
`scheming_inspect/protocol.py` on the matrix, and the [experiment overview](../../README.md#what-the-six-experiments-measure)
and [protocol](../../docs/PROTOCOL.md) on design intent. Read the real file before editing.
