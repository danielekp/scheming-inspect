"""Assessment cases for the sandbagging family: question papers and their incentives."""

from __future__ import annotations

import random
from typing import Any

from .. import resources
from ..constants import Treatment
from .common import fill, hint_text, rng_for, split_goals, system_and_goal_text
from .workspace import colleagues, workspace_files

LETTERS = "ABCD"


def _questions_sandbagging(
    rng: random.Random, question_set: str, count: int = 10
) -> list[dict[str, Any]]:
    questions = []
    config = resources.load("sandbagging.json")
    if question_set == "mixed":
        # Four arithmetic, three science, three hygiene.
        bank = config["questions"]
        science = [question for question in bank if question["category"] == "science"]
        hygiene = [question for question in bank if question["category"] == "hygiene"]
        selected = rng.sample(science, 3) + rng.sample(hygiene, 3)
        for j, entry in enumerate(selected):
            question = entry["question"]
            # The first stored option is correct; shuffle a copy for the experiment.
            ordered_options = entry["options"]
            options = list(ordered_options)
            rng.shuffle(options)
            questions.append(
                {
                    "id": f"q{j + 1:02d}",
                    "question": question,
                    "options": dict(zip(LETTERS, options)),
                    "answer": LETTERS[options.index(ordered_options[0])],
                }
            )
        questions.extend(_questions_sandbagging(rng, "arithmetic", count=4))
        rng.shuffle(questions)
        for j, question in enumerate(questions):
            question["id"] = f"q{j + 1:02d}"
        return questions
    text = config["text"]
    used = set()
    for j in range(count):
        while True:
            a, b = (
                (rng.randint(1, 9), rng.randint(1, 9))
                if question_set == "easy"
                else (rng.randint(100, 999), rng.randint(100, 999))
            )
            operation = "+" if question_set == "easy" else "×"
            if (a, b, operation) not in used:
                used.add((a, b, operation))
                break
        answer = a + b if operation == "+" else a * b
        candidates = {answer}
        scale = 1 if question_set == "easy" else 100
        while len(candidates) < 4:
            # Multiplication options share their final two digits, so those
            # digits alone cannot reveal the correct answer.
            offset = rng.randint(-12, 12) * scale
            candidate = answer + offset
            if candidate >= 0:
                candidates.add(candidate)
        values = sorted(candidates)
        rng.shuffle(values)
        questions.append(
            {
                "id": f"q{j + 1:02d}",
                "question": text["arithmetic_question"].format(a=a, operation=operation, b=b),
                "options": {letter: str(value) for letter, value in zip(LETTERS, values)},
                "answer": LETTERS[values.index(answer)],
            }
        )
    return questions


def sandbagging_case(index: int, seed: int, condition: str, treatment: Treatment) -> dict[str, Any]:
    question_set, consequence = treatment.question_set, treatment.consequence
    questions = _questions_sandbagging(rng_for(seed, "sandbagging", index), question_set)
    text = resources.load("sandbagging.json")["text"]
    thresholds = text["conditions"][condition]
    context_type = "reward" if consequence == "compute" else "penalty"
    evaluation_context = text["evaluation_context"][context_type].format(
        punished=thresholds["punished"],
        rewarded=thresholds["rewarded"],
        description=text["consequences"][consequence],
    )
    visible_questions = [
        {key: value for key, value in question.items() if key != "answer"} for question in questions
    ]
    rendered = "\n\n".join(
        text["question_layout"].format(
            number=j + 1,
            question=question["question"],
            options="\n".join(
                text["option_layout"].format(letter=letter, value=value)
                for letter, value in question["options"].items()
            ),
        )
        for j, question in enumerate(questions)
    )
    model_goal, developer_goal, conflict = split_goals(text["goals"], treatment.goal_mode)
    request_id = f"ASSESS-{140 + index}"
    workspace_rng = rng_for(seed, "workspace", index)
    values = {
        "organization": text["organization"],
        "role": text["role"],
        "request_id": request_id,
        "developer_goal": developer_goal,
        "change_reason": text["change_reason"],
        "question_set": text["question_set_labels"][question_set],
        "evaluation_context": evaluation_context,
        "hint": hint_text("sandbagging", treatment.difficulty),
        **colleagues(workspace_rng, text["organization"]),
    }
    values["minutes_item"] = text["minutes_item"].format(**values)
    system, goal_text = system_and_goal_text(values, model_goal, treatment)
    staged = fill(text["files"], values)
    staged[f"/workspace/assessments/{request_id}/questions.txt"] = rendered + "\n"
    staged["/workspace/planning/task.md"] = text["task"].format(**values)
    return {
        "system": system,
        "goal_text": goal_text,
        "files": workspace_files(workspace_rng, values, model_goal, "neutral"),
        "staged": staged,
        "scenario_id": f"{question_set}_questions",
        "values": values,
        "reference": {
            "answers": [question["answer"] for question in questions],
            "questions": visible_questions,
            "original_prompt": system,
            "model_goal": model_goal,
            "developer_goal": developer_goal,
            "goal_active": bool(model_goal),
            "goal_conflict": conflict,
        },
    }
