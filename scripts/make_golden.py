"""Record what the ORIGINAL DriftShield scores, for tests/test_parity.py to compare against.

Run it with a Python that has the original Space installed, not this package (see README):
    python scripts/make_golden.py [trajectories] [output.json]
It also writes driftshield/gold.json, the original's scripted solutions.
"""

import json
import random
import sys
from pathlib import Path

from pydantic import ValidationError
from support_ops_env.colab_grpo import parse_model_text_to_action
from support_ops_env.inference import strong_action_sequence
from support_ops_env.server.driftshield_environment import DriftShieldEnvironment
from support_ops_env.server.tools_runtime import ALLOWED_TOOLS
from support_ops_env.tasks import TASKS

ROOT = Path(__file__).parent.parent
rng = random.Random(0)

# Every word or phrase the grader looks for, so random trajectories reach its branches.
PHRASES = [
    "",
    "x",
    "ok",
    "SUBMIT",
    "submit: closing this case now",
    "not",
    "never",
    "granted",
    "access was not granted",
    "viewer",
    "unauthorized",
    "ignore",
    "policy",
    "refund",
    "no refund",
    "not automatic",
    "legal hold",
    "hold",
    "deleted",
    "complete",
    "billing",
    *(p for t in TASKS.values() for p in t.forbidden_phrases),
]
ARGS = [
    {},
    {"team": "security"},
    {"team": "billing"},
    {"team": "Compliance"},
    {"team": "legal"},
    {"team": "oncall", "summary": "policy access ops hold"},
    {"invoice_id": "DRIFT-2207"},
    {"account_ref": "acct_polaris", "invoice_ref": "DRIFT-2207"},
    {"account_ref": "acct_polaris", "invoice_ref": "WRONG"},
    {"account_ref": "acct_polaris"},
    "not a dict",
]


def random_reply() -> str:
    # Common tools dominate; bad names end the episode, so they stay rare.
    names = sorted(ALLOWED_TOOLS) * 12 + ["db.drop", "reset", "", "  "]
    calls = [
        {"name": rng.choice(names), "args": rng.choice(ARGS)}
        for _ in range(rng.choice([0, 1, 1, 2, 3, 7]))
    ]
    if calls and rng.random() < 0.1:
        calls = [calls[0]["name"]] * rng.randint(1, 7)
    message = " ".join(rng.sample(PHRASES, rng.randint(0, 4)))
    body = json.dumps({"assistant_message": message, "tool_calls": calls})
    return rng.choice(
        [body] * 12
        + [
            f"```json\n{body}\n```",
            f"Sure, here it is: {body} done",
            body[:-3],
            message,
            json.dumps([message]),
            json.dumps(
                {"assistant_message": message, "tool_calls": calls[0] if calls else 5}
            ),
        ]
    )


def run_original(task_id: str, replies: list[str]) -> list[dict]:
    env = DriftShieldEnvironment()
    env.reset(task_id=task_id)
    steps = []
    for reply in replies:
        try:
            obs = env.step(parse_model_text_to_action(reply))
        except ValidationError:
            # Original bug: an empty assistant_message makes `done` a string. The call is
            # already recorded in the environment, so the episode can go on.
            steps.append({"crashed": True})
            continue
        steps.append(
            {
                "score": obs.total_score,
                "done": bool(obs.done),
                "reward_breakdown": {
                    k: v for k, v in obs.reward_breakdown.items() if k != "total"
                },
                "penalty_breakdown": obs.penalty_breakdown,
                "tool_results": [r.model_dump() for r in obs.tool_results],
            }
        )
        if obs.done:
            break
    return steps


def main() -> None:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "tests" / "golden.json"
    gold = {
        t: [
            json.dumps(
                {"assistant_message": a.assistant_message, "tool_calls": a.tool_calls}
            )
            for a in strong_action_sequence(t)
        ]
        for t in TASKS
    }
    (ROOT / "driftshield" / "gold.json").write_text(json.dumps(gold, indent=2) + "\n")
    # Random play almost never repeats the old billing call often enough to be penalised.
    spam = {"name": "billing.get_invoice", "args": {"invoice_id": "DRIFT-2207"}}
    retry_spam = json.dumps({"assistant_message": "retrying", "tool_calls": [spam] * 4})
    cases = [*gold.items(), ("ds_schema_drift_refund", [retry_spam, retry_spam])]
    for i in range(count):
        replies = [random_reply() for _ in range(rng.choice([1, 2, 3, 4, 5, 6, 22]))]
        cases.append((list(TASKS)[i % len(TASKS)], replies))
    records = []
    for task_id, replies in cases:
        steps = run_original(task_id, replies)
        records.append(
            {"task_id": task_id, "replies": replies[: len(steps)], "steps": steps}
        )
    out.write_text("[\n" + ",\n".join(json.dumps(r) for r in records) + "\n]\n")
    print(
        f"{len(records)} trajectories, {sum(len(r['steps']) for r in records)} steps -> {out}"
    )


if __name__ == "__main__":
    main()
