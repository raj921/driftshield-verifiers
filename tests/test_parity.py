"""The port scores the same as the original on the same model replies.

golden.json was recorded from the original by scripts/make_golden.py.
"""

import hashlib
import json
import os
from pathlib import Path

import pytest

from driftshield.episode import Episode, parse_action

ROOT = Path(__file__).parent
GOLDEN = Path(os.environ.get("DRIFTSHIELD_GOLDEN", ROOT / "golden.json"))
ORIGINAL_SHA256 = {
    "graders.py": "1334fc4d8f3fbeb3cb3d666eee76af689c581e1362ed4cba7224f51dc3c50f8b",
    "tasks.py": "0841ea65e3bc69e8238dc0d849fe83d943e9d825f491fa04eb5493bcd9ac858d",
    "prompts.py": "424200653b9b015f57ac91c8a39813b3bb95ea5e42ba92711479a524b717b306",
    "tools_runtime.py": "9eb09022aee5d851fe40734589079488273b76856daf4f1ac526e0716dd1b926",
}


@pytest.mark.parametrize("name, digest", ORIGINAL_SHA256.items())
def test_original_files_are_unmodified(name: str, digest: str) -> None:
    source = ROOT.parent / "driftshield" / "original" / name
    assert hashlib.sha256(source.read_bytes()).hexdigest() == digest


def test_same_scores_as_original() -> None:
    compared = 0
    for number, record in enumerate(json.loads(GOLDEN.read_text())):
        episode = Episode(record["task_id"])
        for reply, want in zip(record["replies"], record["steps"], strict=True):
            results = episode.step(*parse_action(reply))
            where = f"trajectory {number}, step {episode.steps}"
            if want.get("crashed"):  # the original raises here; the port carries on
                assert not episode.done, where
                continue
            compared += 1
            assert episode.score == want["score"], where
            assert episode.done == want["done"], where
            if episode.grade:  # the original reports neither after a disallowed call
                assert episode.grade.reward_breakdown == want["reward_breakdown"], where
                assert episode.grade.penalty_breakdown == want["penalty_breakdown"], (
                    where
                )
                assert results == want["tool_results"], where
            else:
                assert not want["reward_breakdown"], where
    assert compared > 500
