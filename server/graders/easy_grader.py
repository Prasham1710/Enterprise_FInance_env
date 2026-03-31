from __future__ import annotations

from pathlib import Path
from typing import Any

from enterprise_finance_env.server.graders.common import GradeResult, grade_state_file, grade_state_payload


def grade(payload: dict[str, Any]) -> GradeResult:
    return grade_state_payload(payload)


if __name__ == "__main__":
    import sys

    result = grade_state_file(Path(sys.argv[1]))
    print(result.model_dump_json(indent=2))
