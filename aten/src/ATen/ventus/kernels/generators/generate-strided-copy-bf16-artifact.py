#!/usr/bin/env python3

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parent))
from strided_copy_artifact_common import run


if __name__ == "__main__":
    raise SystemExit(
        run(
            "strided_copy_bf16",
            "strided_copy_bf16_0",
            "Generate strided_copy_bf16 metadata/data artifacts.",
        )
    )
