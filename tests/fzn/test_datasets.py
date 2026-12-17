###############################################################################
# __   _            _____    _____
# | \ | |          / ____|  / ____|
# |  \| |  _   _  | |      | (___
# | . ` | | | | | | |       \___ \
# | |\  | | |_| | | |____   ____) |
# |_| \_|  \__,_|  \_____| |_____/
#
# Fast constraint solving in Python  - https://github.com/yangeorget/nucs
#
# Copyright 2024-2026 - Yan Georget
###############################################################################
"""
Keeps the targets of the models in ``datasets/fzn`` true.

Each model declares, as ``% nucs-target: NAME``, the propagator that it exists to measure. Nothing else reads this
line, so it can become false with no error: since 6f1bd933, ``value_precede_chain`` posts one
``VALUE_PRECEDE_CHAIN``, and ``value_precede_colouring`` kept the target ``VALUE_PRECEDE``, which it no longer posts.
The benchmark then showed 0 calls on its target, and nothing failed.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from nucs.fzn.model import build_model
from nucs.fzn.parser import parse
from nucs.propagators.propagators import get_algorithm_names

ROOT = Path(__file__).resolve().parent.parent.parent
DATASET_DIR = ROOT / "datasets" / "fzn"
SHARE_DIR = ROOT / "nucs" / "fzn" / "share"
MINIZINC = os.environ.get("MINIZINC") or shutil.which("minizinc")
TARGET_PREFIX = "% nucs-target:"


def target_of(mzn: Path) -> str | None:
    """
    Returns the target that a model declares, as ``scripts/fzn_benchmark.py`` reads it.

    :param mzn: the model
    :type mzn: Path

    :return: the name of the algorithm, or None when the model declares no target
    :rtype: Optional[str]
    """
    for line in mzn.read_text().splitlines():
        if line.startswith(TARGET_PREFIX):
            return line[len(TARGET_PREFIX) :].strip()
    return None


MODELS = sorted(DATASET_DIR.glob("*.mzn"))


class TestDatasets:
    @pytest.mark.parametrize("mzn", MODELS, ids=[mzn.stem for mzn in MODELS])
    def test_model_declares_a_registered_target(self, mzn: Path) -> None:
        target = target_of(mzn)
        assert target is not None, f"{mzn.name} has no '{TARGET_PREFIX}' line"
        assert target in get_algorithm_names(), f"{mzn.name}: {target} is not the name of a registered algorithm"

    @pytest.mark.skipif(MINIZINC is None, reason="needs an installed minizinc")
    @pytest.mark.parametrize("mzn", MODELS, ids=[mzn.stem for mzn in MODELS])
    def test_model_posts_its_target(self, mzn: Path, tmp_path: Path) -> None:
        # the library of this checkout (MZN_SOLVER_PATH: the CI does not register NuCS), and not the cached .fzn
        # beside the model, which can come from an older library; a posted propagator always runs at the root
        assert MINIZINC is not None
        fzn = tmp_path / f"{mzn.stem}.fzn"
        subprocess.run(
            [MINIZINC, "-c", "--solver", "nucs", str(mzn), "--output-fzn-to-file", str(fzn)],
            check=True,
            capture_output=True,
            text=True,
            env=dict(os.environ, MZN_SOLVER_PATH=str(SHARE_DIR)),
            timeout=120,
        )
        names = get_algorithm_names()
        posted = {names[algorithm] for _, algorithm, _ in build_model(parse(fzn.read_text())).problem.propagators}
        assert target_of(mzn) in posted, f"{mzn.name} does not post {target_of(mzn)}; it posts {sorted(posted)}"

    def test_readme_gives_the_target_of_each_model(self) -> None:
        rows = re.findall(r"^\| `(\w+)` \| `(\w+)` \|", (DATASET_DIR / "README.md").read_text(), re.MULTILINE)
        assert dict(rows) == {mzn.stem: target_of(mzn) for mzn in MODELS}
