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
# Copyright 2024-2027 - Yan Georget
###############################################################################
import json
import os

from nucs.fzn.register import package_version, register, share_dir


class TestRegister:
    def test_register_writes_resolved_msc(self, tmp_path) -> None:  # type: ignore[no-untyped-def]
        target = register(target_dir=tmp_path)
        assert target == tmp_path / "nucs.msc"
        config = json.loads(target.read_text())
        # the version comes from the installed package metadata, not a hardcoded literal
        assert config["version"] == package_version()
        # executable and mznlib are absolute and exist
        assert os.path.isabs(config["executable"])
        assert os.path.isabs(config["mznlib"])
        assert os.path.isdir(config["mznlib"])
        assert config["id"] == "org.nucs.nucs"
        # MiniZinc passes a solver-specific flag only when the configuration declares it
        assert [flag[0] for flag in config["extraFlags"]] == [
            "--last-conflict",
            "--no-last-conflict",
            "--restart",
            "--lcg",
            "--no-lcg",
        ]
        assert "-f" in config["stdFlags"]  # MiniZinc passes -f only to a solver that declares it
        assert "-r" in config["stdFlags"]  # and -r, the seed of indomain_random
        assert "lcg" in config["tags"]  # NuCS learns clauses, as Chuffed and OR-Tools CP-SAT do

    def test_template_has_the_package_version(self) -> None:
        # register replaces the version, but MiniZinc shows the one of the template when MZN_SOLVER_PATH gives its
        # directory; it stayed at 14.1.0 up to 20.2.0. The release skill sets it, with sync_template_msc
        config = json.loads((share_dir() / "nucs.msc").read_text())
        assert config["version"] == package_version()
