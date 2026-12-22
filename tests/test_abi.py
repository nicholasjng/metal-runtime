"""Compile a consumer against the installed package without Python headers."""

import subprocess
from pathlib import Path

from metal_runtime import c_api


def test_c_abi(tmp_path):
    library = c_api.library_dir()
    executable = tmp_path / "abi"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-Werror",
            "-I",
            c_api.include_dir(),
            str(Path(__file__).with_name("abi.c")),
            "-L",
            library,
            "-lmetal_runtime",
            f"-Wl,-rpath,{library}",
            "-o",
            str(executable),
        ],
        check=True,
    )
    subprocess.run([executable], check=True)
