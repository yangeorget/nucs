# Development shell for NuCS (macOS).
#
# Nix provides the tools (uv, MiniZinc and its solvers); uv provides Python and installs the exact
# pins from pyproject.toml (numba 0.68.1, numpy 2.5.4, ...), as the Dockerfile does.
#
# Usage:  nix-shell, or `use nix` in .envrc with direnv.
# To change Python, edit pythonVersion: .venv is rebuilt automatically on the next load.
{ pkgs ? import <nixpkgs> { } }:

let
  pythonVersion = "3.15"; # CI tests 3.12 and 3.15

  # The chuffed.msc of pkgs.chuffed 0.14.0 gives a wrong path for the executable ("../../../nix/store/..."):
  # MiniZinc lists Chuffed but cannot start it.
  chuffedSolver = pkgs.runCommand "chuffed-solver" { } ''
    mkdir $out
    sed -e 's|"mznlib": .*|"mznlib": "${pkgs.chuffed}/share/minizinc/chuffed",|' \
        -e 's|"executable": .*|"executable": "${pkgs.chuffed}/bin/fzn-chuffed",|' \
      ${pkgs.chuffed}/share/minizinc/solvers/chuffed.msc > $out/chuffed.msc
  '';

  # Choco is not in nixpkgs. Its jar installs its own MiniZinc files, and "-lcg" enables its lazy clause generation.
  # Two corrections of its wrapper: it runs the Java of Nix (Java 25, as in the MiniZinc Challenge image of Choco), and
  # its default time limit is not -1, which Choco 6.0.5 rejects: without --time-limit, it did not start.
  chocoSolver = pkgs.runCommand "choco-solver-6.0.5" {
    jar = pkgs.fetchurl {
      url = "https://github.com/chocoteam/choco-solver/releases/download/v6.0.5/choco-solver-6.0.5-light.jar";
      hash = "sha256-gfeVvYYz1lq8AI53cRJ8mbZqg2+YreWY14RWYwPcc5Y=";
    };
  } ''
    mkdir $out
    ${pkgs.jdk25_headless}/bin/java -jar $jar --install-minizinc $out
    substituteInPlace $out/choco-6.0.5/fzn-choco.py \
      --replace-fail "f'java " "f'${pkgs.jdk25_headless}/bin/java " \
      --replace-fail "TIME_LIMIT = -1" "TIME_LIMIT = 10**10  # ms"
  '';
in
pkgs.mkShell {
  packages = [
    pkgs.uv
    pkgs.minizinc # for the FlatZinc adapter (fzn-nucs) and its tests
  ];

  # The solvers that pkgs.minizinc does not have (it has Gecode): Chuffed, Choco and CP-SAT, for
  # scripts/compare_solvers.py and the differential tests. Do not put or-tools in packages: its Python 3.14 modules
  # (numpy, ...) would go into PYTHONPATH, and the Python of .venv would import them.
  MZN_SOLVER_PATH = "${chuffedSolver}:${chocoSolver}:${pkgs.or-tools}/share/minizinc/solvers";

  # Keep Numba's JIT cache inside the repo, as CI does.
  NUMBA_CACHE_DIR = ".numba/cache";

  shellHook = ''
    current=$(.venv/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)
    if [ "$current" != "${pythonVersion}" ]; then
      echo "Building .venv with Python ${pythonVersion} and installing NuCS (editable) with dev and test extras..."
      rm -rf .venv
      uv venv --python ${pythonVersion} .venv
      uv pip install --python .venv/bin/python -e '.[dev,test]'
    fi
    source .venv/bin/activate
  '';
}