![NucS logo](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/nucs.png)

![pypi version](https://img.shields.io/pypi/v/nucs?color=blue&label=pypi%20version&logo=pypi&logoColor=white)
![pypi downloads](https://img.shields.io/pypi/dm/NUCS)

![python version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml)
![numba version](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml&search=numba%3D%3D%28%5B%5E%22%5D%2B%29&replace=v%241&label=numba&color=blue)
![numpy version](https://img.shields.io/badge/dynamic/regex?url=https%3A%2F%2Fraw.githubusercontent.com%2Fyangeorget%2Fnucs%2Fmain%2Fpyproject.toml&search=numpy%3D%3D%28%5B%5E%22%5D%2B%29&replace=v%241&label=numpy&color=blue)

![tests](https://github.com/yangeorget/nucs/actions/workflows/test.yml/badge.svg)
![coverage](https://coveralls.io/repos/github/yangeorget/nucs/badge.svg?branch=main)
![doc](https://img.shields.io/readthedocs/nucs)
![license](https://img.shields.io/github/license/yangeorget/nucs)

## TLDR

NuCS is a Python library for solving Constraint Satisfaction and Optimization Problems.
Because it is 100% written in Python,
NuCS is easy to install and allows to model complex problems in a few lines of code.
The NuCS solver is also very fast because it is powered by [Numpy](https://numpy.org/)
and [Numba](https://numba.pydata.org/).

## Installation

```bash
pip install nucs
```

## Documentation

Check out [NuCS documentation](https://nucs.readthedocs.io/).

See [CHANGELOG.md](CHANGELOG.md) for what changed between releases, including the 15.0.0, 16.0.0, 17.0.0 and 22.0.0 migration notes.

## With NuCS, in a few seconds you can ...

### Find all 14200 solutions to the [12-queens problem](https://www.csplib.org/Problems/prob054/)

```bash
NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.queens -n 12
```

![queens](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/queens.gif)

### Compute the 92 solutions to the [BIBD(8,14,7,4,3) problem](https://www.csplib.org/Problems/prob028/)

```bash
NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.bibd -v 8 -b 14 -r 7 -k 4 -l 3 --find-all
```

![bibd](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/bibd.gif)

### Demonstrate that the optimal [10-marks Golomb ruler](https://www.csplib.org/Problems/prob006/) length is 55

```bash
NUMBA_CACHE_DIR=.numba/cache python -m nucs.examples.golomb -n 10
```

![golomb](https://raw.githubusercontent.com/yangeorget/nucs/main/assets/golomb.gif)


