#!/bin/bash

rm -rf dist build && \
python -m build && \
twine check dist/*
