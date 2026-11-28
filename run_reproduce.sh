#!/bin/bash
set -e
cd "$(dirname "$0")"
PYTHONPATH=. ../.venv/bin/python benchmarks/reproduce_all.py
