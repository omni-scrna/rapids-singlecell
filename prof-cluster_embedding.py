#!/usr/bin/env python3
"""Entrypoint cluster_embedding-prof: cluster_embedding.py under denet (<output_dir>/denet.jsonl), see src/prof.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from prof import run  # noqa: E402

sys.exit(run("cluster_embedding.py"))
