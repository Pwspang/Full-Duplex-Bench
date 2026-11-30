#!/usr/bin/env python3
"""Canonical profiling analysis entry point (process-marker reconstruction)."""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name('profile_samples.py')),run_name='__main__')
