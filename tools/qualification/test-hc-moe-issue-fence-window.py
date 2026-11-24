# SPDX-License-Identifier: MIT
"""Reuse strict loaded-image refusal cases against the new frozen reviewer."""
import importlib.util
from pathlib import Path
import unittest

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

tests=load('hc_fence_image_controls','test-hc-moe-stages-window.py')
tests.review=load('hc_fence_window','review-hc-moe-issue-fence-window.py')
if __name__=='__main__':unittest.main(module=tests)
