# SPDX-License-Identifier: MIT
"""Retain every original complete-image refusal for the balanced wrapper."""
import importlib.util
from pathlib import Path
import unittest
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
tests=load('HC_image_counterexamples','test-hc-moe-stages-window.py')
tests.review=load('balanced_window','review-hc-moe-balanced-window.py')
if __name__=='__main__':unittest.main(module=tests)
