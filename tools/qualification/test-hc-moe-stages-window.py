# SPDX-License-Identifier: MIT
"""Host-only refusal tests for loaded-image records, not hardware evidence."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('hc_stage_window',Path(__file__).with_name('review-hc-moe-stages-window.py'))
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)

class Images(unittest.TestCase):
    def test_complete_and_refusing_image_records(self):
        # Deliberately synthetic bytes: these controls test the reader only.
        expected=b'\x7fELF'+bytes(range(64))
        report=dict(passed=True,targets=[dict(name=r,expected_prefix_bytes=len(expected),
            loaded_storage_bytes=len(expected))for r in ('parent','candidate')])
        with tempfile.TemporaryDirectory(prefix='hc-stage-window-')as tmp:
            root=Path(tmp);images=root/'loaded-images';images.mkdir()
            def reset():
                (root/'plan.json').write_text(json.dumps(dict(expected_image_sha256=hashlib.sha256(expected).hexdigest())))
                (root/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=0,timed_out=False)))
                (images/'loaded-codeobjects.json').write_text(json.dumps(report))
                for role in ('parent','candidate'):
                    (root/('expected-'+role+'.hsaco')).write_bytes(expected)
                    (images/('expected-'+role+'.hsaco')).write_bytes(expected)
                    (images/('loaded-'+role+'-storage.hsaco')).write_bytes(expected)
            reset();self.assertTrue(review.loaded_images(root)['actual_loaded_images_exact'])
            for role in ('parent','candidate'):
                for location in (root/('expected-'+role+'.hsaco'),
                                 images/('expected-'+role+'.hsaco'),
                                 images/('loaded-'+role+'-storage.hsaco')):
                    reset();location.write_bytes(expected[:-1]+b'x')
                    with self.assertRaises(AssertionError):review.loaded_images(root)
                for field,value in [('expected_prefix_bytes',1),('loaded_storage_bytes',1),('name','clock')]:
                    reset();bad=copy.deepcopy(report)
                    next(row for row in bad['targets']if row['name']==role)[field]=value
                    (images/'loaded-codeobjects.json').write_text(json.dumps(bad))
                    with self.assertRaises(AssertionError):review.loaded_images(root)
            for bad in [dict(report,passed=False),dict(report,targets=report['targets'][:1]),
                        dict(report,targets=list(reversed(report['targets'])))]:
                reset();(images/'loaded-codeobjects.json').write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):review.loaded_images(root)
            for bad in [dict(actual_exit_code=1,timed_out=False),dict(actual_exit_code=0,timed_out=True)]:
                reset();(root/'fixture-exit.json').write_text(json.dumps(bad))
                with self.assertRaises(AssertionError):review.loaded_images(root)

if __name__=='__main__':unittest.main()
