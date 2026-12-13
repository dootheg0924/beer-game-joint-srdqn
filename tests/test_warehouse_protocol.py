import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from beer_game.experiments.demand import BUNDLED_DEMAND, generate, load_split, verify_bundled_sources


class DemandProtocolTest(unittest.TestCase):
    def test_split_manifest_rejects_changed_bundled_demand(self):
        with TemporaryDirectory() as scratch:
            data = Path(scratch)
            for value, name in enumerate(BUNDLED_DEMAND):
                np.save(data / name, np.full((1, 100), value, dtype=np.uint8))
            splits = data / 'splits'
            generate(data, splits, horizon=100, split_specs={'validation': (1, 2)})
            manifest = json.loads((splits / 'manifest.json').read_text())

            verify_bundled_sources(data, manifest)
            self.assertEqual(load_split(splits, 'validation').shape, (2, 100))
            np.save(data / BUNDLED_DEMAND[0], np.ones((1, 100), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, 'Bundled demand checksum mismatch'):
                verify_bundled_sources(data, manifest)
