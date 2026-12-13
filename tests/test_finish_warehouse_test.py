from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from beer_game.evaluation.recover import verify_partial_test
from beer_game.evaluation.summarize import validation_costs


class FinishWarehouseTest(unittest.TestCase):
    def test_partial_test_requires_matching_complete_rows(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            restored = root / 'restored'
            source.mkdir()
            restored.mkdir()
            header = 'checkpoint_episode,partners,path_id,cost\n'
            rows = '2,BBB,0,9.1\n2,BBB,1,4.8\n'
            (restored / 'test.csv').write_text(header + rows)
            (source / 'test.csv').write_text(header + rows[:-3])
            self.assertEqual(verify_partial_test(source, restored), 1)
            (source / 'test.csv').write_text(header + rows.replace('9.1', '9.2'))
            with self.assertRaisesRegex(ValueError, 'Saved test rows differ'):
                verify_partial_test(source, restored)

    def test_validation_recovery_requires_final_episode_and_matching_paths(self):
        config = {'partners': 'BBB', 'episodes': 2, 'validate_every': 1,
                  'horizon': 100, 'warmup': 50, 'validation_paths': 1}
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            validation = directory / 'validation.csv'
            first = 'checkpoint_episode,partners,path_id,cost\n1,BBB,42,7.5\n'
            for suffix in ('', '2,BBB,43,8.5\n'):
                validation.write_text(first + suffix)
                with self.assertRaisesRegex(ValueError, 'Incomplete validation cases'):
                    validation_costs(directory, config)
            validation.write_text(first + '2,BBB,42,8.5\n')
            self.assertEqual(validation_costs(directory, config), {1: 7.5, 2: 8.5})
