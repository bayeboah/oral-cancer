"""Check the released split against audit pairs independently of allocation."""
import json
import unittest
from pathlib import Path

from alexandria import PREP, PARTS, records
from cv_data import validate


class AlexandriaTests(unittest.TestCase):
    def test_coverage_and_screened_pairs(self):
        pairs = records(PREP / 'alexandria_screen.csv')
        self.assertEqual(len(pairs), 363)
        tested = set()
        for i in range(1, 4):
            path = Path('cv_manifests_v1/alexandria') / f'fold{i}.json'
            f = json.loads(path.read_text())
            validate(f)
            self.assertEqual(f['meta']['fold'], i)
            assigned = {p: part for part in PARTS for p in f[part]}
            self.assertEqual(len(assigned), 1774)
            self.assertFalse(tested.intersection(f['test']))
            tested.update(f['test'])
            for part in PARTS:
                strata = {(f['inventory'][p]['label'], f['inventory'][p]['magnification'])
                          for p in f[part]}
                self.assertEqual(len(strata), 4)
            for p, row in f['exclusions'].items():
                self.assertNotIn(p, assigned)
                assigned[p] = assigned[row['retained']]
            self.assertEqual(len(assigned), 1778)
            for pair in pairs:
                self.assertEqual(assigned[pair['file_a']], assigned[pair['file_b']], pair)
        self.assertEqual(tested, set(f['group_ids']))

    def test_reject_silent_group_or_split_change(self):
        f = json.loads(Path('cv_manifests_v1/alexandria/fold1.json').read_text())
        f['group_ids'][f['train'][0]] = 'artificial-singleton'
        with self.assertRaises(ValueError):
            validate(f)
