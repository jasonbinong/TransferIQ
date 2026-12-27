import csv
import unittest
from pathlib import Path
from statistics import mean

class Benchmark(unittest.TestCase):
    def test_aligned_errors(self):
        def read(name):
            with Path(__file__).with_name(name).open(encoding='utf-8-sig') as f:
                return list(csv.reader(f))
        scores = read('neural.csv')
        self.assertEqual([r[:-1] for r in scores], read('accuracy.csv'))
        self.assertEqual(scores[0][-1], 'PyTorch')
        self.assertEqual(len(scores), 666)
        for year, count, mae in [(2022,104,8.138),(2023,94,11.680),(2024,223,8.465),(2025,244,8.600),(None,665,8.918)]:
            rows = [r for r in scores[1:] if not year or f' / {year} / ' in r[0]]
            self.assertEqual(len(rows), count)
            self.assertTrue(all(float(r[-1]) > 0 for r in rows))
            self.assertAlmostEqual(mean(abs(float(r[-1])-float(r[1])) for r in rows), mae, places=3)

if __name__ == '__main__':
    unittest.main()
