import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
import utility as U


class UtilityParsing(unittest.TestCase):
    def test_yes_no(self):
        self.assertEqual(U.parse_yes_no('Yes.'), 'yes')
        self.assertEqual(U.parse_yes_no('No, there is not'), 'no')
        self.assertIsNone(U.parse_yes_no('Maybe'))
        self.assertIsNone(U.parse_yes_no('Nobody knows'))

    def test_letter(self):
        self.assertEqual(U.parse_letter('B', 3), 'B')
        self.assertEqual(U.parse_letter('(C) blue', 3), 'C')
        self.assertEqual(U.parse_letter('A.', 2), 'A')
        self.assertEqual(U.parse_letter('The answer is B', 3), 'B')
        self.assertIsNone(U.parse_letter('D', 3))
        self.assertIsNone(U.parse_letter('Apple', 3))

    def test_summary(self):
        rows = [{'benchmark': 'pope', 'prediction': p, 'target': t, 'n_choices': 2}
                for p, t in (('yes', 'yes'), ('yes', 'no'), ('no', 'no'), ('hmm', 'yes'))]
        s = U.summarize(rows)
        self.assertAlmostEqual(s['accuracy'], 0.5)
        self.assertAlmostEqual(s['invalid'], 0.25)
        self.assertAlmostEqual(s['yes_rate'], 0.5)
        self.assertAlmostEqual(s['f1'], 2 / 4)

    def test_pope_sample_is_balanced_and_deterministic(self):
        items = [{'i': i, 'category': c, 'answer': a} for i, (c, a) in
                 enumerate((c, a) for c in ('random', 'popular', 'adversarial') for a in ('yes', 'no') for _ in range(80))]
        a, b = U.sample_pope(items), U.sample_pope(items)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 300)
        self.assertEqual(sum(x['answer'] == 'yes' for x in a), 150)

    def test_scienceqa_prompt(self):
        p = U.scienceqa_prompt('Which is a mammal?', ['cat', 'fish'], 'Look closely.')
        self.assertIn('A. cat', p)
        self.assertIn('B. fish', p)
        self.assertTrue(p.startswith('Context: Look closely.'))


class Week9Stats(unittest.TestCase):
    def test_boot_p_and_ci(self):
        import analyze_week9 as A9
        m, lo, hi, p = A9.boot([0.1] * 20)
        self.assertAlmostEqual(m, 0.1)
        self.assertLessEqual(p, 1e-4 + 1e-12)
        m, lo, hi, p = A9.boot([-1, 1] * 10)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        self.assertGreater(p, 0.5)


if __name__ == '__main__':
    unittest.main()
