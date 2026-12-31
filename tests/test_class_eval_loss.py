"""Run the actual classification evaluator with synthetic CPU logits."""
import ast
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from sklearn.metrics import precision_recall_fscore_support

# Execute the exact evaluator definition, without bootstrapping the repository's
# unrelated CUDA and imbalanced-learn dependency pins.
SOURCE = Path(__file__).resolve().parents[1] / "utils.py"
TREE = ast.parse(SOURCE.read_text(encoding="utf-8"))
DEFINITION = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "class_eval")


def binary_gmean(truth, prediction, *, average, pos_label):
    assert average == "binary" and pos_label == 1
    positive = [p == 1 for y, p in zip(truth, prediction) if y == 1]
    negative = [p == 0 for y, p in zip(truth, prediction) if y == 0]
    return math.sqrt(sum(positive) / len(positive) * sum(negative) / len(negative))


NATIVE = {
    "torch": torch,
    "precision_recall_fscore_support": precision_recall_fscore_support,
    "geometric_mean_score": binary_gmean,
}
exec(compile(ast.Module([DEFINITION], type_ignores=[]), str(SOURCE), "exec"), NATIVE)


def bernoulli_loss(logits, targets):
    # -log P(observed class), evaluated without overflow.
    wrong = [-z * t for z, t in zip(logits, targets)]
    return math.fsum(max(x, 0) + math.log1p(math.exp(-abs(x))) for x in wrong) / len(wrong)


class CpuInput:
    def __init__(self, logits):
        self.logits = torch.tensor(logits, dtype=torch.float64)

    def to(self, device, *, non_blocking):
        assert device == "cuda"
        return self


class FixedEnsemble:
    def to_eval(self):
        pass

    def forward(self, data):
        return None, data.logits.clone()


class TestClassEvalLoss(unittest.TestCase):
    def evaluate(self, logits, targets):
        batch = (CpuInput(logits), torch.tensor(targets, dtype=torch.float64),
                 [str(i) for i in range(len(logits))])
        # Substitute CUDA transport only. BCE and hard-label metrics run through
        # the actual evaluator; G-mean uses the independent binary fixture above.
        with patch.object(torch.Tensor, "cuda", lambda tensor, **kw: tensor):
            return NATIVE["class_eval"](FixedEnsemble(), [batch])

    def test_finite_correct_and_incorrect_logits(self):
        logits = [2., -3., -1., 0.8]
        targets = [1., -1., 1., -1.]
        loss, precision, recall, gmean, f1 = self.evaluate(logits, targets)
        self.assertAlmostEqual(loss, bernoulli_loss(logits, targets), places=12)
        for value in (precision, recall, gmean, f1):
            self.assertAlmostEqual(value, 0.5, places=12)

    def test_confidence_changes_loss_not_hard_metrics(self):
        targets = [1., -1., 1., -1.]
        low_confidence = self.evaluate([.1, -.1, .1, -.1], targets)
        high_confidence = self.evaluate([4., -4., 4., -4.], targets)
        self.assertGreater(low_confidence[0], high_confidence[0])
        self.assertEqual(low_confidence[1:], high_confidence[1:])
        self.assertEqual(high_confidence[1:], (1., 1., 1., 1.))

    def test_extreme_logits_use_finite_unclamped_log_likelihood(self):
        logits = [1000., -1000., 1000., -1000.]
        targets = [1., -1., -1., 1.]
        loss = self.evaluate(logits, targets)[0]
        self.assertTrue(math.isfinite(loss))
        self.assertAlmostEqual(loss, 500., places=10)


if __name__ == "__main__":
    unittest.main()
