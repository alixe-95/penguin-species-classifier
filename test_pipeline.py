import unittest
from statistics import mean, pstdev

from pipeline.loading import load
from pipeline.cleaning import prepare
from pipeline.splitting import split
from pipeline.encoding import encode
from pipeline.scaling import training_scaler, transform
from pipeline.training import fit_models
from pipeline.evaluation import evaluate


class PipelineTests(unittest.TestCase):
    def setUp(self):
        records = load()
        self.rows = prepare(records)
        self.train, self.test = split(self.rows)
        self.scaler = training_scaler(self.train)
        self.scaled = transform(encode(self.train), self.scaler)

    def test_categories(self):
        self.assertEqual(len(self.rows), 342)
        unknown = [x for x, _ in encode(self.rows) if x[-1]]
        self.assertEqual(len(unknown), 9)
        self.assertEqual(unknown[0][-6:], (0, 0, 1, 0, 0, 1))

    def test_split(self):
        self.assertEqual((len(self.train), len(self.test)), (275, 67))
        self.assertTrue(set(self.train).isdisjoint(self.test))
        self.assertEqual(split(self.rows), (self.train, self.test))

    def test_scaling(self):
        for column in zip(*(x[:4] for x, _ in self.scaled)):
            self.assertAlmostEqual(mean(column), 0)
            self.assertAlmostEqual(pstdev(column), 1)
        self.assertEqual(transform([((7,), "a")], [(3, 2)]), [((2,), "a")])

    def test_scores(self):
        test = transform(encode(self.test), self.scaler)
        models = fit_models(self.scaled)
        for name, count in {"baseline": 30, "centroid": 63, "knn": 67}.items():
            self.assertEqual(evaluate(models[name], test)["accuracy"], count / 67)
