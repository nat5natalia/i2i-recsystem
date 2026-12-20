"""Минимальные проверки на искусственном логе без файлов соревнования."""

import unittest

import numpy as np

from recsys.data import DAY, FAVORITE, HISTORY, MESSAGE, VIEW
from recsys.recommender import Recommender, view_transitions
from recsys.validation import evaluate, validation_queries
from solve import recommend


class SolutionTest(unittest.TestCase):
    def test_view_transitions(self):
        # Строки хранятся по объявлениям. Смотрим направление во времени,
        # игнорируем избранное, переходы между людьми и слишком длинные паузы.
        log = np.array([
            (0, 0, -1801, VIEW), (0, 1, -3, FAVORITE), (0, 2, -3601, VIEW),
            (1, 0, -2000, VIEW), (1, 1, -1, VIEW),
            (2, 0, -1, VIEW), (2, 1, -1, VIEW),
            (3, 0, -2, VIEW), (3, 2, -5, VIEW), (3, 2, -4, VIEW),
        ], dtype=HISTORY)
        matrix = view_transitions(log, 3)
        self.assertEqual(matrix.nnz, 1)
        self.assertEqual(matrix[2, 0], 2)
        model = Recommender(log, np.ones(3), 0)
        row, col, x, names = model.features(np.array([0, 1]), np.array([2, 0]))
        expected = np.where((row == 0) & (col == 0), 2, 0)
        np.testing.assert_array_equal(x[:, names.index("next_views")], expected)

    def test_validation_window(self):
        log = np.array([
            (0, 0, -DAY // 4, VIEW),
            (0, 1, -3, VIEW),
            (0, 2, -1, FAVORITE),
            (0, 3, -15, MESSAGE),
            (0, 3, 5, MESSAGE),  # уже писал
            (0, 1, 10, MESSAGE),  # опорное
            (0, 2, 0, MESSAGE),
            (0, 2, 1, MESSAGE),  # повтор не увеличивает число целей
            (0, 4, DAY, MESSAGE),  # за правой границей
            (1, 2, -DAY // 4 - 1, VIEW),
            (1, 1, 0, MESSAGE),
        ], dtype=HISTORY)
        users, anchors, targets, counts = validation_queries(log, 5, 0)
        self.assertEqual((users.tolist(), anchors.tolist()), ([0], [1]))
        self.assertEqual((targets.tolist(), counts.tolist()), ([2], [1]))

    def test_missing_targets(self):
        # Один из двух релевантных товаров на втором месте. Для второго запроса нет попаданий.
        ndcg, recall = evaluate(np.array([0, 1, 0]), np.array([3, 2, 1]),
                                np.array([0, 0, 1]), np.array([2, 1]))
        self.assertAlmostEqual(ndcg, 0.5 / (np.log2(3) + 1))
        self.assertAlmostEqual(recall, 0.25)

    def test_features_reject_events_at_or_after_cutoff(self):
        for time in (-10, -9):
            with self.subTest(time=time), self.assertRaises(ValueError):
                log = np.array([(0, 0, -11, VIEW), (0, 1, time, MESSAGE)], dtype=HISTORY)
                Recommender(log, np.ones(2), cutoff=-10)

    def test_filters(self):
        log = np.array([(0, 0, -1, VIEW), (0, 1, -2, MESSAGE), (0, 2, -3, VIEW),
                        (1, 0, -20, VIEW), (1, 1, -4, FAVORITE)], dtype=HISTORY)
        model = Recommender(log, np.array([1, 1, 2, 1]), 0)
        buyers, anchors = np.array([0, 1]), np.array([0, 0])
        row, col, x, _ = model.features(buyers, anchors)
        self.assertCountEqual(col[row == 0], [2, 3])
        self.assertCountEqual(col[row == 1], [1, 2, 3])
        self.assertTrue(np.isfinite(x).all())

    def test_no_alternatives(self):
        model = Recommender(np.array([(0, 0, -1, VIEW)], dtype=HISTORY), np.array([1]), 0)
        self.assertEqual(recommend(model, None, np.array([42]), np.array([0]), np.array([0])), [""])

    def test_candidate_limit_after_filtering(self):
        log = np.array([(0, 0, -2, VIEW)] + [(0, i, -1, MESSAGE) for i in range(15)], dtype=HISTORY)
        model = Recommender(log, np.ones(120), 0)
        users = anchors = np.array([0])
        _, col, _ = model.candidates(users, anchors)
        self.assertEqual(len(set(col)), 100)
        self.assertTrue((col >= 15).all())

    def test_other_buyers_future_message_does_not_change_features(self):
        # У второго покупателя много исключений. Его будущий контакт меняет
        # состав валидационной группы, но не выдачу для первого покупателя.
        past = [(0, 0, -1, VIEW), (0, 110, -2, VIEW), (1, 0, -1, VIEW)]
        past += [(1, i, -3, MESSAGE) for i in range(1, 16)]
        past += [(2, i, -2, VIEW) for i in range(16, 130) if i != 110]
        model = Recommender(np.array(past, dtype=HISTORY), np.ones(130), 0)

        def first_buyer(future):
            log = np.array(past + future, dtype=HISTORY)
            users, anchors, _, _ = validation_queries(log, 130, 0)
            row, col, x, _ = model.features(users, anchors)
            return col[row == 0], x[row == 0]

        alone = first_buyer([(0, 110, 1, MESSAGE)])
        together = first_buyer([(0, 110, 1, MESSAGE), (1, 16, 1, MESSAGE)])
        np.testing.assert_array_equal(alone[0], together[0])
        np.testing.assert_array_equal(alone[1], together[1])

    def test_rank_cutoffs(self):
        labels = np.zeros(101, dtype=int)
        labels[[9, 10, 99, 100]] = 1
        ndcg, recall = evaluate(labels, -np.arange(101), np.zeros(101, dtype=int), np.array([4]))
        self.assertAlmostEqual(ndcg, (1 / np.log2(11)) / sum(1 / np.log2(np.arange(2, 6))))
        self.assertAlmostEqual(recall, 0.75)


if __name__ == "__main__":
    unittest.main()
