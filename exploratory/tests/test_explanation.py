import unittest
import numpy as np
from scipy.sparse import csr_matrix
from explain_shift import contribution_parts


class ExactScoreAccounting(unittest.TestCase):
    def test_added_removed_and_shared_features(self):
        xs = csr_matrix([[1., 2., 0.], [0., 1., 1.]])
        xt = csr_matrix([[0., 1., 3.], [0., 1., 1.]])
        w = np.array([-2., .5, 1.])
        got = contribution_parts(xs, xt, w)
        np.testing.assert_allclose(got['headline_only'], [3., 0.])
        np.testing.assert_allclose(got['slug_only_removed'], [2., 0.])
        np.testing.assert_allclose(got['shared_reweighted'], [-.5, 0.])
        np.testing.assert_allclose(sum(got.values()), (xt-xs)@w)

    def test_all_features_shared_can_still_change_score(self):
        xs = csr_matrix([[.6, .8]])
        xt = csr_matrix([[.8, .6]])
        w = np.array([1., -1.])
        got = contribution_parts(xs, xt, w)
        np.testing.assert_allclose(got['headline_only'], [0.])
        np.testing.assert_allclose(got['slug_only_removed'], [0.])
        np.testing.assert_allclose(got['shared_reweighted'], [.4])


if __name__ == '__main__':
    unittest.main()
