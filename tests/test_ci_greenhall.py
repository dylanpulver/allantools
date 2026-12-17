import numpy as np
import pytest

import allantools as at
from allantools import ci


@pytest.mark.parametrize("alpha", [-2, -3, -4])
def test_edf_greenhall_case22_matches_basic_sum(alpha):
    # case 2.2 (table 2 fit) must agree with the exact basic sum
    # (case 2.1b form) for overlapping Hadamard, J > J_max
    d, m, N = 3, 32, 32768
    edf = at.edf_greenhall(alpha=alpha, d=d, m=m, N=N,
                           overlapping=True, modified=False)
    S, L = m, 1 + m * d
    M = 1 + np.floor(S * (N - L) / m)
    J = min(M, (d + 1) * S)
    inf = float('inf')
    inv_edf = (ci.greenhall_BasicSum(J, M, S, inf, alpha, d) /
               (ci.greenhall_sz(0, inf, alpha, d) ** 2 * M))
    assert J > 100
    np.testing.assert_allclose(edf, 1.0 / inv_edf, rtol=1e-3)


def test_greenhall_table2_rejects_out_of_range_alpha():
    with pytest.raises(AssertionError):
        ci.greenhall_table2(3, 3)
