import numpy as np
import pytest

from regime_oracle.hmm import GaussianEmission, HiddenMarkovModel


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def three_state_model():
    """A persistent 3-state Gaussian HMM resembling daily equity returns in percent (calm / normal / turbulent)."""
    A = np.array([[0.98, 0.015, 0.005], [0.02, 0.96, 0.02], [0.01, 0.04, 0.95]])
    em = GaussianEmission(3, 1, "full", means=[[0.06], [0.0], [-0.25]], covars=[[[0.45]], [[1.2]], [[4.5]]])
    return HiddenMarkovModel(em, transmat=A, startprob=[0.6, 0.3, 0.1], order_by=None)


@pytest.fixture
def two_state_mv_model():
    A = np.array([[0.97, 0.03], [0.06, 0.94]])
    means = [[0.05, -0.02], [-0.2, 0.15]]
    covars = [[[0.6, -0.15], [-0.15, 0.5]], [[3.0, 0.9], [0.9, 2.0]]]
    em = GaussianEmission(2, 2, "full", means=means, covars=covars)
    return HiddenMarkovModel(em, transmat=A, startprob=[0.5, 0.5], order_by=None)
