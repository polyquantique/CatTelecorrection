import numpy as np
import pytest

from utils import Fock_cutoff_calc
from channel import channel_tensor_f1, channel_tensor_f1f2, apply_channel


def psd2(rho, rtol=1e-05, atol=1e-08):
    if not np.allclose(rho, rho.T.conj(), rtol=rtol, atol=atol):
        return False
    if not np.all(np.linalg.eigvalsh(rho) >= -atol):
        return False
    return True


def transform_first_mode_of_PhiPlus(channel_f1f2):
    """
    applies supplied transformation to first mode of the Phi-plus Bell state

    Args:
        channel_f1 (array): transformation to apply via channel_tensor_f1f2()
    Returns:
        dm (4,4 array): density matrix of entangled state
    """

    rho_i_00 = [[1, 0], [0, 0]]
    rho_i_11 = [[0, 0], [0, 1]]
    rho_i_01 = [[0, 1], [0, 0]]
    rho_i_10 = [[0, 0], [1, 0]]

    rho_i = [rho_i_00, rho_i_11, rho_i_01, rho_i_10]

    rho_f = []
    for rho in rho_i:
        # transform the state and sum over all (n,m) (gives the average state)
        rho_f += [np.sum(apply_channel(channel_f1f2, rho), axis=(0, 1))]

    rho_entangled = np.zeros((2, 2, 2, 2), dtype=np.complex128)
    for i in range(len(rho_i)):
        # construct entangled state with loss channel applied to first mode
        rho_entangled += 0.5 * np.tensordot(rho_f[i], rho_i[i], axes=0)

    # using np.reshape() does not construct the tensor as it should
    dm = np.block([[rho_entangled[i, j] for j in range(2)] for i in range(2)])

    return dm


# In the list for state, you can use other states to test
@pytest.mark.parametrize("L", [1, 2])
@pytest.mark.parametrize("alpha", np.linspace(0.5, 5, 2))
@pytest.mark.parametrize("loss", np.linspace(0.0, 0.5, 2))
@pytest.mark.parametrize("bias", np.linspace(1, 2, 2))
@pytest.mark.parametrize("state", [np.array([[0.7, 0.2 + 0.3 * 1j], [0.2 - 0.3 * 1j, 0.3]])])
@pytest.mark.parametrize("tolerance", [25])
def test_trace_and_psd(L, alpha, loss, bias, state, tolerance):
    count_to = Fock_cutoff_calc(alpha, tolerance)
    channel_f1 = channel_tensor_f1(L, count_to)
    channel_f1f2 = channel_tensor_f1f2(channel_f1, alpha, loss, count_to, bias)
    states = apply_channel(channel_f1f2, state)
    sum_prob = np.trace(np.sum(states, axis=(0, 1)))
    print(sum_prob)
    assert np.allclose(sum_prob, 1)
    assert np.all(list(map(psd2, np.reshape(states, ((count_to + 1) ** 2, 2, 2)))))


@pytest.mark.parametrize("L", [1, 2])
@pytest.mark.parametrize("alpha", np.linspace(0.5, 5, 2))
@pytest.mark.parametrize("loss", np.linspace(0.0, 0.5, 2))
@pytest.mark.parametrize("bias", np.linspace(1, 2, 2))
@pytest.mark.parametrize("tolerance", [25])
def test_complete_positivity(L, alpha, loss, bias, tolerance):
    count_to = Fock_cutoff_calc(alpha, tolerance)
    print(count_to)
    channel_f1 = channel_tensor_f1(L, count_to)
    channel_f1f2 = channel_tensor_f1f2(channel_f1, alpha, loss, count_to, bias)
    dm = transform_first_mode_of_PhiPlus(channel_f1f2)
    assert psd2(dm)
