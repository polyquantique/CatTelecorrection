import numpy as np
from scipy.special import factorial as sp_factorial

from utils import recursive_poisson_list
from states import normalisation_constants


def channel_tensor_f1(L=1, count_to=40):
    """
    Args:
        L (int): order of the code
        count_to (int): maximum number of photons to count on a single mode
    Returns:
        (array): complex array to be used in cat_states_from_tensor() to calculate the transmitted state at each (n,m) pair of photon measurements
    """

    gamma_lookup = np.fromfunction(
        lambda j, k: np.exp(1j * j * np.pi / (L + 1)) + np.exp(1j * k * np.pi / (L + 1)),
        (2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )
    beta_lookup = np.fromfunction(
        lambda j, k: np.exp(1j * j * np.pi / (L + 1)) - np.exp(1j * k * np.pi / (L + 1)),
        (2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )

    # pre-calc powers
    gamma_lookup_n = np.fromfunction(
        lambda j, k, n: gamma_lookup[j, k] ** n,
        (2 * (L + 1), 2 * (L + 1), count_to + 1),
        dtype=int,
    )
    beta_lookup_n = np.fromfunction(
        lambda j, k, n: beta_lookup[j, k] ** n,
        (2 * (L + 1), 2 * (L + 1), count_to + 1),
        dtype=int,
    )

    pm_lookup = np.fromfunction(
        lambda J, K, JJ, KK, j, k, jj, kk: (-1) ** (j * J + k * K + jj * JJ + kk * KK),
        (2, 2, 2, 2, 2 * (L + 1), 2 * (L + 1), 2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )

    return np.einsum(
        "abcdefgh,efi,fej,ghi,hgj->ijabcdeg",
        pm_lookup,
        gamma_lookup_n,
        beta_lookup_n,
        gamma_lookup_n.conj(),
        beta_lookup_n.conj(),
    )


def channel_tensor_f1f2(channel_f1, alpha=2.5, Gamma=0, x=1, full_loss=True):
    """
    dependent on the output of channel_tensor_f1()

    Args:
        channel_f1 (array): output from channel_tensor_f1(); a general structure associated with the order of the code
        alpha (float): coherent state amplitude
        Gamma (float): magnitude of loss
        x (float): bias of ancilla
        full_loss (bool): whether to use the full or truncated loss model
    Returns:
        (array): the transmitted state associated with each photon-number measurement pair, (n,m), across the first two modes
    """
    # NRz = state_tensor.shape[6]//2
    L = channel_f1.shape[6] // 2 - 1

    count_to = np.shape(channel_f1)[0] - 1

    # normalisation constants for the logical codewords in the Rz basis
    norms = np.array(normalisation_constants(L, alpha))

    # damped amplitude due to loss
    alpha_damped = alpha * (1 - Gamma) ** 0.5

    # damped normalisation constants for the logical codewords in the Rz basis
    norms_damped = np.array(normalisation_constants(L, alpha_damped))

    # normalised factors for our ancilla
    xi = np.array([1, x]) / (1 + abs(x) ** 2) ** 0.5

    # these two cases depends on whether you want to use the complete loss operator (full_loss=True)
    # or only the terms up to the loss capacity of the code (full_loss=False)
    # for the latter case (which I will call the "truncated model" some components of loss are still calculated later
    # the impact of loss comes from the interference of terms depending on j and j' (jj)
    if full_loss:
        j_factors = np.exp(
            (Gamma)
            * abs(alpha) ** 2
            * np.exp(
                1j
                * np.fromfunction(lambda j, jj: j - jj, (2 * (L + 1), 2 * (L + 1)))
                * np.pi
                / (L + 1)
            )
        )
    else:
        j_factors_reduced = np.exp(
            1j * np.fromfunction(lambda j, jj: j - jj, (2 * (L + 1), 2 * (L + 1))) * np.pi / (L + 1)
        )
        # expand to necessary size
        j_factors = np.expand_dims(j_factors_reduced, (0, 1))

        # j_factors will be taken to the power of these values
        iL_powers_reduced = (
            L * np.fromfunction(lambda n, m: n + m, (count_to + 1, count_to + 1))
        ) % (L + 1) + 0 * 1j
        # expand to necessary size
        iL_powers = np.expand_dims(iL_powers_reduced, (2, 3))

        ji_factors = j_factors**iL_powers

    # factors depending only on indices (J,K,JJ,KK)
    JK_factors = np.fromfunction(
        lambda J, K, JJ, KK: xi[K]
        * np.conj(xi[KK])
        * 1
        / (norms[J] * norms_damped[K] * norms[JJ] * norms_damped[KK]) ** 0.5,
        (2, 2, 2, 2),
        dtype=int,
    )

    # lookup tables of Poisson values for ((1 - Gamma)*abs(alpha)**2/2)**(n+m)/(factorial(n)*factorial(m))
    Poisson_lookup_n = recursive_poisson_list((1 - Gamma) * abs(alpha) ** 2 / 2, count_to)

    Poisson_lookup = np.fromfunction(
        lambda n, m: Poisson_lookup_n[n] * Poisson_lookup_n[m],
        (count_to + 1, count_to + 1),
        dtype=int,
    )

    if not full_loss:
        nm_factors = np.fromfunction(
            lambda n, m:
            # SciPy factorial is used because we're dealing mostly with small numbers (<=(L+1))
            (Gamma * abs(alpha) ** 2) ** ((L * (n + m)) % (L + 1))
            / sp_factorial((L * (n + m)) % (L + 1)),
            (count_to + 1, count_to + 1),
            dtype=int,
        )

    scalar_factors = np.exp(-Gamma * abs(alpha) ** 2) * np.exp(-2 * (1 - Gamma) * abs(alpha) ** 2)

    if full_loss:
        construct = np.einsum(
            "abcdefgh,gh,cdef,ab->abcdef", channel_f1, j_factors, JK_factors, Poisson_lookup
        )
    else:
        construct = np.einsum(
            "abcdefgh,abgh,cdef,ab,ab->abcdef",
            channel_f1,
            ji_factors,
            JK_factors,
            Poisson_lookup,
            nm_factors,
        )

    return scalar_factors * construct


def apply_channel(channel_f1f2, input_state):
    """
    apply the transformations given by channel_f1f2 to the specified input state, a 2x2 density matrix in logical basis
    
    Args:
        channel_f1f2 (array): output of channel_tensor_f1f2(), representing a channel of loss and teleportation for a set of parameters
        input_state (array): 2x2 density matrix in logical basis to apply the channel to
    Returns:
        (array): set of 2x2 matrices representing final logical states for each (n,m)
    """
    return np.einsum("abcdef,ce->abdf", channel_f1f2, input_state)


def syndromes(L=1, alpha=2.5, Gamma=0, x=1, count_to=31):
    """
    generates the transformations associated with each total photon measurment up to a limit ('count_to')
    makes proper considerations for loss

    Args:
        L (int): code order
        count_to (int): maximum number of photons to count
        x (float): adaptive factor in ancilla on second term of Bell state (could be complex but...probably don't need that)
        alpha (float): coherent state amplitude (REAL by assumption)
        Gamma (float): loss amount; used to scale ancilla's first mode
    Returns:
        transforms (array): an array of shape (count_to+1,count_to+1,2,2);
                            each 2x2 sub-matrix corresponds is the syndrome of the state for a given (n,m)
    """

    # sequence of loss orders
    max_index = np.array([i for i in range(L + 1)])

    # normalisation constants for the logical codewords
    N0, N1 = normalisation_constants(L, alpha)

    # damped amplitude due to loss
    alpha_damped = alpha * (1 - Gamma) ** 0.5

    # damped normalisation constants
    N0d, N1d = normalisation_constants(L, alpha_damped)

    # a lookup table of Poisson values for ((1 - Gamma)*abs(alpha)**2/2)**(n+m)/(factorial(n)*factorial(m))
    Poisson_lookup_n = recursive_poisson_list((1 - Gamma) * abs(alpha) ** 2 / 2, count_to)

    Poisson_lookup = np.fromfunction(
        lambda n, m: Poisson_lookup_n[n] * Poisson_lookup_n[m],
        (count_to + 1, count_to + 1),
        dtype=int,
    )

    # a lookup table for gamma and beta values
    gamma_lookup = np.fromfunction(
        lambda j, k: np.exp(1j * j * np.pi / (L + 1)) + np.exp(1j * k * np.pi / (L + 1)),
        (2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )
    beta_lookup = np.fromfunction(
        lambda j, k: np.exp(1j * j * np.pi / (L + 1)) - np.exp(1j * k * np.pi / (L + 1)),
        (2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )

    transforms = np.fromfunction(
        lambda n, m, j, k: ((Gamma) ** 0.5 * alpha * np.exp(1j * j * np.pi / (L + 1)))
        ** (max_index[((L * (n + m)) % (L + 1)).astype(int)])
        * 1
        / (sp_factorial(max_index[((L * (n + m)) % (L + 1)).astype(int)])) ** 0.5
        * np.exp((Gamma - 2) * abs(alpha) ** 2 / 2)
        * Poisson_lookup[n, m] ** 0.5
        * gamma_lookup[j, k] ** n
        * beta_lookup[k, j] ** m,
        (count_to + 1, count_to + 1, 2 * (L + 1), 2 * (L + 1)),
        dtype=int,
    )

    transforms = np.expand_dims(transforms, (4, 5))

    ancilla_factors = np.fromfunction(
        lambda j, k, K, J: x**K * (-1) ** (j * J + k * K),
        (2 * (L + 1), 2 * (L + 1), 2, 2),
        dtype=int,
    )

    ancilla_factors = np.expand_dims(ancilla_factors, (0, 1))

    transforms = np.sum(ancilla_factors * transforms, axis=(2, 3))

    transforms /= (1 + abs(x) ** 2) ** 0.5 * np.array(
        ([[N0 * N0d, N1 * N0d], [N0 * N1d, N1 * N1d]])
    ) ** 0.5

    return transforms
