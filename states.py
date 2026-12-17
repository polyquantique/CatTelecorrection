import numpy as np
from scipy.special import factorial as sp_factorial

from utils import recursive_poisson_sqrt_list


def normalisation_constants(L, alpha):
    """
    normalisation constants of the Rz cat Pauli Z eigenstates for order L and amplitude alpha
    calculated from coherent state overlaps

    Args:
        L (int): code order
        alpha (float): coherent state amplitude
    Returns:
        (tuple): (N0, N1), the normalisation constants
    """
    arg = [1j * j * np.pi / (L + 1) for j in range(2 * (L + 1))]
    signs = np.array([1, -1] * (L + 1))

    overlaps = np.exp(abs(alpha) ** 2 * (np.exp(arg) - 1))

    N0 = (2 * (L + 1)) * np.sum(overlaps)
    N1 = (2 * (L + 1)) * np.sum(signs * overlaps)
    # slight numerical error from python leads to non-cancellation between imaginary parts
    return N0.real, N1.real


def coherent_state(m, L=1, alpha=2.5, cutoff=100):
    """
    generates a rotated coherent state in Fock space for use in constructing cat states

    Args:
        m (int): part of numerator in state phase
        L (int): order of cat code; denominator of state phase
        alpha (float): coherent state amplitude
        cutoff (int): highest photon number to define state to
    Returns:
        (array): coherent state amplitudes in Fock space
    """
    # uses a recursive Poisson calc to deal with high cutoff values
    # useful to precalc and store values from this function because the recursive Poisson calc is slow
    return np.exp(-abs(alpha) ** 2 / 2) * np.array(
        recursive_poisson_sqrt_list((np.exp(1j * np.pi * m / (L + 1)) * alpha), cutoff)
    )


def cat_pure(q, L, alpha, cutoff):
    """
    generates the Fock space representation of a pure, lossless, Rz cat state

    Args:
        q (tuple): the two qubit coefficients
        L (int): order of cat code; denominator of state phase
        alpha (float): coherent state amplitude
        cutoff (int): highest photon number to define state to
    Returns:
        (array): pure cat qubit in Fock space
    """
    coherent_states = np.exp(-abs(alpha) ** 2 / 2) * np.array(
        [
            recursive_poisson_sqrt_list(np.exp(1j * np.pi * m / (L + 1)) * alpha, cutoff)
            for m in range(2 * (L + 1))
        ]
    )
    logical_one_signs = np.expand_dims([(-1) ** (m % 2) for m in range(2 * (L + 1))], axis=1)

    cat0 = np.sum(coherent_states, axis=0)
    cat0 /= np.linalg.norm(cat0)
    cat1 = np.sum(logical_one_signs * coherent_states, axis=0)
    cat1 /= np.linalg.norm(cat1)

    qnorm = (abs(q[0]) ** 2 + abs(q[1]) ** 2) ** 0.5

    return (q[0] * cat0 + q[1] * cat1) / qnorm


def cat_lossy(density_matrix, L=1, alpha=2.5, Gamma=0, cutoff=100):
    """
    density matrix of Rz cat state with loss applied

    Args:
        density_matrix (array): 2x2 density matrix in the Rz cat code basis
        L (int): order of cat code
        alpha (float): coherent state amplitude
        Gamma (float): magnitude of energy loss
        cutoff (int): highest photon number to define state to
    Returns:
        (array): density matrix of lossy Rz cat state in Fock space

    """
    # normalisation constants for the logical codewords in the Rz basis
    norms = normalisation_constants(L, alpha)

    # amplitude after loss
    alpha_damped = alpha * (1 - Gamma) ** (1 / 2)

    # coherent states in Fock space with reduced amplitude
    coherent_state_precalc = np.array(
        [coherent_state(j, L, alpha_damped, cutoff) for j in range(2 * (L + 1))]
    )

    # the lossy Rz cat calculation
    cat_lossy = [
        [
            [
                [
                    density_matrix[J, JJ] *
                    # cat prefactors
                    (-1) ** (j * J + jj * JJ) * (1 / (norms[J] * norms[JJ]) ** 0.5) *
                    # loss terms
                    np.exp(Gamma * abs(alpha) ** 2 * np.exp(1j * (j - jj) * np.pi / (L + 1)))
                    * np.exp(-Gamma * abs(alpha) ** 2)
                    *
                    # coherent states at damped amplitude in Fock space
                    np.outer(
                        coherent_state_precalc[j], np.transpose(np.conj(coherent_state_precalc[jj]))
                    )
                    for J in range(2)
                ]
                for JJ in range(2)
            ]
            for j in range(2 * (L + 1))
        ]
        for jj in range(2 * (L + 1))
    ]

    # summing over indices for J, JJ, j, jj, leaving cat in Fock space density matrix
    return np.sum(np.array(cat_lossy), axis=(0, 1, 2, 3))


def cat_lossy_discrete(density_matrix, L=1, l_max=0, alpha=2.5, Gamma=0, cutoff=100):
    """
    density matrices of Rz cat state with each order of the loss channel applied up to l_max

    Args:
        density_matrix (array): 2x2 density matrix in the Rz cat code basis
        L (int): order of cat code
        l_max (int): maximum order of loss channel
        alpha (float): coherent state amplitude
        Gamma (float): magnitude of energy loss
        cutoff (int): highest photon number to define state to
    Returns:
        (array): density matrix of lossy Rz cat state in Fock space for each order of loss

    """
    # normalisation constants for the logical codewords in the Rz basis
    norms = normalisation_constants(L, alpha)

    # amplitude after loss
    alpha_damped = alpha * (1 - Gamma) ** (1 / 2)

    # coherent states in Fock space with reduced amplitude
    coherent_state_precalc = np.array(
        [coherent_state(j, L, alpha_damped, cutoff) for j in range(2 * (L + 1))]
    )

    # l = np.arange(0, l_max, 1)

    # the lossy Rz cat calculation
    cat_lossy = [
        [
            [
                [
                    [
                        density_matrix[J, JJ] *
                        # cat prefactors
                        (-1) ** (j * J + jj * JJ) * (1 / (norms[J] * norms[JJ]) ** 0.5) *
                        # loss terms
                        np.exp(-Gamma * abs(alpha) ** 2)
                        * Gamma**l
                        * abs(alpha) ** (2 * l)
                        * np.exp(1j * l * (j - jj) * np.pi / (L + 1))
                        / sp_factorial(l)
                        *
                        # coherent states at damped amplitude in Fock space
                        np.outer(
                            coherent_state_precalc[j],
                            np.transpose(np.conj(coherent_state_precalc[jj])),
                        )
                        for J in range(2)
                    ]
                    for JJ in range(2)
                ]
                for j in range(2 * (L + 1))
            ]
            for jj in range(2 * (L + 1))
        ]
        for l in range(l_max + 1)
    ]

    # summing over indices for J, JJ, j, jj, leaving cat in Fock space density matrix
    return np.sum(np.array(cat_lossy), axis=(1, 2, 3, 4))

"""
functions for R_X basis
"""

def Rx_norm(L, alpha):
    '''
    calculates the codeword normalisation in the Rx cat basis
    uses coherent state overlap from Gerry & Knight, eqn. (3.61)
    
    Args:
        NRx (int): code order
        alpha (float): coherent state amplitude
    Returns:
        (float): codeword norm, N = <0|0>
    '''
    
    norm = np.fromfunction(lambda j,k:
                           np.exp(abs(alpha)**2 *
                                  (np.exp(1j*np.pi*2*(k - j)/(L+1)) - 1)),
                           (L+1,L+1))
    
    return np.sum(norm, axis=(0,1))

def Rx_codeword_overlap(L, alpha, norm=1):
    '''
    calculates the codeword overlap in the Rx cat basis
    uses coherent state overlap from Gerry & Knight, eqn. (3.61)
    
    Args:
        NRx (int): code order
        alpha (float): coherent state amplitude
    Returns:
        (float): codeword overlap, Q = <1|0>
    '''
    
    overlap = np.fromfunction(lambda m,mm:
                              np.exp(abs(alpha)**2 *
                                     (np.exp(1j*np.pi*(2*m - 2*mm + 1)/(L+1)) - 1)),
                              (L+1,L+1))
    
    return np.sum(overlap, axis=(0,1))/norm