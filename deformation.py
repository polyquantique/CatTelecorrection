import numpy as np

from utils import Fock_cutoff_calc, Pauli_eigenstates
from channel import channel_tensor_f1, channel_tensor_f1f2, apply_channel, syndromes
from performance import fidelity

"""
deformation correction functions
"""


def transmission(channel_f1f2, initial_state, failure_cases, N=10, seed=1):
    """
    transmission pipeline but with a re-used construct
    end if a selection matches any index supplied in 'failure_cases'

    Args:
        channel_f1f2 (array): the channel tensor to apply for each segment of the transmission
        initial_state (array): state at input
        failure_cases (list): indices corresponding to syndromes indicating failure (unrecoverable loss of state)
        N (int): number of segments
        seed (int): seed for selecting outcomes
    Return:
        state (array): output state
        selections (list): teleportation outcome selected at each segment
    """

    rng = np.random.default_rng(seed)

    count_to = np.shape(channel_f1f2)[0] - 1

    state = initial_state

    probability = 1

    selections = []

    pad = False

    index = [i for i in range((count_to + 1) ** 2)]
    for it in range(N):
        # generate set of possible transformed states
        # reshape to make selection via rng.choice() easier
        state_transforms = np.reshape(
            apply_channel(channel_f1f2, state), ((count_to + 1) ** 2, 2, 2)
        )

        # calculate the probability of each outcome by summing over the trace
        state_probabilities = state_transforms[:, 0, 0] + state_transforms[:, 1, 1]
        # take abs to deal with very small negatives from numerical error
        state_probabilities = np.abs(state_probabilities)
        # force sum to 1 or rng.choice() will complain
        state_probabilities /= np.sum(state_probabilities)

        # select from probabilities
        select = rng.choice(a=index, p=state_probabilities)

        state = state_transforms[select]

        # correct trace to 1 before continuing so probabilities don't get screwed up
        state /= state[0, 0] + state[1, 1]

        probability *= state_probabilities[select]

        # end transmission if a failure case is selected
        # mark with [-1]
        if select in failure_cases:
            pad = True
            selections += [-1]
            padding = N
            break

        selections += [select]

    if pad:
        # use -1 as marker of failure
        probability = -1
        selections += [-2] * padding

    return state, selections[:N]


def cumulative_deformation(trans_rs, selections):
    """
    Args:
        trans_rs (array): the flattened set of syndromes
        selections (list): a set of indices corresponding to elements of trans_rs
    Returns:
        deformation (array): the cumulative deformation
    """
    deformation = np.eye(2)
    for s in selections:
        try:
            D = trans_rs[s]
        except:
            print("!")
            break

        deformation = D @ deformation
        # normalise this so it doesn't shrink to nothing
        deformation /= np.sum(np.abs(deformation))

    return deformation


def correction(dm, D):
    """
    Args:
        dm (array): input state
        D (array): syndrome
    Returns
        dm_PC (array): state with Pauli correction applied
        dm_DC (array): state with deformation correction applied
    """
    X = np.array([[0, 1], [1, 0]])
    Z = np.array([[1, 0], [0, -1]])

    dm_PC = np.copy(dm)
    # check for X
    # based on syndromes being either diagonal or off-diagonal
    if D[0, 1] != 0:
        dm_PC = X @ dm_PC @ X

    # check for Z
    D_flat = np.sum(D, axis=0)

    try:
        with np.errstate(divide="raise", invalid="raise"):
            D_ratio = D_flat[0] / D_flat[1]
            Dr = np.linalg.inv(D)
    except:
        D_ratio = 1
        Dr = np.eye(2)

    # negative ratio indicates Z error
    if D_ratio < 0:
        dm_PC = Z @ dm_PC @ Z

    # apply deformation correction
    dm_DC = Dr @ dm @ Dr

    dm_DC /= dm_DC[0, 0] + dm_DC[1, 1]

    return dm_PC, dm_DC


def deformation_correction_scan(
    L, alpha_list, Gamma_list, N, total_transmissions, tolerance=15, initial_seed=0
):
    """
    simulate the channel with deformation corrected at end point according to the cumulative syndrome

    Args:
        L (int): code order
        alpha_list (list): amplitude values to scan
        Gamma_list (list): loss values to scan
        N (int): number of segments
        total_transmissions (int): total times to simulate channel
        tolerance (int): tolerance for cutoffs
        initial_seed (int): seed for selecting outcomes at each stage; increments with change in parameters
    Returns:
        selections (list): the selected indices in the flattened array of outcomes
        deformations (array): the cumulative deformation from each total transmission
        f_PC (array): output states with Pauli correction
        f_DC (array): output states with deformation correction
    """

    dm_list = Pauli_eigenstates()

    cutoffs = [Fock_cutoff_calc(alpha, tolerance) for alpha in alpha_list]

    shape_tuple = (len(alpha_list), len(Gamma_list), len(dm_list), total_transmissions)

    selections = np.zeros(shape_tuple + (N,), dtype=int)
    deformations = np.zeros(shape_tuple + (2, 2), dtype=np.complex128)
    f_PC = np.zeros(shape_tuple, dtype=np.complex128)
    f_DC = np.zeros(shape_tuple, dtype=np.complex128)

    seed = initial_seed

    f1 = channel_tensor_f1(L, max(cutoffs))

    for a, alpha in enumerate(alpha_list):
        for g, Gamma in enumerate(Gamma_list):

            count_to = cutoffs[a]

            gamma = 1 - (1 - Gamma) ** (1 / (N))

            f1f2 = channel_tensor_f1f2(f1[: count_to + 1, : count_to + 1], alpha, gamma, 1, True)

            trans = (
                syndromes(L, alpha, gamma, 1, count_to).round(10).reshape((count_to + 1) ** 2, 2, 2)
            )
            trans_nonzerocount = np.count_nonzero(trans, axis=(1, 2))
            failure_cases = np.where(trans_nonzerocount == 1)[0]

            for d, dm in enumerate(dm_list):
                for tr in range(total_transmissions):
                    index_tuple = (a, g, d, tr)

                    dms_out_, selections_ = transmission(f1f2, dm, failure_cases, N, seed)

                    deformations_ = cumulative_deformation(trans, selections_)

                    dms_out_PC_, dms_out_DC_ = correction(dms_out_, deformations_)

                    if -1 in selections_:
                        f_PC_ = 0
                        f_DC_ = 0

                    else:
                        f_PC_ = fidelity(dm, dms_out_PC_)
                        f_DC_ = fidelity(dm, dms_out_DC_)

                    selections[index_tuple] = selections_

                    deformations[index_tuple] = deformations_

                    f_PC[index_tuple] = f_PC_
                    f_DC[index_tuple] = f_DC_

                    seed += 1

    return selections, deformations, f_PC, f_DC


def deformation_correction_stats(selections, deformations, f_PC, f_DC):
    '''
    generates stats from the output of deformation_correction_scan
    
    Args:
        selections (list): the selected indices in the flattened array of outcomes
        deformations (array): the cumulative deformation from each total transmission
        f_PC (array): output states with Pauli correction
        f_DC (array): output states with deformation correction
    Returns:
        total_failure (array): total number of failure cases in selections
        fidelity_diff_mean_nofail (array): mean difference in fidelity from Pauli-corrected cases when excluding failures
        f_diff_opt (array): mean difference in fidelity from optimal Pauli-corrected cases when excluding failures
    '''
    
    total_transmissions = np.shape(selections)[3]
    N = np.shape(selections)[4]

    map_success = np.abs((np.count_nonzero(selections + 1, axis=4) - N).astype(bool) - 1)

    total_success_dm = np.sum(map_success, axis=3)
    total_failure_dm = np.abs(total_success_dm - total_transmissions)
    total_failure = np.sum(total_failure_dm, axis=2)
    
    #averages across success cases
    f_pc_avg = np.average(f_PC, axis=(1, 2, 3), weights=map_success).real
    f_dc_avg = np.average(f_DC, axis=(1, 2, 3), weights=map_success).real

    return total_failure[:, 0], f_pc_avg, f_dc_avg


"""
biased probability functions
"""


def unique_deformations(syndromes_nm, precision=10):
    """
    return unique deformations and their indices
    ignors X and Z errors
    
    Args:
        syndromes_nm (array): 2x2 syndrome for each (n,m)
        precision (int): what decimal place to compare syndromes up to
    Returns:
        unique_d (array): set of unique transformations from syndromes_nm
        unique_d_index (list): ragged list of indices matching unique_d in the flattened syndromes_nm
    """

    # can't ignore X because bit-flips will have the opposite effect when adapted
    # grouping them at the un-adapted stage would lead to confusion
    # therefore need to separate them even when their element ratio is identical to a diagonal transform

    count_to = np.shape(syndromes_nm)[0] - 1

    trans_flat = np.sum(np.abs(syndromes_nm).reshape((count_to + 1) ** 2, 2, 2), axis=1)

    tf_nonzero = np.count_nonzero(trans_flat, axis=1)

    d_ratio = []
    for i in range((count_to + 1) ** 2):
        if tf_nonzero[i] == 2:
            d_ratio += [trans_flat[i, 0] / trans_flat[i, 1]]
        elif tf_nonzero[i] == 1:
            # transmission failure
            d_ratio += [-1]
        elif tf_nonzero[i] == 0:
            # no syndrome, i.e., zero prob
            d_ratio += [0]

    if precision:
        d_ratio = np.round(d_ratio, precision)

    # create arrays of only the unique entries
    unique_d = np.unique(d_ratio)

    # now find indices of these unique elements
    unique_d_index = []
    for ud in unique_d:
        unique_d_index += [np.where(d_ratio == ud)[0]]

    return unique_d, unique_d_index


def total_transform_probabilities(probs_nm, indices):
    """
    determines the total probability associated with a set of indices

    Args:
        probs_nm (array): probabilities at each (n,m) for a given state and channel
        indices (list): a ragged list containing at each index a list of indices from the flattened probability map; each list of indices is counted together
    Returns:
        array: the total probability associated
    """

    count_to = np.shape(probs_nm)[0] - 1

    probs_flat = np.reshape(probs_nm, ((count_to + 1) ** 2))

    return np.array([sum([probs_flat[j] for j in i]) for i in indices])


def biased_probability(L, alpha, Gamma, biases, precision, tolerance):
    """
    calculate the probability of selecting the appropriate transformation with a given bias
    
    Args:
        L (int): code order
        alpha (float): amplitude
        Gamma (float): loss
        biases (list): list of biases to apply to ancilla
        precision (int): decimal precision up to which transformations are considered alike or not
        tolerance (int): tolerance for Fock cutoff
    Returns:
        probs_biased (list): probability of selecting desired syndrome for a given bias
    """
    dm_list = Pauli_eigenstates()

    count_to = Fock_cutoff_calc(alpha, tolerance)

    f1 = channel_tensor_f1(L, count_to)

    probs_biased = np.zeros((len(biases), len(dm_list)))

    for i, bias in enumerate(biases):

        f1f2 = channel_tensor_f1f2(f1, alpha, Gamma, bias, True)
        S = syndromes(L, alpha, Gamma, bias, count_to)

        # unique deformations and their indices
        unique_d, unique_d_index = unique_deformations(S, precision)

        # index of target syndromes in set of unique transformations
        target_loc = np.where(unique_d == np.round(bias, precision))[0]

        for j, dm in enumerate(dm_list):
            dm_out_b = apply_channel(f1f2, dm)
            probs_nm_b = np.trace(dm_out_b, axis1=2, axis2=3).real

            # probability of each unique transformation
            ttp = total_transform_probabilities(probs_nm_b, unique_d_index)

            target_prob = ttp[target_loc][0]

            probs_biased[i, j] = target_prob

    return probs_biased
