import numpy as np
import numpy.typing as npt


class AveragePhotons:
    """Class to compute the average number of photons per mode.

    Args:
        input_state: shape (n_modes)
    """

    def __init__(
        self,
        input_state: npt.NDArray[np.int_],
    ) -> None:
        input_state = np.asarray(input_state)
        self.q_list = np.where(input_state > 0)[0]

    def calculate(self, unitary: npt.NDArray[np.float64 | np.complex128]) -> npt.NDArray[np.float64]:
        """Given a unitary tensor, computes the <ni>.

        Args:
            unitary: shape (n_modes, n_photons)

        Returns:
            means: shape (n_modes)
        """
        unitary = np.asarray(unitary)
        U_reindexed = unitary[:, self.q_list]
        U_reindexed_2 = np.abs(U_reindexed) ** 2

        return np.sum(U_reindexed_2, axis=1)


class StandardDeviationIndistPhotons:
    """Class to compute the standard deviation of the number of photons in each mode.

    Args:
            input_state: shape (n_modes)
    """

    def __init__(
        self,
        input_state: npt.NDArray[np.int_],
    ) -> None:
        input_state = np.asarray(input_state)
        self.q_list = np.where(input_state > 0)[0]

    def calculate(self, unitary: npt.NDArray[np.float64 | np.complex128]) -> npt.NDArray[np.float64]:
        """Given a unitary tensor, computes the <ni nj>.

        Args:
            unitary: shape (n_modes, n_photons)

        Returns:
            stadard deviation: shape (n_modes)
        """
        unitary = np.asarray(unitary)
        U_reindexed = unitary[:, self.q_list]  # shape (n_modes, n_photons)
        U_reindexed_2 = np.abs(U_reindexed) ** 2

        avg = np.sum(U_reindexed_2, axis=1)
        ur2 = np.sum(U_reindexed_2**2, axis=1)

        C = avg**2 - 2 * ur2 + avg

        return np.sqrt(C)


class StandardDeviationDistPhotons:
    """Class to compute the standard deviation of the number of distinguishable photons in each mode.

    Args:
        input_state: shape (n_modes)
    """

    def __init__(
        self,
        input_state: npt.NDArray[np.int_],
    ) -> None:
        input_state = np.asarray(input_state)
        self.q_list = np.where(input_state > 0)[0]

    def calculate(self, unitary: npt.NDArray[np.float64 | np.complex128]) -> npt.NDArray[np.float64]:
        """Given a unitary tensor, computes the <ni nj>.

        Args:
            unitary: shape (n_modes, n_photons)

        Returns:
            standard deviation: shape (n_modes)
        """
        unitary = np.asarray(unitary)
        U_reindexed = unitary[:, self.q_list]  # shape (n_modes, n_photons)
        U_reindexed_2 = np.abs(U_reindexed) ** 2

        avg = np.sum(U_reindexed_2, axis=1)
        ur2 = np.sum(U_reindexed_2**2, axis=1)

        C = avg - ur2

        return np.sqrt(C)


def standardize(
    x: npt.NDArray[np.int_],
    m: npt.NDArray[np.float64],
    s: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Standardize the input data.

    Args:
        x: input data
        m: mean
        s: standard deviation
    Returns:
        standardized data
    """
    x = np.asarray(x)
    m = np.asarray(m)
    s = np.asarray(s)
    return (x - m) / s


def center(
    x: npt.NDArray[np.int_],
    m: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Center the input data.

    Args:
        x: input data
        m: mean
    Returns:
        centered data
    """
    x = np.asarray(x)
    m = np.asarray(m)
    return x - m


def dist_gbs_analytic_photon_num_std_dev(
    input_state: npt.NDArray[np.float64], U: npt.NDArray[np.complex128 | np.float64]
) -> npt.NDArray[np.float64]:
    """Analyticaly calculates the variance of the photon numbers for each mode:  Var( N_x | U ).

    Args:
        input_state: array of squeezing parameters for each mode
        U: unitary matrix of the interferometer

    Returns:
        std_dev: standard deviations for each mode
    """
    sinhI2 = np.sinh(input_state) ** 2
    absU2 = np.abs(U) ** 2
    var = absU2 @ sinhI2 + absU2**2 @ sinhI2 + 2 * absU2**2 @ sinhI2**2
    std_dev = np.sqrt(var)

    return std_dev


def indist_gbs_analytic_photon_num_std_dev(input_state, U):
    """Analyticaly calculates the variance of the photon numbers for each mode:  Var( N_x | U ).

    Args:
        input_state: array of squeezing parameters for each mode
        U: unitary matrix of the interferometer

    Returns:
        std_dev: standard deviations for each mode
    """
    sinh2 = np.sinh(input_state) ** 2
    absU2 = np.abs(U) ** 2

    term_1 = absU2 @ sinh2

    term_2 = 0.5 * U**2 @ np.sinh(2 * input_state)

    var = 2 * term_1**2 + abs(term_2) ** 2 + term_1

    return np.sqrt(var)


def gbs_analytic_photon_num_mean(
    input_state: npt.NDArray[np.float64], U: npt.NDArray[np.complex128 | np.float64]
) -> npt.NDArray[np.float64]:
    """Analyticaly calculates the mean of the photon numbers for each mode:  E( N_x | U ).

    Args:
        input_state: array of squeezing parameters for each mode
        U: unitary matrix of the interferometer

    Returns:
        means: means for each mode
    """
    means = np.abs(U) ** 2 @ np.sinh(input_state) ** 2
    return means
