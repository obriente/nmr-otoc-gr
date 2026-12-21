# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import Optional
import itertools
import numpy as np
import scipy
from openfermion import QubitOperator, get_sparse_operator


I = np.array([[1, 0], [0, 1]])
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])


def get_pauli_tensor(pauli_op: np.ndarray, index: int, num_qubits: int) -> np.ndarray:
    """Creates the tensor product operator for a Pauli matrix acting on a specific qubit.

    Args:
        pauli_op: The 2x2 Pauli matrix (e.g., X, Y, Z).
        index: The index of the qubit the operator acts on.
        num_qubits: The total number of qubits in the system.

    Returns:
        A (2**num_qubits, 2**num_qubits) numpy array representing the operator.
    """
    if index < 0 or index >= num_qubits:
        raise ValueError(f"Index {index} out of bounds for {num_qubits} qubits.")

    op_list = [I] * num_qubits
    op_list[index] = pauli_op

    tensor_op = op_list[0]
    for i in range(1, num_qubits):
        tensor_op = np.kron(tensor_op, op_list[i])
    return tensor_op


def split_into_number_conserving_sectors(mat):
    num_qubits = int(np.log2(mat.shape[0]))
    assert 2**num_qubits == mat.shape[0]
    split_indices = [
        np.array([index for index in range(2**num_qubits) if int.bit_count(index) == n])
        for n in range(num_qubits + 1)
    ]
    split_mats = [mat[np.ix_(indices, indices)] for indices in split_indices]
    return split_mats


def construct_dq_hamiltonian_of(
    hom: np.ndarray,
    het: np.ndarray,
    z_vector: Optional[np.ndarray] = None,
    xyyx_flag: Optional[bool] = False,
):
    """Constructs the Hamiltonian matrix using OpenFermion."""
    num_qubits = hom.shape[0]
    assert het.shape == (num_qubits, num_qubits)
    H = QubitOperator()
    for i in range(num_qubits):
        if z_vector is not None:
            H += z_vector[i] * QubitOperator(f"Z{i}")
        for j in range(i + 1, num_qubits):
            if xyyx_flag is True:
                H += hom[i, j] * (
                    QubitOperator(f"X{i} Y{j}") + QubitOperator(f"Y{i} X{j}")
                )
            else:
                H += hom[i, j] * (
                    QubitOperator(f"Y{i} Y{j}") - QubitOperator(f"X{i} X{j}")
                )
            H += het[i, j] * QubitOperator(f"Z{i} Z{j}")
    return H

def construct_dq_hamiltonian_matrix(
    hom: np.ndarray,
    het: np.ndarray,
    z_vector: Optional[np.ndarray] = None,
    xyyx_flag: Optional[bool] = False,
):
    num_qubits = hom.shape[0]
    H = construct_dq_hamiltonian_of(
        hom=hom, het=het, z_vector=z_vector, xyyx_flag=xyyx_flag
    )
    H_mat = get_sparse_operator(H, n_qubits=num_qubits).todense()
    return H_mat


def construct_nmr_hamiltonian_of(
    hom: np.ndarray,
    het: np.ndarray,
    z_vector: Optional[np.ndarray] = None,
    J_hom: Optional[np.ndarray] = None,
    J_het: Optional[np.ndarray] = None,
):
    """Constructs the Hamiltonian matrix using OpenFermion."""
    num_qubits = hom.shape[0]
    assert het.shape == (num_qubits, num_qubits)
    H = QubitOperator()
    for i in range(num_qubits):
        if z_vector is not None:
            H += z_vector[i] * QubitOperator(f"Z{i}")
        for j in range(i + 1, num_qubits):
            H += hom[i, j] * (
                2 * QubitOperator(f"Z{i} Z{j}")
                - QubitOperator(f"X{i} X{j}")
                - QubitOperator(f"Y{i} Y{j}")
            )
            H += 2 * het[i, j] * QubitOperator(f"Z{i} Z{j}")
            if J_hom is not None:
                H += J_hom[i, j] * (
                    QubitOperator(f"Z{i} Z{j}")
                    + QubitOperator(f"X{i} X{j}")
                    + QubitOperator(f"Y{i} Y{j}")
                )
            if J_het is not None:
                H += J_het[i, j] * QubitOperator(f"Z{i} Z{j}")
    return H


def construct_nmr_hamiltonian_matrix(
    hom: np.ndarray,
    het: np.ndarray,
    z_vector: Optional[np.ndarray] = None,
    J_hom: Optional[np.ndarray] = None,
    J_het: Optional[np.ndarray] = None,
):
    """Constructs the Hamiltonian matrix using OpenFermion."""
    H = construct_nmr_hamiltonian_of(
        hom=hom,
        het=het,
        z_vector=z_vector,
        J_hom=J_hom,
        J_het=J_het
    )
    num_qubits = hom.shape[0]
    H_mat = get_sparse_operator(H, n_qubits=num_qubits).todense()
    return H_mat


def calculate_true_unitary(H_mat: np.ndarray, time: float):
    """Calculates the true unitary evolution."""
    U_true = scipy.linalg.expm(-1j * time * H_mat)
    return U_true


def calculate_infidelity(U_true: np.ndarray, U_trotter: np.ndarray, num_qubits: int):
    """Calculates the infidelity between the true and Trotter unitaries."""
    infidelity = 1 - (abs(np.trace(U_true.conj().T @ U_trotter)) / (2**num_qubits)) ** 2
    return infidelity


def calculate_expectation_value_error(
    U_true: np.ndarray,
    U_trotter: np.ndarray,
    initial_state: np.ndarray,
    operator: np.ndarray,
):
    """Calculates the error in the expectation value of an operator
       between a true unitary and a Trotterized unitary.

    Args:
        U_true: The true unitary matrix.
        U_trotter: The Trotterized unitary matrix.
        initial_state: The initial state vector.
        operator: The operator matrix.

    Returns:
        float: The absolute difference between the expectation values.
    """

    # Ensure the initial state is a column vector
    if initial_state.ndim == 1:
        initial_state = initial_state.reshape(-1, 1)

    final_state_true = U_true @ initial_state
    expectation_true = (final_state_true.conj().T @ operator @ final_state_true)[
        0, 0
    ].real

    final_state_trotter = U_trotter @ initial_state
    expectation_trotter = (
        final_state_trotter.conj().T @ operator @ final_state_trotter
    )[0, 0].real

    error = abs(expectation_true - expectation_trotter)

    return error


def calculate_otoc_exact(unitary, butterfly_op, measurement_op, num_qubits):
    """Calculates the exact infinite-temperature OTOC.

    Args:
        unitary: The unitary matrix.
        butterfly_op: The butterfly operator matrix.
        measurement_op: The measurement operator matrix.
        num_qubits: The number of qubits in the system.

    Returns:
        float: The infinite-temperature OTOC.
    """

    otoc_matrix = (
        unitary.conj().T
        @ butterfly_op
        @ unitary
        @ measurement_op
        @ unitary.conj().T
        @ butterfly_op.conj().T
        @ unitary
        @ measurement_op
    )
    otoc = np.trace(otoc_matrix).real / (2**num_qubits)

    return otoc


def calculate_otoc_error(U_true, U_trotter, butterfly_op, measurement_op, num_qubits):
    """Calculates the error in estimating the infinite-temperature OTOC.

    Args:
        U_true: The true unitary matrix.
        U_trotter: The Trotterized unitary matrix.
        butterfly_op: The butterfly operator matrix.
        measurement_op: The measurement operator matrix.
        num_qubits: The number of qubits in the system.

    Returns:
        float: The absolute difference between the OTOCs.
    """

    otoc_true = calculate_otoc_exact(U_true, butterfly_op, measurement_op, num_qubits)
    otoc_trotter = calculate_otoc_exact(
        U_trotter, butterfly_op, measurement_op, num_qubits
    )
    error = abs(otoc_true - otoc_trotter)

    return error


def matrix_to_qubitoperator(mat: np.ndarray, tol=1e-9, max_k=None):
    """
    Converts a matrix to a QubitOperator.

    This function decomposes a given matrix into a linear combination of Pauli strings,
    represented as a QubitOperator. It achieves this by calculating the trace of the
    matrix with various Pauli strings and using these traces to determine the coefficients
    of the Pauli strings in the QubitOperator.

    Args:
        mat: The input matrix (NumPy array) to be converted. The matrix must be of
            shape 2^N x 2^N, where N is the number of qubits.
        tol: The tolerance for discarding small coefficients. Coefficients with absolute
            value less than `tol` are considered zero and are not included in the
            resulting QubitOperator. Defaults to 1e-9.
        max_k: The maximum number of qubits to include in the Pauli strings. If None,
            all qubits are included. This parameter can be used to truncate the
            expansion to lower-order terms. Defaults to None.

    Returns:
        A QubitOperator representing the input matrix as a linear combination of
        Pauli strings.

    Raises:
        ValueError: If the input matrix dimensions are not of the form 2^N x 2^N.

    Notes:
        - This function is computationally expensive, especially for larger matrices
          and higher values of `max_k`.
        - The function iterates over all combinations of `k` qubits (up to `max_k`) and
          all possible Pauli strings on those qubits.
        - The coefficient of each Pauli string is determined by calculating the trace
          of the matrix with the Pauli string and dividing by 2^N, where N is the
          number of qubits.
        - The resulting QubitOperator is truncated by discarding terms with coefficients
          smaller than `tol`.
    """

    nqubits = int(np.log2(mat.shape[0]))
    if 2**nqubits != mat.shape[1] or 2**nqubits != mat.shape[0]:
        raise ValueError("Matrix dimensions must be 2^N x 2^N")
    max_k = max_k or nqubits

    mat_tensor = np.array(mat).reshape([2] * nqubits * 2)

    qubit_op = QubitOperator()
    for k in range(max_k + 1):
        # Iterate over all combinations of k qubits
        for indices in itertools.combinations(range(nqubits), k):
            for paulis in itertools.product(["X", "Y", "Z"], repeat=k):
                pstring = tuple((index, pauli) for index, pauli in zip(indices, paulis))
                if pstring in qubit_op.terms:
                    continue
                coeff = (
                    calculate_trace_with_pauli_string(mat_tensor, pstring) / 2**nqubits
                )
                if abs(coeff) > tol:
                    qubit_op.terms[pstring] = coeff
    return qubit_op


def calculate_trace_with_pauli_string(
    matrix_tensor: np.ndarray, pauli_string: tuple
) -> complex:
    """
    Calculates the trace of the product of a matrix (in tensor form) and a Pauli operator using np.einsum.

    Args:
        matrix_tensor: The matrix in tensor form (e.g., a 2x2x2x...x2 NumPy array).
        pauli_string: A tuple of (index, pauli) pairs, where:
            - index: The qubit index (0-based).
            - pauli: The Pauli operator ('I', 'X', 'Y', or 'Z').

    Returns:
        The trace of the product as a complex number.
    """

    num_qubits = len(matrix_tensor.shape) // 2
    if len(matrix_tensor.shape) != 2 * num_qubits:
        raise ValueError(
            "Matrix tensor must have shape (2, 2, ..., 2) with an even number of dimensions."
        )

    # Define Pauli matrices
    pauli_matrices = {
        "I": np.array([[1, 0], [0, 1]], dtype=complex),
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }

    # Build the einsum input
    matrix_indices = list(range(2 * num_qubits))
    data = [matrix_tensor, matrix_indices]
    qubits_found = []
    for index, pauli in pauli_string:
        if index >= num_qubits:
            raise ValueError(
                "Attempted to access qubit {}, but have only {}".format(
                    index, num_qubits
                )
            )
        data.append(pauli_matrices[pauli])
        data.append([index + num_qubits, index])
        qubits_found.append(index)

    # Trace over qubits we haven't found
    for index in range(num_qubits):
        if index not in qubits_found:
            data[1][index + num_qubits] = index

    # Calculate the trace using einsum
    trace = np.einsum(*data)

    return trace

