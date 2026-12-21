# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import numpy as np
import cirq
import qsimcirq
from typing import Optional, List
from tqdm import tqdm

from nmrotoc.dataclasses import (
    NMROTOCExperiment,
    SimulatorWrapper,
    OTOCCircuitObj,
    DoubleQuantumSwapNetworkObj,
)
from nmrotoc.scripts.otocs import get_inf_temp_OTOC
from nmrotoc.circuits.otocs import make_butterfly_circuit
from nmrotoc.circuits.trotter import (
    make_product_formula_swap_network_dq_hamiltonian,
    first_order_trotterize_dq_hamiltonian,
    swap_network,
)
from nmrotoc.circuits.misc import prep_basis_state
from nmrotoc.math.operators import (
    construct_dq_hamiltonian_matrix,
    calculate_true_unitary,
    calculate_infidelity,
)


def simulate_noisy_expval_till_converged(
    circuit: cirq.Circuit,
    observable: cirq.Pauli,
    target_stderr: float,
    cpu_threads: int,
    init_number_sims: int = 10,
    approx_num_batches: int = 10,
):
    """Performs repeated trajectory simulation of an expectation value until converged

    We estimate <0|U^dag P U|0> by repeated trajectory simulation till we observe
    a standard error epsilon

    Args:
        circuit: circuit to be simulated (U)
        observable: operator (P) to target the expectation value of
        target_std_error: target error (epsilon)
        cpu_threads: how many cpu threads for qsimcirq
    """

    # First we perform a few initial simulations with single trajectories to check the std. dev.
    qsim_options = qsimcirq.QSimOptions(cpu_threads=cpu_threads, ev_noisy_repetitions=1)  # type: ignore
    simulator = qsimcirq.QSimSimulator(qsim_options=qsim_options)  # type: ignore
    initial_ests = []
    for _ in range(init_number_sims):
        res = simulator.simulate_expectation_values(circuit, [observable])[0]
        initial_ests.append(res)
    std_est = np.std(initial_ests)
    if std_est / np.sqrt(init_number_sims) < target_stderr:
        return np.mean(initial_ests), std_est / np.sqrt(init_number_sims)
    est_num_points = int(np.ceil((std_est / target_stderr) ** 2))

    # Increasing the number of trajectories now to prevent qsimcirq
    # being held up by transposition
    ev_noisy_repetitions = est_num_points // approx_num_batches
    qsim_options = qsimcirq.QSimOptions(  # type: ignore
        cpu_threads=cpu_threads, ev_noisy_repetitions=ev_noisy_repetitions
    )
    simulator = qsimcirq.QSimSimulator(qsim_options=qsim_options)  # type: ignore
    ests = []
    for _ in range(approx_num_batches):
        ests.append(simulator.simulate_expectation_values(circuit, [observable])[0])
    while np.std(ests) / np.sqrt(len(ests)) > target_stderr:
        ests.append(simulator.simulate_expectation_values(circuit, [observable])[0])
    return np.mean(ests), np.std(ests) / np.sqrt(len(ests))


def calculate_expval_bfly_operator(
    experiment: NMROTOCExperiment,
    circuit_obj: OTOCCircuitObj,
    time: float,
    state: int,
):
    prep_unitary = prep_basis_state(circuit_obj.qubits, state).unitary(
        qubit_order=circuit_obj.qubits
    )
    U_circ = circuit_obj.unitary.unitary(qubit_order=circuit_obj.qubits)
    H_mat = construct_dq_hamiltonian_matrix(
        experiment.homogeneous_coupling_mat,
        experiment.heterogeneous_coupling_mat,
        xyyx_flag=experiment.xyyx_flag,
        z_vector=experiment.onsite_vector,
    )
    U_true = calculate_true_unitary(H_mat, time)
    B = circuit_obj.butterfly.unitary(qubit_order=circuit_obj.qubits)
    zero_state = np.zeros(2 ** len(circuit_obj.qubits))
    zero_state[0] = 1
    target_state = U_true @ prep_unitary @ zero_state
    circuit_state = U_circ @ prep_unitary @ zero_state
    target_expval = np.dot(target_state.conj().T, B @ target_state)
    circuit_expval = np.dot(circuit_state.conj().T, B @ circuit_state)
    return target_expval, circuit_expval


def calculate_otoc_direct_all_times(
    experiment: NMROTOCExperiment,
    t_range: Optional[np.ndarray | list] = None,
    use_tqdm: Optional[bool] = False,
):
    """Calculates the OTOC directly using matrix multiplication for all times in t_range.

    Args:
        experiment: NMROTOCExperiment dataclass containing experiment parameters.

    Returns:
        List[float]: A list of calculated OTOC values, one for each time in experiment.t_range.
    """

    num_qubits = experiment.homogeneous_coupling_mat.shape[0]
    qubits = cirq.LineQubit.range(num_qubits)

    H_mat = construct_dq_hamiltonian_matrix(
        experiment.homogeneous_coupling_mat,
        experiment.heterogeneous_coupling_mat,
        xyyx_flag=experiment.xyyx_flag,
        z_vector=experiment.onsite_vector,
    )

    otoc_values = []
    if t_range is None:
        t_range = experiment.t_range

    if use_tqdm:
        t_range = tqdm(t_range)  # type: ignore

    for time in t_range:  # type: ignore
        U_true = calculate_true_unitary(H_mat, time)
        U_true_conj_T = U_true.conj().T

        # Construct butterfly and measurement operators as matrices, accounting for qubit order
        if experiment.bfly_gate_list is not None:
            B_circuit = cirq.Circuit(
                gate(qubits[idx])
                for gate, idx in zip(experiment.bfly_gate_list, experiment.bfly_ids)
            )
        else:
            B_circuit = cirq.Circuit(
                [experiment.bfly_gate(qubits[idx]) for idx in experiment.bfly_ids]
            )
        M_circuit = cirq.Circuit(experiment.msmt_gate(qubits[experiment.msmt_id]))

        B = B_circuit.unitary(qubit_order=qubits)
        M = M_circuit.unitary(qubit_order=qubits)

        # Direct calculation of OTOC
        otoc_matrix = (
            U_true_conj_T @ B @ U_true @ M @ U_true_conj_T @ B.conj().T @ U_true @ M
        )
        otoc = np.trace(otoc_matrix).real / (2**num_qubits)
        otoc_values.append(otoc)

    return otoc_values


def simulate_trotterized_otoc(
    trotter_obj: DoubleQuantumSwapNetworkObj,
    experiment: NMROTOCExperiment,
    circuit_obj: OTOCCircuitObj,
    simulator_wrapper: SimulatorWrapper,
):
    """Generates a Trotterized circuit from an OTOCCircuitObj and simulates the OTOC.

    Args:
        circuit_obj: OTOCCircuitObj object containing qubits and measurement details.
        simulator_wrapper: SimulatorWrapper object with simulator and simulation settings.
        experiment: NMROTOCExperiment object specifying butterfly operation and other experimental details

    Returns:
        Tuple[float, float]: A tuple containing the simulated OTOC value and its standard error.
    """

    circuit_obj.unitary, qubit_id_refs = (  # type: ignore
        make_product_formula_swap_network_dq_hamiltonian(
            trotter_obj, circuit_obj.qubits
        )
    )  # Updates circuit_obj in-place
    circuit_obj.butterfly = make_butterfly_circuit(experiment, qubit_id_refs)

    # Simulate and return OTOC (pass circuit_obj directly)
    mean_otoc, stderr_otoc = get_inf_temp_OTOC(circuit_obj, simulator_wrapper)

    return mean_otoc, stderr_otoc


def simulate_trotterized_otoc_direct(
    trotter_obj: DoubleQuantumSwapNetworkObj,
    circuit_obj: OTOCCircuitObj,
    experiment: NMROTOCExperiment,
):
    """Generates a Trotterized circuit from an OTOCCircuitObj and simulates the OTOC.

        Args:
            circuit_obj: OTOCCircuitObj object containing Trotter matrices, qubits, and measurement details.
            simulator_wrapper: SimulatorWrapper object with simulator and simulation settings.
            experiment: NMROTOCExperiment object specifying butterfly operation and other experimental details
    infidelities = []
    otoc_errors = []
        Returns:
            Tuple[float, float]: A tuple containing the simulated OTOC value and its standard error.
    """

    circuit, qubit_id_refs = make_product_formula_swap_network_dq_hamiltonian(  # type: ignore
        trotter_obj, circuit_obj.qubits
    )
    butterfly = make_butterfly_circuit(experiment, qubit_id_refs)

    unitary = circuit.unitary(qubit_order=circuit_obj.qubits)
    B = butterfly.unitary(qubit_order=circuit_obj.qubits)
    M_circuit = cirq.Circuit(
        experiment.msmt_gate(circuit_obj.qubits[experiment.msmt_id])
    )
    M = M_circuit.unitary(qubit_order=circuit_obj.qubits)

    otoc_matrix = (
        unitary.conj().T @ B @ unitary @ M @ unitary.conj().T @ B.conj().T @ unitary @ M
    )
    otoc = np.trace(otoc_matrix).real / (2 ** len(circuit_obj.qubits))

    return otoc


def calculate_otoc_trotter_error(
    experiment: NMROTOCExperiment,
    trotter_obj: DoubleQuantumSwapNetworkObj,
    simulator_wrapper: SimulatorWrapper,
    circuit_obj: OTOCCircuitObj,
    time: float,
    direct: Optional[bool] = False,
):
    """Estimates the Trotter error in the OTOC calculation.

    Args:
        experiment: NMROTOCExperiment object with experiment details.
        trotter_circuit_obj: DoubleQuantumSwapNetworkObj with Trotter parameters.
        simulator_wrapper: SimulatorWrapper for simulation.
        time: Total evolution time.

    Returns:
        float: Estimated Trotter error.
    """

    # Calculate the true OTOC
    experiment.t_range = np.array([time])
    (true_otoc,) = calculate_otoc_direct_all_times(experiment)

    # Calculate the Trotterized OTOC
    if direct == True:
        trotterized_otoc = simulate_trotterized_otoc_direct(
            trotter_obj, circuit_obj, experiment
        )
    else:
        trotterized_otoc, _ = simulate_trotterized_otoc(  # _ is stderr, not needed here
            trotter_obj, experiment, circuit_obj, simulator_wrapper
        )

    # Estimate the error
    error = np.abs(true_otoc - trotterized_otoc)

    return error


def calculate_unitary_trotter_error(
    experiment: NMROTOCExperiment,
    trotter_obj: DoubleQuantumSwapNetworkObj,
    circuit_obj: OTOCCircuitObj,
    time: float,
):
    """Estimates the Trotter error in the OTOC calculation.

    Args:
        experiment: NMROTOCExperiment object with experiment details.
        trotter_circuit_obj: DoubleQuantumSwapNetworkObj with Trotter parameters.
        simulator_wrapper: SimulatorWrapper for simulation.
        time: Total evolution time.

    Returns:
        float: Estimated Trotter error.
    """

    # Calculate the true OTOC unitary
    H_mat = construct_dq_hamiltonian_matrix(
        hom=experiment.homogeneous_coupling_mat,
        het=experiment.heterogeneous_coupling_mat,
        xyyx_flag=experiment.xyyx_flag,
        z_vector=experiment.onsite_vector,
    )
    U_true = calculate_true_unitary(H_mat, time)

    # Calculate the Trotterized OTOC unitary
    trotter_circuit, qubit_id_refs = make_product_formula_swap_network_dq_hamiltonian(  # type: ignore
        trotter_obj, qubits=circuit_obj.qubits
    )
    # We don't account for / care about a final qubit permutation, but we need to keep
    # track of it. We do this here with a sorting algorithm
    for qid, qubit in enumerate(circuit_obj.qubits):

        # Check whether qid is in the appropriate qubit
        if qubit_id_refs[qid] == qubit:
            continue

        # Otherwise, find out which qubit qid is in (qubit2), and which id is in
        # qubit (qid2). Doing a swap gate on qubit and qubit2 switches qid and qid2
        # Doing this across the range of qid guarantees that qid2 >= qid, so this
        # converges.
        qubit2 = qubit_id_refs[qid]
        qid2 = qubit_id_refs[qubit]
        assert qid2 > qid
        trotter_circuit.append(cirq.SWAP(qubit, qubit2))

        # Update ids
        qubit_id_refs[qid] = qubit
        qubit_id_refs[qubit] = qid
        qubit_id_refs[qid2] = qubit2
        qubit_id_refs[qubit2] = qid2

    U_trotter = trotter_circuit.unitary(qubit_order=circuit_obj.qubits)

    # Estimate the error using the spectral norm
    error = calculate_infidelity(U_trotter, U_true, num_qubits=len(circuit_obj.qubits))

    return error
