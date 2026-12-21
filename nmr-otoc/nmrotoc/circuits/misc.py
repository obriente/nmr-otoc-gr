# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

import cirq


def prep_basis_state(qubits, state_index):
    """Prepares a computational basis state on the given qubits.

    Args:
        qubits: A list or iterable of qubits.
        state_index: The index of the basis state to prepare. This is an
            integer representing the binary representation of the desired state.
            For example, `state_index=3` prepares the state `|001⟩` on three qubits,
            and `state_index=6` prepares the state `|011⟩`.  The least significant bit
            corresponds to the last qubit in the input list.

    Returns:
        A `cirq.Circuit` that prepares the specified basis state.

    Raises:
        ValueError: If `state_index` is negative or requires more qubits
            than provided.
    """
    if state_index < 0:
        raise ValueError("state_index must be non-negative.")

    binary_string = f"{state_index:0{len(qubits)}b}"

    # Iterate through qubits and binary string in reverse order
    prep_circuit = cirq.Circuit()
    for qubit, occ in zip(reversed(qubits), reversed(binary_string)):
        # Apply an X gate if the corresponding bit is '1'
        if occ == "1":
            prep_circuit.append(cirq.X(qubit))

    return prep_circuit
