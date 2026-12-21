# Copyright 2026 Google LLC
# SPDX-License-Identifier: BSD-3-Clause-Clear

from typing import Optional, List

import cirq
import numpy as np
import scipy

I = np.identity(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
P = {"X": X, "Y": Y, "Z": Z, "I": I}
P2 = {p1 + p2: np.kron(P[p1], P[p2]) for p1 in P for p2 in P}
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])


def dq_gate_fsim(dt, q0, q1, het, hom, swap=False, tol=1e-5):
    """Implements the gate exp(-i * dt * hom * (XX - YY)) * exp(-i * dt * het * ZZ)
    using a single FSimGate and single-qubit rotations. Optionally includes a SWAP gate.

    Args:
        q0, q1: The qubits to apply the gate to.
        dt: The time step.
        het: The strength of the ZZ interaction (heterogeneous coupling).
        hom: The strength of the XX-YY interaction (homogeneous coupling).
        swap: A boolean flag. If True, a SWAP gate is compiled into the FSimGate.
    """
    phi = -dt * het
    theta = -dt * hom

    # Adjust theta and phi for the swap
    if swap:
        theta += np.pi / 4
        phi += np.pi / 4
        qout = q1
    else:
        qout = q0

    # Construct the circuit
    if abs(phi) < tol:
        circuit = cirq.Circuit(
            cirq.ry(np.pi)(q0),  # Convert XX + YY to XX - YY
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
            cirq.ry(np.pi)(qout),  # Convert XX + YY to XX - YY
        )
    else:
        circuit = cirq.Circuit(
            cirq.ry(np.pi)(q0),  # Convert XX + YY to XX - YY
            cirq.rz(2 * phi)(q0),  # Correct phi rotation to ZZ rotation
            cirq.rz(2 * phi)(q1),  # Correct phi rotation to ZZ rotation
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
            cirq.ry(np.pi)(qout),  # Convert XX + YY to XX - YY
        )
    return circuit

def dipolar_gate_fsim(dt, q0, q1, het, hom, swap=False, tol=1e-5):
    """Implements the gate exp(-i * dt * hom * (XX + YY)) * exp(-i * dt * het * ZZ)
    using a single FSimGate and single-qubit rotations. Optionally includes a SWAP gate.

    Args:
        q0, q1: The qubits to apply the gate to.
        dt: The time step.
        het: The strength of the ZZ interaction (heterogeneous coupling).
        hom: The strength of the XX+YY interaction (homogeneous coupling).
        swap: A boolean flag. If True, a SWAP gate is compiled into the FSimGate.
    """
    phi = dt * het
    theta = dt * hom

    # Adjust theta and phi for the swap
    if swap:
        theta += np.pi / 4
        phi += np.pi / 4
        qout = q1
    else:
        qout = q0

    # Construct the circuit
    if abs(phi) < tol:
        circuit = cirq.Circuit(
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
        )
    else:
        circuit = cirq.Circuit(
            cirq.rz(2 * phi)(q0),  # Correct phi rotation to ZZ rotation
            cirq.rz(2 * phi)(q1),  # Correct phi rotation to ZZ rotation
            cirq.FSimGate(theta=2 * theta, phi=4 * phi)(q0, q1),
        )
    return circuit


def dipolar_gate(
    dt: float,
    q0: cirq.Qid,
    q1: cirq.Qid,
    *,
    onsite_0: Optional[float] = 0,
    onsite_1: Optional[float] = 0,
    coupling: Optional[float] = 0,
    J_coupling: Optional[float] = 0,
    ZZ_coupling: Optional[float] = 0,
    float_tol=1e-9,
):
    """Implements a single dipolar evolution exactly

    A dipolar coupling takes the form

    exp[-i * dt * (d * (ZZ - 0.5 * XX - 0.5 * YY)
                   + J * (ZZ + XX + YY) + J_z * ZZ
                   + c0 * IZ + c1 * ZI)]

    This can be simulated exactly as a quantum circuit by doing a basis rotation
    between XX + YY and IZ - ZI to implement these terms in a single shot,
    and separately implementing the IZ + ZI and ZZ terms (which commute with
    all other gates.

    Args:
        onsite_0: c0 in the above formalism [corresponds to q0]
        onsite_1: c1 in the above formalism [corresponds to q1]
        coupling: d in the above formalism
        J_coupling: J in the above formalism
        ZZ_coupling: J_z in the above formalism
    """
    # Get diagonal coupling terms
    zz_exponent = -(2 / np.pi) * dt * (coupling + J_coupling + ZZ_coupling)
    iz_plus_zi_exponent = -(2 / np.pi) * 0.5 * dt * (onsite_0 + onsite_1)

    # We perform the XX + YY and IZ - ZI rotations by doing a basis change using
    #
    # H * exp(i * phi * (XY - YX))
    # * (cos(theta) (IZ - ZI) + sin(theta) (XX + YY))
    # * exp(-i * phi * (XY - YX))
    # = H * cos(theta - 4 * phi)(IZ - ZI)
    # + H * sin(theta - 4 * phi)(XX + YY).
    #
    # Thus, we need to calculate
    # theta = arctan(xx_plus_yy_term / iz_minus_zi_term)
    # And H = sqrt(xx_plus_yy_term ** 2 + iz_minus_zi_term ** 2),
    # and set phi = theta / 4
    #
    xx_plus_yy_term = -0.5 * coupling + J_coupling
    iz_minus_zi_term = 0.5 * (onsite_0 - onsite_1)

    # Have to go through a condition tree to avoid the branches of arctan
    if np.abs(xx_plus_yy_term) < float_tol:
        basis_rotation_exponent = 0
        angle_sign = np.sign(iz_minus_zi_term)
    elif np.abs(iz_minus_zi_term) < float_tol:
        basis_rotation_exponent = 0.5 * np.sign(xx_plus_yy_term)
        angle_sign = 1.0
    else:
        basis_rotation_exponent = (1 / np.pi) * np.arctan(
            xx_plus_yy_term / iz_minus_zi_term
        )
        angle_sign = np.sign(iz_minus_zi_term)

    iz_zi_final_angle = (
        -angle_sign
        * dt
        * np.sqrt(xx_plus_yy_term**2 + iz_minus_zi_term**2)
    )

    # Construct the circuit!
    circuit = cirq.Circuit(
        [
            # Fully-commuting pieces first
            (
                cirq.CZ(q0, q1) ** (2 * zz_exponent)
                if abs(zz_exponent) > float_tol
                else []
            ),
            cirq.Z(q0) ** (-zz_exponent - iz_plus_zi_exponent),
            cirq.Z(q1) ** (-zz_exponent - iz_plus_zi_exponent),
            # Basis rotation
            (
                [
                    cirq.rz(-np.pi / 2).on(q0),
                    cirq.ISWAP(q0, q1) ** basis_rotation_exponent,
                    cirq.rz(np.pi / 2).on(q0),
                ]
                if abs(basis_rotation_exponent) > float_tol
                else []
            ),
            # IZ - ZI rotation
            cirq.rz(-iz_zi_final_angle * 2).on(q0),
            cirq.rz(iz_zi_final_angle * 2).on(q1),
            # Inverse basis rotation
            (
                [
                    cirq.rz(-np.pi / 2).on(q0),
                    cirq.ISWAP(q0, q1) ** -basis_rotation_exponent,
                    cirq.rz(np.pi / 2).on(q0),
                ]
                if abs(basis_rotation_exponent) > float_tol
                else []
            ),
        ]
    )
    circuit = cirq.merge_single_qubit_gates_to_phxz(circuit)
    return circuit

