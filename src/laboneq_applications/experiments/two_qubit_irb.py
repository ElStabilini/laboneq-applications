# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""This module defines a two-qubit interleaved randomized benchmarking experiment.

In this experiment, every random sequence of two-qubit Clifford gates is played
twice: as it is, and with the interleaved gate after every Clifford. Each sequence
ends with the recovery gate that returns the qubits to |00⟩ for perfect gates.
Comparing the decays of the two kinds of sequences gives the error of the
interleaved gate.

The experiment has the following pulse sequences, for every variation and length:

    q0, q1 --- [ clifford sequence ] --- [ recovery gate ] --- [ measure ]
    q0, q1 --- [ clifford sequence w/ interleaved gate ] --- [ recovery gate ] ---
    [ measure ]

If multiple qubit pairs are passed, the above pulses are applied in parallel on
all pairs. A different random Clifford sequence is played on each pair. Shorter
sequences start later, so that every sequence ends right before the measurement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from laboneq.simple import workflow
from laboneq.workflow.tasks import (
    compile_experiment,
    run_experiment,
)

from laboneq_applications.analysis.two_qubit_irb import (
    analysis_workflow,
)
from laboneq_applications.core._clifford import (
    Gate,
    clifford_group,
    gate_clifford,
    random_generator,
)
from laboneq_applications.core.validation import validate_flux_driven_edges
from laboneq_applications.experiments.options import TuneUpWorkflowOptions
from laboneq_applications.experiments.two_qubit_rb import (
    create_experiment,
    flatten_qubit_pairs,
)
from laboneq_applications.tasks.parameter_updating import temporary_qpu

if TYPE_CHECKING:
    from laboneq.dsl.quantum import QuantumParameters
    from laboneq.dsl.quantum.qpu import QPU
    from laboneq.dsl.session import Session

    from laboneq_applications.core._clifford import Clifford, CliffordGroup


@workflow.task_options
class InterleavedGateOptions:
    """Options for the tasks that need to know the interleaved gate.

    Attributes:
       interleaved_gate:
           The gate to interleave within the RB sequences. A quantum operation of
           the same name must implement it, unless `gate_map` names another
           one, and the QPU needs an edge of the same tag between the qubits of
           every pair. Can be one of:

           - `"iswap"`
           - `"cz"`
           - `"cx"`

           With `cx`, the sequences return to |00⟩ only if `rz(θ)` implements
           exp(-iθZ/2) and `sx` implements exp(-iπX/4), or both implement the
           inverses, and if `cx` takes its control qubit first. With `cz` and
           `iswap`, the directions of these rotations do not matter.

           Default: `"cz"`
    """

    interleaved_gate: Literal["iswap", "cz", "cx"] = workflow.option_field(
        "cz",
        description="The gate to interleave within the RB sequences.",
    )


@workflow.workflow(name="two_qubit_irb")
def experiment_workflow(
    session: Session,
    qpu: QPU,
    qubit_pairs: list[list[str]],
    *,
    length_cliffords: list[int],
    variations: int = 1,
    seed: int | None = None,
    gate_map: dict | None = None,
    temporary_parameters: dict[str, dict | QuantumParameters] | None = None,
    options: TuneUpWorkflowOptions | None = None,
) -> None:
    """The IRB Workflow for two qubits coupled by a tunable coupler.

    The workflow consists of the following steps:

    - [validate_interleaved_gate_edges][]
    - [generate_irb_sequences][]
    - [flatten_qubit_pairs][]
    - [create_experiment][]
    - [compile_experiment][]
    - [run_experiment][]
    - [analysis_workflow][]

    !!! version-changed "Changed in version 27.1.0"
        The experiment moved out of `contrib` and no longer needs Qiskit.

        - The workflow is named `two_qubit_irb` instead of `two_qubit_coupler_irb`
          and takes [TuneUpWorkflowOptions][] instead of
          `TwoQubitCouplerIRBWorkflowOptions`.
        - It plays every pair passed instead of only the first, each with its own
          random Clifford sequences, so the pairs must not share qubits.
        - All arguments apart from `session`, `qpu` and `qubit_pairs` are keyword
          arguments, and `seed` is new.
        - `gate_map` replaces the default gate map instead of extending it.
        - It creates its experiment with the `create_experiment` task of the
          two-qubit RB experiment, and resets the qubits actively when the
          `active_reset` option is set instead of `add_reset`.
        - It takes single-shot, discriminated data by default, and raises an error
          for other values of the `averaging_mode` and `acquisition_type` options.
        - `create_irb_sequences` is now [generate_irb_sequences][], and
          `create_qasm_qubit_map`, `register_qasm_operations`,
          `create_qasm_batch_experiment` and `MultiQASMProgramOptions` are gone.

    Arguments:
        session:
            The connected session to use for running the experiment.
        qpu:
            The qpu consisting of the original qubits, tunable couplers and
            quantum operations.
        qubit_pairs:
            The pairs of qubits to run the experiments on. Each pair must be a
            list of two qubit UIDs.
        length_cliffords:
            List of the numbers of Clifford gates to sweep.
        variations:
            Number of random sequences per sequence length.
        seed:
            The seed of the random sequences. The sequences of a pair depend only on
            the seed and the UIDs of its qubits.
            Default is None and provides a random seed.
        gate_map:
            Maps the native gates `sx`, `x`, `rz` and the interleaved gate to the
            quantum operations that implement them. Needs `sx`, `rz` and the
            interleaved gate; `x` is optional. With the interleaved gate `cx`,
            the operations must follow the conventions that
            [InterleavedGateOptions][] states.
            Default: {"sx": "x90", "x": "x180", "rz": "rz"}, with the
            interleaved gate mapped to the operation of the same name.
        temporary_parameters:
            The temporary parameters with which to update the qubit-pair
            parameters for the duration of the experiment.
        options:
            The options for building the workflow, passed as an instance of
            [TuneUpWorkflowOptions][].
            In addition to options from
            [WorkflowOptions][laboneq.workflow.WorkflowOptions], the following
            custom options are supported:

            - validate_interleaved_gate_edges and generate_irb_sequences: The
              options for the interleaved gate, as an instance of
              [InterleavedGateOptions][].
            - create_experiment: The options for creating the experiment, as an
              instance of
              [TwoQubitRBExperimentOptions][laboneq_applications.experiments.two_qubit_rb.TwoQubitRBExperimentOptions].

    Returns:
        result:
            The result of the workflow.

    Example:
        ```python
        options = experiment_workflow.options()
        options.count(10)
        options.interleaved_gate("iswap")
        result = experiment_workflow(
            session=session,
            qpu=qpu,
            qubit_pairs=[["q0", "q1"]],
            length_cliffords=[1, 5, 10, 20, 50],
            variations=5,
            options=options,
        ).run()
        ```
    """
    temp_qpu = temporary_qpu(qpu, temporary_parameters)
    validate_interleaved_gate_edges(temp_qpu, qubit_pairs)
    sequences = generate_irb_sequences(
        qubit_pairs,
        length_cliffords=length_cliffords,
        variations=variations,
        gate_map=gate_map,
        seed=seed,
    )
    all_qubits = flatten_qubit_pairs(temp_qpu, qubit_pairs)
    experiment = create_experiment(temp_qpu, all_qubits, qubit_pairs, sequences)
    compiled_experiment = compile_experiment(session, experiment)
    results = run_experiment(session, compiled_experiment)
    with workflow.if_(options.do_analysis):
        analysis_workflow(results, qubit_pairs, length_cliffords, variations)
    workflow.return_(results)


@workflow.task
def validate_interleaved_gate_edges(
    qpu: QPU,
    qubit_pairs: list[list[str]],
    options: InterleavedGateOptions | None = None,
) -> None:
    """Checks that every pair has a flux-driven edge for the interleaved gate.

    Arguments:
        qpu:
            The QPU, whose topology holds the edges between the qubits.
        qubit_pairs:
            List of [q0, q1] pairs, passed by UID.
        options:
            The options for this task, passed as an instance of
            [InterleavedGateOptions][].

    Raises:
        KeyError:
            If a pair has no edge tagged with the interleaved gate.
        ValueError:
            If the quantum element of an edge has no flux line.
    """
    opts = InterleavedGateOptions() if options is None else options
    validate_flux_driven_edges(
        [qpu.topology[opts.interleaved_gate, q0, q1] for q0, q1 in qubit_pairs]
    )


@workflow.task
def generate_irb_sequences(
    qubit_pairs: list[list[str]],
    length_cliffords: list,
    variations: int = 1,
    gate_map: dict | None = None,
    seed: int | None = None,
    options: InterleavedGateOptions | None = None,
) -> dict[str, tuple[list[tuple], ...]]:
    """Creates the standard and interleaved RB sequences of each pair as gates.

    For every variation and length, draws one sequence of uniformly random
    two-qubit Cliffords and returns it twice: as it is, and with the interleaved
    gate after every Clifford. Both sequences end with the Clifford that inverts
    them. Each Clifford takes the fewest interleaved gates, then the fewest
    pulses, that the gates of `gate_map` allow. Every pair gets its own sequences.

    Arguments:
        qubit_pairs:
            List of [q0, q1] pairs to create the sequences for, passed by UID.
        length_cliffords:
            A list of RB sequence lengths (number of 2-qubit Cliffords).
        variations:
            Number of random sequences per sequence length.
        gate_map:
            Maps the native gates `sx`, `x`, `rz` and the interleaved gate to the
            quantum operations that implement them. Needs `sx`, `rz` and the
            interleaved gate; `x` is optional. With the interleaved gate `cx`,
            the operations must follow the conventions that
            [InterleavedGateOptions][] states.
            Default: {"sx": "x90", "x": "x180", "rz": "rz"}, with the
            interleaved gate mapped to the operation of the same name.
        seed:
            The seed of the random sequences. The sequences of a pair depend only on
            the seed and the UIDs of its qubits.
        options:
            The options for this task, passed as an instance of
            [InterleavedGateOptions][].

    Returns:
        A dictionary of Clifford sequences, keyed by `"q0_uid-q1_uid"`. Each
            sequence is a list of `(operation, qubits, *parameters)` gates, where
            `operation` is the name of a quantum operation and `qubits` holds the
            positions in the pair of the qubits it acts on. A pair has a standard
            and then an interleaved sequence per variation and length, ordered by
            variation and then by length: for `length_cliffords=[1, 5]` and
            `variations=2`, the lengths are 1, 1, 5, 5, 1, 1, 5, 5.

    Raises:
        ValueError:
            If `gate_map` names a gate other than `sx`, `x`, `rz` and the
            interleaved gate, or lacks `sx`, `rz` or the interleaved gate.
    """
    opts = InterleavedGateOptions() if options is None else options
    interleaved = Gate(opts.interleaved_gate, (0, 1))
    gate_map = gate_map or {
        "sx": "x90",
        "x": "x180",
        "rz": "rz",
        interleaved.name: interleaved.name,
    }
    unsupported = set(gate_map) - {"sx", "x", "rz", interleaved.name}
    if unsupported:
        raise ValueError(
            f"Unsupported gates {sorted(unsupported)} in the gate map. Interleaved RB "
            f"of {interleaved.name!r} supports the gates "
            f"{sorted({'sx', 'x', 'rz', interleaved.name})}."
        )
    group = clifford_group(2, gate_map)
    keys = [f"{q0}-{q1}" for q0, q1 in qubit_pairs]
    rngs = {key: random_generator(seed, key) for key in keys}
    # The tuple is needed because the folder store serializes lists
    # through numpy, which cannot hold sequences of different lengths.
    return {
        f"{q0}-{q1}": tuple(
            [(gate_map[g.name], g.qubits, *g.params) for g in gates]
            for _ in range(variations)
            for length in length_cliffords
            for gates in _standard_and_interleaved(
                group, group.sample(length, rngs[f"{q0}-{q1}"]), interleaved
            )
        )
        for q0, q1 in qubit_pairs
    }


def _standard_and_interleaved(
    group: CliffordGroup, cliffords: list[Clifford], interleaved: Gate
) -> tuple[list[Gate], list[Gate]]:
    """Returns the gates of `cliffords` without and with `interleaved` after each.

    Each list ends with the gates of the Clifford that inverts its sequence.
    """
    interleaved_clifford = gate_clifford(interleaved, 2)
    interleaved_sequence = [
        c for clifford in cliffords for c in (clifford, interleaved_clifford)
    ]
    standard = [
        gate
        for clifford in [*cliffords, group.recovery(cliffords)]
        for gate in group.decompose(clifford)
    ]
    with_interleaved = [
        gate
        for clifford in cliffords
        for gate in (*group.decompose(clifford), interleaved)
    ]
    with_interleaved += group.decompose(group.recovery(interleaved_sequence))
    return standard, with_interleaved
