# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""This module defines a two-qubit randomized benchmarking experiment.

In this experiment, random sequences of two-qubit Clifford gates are applied to
qubit pairs, followed by a recovery gate that should return the system to |00⟩ for
perfect gates.

The experiment has the following pulse sequence:

    qb0 --- [2q-clifford sequence] --- [recovery gate] --- [ measure ]
    qb1 --- [2q-clifford sequence] --- [recovery gate] --- [ measure ]

If multiple qubit pairs are passed, the above pulses are applied in parallel on
all pairs. A different random Clifford sequence is played on each pair. Shorter
sequences start later, so that every sequence ends right before the measurement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from laboneq.dsl.enums import AcquisitionType, AveragingMode
from laboneq.dsl.quantum import QuantumElement, QuantumParameters
from laboneq.simple import (
    Experiment,
    SectionAlignment,
    SweepParameter,
    dsl,
    workflow,
)
from laboneq.workflow.tasks import (
    compile_experiment,
    run_experiment,
)

from laboneq_applications.analysis.two_qubit_rb import (
    analysis_workflow,
)
from laboneq_applications.core._clifford import clifford_group, random_generator
from laboneq_applications.experiments.options import (
    TuneupExperimentOptions,
    TuneUpWorkflowOptions,
)
from laboneq_applications.tasks.parameter_updating import temporary_qpu
from laboneq_applications.typing import QuantumElements

if TYPE_CHECKING:
    from laboneq.dsl.quantum.qpu import QPU
    from laboneq.dsl.session import Session


_TWO_QUBIT_GATES = ("cx", "cz", "iswap")


@workflow.task_options(base_class=TuneupExperimentOptions)
class TwoQubitRBExperimentOptions:
    """Experiment options for two-qubit randomized benchmarking.

    Sets `averaging_mode` to `SINGLE_SHOT` and `acquisition_type` to
    `DISCRIMINATION`, the only values that [create_experiment][] accepts. The
    analysis computes the joint populations of each pair from the states that
    the single shots of its qubits are assigned to.
    """

    averaging_mode: AveragingMode = workflow.option_field(
        AveragingMode.SINGLE_SHOT,
        description="Averaging mode. Must be SINGLE_SHOT.",
        converter=AveragingMode,
    )
    acquisition_type: AcquisitionType = workflow.option_field(
        AcquisitionType.DISCRIMINATION,
        description="Acquisition type. Must be DISCRIMINATION.",
        converter=AcquisitionType,
    )


@workflow.workflow(name="two_qubit_rb")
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
    """The Randomized Benchmarking Workflow for two-qubit pairs.

    The workflow consists of the following steps:

    - [generate_clifford_sequences][]
    - [flatten_qubit_pairs][]
    - [create_experiment][]
    - [compile_experiment][]
    - [run_experiment][]
    - [analysis_workflow][]

    !!! version-changed "Changed in version 27.1.0"
        The experiment moved out of `contrib` and no longer needs Qiskit.

        - Each pair plays its own random Clifford sequences, so the pairs must not
          share qubits.
        - The same `seed` gives different sequences than before.
        - `gate_map` accepts only the gates `sx`, `x` and `rz` and one two-qubit
          gate, `cz`, `cx` or `iswap`.
        - The experiment supports only the ge transition, and only single-shot,
          discriminated data: the `averaging_mode` and `acquisition_type` options
          must be `SINGLE_SHOT` and `DISCRIMINATION`.
        - It resets the qubits actively before every sequence when the
          `active_reset` option is set.
        - The tasks take the qubit pairs as UIDs.
        - `create_tq_rb_qasm` is now [generate_clifford_sequences][], and
          `resolve_qubit_pairs`, `get_gate_map` and `add_qasm_operations` are gone.

    Arguments:
        session:
            The connected session to use for running the experiment.
        qpu:
            The qpu consisting of the original qubits and quantum operations.
        qubit_pairs:
            List of [q0, q1] qubit pairs to run the experiments on, passed by UID.
            The pairs must not share qubits.
        length_cliffords:
            List of numbers of 2-qubit Clifford gates to sweep.
        variations:
            Number of random seeds for RB.
        seed:
            The seed of the random sequences. The sequences of a pair depend only on
            the seed and the UIDs of its qubits.
            Default is None and provides a random seed.
        gate_map:
            Maps the native gates `sx`, `x` and `rz` and one two-qubit gate, `cz`,
            `cx` or `iswap`, to the quantum operations that implement them. Needs
            `sx`, `rz` and the two-qubit gate; `x` is optional. With `cx`, the
            operations must follow the conventions that
            [generate_clifford_sequences][] states.
            Default: {"sx": "x90", "x": "x180", "rz": "rz", "cz": "cz"}.
        temporary_parameters:
            The temporary QPU parameters.
        options:
            The options for building the workflow.

    Returns:
        WorkflowBuilder:
            The builder for the experiment workflow.

    Example:
        ```python
        options = experiment_workflow.options()
        options.count(10)
        # QPU from a two-qubit device setup
        qpu = QPU(
            quantum_elements=TunableTransmonQubit.from_device_setup(setup),
            quantum_operations=TunableTransmonOperations(),
        )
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
    clifford_sequences = generate_clifford_sequences(
        qubit_pairs,
        length_cliffords=length_cliffords,
        gate_map=gate_map,
        variations=variations,
        seed=seed,
    )
    all_qubits = flatten_qubit_pairs(temp_qpu, qubit_pairs)
    exp = create_experiment(temp_qpu, all_qubits, qubit_pairs, clifford_sequences)
    compiled_exp = compile_experiment(session, exp)
    result = run_experiment(session, compiled_exp)
    with workflow.if_(options.do_analysis):
        analysis_workflow(result, qubit_pairs, length_cliffords, variations)
    workflow.return_(result)


@workflow.task
def generate_clifford_sequences(
    qubit_pairs: list[list[str]],
    length_cliffords: list,
    gate_map: dict | None = None,
    variations: int = 1,
    seed: int | None = None,
) -> dict[str, tuple[list[tuple], ...]]:
    """Creates the two-qubit RB Clifford sequences of each pair as lists of gates.

    Each sequence draws its two-qubit Cliffords uniformly at random and ends with
    the Clifford that inverts them. Each Clifford takes the fewest two-qubit gates,
    then the fewest pulses, that the gates of `gate_map` allow. Every pair gets its own
    sequences.

    Arguments:
        qubit_pairs:
            List of [q0, q1] pairs to create the sequences for, passed by UID.
        length_cliffords:
            A list of RB sequence lengths (number of 2-qubit Cliffords).
        gate_map:
            Maps the native gates `sx`, `x` and `rz` and one two-qubit gate, `cz`,
            `cx` or `iswap`, to the quantum operations that implement them. Needs
            `sx`, `rz` and the two-qubit gate; `x` is optional. With `cx`, the
            sequences return to |00⟩ only if `rz(θ)` implements exp(-iθZ/2) and
            `sx` implements exp(-iπX/4), or both implement the inverses, and if
            `cx` takes its control qubit first. With `cz` and `iswap`, the
            directions of these rotations do not matter.
            Default: {"sx": "x90", "x": "x180", "rz": "rz", "cz": "cz"}.
        variations:
            Number of random sequences per sequence length.
        seed:
            The seed of the random sequences. The sequences of a pair depend only on
            the seed and the UIDs of its qubits.

    Returns:
        A dictionary of Clifford sequences, keyed by `"q0_uid-q1_uid"`. Each
            sequence is a list of `(operation, qubits, *parameters)` gates, where
            `operation` is the name of a quantum operation and `qubits` holds the
            positions in the pair of the qubits it acts on. A pair has one
            sequence per variation and length, ordered by variation and then by
            length: for `length_cliffords=[1, 5]` and `variations=2`, the
            lengths are 1, 5, 1, 5.

    Raises:
        ValueError:
            If `gate_map` names a gate other than `sx`, `x`, `rz`, `cz`, `cx` and
            `iswap`, lacks `sx` or `rz`, or does not name exactly one two-qubit
            gate.
    """
    gate_map = gate_map or {"sx": "x90", "x": "x180", "rz": "rz", "cz": "cz"}
    unsupported = set(gate_map) - {"sx", "x", "rz", *_TWO_QUBIT_GATES}
    if unsupported:
        raise ValueError(
            f"Unsupported gates {sorted(unsupported)} in the gate map. Two-qubit RB "
            f"supports the gates ['rz', 'sx', 'x'] and one of {list(_TWO_QUBIT_GATES)}."
        )
    two_qubit_gates = sorted(set(gate_map) & set(_TWO_QUBIT_GATES))
    if len(two_qubit_gates) != 1:
        raise ValueError(
            "The gate map must name exactly one of the two-qubit gates "
            f"{list(_TWO_QUBIT_GATES)}, not {two_qubit_gates}."
        )
    group = clifford_group(2, gate_map)
    rngs = {key: random_generator(seed, key) for key in map(_pair_key, qubit_pairs)}
    # The tuple is needed because the folder store serializes lists
    # through numpy, which cannot hold sequences of different lengths.
    return {
        _pair_key(pair): tuple(
            [
                (gate_map[gate.name], gate.qubits, *gate.params)
                for gate in group.random_sequence(length, rngs[_pair_key(pair)])
            ]
            for _ in range(variations)
            for length in length_cliffords
        )
        for pair in qubit_pairs
    }


@workflow.task(save=False)
def flatten_qubit_pairs(qpu: QPU, qubit_pairs: list[list[str]]) -> list[QuantumElement]:
    """Returns the qubits of `qubit_pairs` and the elements on the edges between them.

    [create_experiment][] passes this list to `@dsl.qubit_experiment`, which
    registers the signals of the qubits and of the couplers that the two-qubit
    gates drive.

    Arguments:
        qpu:
            The QPU, whose topology holds the edges between the qubits.
        qubit_pairs:
            List of [q0, q1] pairs, passed by UID.

    Returns:
        The qubits of all pairs, each followed by the quantum elements on the
            edges between them, without duplicates:
            ``[q0, q1, coupler_q0q1, q2, q3, coupler_q2q3, ...]``.
    """
    elements = {}
    for q0, q1 in qubit_pairs:
        elements.setdefault(q0, qpu[q0])
        elements.setdefault(q1, qpu[q1])
        for edge in qpu.topology.get_edges(q0, other_node=q1):
            if edge.quantum_element is not None:
                elements.setdefault(edge.quantum_element.uid, edge.quantum_element)
    return list(elements.values())


@workflow.task
@dsl.qubit_experiment
def create_experiment(
    qpu: QPU,
    qubits: QuantumElements,
    qubit_pairs: list[list[str]],
    clifford_sequences: dict[str, tuple[list[tuple], ...]],
    options: TwoQubitRBExperimentOptions | None = None,
) -> Experiment:
    """Creates a two-qubit randomized benchmarking experiment.

    Arguments:
        qpu:
            The qpu consisting of the original qubits and quantum operations.
        qubits:
            The qubits and couplers that [flatten_qubit_pairs][] returns.
            `@dsl.qubit_experiment` registers their signals.
        qubit_pairs:
            List of [q0, q1] qubit pairs to run the experiments on, passed by UID.
            The pairs must not share qubits.
        clifford_sequences:
            The RB sequences of each pair, keyed by `"q0_uid-q1_uid"`, as
            [generate_clifford_sequences][] returns them.
        options:
            The options for building the workflow.

    Returns:
        experiment:
            The generated LabOne Q experiment instance to be compiled and executed.

    Raises:
        ValueError:
            If two pairs share a qubit, if the `transition` option is not
            `"ge"`, or if the `averaging_mode` and `acquisition_type` options
            are not `SINGLE_SHOT` and `DISCRIMINATION`.
    """
    opts = TwoQubitRBExperimentOptions() if options is None else options
    if opts.transition != "ge":
        raise ValueError(
            "Two-qubit randomized benchmarking supports only the ge transition, "
            f"not {opts.transition!r}."
        )
    if (
        opts.averaging_mode != AveragingMode.SINGLE_SHOT
        or opts.acquisition_type != AcquisitionType.DISCRIMINATION
    ):
        raise ValueError(
            "Two-qubit randomized benchmarking needs single-shot, discriminated "
            "data, because its analysis counts the joint states of each shot. Set "
            "averaging_mode to AveragingMode.SINGLE_SHOT and acquisition_type to "
            "AcquisitionType.DISCRIMINATION."
        )
    pairs = [[qpu[q0], qpu[q1]] for q0, q1 in qubit_pairs]
    pair_qubits = [q for pair in pairs for q in pair]
    if len({q.uid for q in pair_qubits}) < len(pair_qubits):
        raise ValueError(
            "Qubit pairs must not share qubits, because the experiment plays all "
            "pairs at the same time."
        )
    indices = [
        SweepParameter(
            f"index_{_pair_key(pair)}",
            np.arange(len(clifford_sequences[_pair_key(pair)])),
        )
        for pair in qubit_pairs
    ]

    qop = qpu.quantum_operations
    # We will fix the length of the measure section to the longest section among
    # the qubits to allow the qubits to have different readout and/or
    # integration lengths.
    max_measure_section_length = qop.measure_section_length(pair_qubits)
    with dsl.acquire_loop_rt(
        count=opts.count,
        averaging_mode=opts.averaging_mode,
        acquisition_type=opts.acquisition_type,
        repetition_mode=opts.repetition_mode,
        repetition_time=opts.repetition_time,
        reset_oscillator_phase=opts.reset_oscillator_phase,
    ):
        with dsl.sweep(
            name="rb_sweep",
            parameter=indices,
            chunk_count=opts.chunk_count,
            auto_chunking=opts.auto_chunking,
        ):
            if opts.active_reset:
                qop.active_reset(
                    pair_qubits,
                    active_reset_states=opts.active_reset_states,
                    number_resets=opts.active_reset_repetitions,
                    measure_section_length=max_measure_section_length,
                )
            with dsl.section(name="main", alignment=SectionAlignment.RIGHT):
                with dsl.section(name="main_drive", alignment=SectionAlignment.RIGHT):
                    for uids, pair, index in zip(
                        qubit_pairs, pairs, indices, strict=True
                    ):
                        for q in pair:
                            qop.prepare_state.omit_section(q, "g")
                        with dsl.match(
                            name=f"cliffords_{_pair_key(uids)}", sweep_parameter=index
                        ):
                            for i, sequence in enumerate(
                                clifford_sequences[_pair_key(uids)]
                            ):
                                with dsl.case(i):
                                    for operation, positions, *params in sequence:
                                        qop[operation](
                                            *(pair[k] for k in positions), *params
                                        )
                with dsl.section(name="main_measure", alignment=SectionAlignment.LEFT):
                    for q in pair_qubits:
                        sec = qop.measure(q, dsl.handles.result_handle(q.uid))
                        sec.length = max_measure_section_length
                        qop.passive_reset(q)
        if opts.use_cal_traces:
            qop.calibration_traces.omit_section(
                qubits=pair_qubits,
                states=opts.cal_states,
                active_reset=opts.active_reset,
                active_reset_states=opts.active_reset_states,
                active_reset_repetitions=opts.active_reset_repetitions,
                measure_section_length=max_measure_section_length,
            )


def _pair_key(pair: list[str]) -> str:
    """Returns the key `"q0_uid-q1_uid"` of a pair of qubit UIDs."""
    return f"{pair[0]}-{pair[1]}"
