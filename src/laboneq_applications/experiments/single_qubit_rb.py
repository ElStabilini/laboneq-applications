# Copyright 2024 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""This module defines the single-qubit randomized benchmarking experiment.

In this experiment, we apply sequences of random Clifford gates of increasing
length to a qubit, each followed by the recovery gate that returns the qubit to
its initial state. The decay of the return probability with the sequence length
gives the average error of the Clifford gates.

The experiment has the following pulse sequence:

    qb --- [ prep transition ] --- [ clifford sequence ] --- [ recovery gate ] ---
    [ measure ]

If multiple qubits are passed to the `run` workflow, the above pulses are applied
in parallel on all the qubits. A different random Clifford sequence is played on
each qubit. Shorter sequences start later, so that every sequence ends right
before the measurement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from laboneq.dsl.quantum import QuantumParameters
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

from laboneq_applications.analysis.single_qubit_rb import (
    analysis_workflow,
)
from laboneq_applications.conversion import as_quantum_element_list
from laboneq_applications.core._clifford import clifford_group, random_generator
from laboneq_applications.experiments.options import (
    TuneupExperimentOptions,
    TuneUpWorkflowOptions,
)
from laboneq_applications.tasks import (
    temporary_qpu,
    temporary_quantum_elements_from_qpu,
)

if TYPE_CHECKING:
    from laboneq.dsl.quantum.qpu import QPU
    from laboneq.dsl.session import Session

    from laboneq_applications.core._clifford import Gate
    from laboneq_applications.typing import QuantumElements


@workflow.workflow(name="single_qubit_rb")
def experiment_workflow(
    session: Session,
    qpu: QPU,
    qubits: list[str] | str,
    *,
    length_cliffords: list,
    variations: int = 1,
    seed: int | None = None,
    gate_map: dict | None = None,
    temporary_parameters: dict[str, dict | QuantumParameters] | None = None,
    options: TuneUpWorkflowOptions | None = None,
) -> None:
    """The Randomized Benchmarking Workflow for single qubits.

    The workflow consists of the following steps:

    - [generate_clifford_sequences][]
    - [create_experiment][]
    - [compile_experiment][]
    - [run_experiment][]
    - [analysis_workflow][]

    !!! version-changed "Changed in version 27.1.0"
        The experiment moved out of `contrib` and no longer needs Qiskit.

        - The workflow is named `single_qubit_rb` instead of
          `single_qubit_randomized_benchmarking`.
        - Each qubit plays its own random Clifford sequences instead of the same
          ones.
        - The same `seed` gives different sequences than before.
        - `gate_map` accepts only the gates `sx`, `x` and `rz`.
        - Its operations play on the transition of the `transition` option, which
          they take as the keyword argument `transition`.
        - [generate_clifford_sequences][] takes the qubits as its first argument,
          returns the sequences per qubit UID and no longer takes `options`.

    !!! version-changed "Changed in version 26.10.0"
        The experiment no longer routes its Clifford sequences through OpenQASM.
        `create_sq_rb_qasm` is now `generate_clifford_sequences`, returns the
        gates themselves and applies the default `gate_map` itself, so
        `add_qasm_operations` and `get_gate_map` are gone.

    !!! version-removed "Removed in version 26.7.0"
        The `qubits` argument of type `QuantumElements` has been removed.
        Please pass `qubits` of type `list[str] | str` instead, i.e., the quantum
        element UIDs instead of the quantum element instances.

    !!! version-changed "Changed in version 26.4.0"
        All arguments apart from `session`, `qpu`, and `qubits` are now keyword
        arguments.

    !!! version-changed "Changed in version 26.1.0"
        The `temporary_parameters` positional argument was added in the
        penultimate position. Note that this is a breaking change if
        calling the experiment workflow with the `options` positional argument.

    Arguments:
        session:
            The connected session to use for running the experiment.
        qpu:
            The qpu consisting of the original qubits and quantum operations.
        qubits:
            The qubits to run the experiments on, passed by UID. May be either a single
            qubit or a list of qubits.
        length_cliffords:
            list of numbers of Clifford gates to sweep
        variations:
            Number of random seeds for RB.
        seed:
            The seed of the random sequences. The sequences of a qubit depend only
            on the seed and the qubit UID.
            Default is None and provides a random seed.
        gate_map:
            Maps the native gates `sx`, `x` and `rz` to the quantum operations that
            implement them. Needs `sx` and `rz`; `x` is optional. The operations
            take the transition of the experiment as the keyword argument
            `transition`.
            Default: {"sx": "x90", "x": "x180", "rz": "rz"}.
        temporary_parameters:
            The temporary parameters to update the qubits with.
        options:
            The options for building the workflow.
            In addition to options from
            [WorkflowOptions][laboneq.workflow.WorkflowOptions], the following
            custom options are supported:

            - create_experiment: The options for creating the experiment.

    Returns:
        result:
            The result of the workflow.

    Example:
        ```python
        options = experiment_workflow.options()
        options.count(10)
        options.transition("ge")
        # QPU from a two-qubit device setup
        qpu = QPU(
            quantum_elements=TunableTransmonQubit.from_device_setup(setup),
            quantum_operations=TunableTransmonOperations(),
        )
        result = experiment_workflow(
            session=session,
            qpu=qpu,
            qubits=["q0", "q1"],
            length_cliffords=[1, 5, 10, 20, 50],
            variations=5,
            options=options,
        ).run()
        ```
    """
    temp_qpu = temporary_qpu(qpu, temporary_parameters)
    temp_qubits = temporary_quantum_elements_from_qpu(temp_qpu, qubits)
    clifford_sequences = generate_clifford_sequences(
        temp_qubits,
        length_cliffords=length_cliffords,
        gate_map=gate_map,
        variations=variations,
        seed=seed,
    )
    exp = create_experiment(temp_qpu, temp_qubits, clifford_sequences)
    compiled_exp = compile_experiment(session, exp)
    result = run_experiment(session, compiled_exp)
    with workflow.if_(options.do_analysis):
        analysis_workflow(result, temp_qubits, length_cliffords, variations)
    workflow.return_(result)


@workflow.task
def generate_clifford_sequences(
    qubits: QuantumElements,
    length_cliffords: list,
    gate_map: dict | None = None,
    variations: int = 1,
    seed: int | None = None,
) -> dict[str, tuple[list[tuple], ...]]:
    """Creates the RB Clifford sequences for each qubit.

    Each sequence draws its Cliffords uniformly at random and ends with the
    Clifford that inverts them. Each Clifford takes the fewest pulses that the
    gates of `gate_map` allow. A sequence drops the `rz` gates before its first
    pulse, because Z rotations of the prepared state do not change the measured
    populations. Every qubit gets its own sequences.

    Arguments:
        qubits:
            The qubits to create the sequences for. May be either a single
            qubit or a list of qubits.
        length_cliffords:
            A list of RB sequences lengths.
        gate_map:
            Maps the native gates `sx`, `x` and `rz` to the quantum operations that
            implement them. Needs `sx` and `rz`; `x` is optional. The operations
            take the transition of the experiment as the keyword argument
            `transition`.
            Default: {"sx": "x90", "x": "x180", "rz": "rz"}.
        variations:
            Number of samples to generate for each sequence length.
        seed:
            The seed of the random sequences. The sequences of a qubit depend only
            on the seed and the qubit UID.

    Returns:
        A dictionary of Clifford sequences, keyed by qubit UID. Each sequence is
            a list of `(operation, *parameters)` gates, where `operation` is the
            name of a quantum operation. A qubit has one sequence per variation
            and length, ordered by variation and then by length: for
            `length_cliffords=[1, 5]` and `variations=2`, the lengths are 1, 5,
            1, 5.

    Raises:
        ValueError:
            If `gate_map` names a gate other than `sx`, `x` and `rz`, or lacks
            `sx` or `rz`.
    """
    gate_map = gate_map or {"sx": "x90", "x": "x180", "rz": "rz"}
    group = clifford_group(1, gate_map)
    qubits = as_quantum_element_list(qubits)
    rngs = {q.uid: random_generator(seed, q.uid) for q in qubits}
    # The tuple is needed because the folder store serializes lists
    # through numpy, which cannot hold sequences of different lengths.
    return {
        q.uid: tuple(
            [
                (gate_map[gate.name], *gate.params)
                for gate in _strip_leading_rz(
                    group.random_sequence(length, rngs[q.uid])
                )
            ]
            for _ in range(variations)
            for length in length_cliffords
        )
        for q in qubits
    }


def _strip_leading_rz(gates: list[Gate]) -> list[Gate]:
    """Returns `gates` from the first pulse on, or no gates if none is a pulse.

    Z rotations before the first pulse do not change the measured populations,
    so dropping them leaves the result unchanged on every backend. On ZQCS with
    `transition="ef"`, they also fail to compile. There, a pulse on the ge drive
    line prepares the e state, and the ge and ef lines of a qubit share one
    channel. The channel needs a gap between that pulse and the first ef pulse
    to apply the phase change of an `rz` and switch to the oscillator of the ef
    line. A phase change also needs an ef pulse after it, so a sequence of only
    `rz` gates fails too.
    """
    first = next((i for i, gate in enumerate(gates) if gate.name != "rz"), len(gates))
    return gates[first:]


@workflow.task
@dsl.qubit_experiment
def create_experiment(
    qpu: QPU,
    qubits: QuantumElements,
    clifford_sequences: dict[str, tuple[list[tuple], ...]],
    options: TuneupExperimentOptions | None = None,
) -> Experiment:
    """Creates a single-qubit randomized benchmarking experiment.

    Arguments:
        qpu:
            The qpu consisting of the original qubits and quantum operations.
        qubits:
            The qubits to run the experiments on. May be either a single
            qubit or a list of qubits.
        clifford_sequences:
            The RB sequences of each qubit that [generate_clifford_sequences][]
            returns.
        options:
            The options for building the workflow.
            In addition to options from
            [WorkflowOptions][laboneq.workflow.WorkflowOptions], the following
            custom options are supported:

            - create_experiment: The options for creating the experiment.

    Returns:
        experiment:
            The generated LabOne Q experiment instance to be compiled and executed.

    Raises:
        ValueError:
            If the quantum operations cannot prepare the initial state of the
            transition or one of the calibration states.

    Example:
        ```python
        options = TuneupExperimentOptions()
        options.count = 10
        # QPU from a two-qubit device setup
        qpu = QPU(
            quantum_elements=TunableTransmonQubit.from_device_setup(setup),
            quantum_operations=TunableTransmonOperations(),
        )
        q0, q1 = qpu["q0"], qpu["q1"]
        clifford_sequences = generate_clifford_sequences(
            [q0, q1],
            length_cliffords=[1, 5, 10, 20, 50],
            variations=5,
        )
        create_experiment(
            qpu=qpu,
            qubits=[q0, q1],
            clifford_sequences=clifford_sequences,
            options=options,
        )
        ```
    """
    opts = TuneupExperimentOptions() if options is None else options
    qubits = as_quantum_element_list(qubits)
    indices = [
        SweepParameter(f"index_{q.uid}", np.arange(len(clifford_sequences[q.uid])))
        for q in qubits
    ]

    qop = qpu.quantum_operations
    # We will fix the length of the measure section to the longest section among
    # the qubits to allow the qubits to have different readout and/or
    # integration lengths.
    max_measure_section_length = qop.measure_section_length(qubits)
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
                    qubits,
                    active_reset_states=opts.active_reset_states,
                    number_resets=opts.active_reset_repetitions,
                    measure_section_length=max_measure_section_length,
                )
            with dsl.section(name="main", alignment=SectionAlignment.RIGHT):
                with dsl.section(name="main_drive", alignment=SectionAlignment.RIGHT):
                    for q, index in zip(qubits, indices, strict=True):
                        qop.prepare_state.omit_section(q, opts.transition[0])
                        with dsl.match(
                            name=f"cliffords_{q.uid}", sweep_parameter=index
                        ):
                            for i, sequence in enumerate(clifford_sequences[q.uid]):
                                with dsl.case(i):
                                    for operation, *params in sequence:
                                        qop[operation](
                                            q, *params, transition=opts.transition
                                        )
                with dsl.section(name="main_measure", alignment=SectionAlignment.LEFT):
                    for q in qubits:
                        sec = qop.measure(q, dsl.handles.result_handle(q.uid))
                        sec.length = max_measure_section_length
                        qop.passive_reset(q)
        if opts.use_cal_traces:
            qop.calibration_traces.omit_section(
                qubits=qubits,
                states=opts.cal_states,
                active_reset=opts.active_reset,
                active_reset_states=opts.active_reset_states,
                active_reset_repetitions=opts.active_reset_repetitions,
                measure_section_length=max_measure_section_length,
            )
