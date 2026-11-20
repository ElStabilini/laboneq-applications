# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0


"""Analysis for a two-qubit interleaved randomized benchmarking experiment.

The experiment is defined in `laboneq_applications.experiments`.

The single-shot readout results of the two qubits of each pair give the
probability P(00) that a sequence returns the pair to its initial state. A joint
fit models the standard sequences with A α^m + B and the interleaved ones with
A (α α_c)^m + B, sharing A and B. The decays give the error per Clifford,
3/4 (1 - α), and the error of the interleaved gate, 3/4 (1 - α_c), with the
systematic bounds of Magesan et al., Phys. Rev. Lett. 109, 080505 (2012).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import lmfit
import matplotlib.pyplot as plt
import numpy as np
from laboneq import workflow
from laboneq.simple import AveragingMode, dsl

from laboneq_applications.analysis.options import BasePlottingOptions
from laboneq_applications.core.validation import validate_result

if TYPE_CHECKING:
    import matplotlib as mpl
    from laboneq.workflow.tasks.run_experiment import RunExperimentResults

# The dimension of the state space of two qubits.
_D = 4
_DISCRIMINATION_THRESHOLD = 0.5


@workflow.workflow_options
class TwoQubitIRBTuneUpAnalysisWorkflowOptions:
    """Options for the two-qubit interleaved RB analysis workflow.

    Attributes:
        do_plotting:
            Whether to plot the data and the fit.
            Default: `True`.
    """

    do_plotting: bool = workflow.option_field(default=True)


@workflow.task_options
class ProcessRawDataOptions:
    """Options for the [calculate_survival_probabilities][] task.

    Attributes:
        averaging_mode:
            The averaging mode of the data. Only single-shot data can be
            analyzed.
            Default: `AveragingMode.SINGLE_SHOT`.
    """

    averaging_mode: AveragingMode = workflow.option_field(
        default=AveragingMode.SINGLE_SHOT, converter=AveragingMode
    )


@workflow.task_options(base_class=BasePlottingOptions)
class PlotIRBOptions:
    """Options for the [plot_irb][] task.

    Attributes:
        interleaved_gate:
            The interleaved gate, which the plot title names.
            Default: `"cz"`.
    """

    interleaved_gate: Literal["iswap", "cz", "cx"] = workflow.option_field(
        "cz",
        description="The interleaved gate, which the plot title names.",
    )


@workflow.workflow
def analysis_workflow(
    result: RunExperimentResults,
    qubit_pairs: list[list[str]],
    length_cliffords: list,
    variations: int,
    options: TwoQubitIRBTuneUpAnalysisWorkflowOptions | None = None,
) -> None:
    """The two-qubit interleaved randomized benchmarking analysis workflow.

    The workflow consists of the following steps:

    - [calculate_survival_probabilities][]
    - [fit_data][]
    - [extract_gate_errors][]
    - [plot_irb][]

    !!! version-changed "Changed in version 27.1.0"
        The analysis moved out of `contrib` and fits the data itself instead of
        with Qiskit Experiments. It takes the qubit pairs as UIDs instead of the
        QPU and the pairs, and returns the errors of each pair. The workflow is
        named `analysis_workflow` instead of `two qubit IRB analysis workflow`.

    Arguments:
        result:
            The experiment results returned by the `run_experiment` task.
        qubit_pairs:
            The qubit pairs the experiment was run on, passed by UID.
        length_cliffords:
            The Clifford-sequence lengths used in the experiment.
        variations:
            The number of random sequences per Clifford-sequence length.
        options:
            The options for building the workflow, passed as an instance of
            [TwoQubitIRBTuneUpAnalysisWorkflowOptions][]. See the docstring of
            that class for more details.

    Returns:
        WorkflowBuilder:
            The builder for the analysis workflow. The workflow returns the
            errors of each pair, as [extract_gate_errors][] returns them.
    """
    processed_data_dict = calculate_survival_probabilities(
        qubit_pairs, result, length_cliffords, variations
    )
    fit_results = fit_data(qubit_pairs, processed_data_dict)
    gate_errors = extract_gate_errors(qubit_pairs, fit_results)
    with workflow.if_(options.do_plotting):
        plot_irb(qubit_pairs, processed_data_dict, fit_results, gate_errors)
    workflow.return_(gate_errors)


@workflow.task
def calculate_survival_probabilities(
    qubit_pairs: list[list[str]],
    result: RunExperimentResults,
    length_cliffords: list,
    variations: int,
    options: ProcessRawDataOptions | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Calculates the probability P(00) after each sequence from single-shot data.

    Counts the shots in which both qubits of a pair end in their ground state.

    Arguments:
        qubit_pairs:
            The qubit pairs the experiment was run on, passed by UID.
        result:
            The experiment results returned by the `run_experiment` task.
        length_cliffords:
            The Clifford-sequence lengths used in the experiment.
        variations:
            The number of random sequences per Clifford-sequence length.
        options:
            The options for this task, passed as an instance of
            [ProcessRawDataOptions][].

    Returns:
        Dictionary keyed by `"q0_uid-q1_uid"`, holding for each pair:

            - `"sweep_points"`: the sequence lengths, `length_cliffords`;
            - `"standard"`: P(00) after the standard sequences, with one row per
              variation and one column per length;
            - `"interleaved"`: P(00) after the interleaved sequences, in the
              same layout.

    Raises:
        TypeError:
            If `result` is not an instance of `RunExperimentResults`.
        ValueError:
            If the data is not single-shot.
    """
    validate_result(result)
    opts = ProcessRawDataOptions() if options is None else options
    if opts.averaging_mode != AveragingMode.SINGLE_SHOT:
        raise ValueError(
            "Only data acquired with options.averaging_mode(AveragingMode.SINGLE_SHOT) "
            "can be analyzed in this workflow."
        )

    processed_data_dict = {}
    for q0, q1 in qubit_pairs:
        # One row per shot and one column per sequence; discriminated states are 0 or 1.
        ground = [
            np.atleast_2d(np.real(result[dsl.handles.result_handle(q)].data))
            < _DISCRIMINATION_THRESHOLD
            for q in (q0, q1)
        ]
        survival = np.mean(ground[0] & ground[1], axis=0).reshape(
            variations, len(length_cliffords), 2
        )
        processed_data_dict[f"{q0}-{q1}"] = {
            "sweep_points": np.asarray(length_cliffords),
            "standard": survival[..., 0],
            "interleaved": survival[..., 1],
        }
    return processed_data_dict


@workflow.task
def fit_data(
    qubit_pairs: list[list[str]],
    processed_data_dict: dict[str, dict[str, np.ndarray]],
) -> dict[str, lmfit.model.ModelResult]:
    """Fits the standard and interleaved decays of each pair together.

    Fits A α^m + B to the standard sequences and A (α α_c)^m + B to the
    interleaved ones, sharing the amplitude A and the offset B.

    Arguments:
        qubit_pairs:
            The qubit pairs the experiment was run on, passed by UID.
        processed_data_dict:
            The probabilities that [calculate_survival_probabilities][] returns.

    Returns:
        The fit result of each pair whose fit succeeds, keyed by
            `"q0_uid-q1_uid"`. Its parameters are `amplitude`, `offset`, `alpha`
            and `alpha_c`.
    """
    fit_results = {}
    for q0, q1 in qubit_pairs:
        key = f"{q0}-{q1}"
        data = processed_data_dict[key]
        lengths = np.broadcast_to(data["sweep_points"], data["standard"].shape)
        try:
            fit_results[key] = _fit_decays(
                lengths.ravel(), data["standard"].ravel(), data["interleaved"].ravel()
            )
        except ValueError as err:
            workflow.comment(f"Fit failed for {key}: {err}.")
    return fit_results


def _fit_decays(
    lengths: np.ndarray, standard: np.ndarray, interleaved: np.ndarray
) -> lmfit.model.ModelResult:
    """Fits the decays of `standard` and `interleaved` over `lengths` together."""
    offset = 1 / _D
    alpha = _decay_guess(lengths, standard, offset)
    alpha_c = np.clip(_decay_guess(lengths, interleaved, offset) / alpha, 0.5, 1)
    amplitude = np.clip(np.max(standard) - offset, 0.05, 1)
    model = lmfit.Model(_irb_model, independent_vars=["m", "interleaved"])
    params = model.make_params(
        amplitude={"value": amplitude, "min": 0, "max": 1},
        offset={"value": offset, "min": 0, "max": 1},
        alpha={"value": alpha, "min": 0, "max": 1},
        alpha_c={"value": alpha_c, "min": 0, "max": 1},
    )
    flags = np.repeat([False, True], len(lengths))
    return model.fit(
        np.concatenate([standard, interleaved]),
        params,
        m=np.concatenate([lengths, lengths]),
        interleaved=flags,
    )


def _irb_model(
    m: np.ndarray,
    interleaved: np.ndarray,
    amplitude: float,
    offset: float,
    alpha: float,
    alpha_c: float,
) -> np.ndarray:
    """Returns P(00) after `m` Cliffords, for interleaved sequences where set."""
    return amplitude * (alpha * np.where(interleaved, alpha_c, 1.0)) ** m + offset


def _decay_guess(lengths: np.ndarray, data: np.ndarray, offset: float) -> float:
    """Returns the decay per Clifford from the mean data at the shortest and
    longest length.
    """
    shortest, longest = lengths.min(), lengths.max()
    start = np.mean(data[lengths == shortest]) - offset
    end = np.mean(data[lengths == longest]) - offset
    if longest == shortest or start <= 0 or end <= 0:
        return 0.9
    return float(np.clip((end / start) ** (1 / (longest - shortest)), 0.5, 0.9999))


@workflow.task
def extract_gate_errors(
    qubit_pairs: list[list[str]],
    fit_results: dict[str, lmfit.model.ModelResult],
) -> dict[str, dict[str, float | tuple[float, float]]]:
    """Extracts the error per Clifford and the error of the interleaved gate.

    The error per Clifford is 3/4 (1 - α) and the error of the interleaved gate
    3/4 (1 - α_c), where α and α_c are the fitted decays. The bounds of the
    interleaved-gate error follow Eq. (5) of Magesan et al., Phys. Rev. Lett.
    109, 080505 (2012).

    Arguments:
        qubit_pairs:
            The qubit pairs the experiment was run on, passed by UID.
        fit_results:
            The fit results that [fit_data][] returns.

    Returns:
        The errors of each pair whose fit succeeded, keyed by `"q0_uid-q1_uid"`:

            ```python
            {
                "error_per_clifford": float,
                "error_per_clifford_stderr": float,
                "interleaved_gate_error": float,
                "interleaved_gate_error_stderr": float,
                "interleaved_gate_error_bounds": (float, float),
            }
            ```

            A standard error is NaN when the fit cannot estimate it.
    """
    scale = (_D - 1) / _D
    gate_errors = {}
    for q0, q1 in qubit_pairs:
        key = f"{q0}-{q1}"
        if key not in fit_results:
            continue
        params = fit_results[key].params
        alpha, alpha_c = params["alpha"], params["alpha_c"]
        gate_error = scale * (1 - alpha_c.value)
        systematic_error = _systematic_error(alpha.value, alpha_c.value)
        gate_errors[key] = {
            "error_per_clifford": float(scale * (1 - alpha.value)),
            "error_per_clifford_stderr": float(scale * _stderr(alpha)),
            "interleaved_gate_error": float(gate_error),
            "interleaved_gate_error_stderr": float(scale * _stderr(alpha_c)),
            "interleaved_gate_error_bounds": (
                float(gate_error - systematic_error),
                float(gate_error + systematic_error),
            ),
        }
    return gate_errors


def _systematic_error(alpha: float, alpha_c: float) -> float:
    """Returns the smaller bound of Eq. (5) of Magesan et al. on the systematic error."""
    first = (_D - 1) / _D * (abs(alpha - alpha_c) + 1 - alpha)
    if alpha <= 0:
        # The second bound diverges.
        return first
    second = (
        2 * (_D**2 - 1) * (1 - alpha) / (alpha * _D**2)
        + 4 * np.sqrt(1 - alpha) * np.sqrt(_D**2 - 1) / alpha
    )
    return min(first, second)


def _stderr(parameter: lmfit.Parameter) -> float:
    """Returns the standard error of `parameter`, or NaN if the fit has none."""
    return np.nan if parameter.stderr is None else parameter.stderr


@workflow.task
def plot_irb(
    qubit_pairs: list[list[str]],
    processed_data_dict: dict[str, dict[str, np.ndarray]],
    fit_results: dict[str, lmfit.model.ModelResult],
    gate_errors: dict[str, dict[str, float | tuple[float, float]]],
    options: PlotIRBOptions | None = None,
) -> dict[str, mpl.figure.Figure]:
    """Plots P(00) of the standard and interleaved sequences of each pair.

    Shows every sequence, the mean over the variations, the fit and the errors.

    Arguments:
        qubit_pairs:
            The qubit pairs the experiment was run on, passed by UID.
        processed_data_dict:
            The probabilities that [calculate_survival_probabilities][] returns.
        fit_results:
            The fit results that [fit_data][] returns.
        gate_errors:
            The errors that [extract_gate_errors][] returns.
        options:
            The options for this task, passed as an instance of [PlotIRBOptions][].

    Returns:
        The figure of each pair, keyed by `"q0_uid-q1_uid"`.
    """
    opts = PlotIRBOptions() if options is None else options
    figures = {}
    for q0, q1 in qubit_pairs:
        key = f"{q0}-{q1}"
        data = processed_data_dict[key]
        lengths = data["sweep_points"]
        fig, ax = plt.subplots()
        ax.set_title(f"IRB | Interleaved: {opts.interleaved_gate} | Qubits: {key}")
        ax.set_xlabel("Number of Cliffords")
        ax.set_ylabel("P(00)")
        for kind, color in (("standard", "C0"), ("interleaved", "C1")):
            values = data[kind]
            ax.plot(
                np.broadcast_to(lengths, values.shape).ravel(),
                values.ravel(),
                "o",
                color=color,
                alpha=0.3,
            )
            ax.plot(lengths, values.mean(axis=0), "o", color=color, label=kind)
            if key in fit_results:
                fine = np.linspace(lengths.min(), lengths.max(), 501)
                ax.plot(
                    fine,
                    fit_results[key].eval(
                        m=fine, interleaved=np.full(fine.shape, kind == "interleaved")
                    ),
                    "-",
                    color=color,
                )
        if key in gate_errors:
            errors = gate_errors[key]
            low, high = errors["interleaved_gate_error_bounds"]
            ax.text(
                0,
                -0.15,
                f"error per Clifford = {errors['error_per_clifford']:.4f} $\\pm$ "
                f"{errors['error_per_clifford_stderr']:.4f}\n"
                f"interleaved gate error = {errors['interleaved_gate_error']:.4f} "
                f"$\\pm$ {errors['interleaved_gate_error_stderr']:.4f}, "
                f"bounds [{low:.4f}, {high:.4f}]",
                ha="left",
                va="top",
                transform=ax.transAxes,
            )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

        if opts.save_figures:
            workflow.save_artifact(f"IRB_{key}", fig)
        if opts.close_figures:
            plt.close(fig)
        figures[key] = fig
    return figures
