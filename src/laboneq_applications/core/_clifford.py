# Copyright 2026 Zurich Instruments AG
# SPDX-License-Identifier: Apache-2.0

"""The Clifford group on a few qubits, decomposed into native gates.

A Clifford is stored as a tableau: the images of the Pauli generators, with
their signs. A cheapest-path search over the group, whose edges apply one native
gate, finds every Clifford together with its cheapest decomposition. The search
covers the one- and two-qubit groups, of 24 and 11520 elements.
"""

from __future__ import annotations

import functools
import heapq
import itertools
import math
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator


class Pauli(NamedTuple):
    """The Pauli operator i^phase X^x Z^z, where bit j of x and z acts on qubit j."""

    phase: int
    x: int
    z: int


class Gate(NamedTuple):
    """A native gate on the given qubits."""

    name: str
    qubits: tuple[int, ...]
    params: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class Clifford:
    """A Clifford operator, stored as its tableau.

    Unitaries that differ only by a global phase e^(iφ) have the same tableau,
    since the phase cancels in C P C†, and are the same Clifford here.

    Attributes:
        images:
            The images of X on qubits 0 to n-1, followed by those of Z.
    """

    images: tuple[Pauli, ...]

    @classmethod
    def identity(cls, num_qubits: int) -> Clifford:
        """Returns the identity on `num_qubits` qubits."""
        return cls(
            tuple(Pauli(0, 1 << q, 0) for q in range(num_qubits))
            + tuple(Pauli(0, 0, 1 << q) for q in range(num_qubits))
        )

    @property
    def num_qubits(self) -> int:
        """The number of qubits."""
        return len(self.images) // 2

    def conjugate(self, pauli: Pauli) -> Pauli:
        """Returns the image of `pauli` under this Clifford."""
        n = self.num_qubits
        image = Pauli(pauli.phase, 0, 0)
        for q in range(n):
            if pauli.x >> q & 1:
                image = _multiply(image, self.images[q])
        for q in range(n):
            if pauli.z >> q & 1:
                image = _multiply(image, self.images[n + q])
        return image

    def then(self, other: Clifford) -> Clifford:
        """Returns the Clifford that applies this Clifford, then `other`."""
        return Clifford(tuple(other.conjugate(image) for image in self.images))

    def inverse(self) -> Clifford:
        """Returns the inverse.

        Takes time exponential in the number of qubits.
        """
        n = self.num_qubits
        preimages = {}
        for x, z in itertools.product(range(1 << n), repeat=2):
            image = self.conjugate(Pauli(0, x, z))
            preimages[image.x, image.z] = Pauli(-image.phase % 4, x, z)
        return Clifford(tuple(preimages[p.x, p.z] for p in Clifford.identity(n).images))


class CliffordGroup:
    """The Clifford group on `num_qubits` qubits.

    Decomposes every Clifford into the native `gates` at the lowest cost. The
    cost counts two-qubit gates (`cz`, `cx` and `iswap`) first, then pulses
    (`sx` and `x`), then virtual `rz` gates.

    Raises:
        ValueError:
            If `num_qubits` is not 1 or 2, or if `gates` names a gate that does
            not act on `num_qubits` qubits, or does not generate the group.
    """

    def __init__(self, num_qubits: int, gates: Collection[str]) -> None:
        if num_qubits not in (1, 2):
            raise ValueError(
                f"Supports the Clifford groups on 1 and 2 qubits, not {num_qubits}."
            )
        supported = {"sx", "x", "rz"} | (
            _TWO_QUBIT_GATES.keys() if num_qubits > 1 else set()
        )
        unsupported = set(gates) - supported
        if unsupported:
            raise ValueError(
                f"Unsupported native gates {sorted(unsupported)} on {num_qubits} "
                f"qubits. Supported gates: {sorted(supported)}."
            )
        self._num_qubits = num_qubits
        self._decompositions = _cheapest_decompositions(num_qubits, gates)
        if len(self._decompositions) != _group_order(num_qubits):
            raise ValueError(
                f"The gates {sorted(gates)} do not generate the "
                f"{num_qubits}-qubit Clifford group."
            )
        self._cliffords = tuple(self._decompositions)

    def __len__(self) -> int:
        return len(self._cliffords)

    def __iter__(self) -> Iterator[Clifford]:
        return iter(self._cliffords)

    def __getitem__(self, index: int) -> Clifford:
        return self._cliffords[index]

    def decompose(self, clifford: Clifford) -> tuple[Gate, ...]:
        """Returns the native gates that implement `clifford`, in the order applied."""
        return self._decompositions[clifford]

    def sample(self, length: int, rng: np.random.Generator) -> list[Clifford]:
        """Returns `length` Cliffords drawn uniformly at random."""
        return [self._cliffords[i] for i in rng.integers(len(self), size=length)]

    def recovery(self, cliffords: Iterable[Clifford]) -> Clifford:
        """Returns the Clifford that inverts `cliffords`, applied in order."""
        return functools.reduce(
            Clifford.then, cliffords, Clifford.identity(self._num_qubits)
        ).inverse()

    def random_cliffords(self, length: int, rng: np.random.Generator) -> list[Clifford]:
        """Returns `length` uniformly random Cliffords and the Clifford that inverts them."""
        cliffords = self.sample(length, rng)
        return [*cliffords, self.recovery(cliffords)]

    def random_sequence(self, length: int, rng: np.random.Generator) -> list[Gate]:
        """Returns the native gates of [random_cliffords][], in the order applied."""
        return [
            gate
            for clifford in self.random_cliffords(length, rng)
            for gate in self._decompositions[clifford]
        ]


def clifford_group(num_qubits: int, gates: Collection[str]) -> CliffordGroup:
    """Returns the [CliffordGroup][] on `num_qubits` qubits, decomposed into `gates`.

    Builds the group once for each number of qubits and set of gates.
    """
    return _cached_clifford_group(num_qubits, frozenset(gates))


@functools.cache
def _cached_clifford_group(num_qubits: int, gates: frozenset[str]) -> CliffordGroup:
    return CliffordGroup(num_qubits, gates)


def gate_clifford(gate: Gate, num_qubits: int) -> Clifford:
    """Returns the Clifford that the native `gate` applies on `num_qubits` qubits."""
    images = list(Clifford.identity(num_qubits).images)
    if gate.name in _TWO_QUBIT_GATES:
        x_images, z_images = _TWO_QUBIT_GATES[gate.name]
    else:
        x_images, z_images = _SINGLE_QUBIT_IMAGES[gate.name, gate.params]
    for q, x_image, z_image in zip(gate.qubits, x_images, z_images, strict=True):
        images[q] = _place(x_image, gate.qubits)
        images[num_qubits + q] = _place(z_image, gate.qubits)
    return Clifford(tuple(images))


def random_generator(seed: int | None, key: str) -> np.random.Generator:
    """Returns a random generator for the sequences of `key`, such as a qubit UID.

    With a `seed`, the generator depends only on `seed` and `key`, so the
    sequences of one qubit do not change when other qubits are added or removed.
    Without a seed, every generator draws fresh entropy.
    """
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng([seed, zlib.crc32(key.encode())])


# Costs of the native gates: two-qubit gates, pulses, virtual gates.
_COSTS = {
    "cz": (1, 0, 0),
    "cx": (1, 0, 0),
    "iswap": (1, 0, 0),
    "sx": (0, 1, 0),
    "x": (0, 1, 0),
    "rz": (0, 0, 1),
}

# Single-qubit native gates, with the images of X and Z.
_SINGLE_QUBIT_GATES = (
    ("sx", (), Pauli(0, 1, 0), Pauli(3, 1, 1)),  # Z -> -Y
    ("x", (), Pauli(0, 1, 0), Pauli(2, 0, 1)),  # Z -> -Z
    ("rz", (math.pi / 2,), Pauli(1, 1, 1), Pauli(0, 0, 1)),  # X -> Y
    ("rz", (-math.pi / 2,), Pauli(3, 1, 1), Pauli(0, 0, 1)),  # X -> -Y
    ("rz", (math.pi,), Pauli(2, 1, 0), Pauli(0, 0, 1)),  # X -> -X
)
_SINGLE_QUBIT_IMAGES: dict[
    tuple[str, tuple[float, ...]], tuple[tuple[Pauli, ...], tuple[Pauli, ...]]
] = {
    (name, params): ((x_image,), (z_image,))
    for name, params, x_image, z_image in _SINGLE_QUBIT_GATES
}

# Two-qubit native gates on the qubits (a, b), with the images of X_a and X_b, and
# of Z_a and Z_b. Bit 0 of an image acts on a, bit 1 on b.
_TWO_QUBIT_GATES: dict[str, tuple[tuple[Pauli, ...], tuple[Pauli, ...]]] = {
    "cz": (
        (Pauli(0, 0b01, 0b10), Pauli(0, 0b10, 0b01)),  # X_a -> X_a Z_b
        (Pauli(0, 0, 0b01), Pauli(0, 0, 0b10)),
    ),
    "cx": (
        (Pauli(0, 0b11, 0), Pauli(0, 0b10, 0)),  # X_a -> X_a X_b
        (Pauli(0, 0, 0b01), Pauli(0, 0, 0b11)),  # Z_b -> Z_a Z_b
    ),
    "iswap": (
        (Pauli(1, 0b10, 0b11), Pauli(1, 0b01, 0b11)),  # X_a -> Z_a Y_b
        (Pauli(0, 0, 0b10), Pauli(0, 0, 0b01)),  # Z_a -> Z_b
    ),
}


def _cheapest_decompositions(
    num_qubits: int, gates: Collection[str]
) -> dict[Clifford, tuple[Gate, ...]]:
    """Returns every Clifford that `gates` generate, with its cheapest decomposition.

    Runs Dijkstra's algorithm from the identity. Ties go to the gate that comes
    first in `_native_gates`, so the result does not depend on the order of `gates`.
    """
    native_gates = _native_gates(num_qubits, gates)
    decompositions: dict[Clifford, tuple[Gate, ...]] = {}
    tie_breaker = itertools.count()
    queue: list[tuple[tuple[int, ...], int, Clifford, tuple[Gate, ...]]] = [
        ((0, 0, 0), next(tie_breaker), Clifford.identity(num_qubits), ())
    ]
    while queue:
        cost, _, clifford, decomposition = heapq.heappop(queue)
        if clifford in decompositions:
            continue
        decompositions[clifford] = decomposition
        for gate, gate_clifford in native_gates:
            successor = clifford.then(gate_clifford)
            if successor not in decompositions:
                successor_cost = tuple(
                    a + b for a, b in zip(cost, _COSTS[gate.name], strict=True)
                )
                heapq.heappush(
                    queue,
                    (
                        successor_cost,
                        next(tie_breaker),
                        successor,
                        (*decomposition, gate),
                    ),
                )
    return decompositions


def _native_gates(
    num_qubits: int, gates: Collection[str]
) -> list[tuple[Gate, Clifford]]:
    """Returns every placement of the native `gates` on the qubits, with its Clifford."""
    placements = [
        Gate(name, (q,), params)
        for q in range(num_qubits)
        for name, params, *_ in _SINGLE_QUBIT_GATES
        if name in gates
    ] + [
        Gate(name, (a, b))
        for name in _TWO_QUBIT_GATES
        if name in gates
        for a, b in itertools.combinations(range(num_qubits), 2)
    ]
    return [(gate, gate_clifford(gate, num_qubits)) for gate in placements]


def _multiply(left: Pauli, right: Pauli) -> Pauli:
    """Returns the product `left` `right`."""
    # Moving Z^z of `left` past X^x of `right` gives a sign per shared qubit.
    sign = 2 * (left.z & right.x).bit_count()
    return Pauli(
        (left.phase + right.phase + sign) % 4, left.x ^ right.x, left.z ^ right.z
    )


def _place(pauli: Pauli, qubits: tuple[int, ...]) -> Pauli:
    """Returns `pauli` with its bit i acting on `qubits[i]`."""
    x = sum(1 << q for i, q in enumerate(qubits) if pauli.x >> i & 1)
    z = sum(1 << q for i, q in enumerate(qubits) if pauli.z >> i & 1)
    return Pauli(pauli.phase, x, z)


def _group_order(num_qubits: int) -> int:
    """Returns the number of Cliffords on `num_qubits` qubits."""
    return 2 ** (num_qubits**2 + 2 * num_qubits) * math.prod(
        4**j - 1 for j in range(1, num_qubits + 1)
    )
