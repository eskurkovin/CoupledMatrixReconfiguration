"""Generate numerically realizable coupling-matrix topologies.

Each topology is constructed from the reference matrix of the same order. A
short sequence of Givens similarity transformations is applied to resonators
2..N-1 while the source/load resonators stay fixed. Every rotation is chosen
to eliminate an existing coupling. The topology is then read from the support
of ``Q.T @ M_ext @ Q``.

This is stronger than checking that a random graph is connected or planar: the
matrix produced during generation is a numerical witness that the topology is
reachable from the reference filter by an orthogonal similarity transform.
"""

from __future__ import annotations

import argparse
import math
import random
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


# Main settings. Change EXAMPLES_PER_ORDER and run this file again when a
# different number of examples is needed.
ORDERS = (8, 10, 12, 14, 16, 18, 20)
EXAMPLES_PER_ORDER = 50
RANDOM_SEED = 20260817
TARGET_ERROR = 1e-12
MAX_ROTATIONS = 4
MAX_RESONATOR_DEGREE = 6
MIN_ROTATION_ANGLE = 0.08
MAX_ROTATION_ANGLE = math.pi / 2 - MIN_ROTATION_ANGLE
OUTPUT_FILE = Path(__file__).with_name("topology_examples_generated.py")

REFERENCE_MATRIX_FILES = {
    8: "MatrixExamples/filter-8-izotov.txt",
    10: "MatrixExamples/10-order.txt",
    12: "MatrixExamples/12-order.txt",
    14: "MatrixExamples/14-order.txt",
    16: "MatrixExamples/16-order.txt",
    18: "MatrixExamples/18-order.txt",
    20: "MatrixExamples/20-order.txt"
}

Node = int | str
Link = tuple[Node, Node]
Topology = list[Link]
Rotation = tuple[int, int, float]


def _node_index(node: Node, order: int) -> int:
    if node == "S":
        return 0
    if node == "L":
        return order + 1
    if isinstance(node, bool) or not isinstance(node, int):
        raise ValueError(f"Недопустимая вершина: {node!r}")
    return node


def _node_name(index: int, order: int) -> Node:
    if index == 0:
        return "S"
    if index == order + 1:
        return "L"
    return index


def _normalize_link(link: Link, order: int) -> Link:
    a, b = link
    if _node_index(a, order) <= _node_index(b, order):
        return a, b
    return b, a


def _load_reference_matrix(order: int) -> np.ndarray:
    relative_path = REFERENCE_MATRIX_FILES.get(order)
    if relative_path is None:
        available = ", ".join(map(str, sorted(REFERENCE_MATRIX_FILES)))
        raise ValueError(
            f"Для порядка {order} не задана опорная матрица. "
            f"Доступные порядки: {available}"
        )

    path = Path(__file__).resolve().parent / relative_path
    matrix = np.loadtxt(path, delimiter=",", dtype=np.float64)
    expected_shape = (order + 2, order + 2)
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Матрица {path} имеет размер {matrix.shape}, "
            f"ожидался {expected_shape}"
        )
    if not np.isfinite(matrix).all():
        raise ValueError(f"Матрица {path} содержит NaN или inf")
    if not np.allclose(matrix, matrix.T, atol=1e-13, rtol=0):
        raise ValueError(f"Матрица {path} должна быть симметричной")
    return matrix


def _link_tolerance(matrix: np.ndarray) -> float:
    scale = max(1.0, float(np.abs(matrix).max()))
    numerical_floor = 100 * np.finfo(matrix.dtype).eps * scale
    return max(math.sqrt(TARGET_ERROR), numerical_floor)


def _support(matrix: np.ndarray, link_tolerance: float) -> np.ndarray:
    support = np.abs(matrix) > link_tolerance
    np.fill_diagonal(support, False)
    return support


def _topology_from_support(support: np.ndarray, order: int) -> Topology:
    return [
        (_node_name(row, order), _node_name(column, order))
        for row in range(order + 2)
        for column in range(row + 1, order + 2)
        if support[row, column]
    ]


def _topology_mask(order: int, topology: Sequence[Link]) -> np.ndarray:
    mask = np.eye(order + 2, dtype=bool)
    for a, b in topology:
        row = _node_index(a, order)
        column = _node_index(b, order)
        mask[row, column] = True
        mask[column, row] = True
    return mask


def _canonical_topology_key(
    order: int,
    topology: Sequence[Link],
) -> tuple[tuple[int, int], ...]:
    links = tuple(
        sorted(
            tuple(sorted((_node_index(a, order), _node_index(b, order))))
            for a, b in topology
        )
    )
    reflected = tuple(
        sorted(
            tuple(sorted((order + 1 - a, order + 1 - b)))
            for a, b in links
        )
    )
    return min(links, reflected)


def validate_topology(order: int, topology: Sequence[Link]) -> None:
    """Raise ValueError if a generated topology violates the mask contract."""
    if order < 2:
        raise ValueError("Порядок должен быть не меньше 2")

    allowed_nodes: set[Node] = {"S", "L", *range(1, order + 1)}
    normalized_links: list[Link] = []
    for link in topology:
        if not isinstance(link, tuple) or len(link) != 2:
            raise ValueError(
                f"Связь должна быть кортежем из двух вершин: {link!r}"
            )
        a, b = link
        if a not in allowed_nodes or b not in allowed_nodes:
            raise ValueError(
                f"Связь содержит вершину вне порядка {order}: {link!r}"
            )
        if a == b:
            raise ValueError(f"Петля запрещена: {link!r}")
        normalized_links.append(_normalize_link(link, order))

    if len(normalized_links) != len(set(normalized_links)):
        raise ValueError("Топология содержит повторяющиеся неориентированные связи")

    port_links = [
        link for link in normalized_links if "S" in link or "L" in link
    ]
    if set(port_links) != {("S", 1), (order, "L")} or len(port_links) != 2:
        raise ValueError(
            "S и L должны иметь ровно по одной связи: S-1 и N-L"
        )

    resonators = {
        node
        for link in normalized_links
        for node in link
        if isinstance(node, int) and not isinstance(node, bool)
    }
    if resonators != set(range(1, order + 1)):
        raise ValueError("Топология должна содержать все резонаторы 1..N")

    degrees = Counter(node for link in normalized_links for node in link)
    if any(
        degrees[node] > MAX_RESONATOR_DEGREE
        for node in range(1, order + 1)
    ):
        raise ValueError(
            f"Степень резонатора превышает {MAX_RESONATOR_DEGREE}"
        )

    adjacency: dict[Node, set[Node]] = {node: set() for node in allowed_nodes}
    for a, b in normalized_links:
        adjacency[a].add(b)
        adjacency[b].add(a)

    visited: set[Node] = set()
    pending: list[Node] = ["S"]
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        pending.extend(adjacency[node] - visited)
    if visited != allowed_nodes:
        raise ValueError("Топология должна быть связной")


def _normalize_rotation_angle(angle: float) -> float:
    while angle > math.pi / 2:
        angle -= math.pi
    while angle <= -math.pi / 2:
        angle += math.pi
    return angle


def _zeroing_rotations(
    matrix: np.ndarray,
    order: int,
    link_tolerance: float,
) -> list[Rotation]:
    """Return rotations that zero one current resonator coupling."""
    rotations: list[Rotation] = []

    # Extended indices 2..N-1 correspond to resonators 2..N-1. Keeping
    # resonators 1 and N fixed preserves the single S-1 and N-L port links.
    for first, second in combinations(range(2, order), 2):
        for neighbour in range(1, order + 1):
            if neighbour in (first, second):
                continue

            first_value = float(matrix[first, neighbour])
            second_value = float(matrix[second, neighbour])
            if (
                abs(first_value) <= link_tolerance
                or abs(second_value) <= link_tolerance
            ):
                continue

            angles = (
                math.atan2(-first_value, second_value),
                math.atan2(second_value, first_value),
            )
            for angle in angles:
                angle = _normalize_rotation_angle(angle)
                if MIN_ROTATION_ANGLE < abs(angle) < MAX_ROTATION_ANGLE:
                    rotations.append((first, second, angle))

    return rotations


def _apply_rotation(
    matrix: np.ndarray,
    Q: np.ndarray,
    rotation: Rotation,
) -> tuple[np.ndarray, np.ndarray]:
    first, second, angle = rotation
    cosine = math.cos(angle)
    sine = math.sin(angle)
    givens = np.eye(matrix.shape[0], dtype=matrix.dtype)
    givens[first, first] = cosine
    givens[first, second] = -sine
    givens[second, first] = sine
    givens[second, second] = cosine
    return givens.T @ matrix @ givens, Q @ givens


def _witness_errors(
    reference: np.ndarray,
    transformed: np.ndarray,
    Q: np.ndarray,
    topology: Sequence[Link],
    order: int,
) -> tuple[float, float]:
    reconstructed = Q.T @ reference @ Q
    if not np.allclose(reconstructed, transformed, atol=1e-13, rtol=0):
        raise RuntimeError("Нарушена последовательность similarity-преобразований")

    allowed = _topology_mask(order, topology)
    topology_error = float(np.square(reconstructed * ~allowed).sum())
    orthogonality_error = float(
        np.square(Q.T @ Q - np.eye(order + 2)).sum()
    )
    return topology_error, orthogonality_error


def generate_topologies(order: int, count: int, seed: int) -> list[Topology]:
    if isinstance(order, bool) or not isinstance(order, int) or order < 4:
        raise ValueError("Порядок должен быть целым числом не меньше 4")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Число примеров должно быть положительным целым числом")

    reference = _load_reference_matrix(order)
    link_tolerance = _link_tolerance(reference)
    reference_support = _support(reference, link_tolerance)
    reference_links = int(np.triu(reference_support, k=1).sum())
    reference_degree = max(
        int(reference_support[node].sum())
        for node in range(1, order + 1)
    )
    degree_limit = min(
        MAX_RESONATOR_DEGREE,
        max(4, reference_degree + 1),
    )
    link_limit = reference_links + max(4, order // 3)

    rng = random.Random(seed * 1_000 + order)
    attempt_limit = max(20_000, count * 5_000)
    topologies: list[Topology] = []
    seen: set[tuple[tuple[int, int], ...]] = set()

    for _attempt in range(attempt_limit):
        transformed = reference.copy()
        Q = np.eye(order + 2, dtype=reference.dtype)

        for _ in range(rng.randint(1, MAX_ROTATIONS)):
            rotations = _zeroing_rotations(
                transformed,
                order,
                link_tolerance,
            )
            if not rotations:
                break
            transformed, Q = _apply_rotation(
                transformed,
                Q,
                rng.choice(rotations),
            )

        support = _support(transformed, link_tolerance)
        topology = _topology_from_support(support, order)
        if len(topology) > link_limit:
            continue

        degrees = support.sum(axis=1)
        if any(degrees[node] > degree_limit for node in range(1, order + 1)):
            continue

        try:
            validate_topology(order, topology)
        except ValueError:
            continue

        topology_error, orthogonality_error = _witness_errors(
            reference,
            transformed,
            Q,
            topology,
            order,
        )
        if topology_error > TARGET_ERROR or orthogonality_error > TARGET_ERROR:
            continue

        key = _canonical_topology_key(order, topology)
        if key in seen:
            continue

        seen.add(key)
        topologies.append(topology)
        if len(topologies) == count:
            return topologies

    raise RuntimeError(
        f"Не удалось получить {count} уникальных реализуемых топологий "
        f"порядка {order} за {attempt_limit} попыток. Уменьшите "
        "EXAMPLES_PER_ORDER или ослабьте ограничения разреженности."
    )


def generate_dataset(
    orders: Iterable[int] = ORDERS,
    examples_per_order: int = EXAMPLES_PER_ORDER,
    seed: int = RANDOM_SEED,
) -> dict[str, list[Topology]]:
    unique_orders = tuple(dict.fromkeys(orders))
    if not unique_orders:
        raise ValueError("Нужно указать хотя бы один порядок")
    return {
        str(order): generate_topologies(order, examples_per_order, seed)
        for order in unique_orders
    }


def _format_node(node: Node) -> str:
    return f'"{node}"' if isinstance(node, str) else str(node)


def _format_topology(topology: Sequence[Link]) -> str:
    links = ", ".join(
        f"({_format_node(a)}, {_format_node(b)})" for a, b in topology
    )
    return f"[{links}]"


def render_module(
    dataset: dict[str, list[Topology]],
    *,
    examples_per_order: int,
    seed: int,
) -> str:
    lines = [
        '"""Generated realizable topologies. Rebuild with generate_topology_examples.py."""',
        "",
        "# Every topology has a Q.T @ M_ext @ Q witness during generation.",
        f"GENERATION_SEED = {seed}",
        f"EXAMPLES_PER_ORDER = {examples_per_order}",
        f"ORDERS = {tuple(int(order) for order in dataset)}",
        'GENERATION_METHOD = "orthogonal_similarity_givens"',
        f"GENERATION_TARGET_ERROR = {TARGET_ERROR!r}",
        f"GENERATION_LINK_TOLERANCE = {math.sqrt(TARGET_ERROR)!r}",
        f"REFERENCE_MATRIX_FILES = {REFERENCE_MATRIX_FILES!r}",
        "",
        "topology_examples_generated = {",
    ]
    for order, topologies in dataset.items():
        lines.append(f'    "{order}": [')
        lines.extend(
            f"        {_format_topology(topology)}," for topology in topologies
        )
        lines.append("    ],")
    lines.extend(["}", ""])
    return "\n".join(lines)


def write_dataset(
    output_file: Path,
    *,
    orders: Iterable[int] = ORDERS,
    examples_per_order: int = EXAMPLES_PER_ORDER,
    seed: int = RANDOM_SEED,
) -> dict[str, list[Topology]]:
    dataset = generate_dataset(orders, examples_per_order, seed)
    source = render_module(
        dataset,
        examples_per_order=examples_per_order,
        seed=seed,
    )
    output_file.write_text(source, encoding="utf-8")
    return dataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        type=int,
        default=EXAMPLES_PER_ORDER,
        help="число топологий для каждого порядка",
    )
    parser.add_argument(
        "--orders",
        type=int,
        nargs="+",
        default=ORDERS,
        help="генерируемые порядки",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT_FILE)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    dataset = write_dataset(
        args.output,
        orders=args.orders,
        examples_per_order=args.count,
        seed=args.seed,
    )
    total = sum(len(topologies) for topologies in dataset.values())
    print(
        f"Создано {total} численно реализуемых топологий "
        f"({args.count} для каждого порядка) в {args.output}"
    )


if __name__ == "__main__":
    main()
