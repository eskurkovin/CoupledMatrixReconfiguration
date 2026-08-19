"""Generate sparse target topologies for coupling-matrix reconfiguration.

The resonators are placed on a folded (serpentine) rectangular path.  The
mandatory path ``S-1-...-N-L`` is supplemented only with couplings between
nearby cells of that layout.  This produces connected, sparse masks with a
simple planar interpretation instead of arbitrary random graphs.

The generated masks are structurally plausible, but their realizability for a
particular coupling matrix still has to be checked by the optimizer.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence


# Main settings.  Change EXAMPLES_PER_ORDER and run this file again when a
# different number of examples is needed.
ORDERS = (8, 10, 12, 14, 16, 18)
EXAMPLES_PER_ORDER = 32
RANDOM_SEED = 20260817
MAX_LAYOUT_WIDTH = 7
MAX_RESONATOR_DEGREE = 4
OUTPUT_FILE = Path(__file__).with_name("topology_examples_generated.py")

Node = int | str
Link = tuple[Node, Node]
Topology = list[Link]
Point = tuple[int, int]


def _node_index(node: Node, order: int) -> int:
    if node == "S":
        return 0
    if node == "L":
        return order + 1
    if isinstance(node, bool) or not isinstance(node, int):
        raise ValueError(f"Недопустимая вершина: {node!r}")
    return node


def _normalize_link(link: Link, order: int) -> Link:
    a, b = link
    if _node_index(a, order) <= _node_index(b, order):
        return a, b
    return b, a


def _backbone(order: int) -> Topology:
    return [
        ("S", 1),
        *((resonator, resonator + 1) for resonator in range(1, order)),
        (order, "L"),
    ]


def _serpentine_positions(order: int, width: int) -> dict[int, Point]:
    """Place 1..N along a continuous serpentine path on an integer grid."""
    positions: dict[int, Point] = {}
    for resonator in range(1, order + 1):
        row, offset = divmod(resonator - 1, width)
        column = offset if row % 2 == 0 else width - 1 - offset
        positions[resonator] = column, row
    return positions


def _nearby_cross_links(
    order: int,
    positions: dict[int, Point],
) -> list[tuple[tuple[int, int], int]]:
    """Return non-backbone links of grid distance 1 or sqrt(2)."""
    candidates: list[tuple[tuple[int, int], int]] = []
    for a in range(1, order + 1):
        x_a, y_a = positions[a]
        for b in range(a + 2, order + 1):
            x_b, y_b = positions[b]
            distance_squared = (x_a - x_b) ** 2 + (y_a - y_b) ** 2
            if distance_squared in (1, 2):
                candidates.append(((a, b), distance_squared))
    return candidates


def _orientation(a: Point, b: Point, c: Point) -> int:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _strictly_crosses(
    first: tuple[int, int],
    second: tuple[int, int],
    positions: dict[int, Point],
) -> bool:
    """Check for an interior crossing; touching at a resonator is allowed."""
    if set(first) & set(second):
        return False

    a, b = (positions[node] for node in first)
    c, d = (positions[node] for node in second)
    return (
        _orientation(a, b, c) * _orientation(a, b, d) < 0
        and _orientation(c, d, a) * _orientation(c, d, b) < 0
    )


def _choose_cross_links(
    *,
    order: int,
    positions: dict[int, Point],
    count: int,
    rng: random.Random,
) -> list[tuple[int, int]] | None:
    candidates = _nearby_cross_links(order, positions)

    # Orthogonal neighbours are slightly preferred to diagonal ones.  The
    # random part still supplies enough variety for dozens of unique masks.
    ranked = sorted(
        candidates,
        key=lambda candidate: rng.random() + 0.25 * (candidate[1] - 1),
    )

    degrees = Counter({resonator: 2 for resonator in range(1, order + 1)})
    chosen: list[tuple[int, int]] = []
    for (a, b), _distance_squared in ranked:
        if degrees[a] >= MAX_RESONATOR_DEGREE or degrees[b] >= MAX_RESONATOR_DEGREE:
            continue
        if any(_strictly_crosses((a, b), other, positions) for other in chosen):
            continue

        chosen.append((a, b))
        degrees[a] += 1
        degrees[b] += 1
        if len(chosen) == count:
            return sorted(chosen)

    return None


def _canonical_cross_link_key(order: int, topology: Sequence[Link]) -> tuple[tuple[int, int], ...]:
    cross_links = sorted(
        (int(a), int(b))
        for a, b in topology
        if isinstance(a, int) and isinstance(b, int) and abs(a - b) > 1
    )
    reflected = sorted((order + 1 - b, order + 1 - a) for a, b in cross_links)
    return min(tuple(cross_links), tuple(reflected))


def validate_topology(order: int, topology: Sequence[Link]) -> None:
    """Raise ValueError if a generated topology violates the mask contract."""
    if order < 2:
        raise ValueError("Порядок должен быть не меньше 2")

    allowed_nodes: set[Node] = {"S", "L", *range(1, order + 1)}
    normalized_links: list[Link] = []
    for link in topology:
        if not isinstance(link, tuple) or len(link) != 2:
            raise ValueError(f"Связь должна быть кортежем из двух вершин: {link!r}")
        a, b = link
        if a not in allowed_nodes or b not in allowed_nodes:
            raise ValueError(f"Связь содержит вершину вне порядка {order}: {link!r}")
        if a == b:
            raise ValueError(f"Петля запрещена: {link!r}")
        normalized_links.append(_normalize_link(link, order))

    if len(normalized_links) != len(set(normalized_links)):
        raise ValueError("Топология содержит повторяющиеся неориентированные связи")

    required_backbone = set(_backbone(order))
    if not required_backbone.issubset(normalized_links):
        raise ValueError("В топологии отсутствует часть тракта S-1-...-N-L")

    port_links = [link for link in normalized_links if "S" in link or "L" in link]
    if set(port_links) != {("S", 1), (order, "L")} or len(port_links) != 2:
        raise ValueError("S и L должны иметь ровно по одной связи: S-1 и N-L")

    resonators = {
        node
        for link in normalized_links
        for node in link
        if isinstance(node, int) and not isinstance(node, bool)
    }
    if resonators != set(range(1, order + 1)):
        raise ValueError("Топология должна содержать все резонаторы 1..N")

    degrees = Counter(node for link in normalized_links for node in link)
    if any(degrees[node] > MAX_RESONATOR_DEGREE for node in range(1, order + 1)):
        raise ValueError(f"Степень резонатора превышает {MAX_RESONATOR_DEGREE}")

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


def generate_topologies(order: int, count: int, seed: int) -> list[Topology]:
    if isinstance(order, bool) or not isinstance(order, int) or order < 4:
        raise ValueError("Порядок должен быть целым числом не меньше 4")
    if count < 1:
        raise ValueError("Число примеров должно быть положительным")

    rng = random.Random(seed * 1_000 + order)
    minimum_cross_links = max(2, order // 3)
    maximum_cross_links = max(minimum_cross_links, order // 2)
    maximum_width = min(MAX_LAYOUT_WIDTH, order - 1)
    attempt_limit = max(10_000, count * 2_000)

    topologies: list[Topology] = []
    seen: set[tuple[tuple[int, int], ...]] = set()
    for _attempt in range(attempt_limit):
        width = rng.randint(2, maximum_width)
        positions = _serpentine_positions(order, width)
        cross_link_count = rng.randint(minimum_cross_links, maximum_cross_links)
        cross_links = _choose_cross_links(
            order=order,
            positions=positions,
            count=cross_link_count,
            rng=rng,
        )
        if cross_links is None:
            continue

        topology: Topology = [*_backbone(order), *cross_links]
        validate_topology(order, topology)
        key = _canonical_cross_link_key(order, topology)
        if key in seen:
            continue

        seen.add(key)
        topologies.append(topology)
        if len(topologies) == count:
            return topologies

    raise RuntimeError(
        f"Не удалось получить {count} уникальных топологий порядка {order} "
        f"за {attempt_limit} попыток. Уменьшите EXAMPLES_PER_ORDER."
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
    links = ", ".join(f"({_format_node(a)}, {_format_node(b)})" for a, b in topology)
    return f"[{links}]"


def render_module(
    dataset: dict[str, list[Topology]],
    *,
    examples_per_order: int,
    seed: int,
) -> str:
    lines = [
        '"""Generated target topologies.  Rebuild with generate_topology_examples.py."""',
        "",
        "# This file is generated; change the settings in the generator instead.",
        f"GENERATION_SEED = {seed}",
        f"EXAMPLES_PER_ORDER = {examples_per_order}",
        f"ORDERS = {tuple(int(order) for order in dataset)}",
        "",
        "topology_examples_generated = {",
    ]
    for order, topologies in dataset.items():
        lines.append(f'    "{order}": [')
        lines.extend(f"        {_format_topology(topology)}," for topology in topologies)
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
        f"Создано {total} топологий ({args.count} для каждого порядка) "
        f"в {args.output}"
    )


if __name__ == "__main__":
    main()
