from config import *

# Соберём примеры топологий для бенчмарка

# @@@@@@@@@
# 8 ПОРЯДОК
# @@@@@@@@@

# Exhaustive Synthesis Framework of Coupled
# Resonator Microwave Bandpass Filters

target_links_4_solutions = [
    ('S', 1),
    (1, 2),
    (1, 5),

    (2, 3),
    (2, 4),
    (2, 5),

    (3, 4),
    (4, 5),
    (5, 6),

    (6, 7),
    (6, 8),
    (7, 8),
    (8, 'L')
]

target_links_6_solutions = [
    ('S', 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (2, 4),
    (1, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (6, 8),
    (8, "L")
]

target_links_17_solutions = [
    ("S", 1),
	(1, 2),
	(1, 3),
	(2, 3),
	(2, 5),
	(5, 6),
	(3, 4),
	(4, 5),
	(4, 7),
	(5, 6),
	(6, 7),
	(6, 8),
	(7, 8),
	(6, "L")
]

target_links_20_solutions = [
    ("S", 1),
	(1, 2),
    (1, 4),
    (1, 5),

    (2, 3),

    (3, 4),
    (3, 8),

    (4, 5),
    (4, 7),

    (5, 6),
    (6, 7),

    (7, 8),

	(8, "L")
]

target_links_24_solutions = [
    ("S", 2),
    (2, 3),
    (2, 1),
    (2, 4),

    (3, 4),
    (1, 4),

    (4, 5),

    (5, 8),
    (5, 6),
    (5, 7),

	(7, "L")
]

target_links_26_solutions = [
    ("S", 1),
    (1, 2),
    (1, 5),

    (3, 2),
    (3, 5),
    (3, 4),

    (4, 5),
    (4, 6),
    (4, 8),

    (7, 6),
    (7, 8),

    (8, "L")
]


# @@@@@@@@@
# 10 ПОРЯДОК
# @@@@@@@@@

target_links_10_order_1 = [
    ("S", 1),
    (1, 2),
    (1, 4),
    (2, 3),
    (3, 6),
    (5, 4),
    (5, 6),
    (5, 8),
    (6, 7),
    (7, 8),
    (7, 10),
    (8, 9),
    (9, 10),
    (10, "L")
]

target_links_10_order_2 = [
    ("S", 1),
    (1, 2),
    (1, 4),
    (2, 3),
    (3, 6),
    (5, 4),
    (5, 6),
    (5, 7),
    (5, 8),
    (6, 7),
    (7, 8),
    (7, 10),
    (8, 9),
    (9, 10),
    (10, "L")
]

target_links_10_order_44_solutions = [
    ("S", 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (9, 10),
    (10, "L"),

    (1, 4),
    (5, 8),
    (3, 6),
    (7, 10)
]

# @@@@@@@@@
# 12 ПОРЯДОК
# @@@@@@@@@

target_links_12_order_1 = [
    ("S", 1),
    (1, 2),
    (1, 4),
    (2, 3),
    (3, 4),
    (3, 6),
    (5, 4),
    (5, 6),
    (5, 8),
    (6, 7),
    (7, 8),
    (7, 10),
    (8, 9),
    (9, 10),
    (9, 11),
    (10, 12),
    (11, 12),
    (12, "L")
]

target_links_12_order_2 = [
    ("S", 1),
    (1, 2),
    (1, 4),
    (2, 3),
    (3, 4),
    (3, 6),
    (5, 4),
    (5, 6),
    (5, 7),
    (5, 8),
    (6, 7),
    (7, 8),
    (7, 10),
    (8, 9),
    (9, 10),
    (9, 11),
    (10, 12),
    (11, 12),
    (12, "L")
]


# @@@@@@@@@
# 14 ПОРЯДОК
# @@@@@@@@@


target_links_14_order_1 = [
	("S", 1),
	(1, 2),
	(2, 3),
	(3, 4),
	(4, 1),
	(3, 6),
	(4, 5),
	(6, 5),
	(6, 7),
	(5, 8),
	(7, 8),
	(7, 10),
	(8, 9),
	(10, 9),
	(10, 11),
	(9, 12),
	(11, 12),
	(11, 14),
	(12, 13),
	(14, 13),
	(14, "L"),
]




target_topologies_8_order = [
    target_links_4_solutions,
    target_links_6_solutions,
    target_links_17_solutions,
    target_links_20_solutions,
    target_links_24_solutions,
    target_links_26_solutions
]

target_topologies_10_order = [
    target_links_10_order_1,
    target_links_10_order_2,
    target_links_10_order_44_solutions
]

target_topologies_12_order = [
    target_links_12_order_1,
    target_links_12_order_2
]

target_topologies_14_order = [
    target_links_12_order_1
]




# Главный массив

topology_examples = {
    "8": target_topologies_8_order,
    "10": target_topologies_10_order,
    "12": target_topologies_12_order
}