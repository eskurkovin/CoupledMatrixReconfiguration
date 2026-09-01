from dataclasses import dataclass

from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from Optimizers.LMOptimizer import LMOptimizer
from Optimizers.LBFGSOptimizer import LBFGSOptimizer
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from Optimizers.NevergradOptimizer import NevergradOptimizer
from topology_examples import *
from generate_topology_examples import (
    GENERATION_LINK_TOLERANCE,
    generate_dataset as generate_topology_dataset,
)


"""
Что должен показывать бенчмарк:

График времени на поиск решения от числа итераций
График времени на поиск решения от размера пачки

График количества найденных уникальных решений от числа итераций
График количества найденных уникальных решений от размера пачки

И для каждого порядка такой график
Внутри каждого порядка для нескольких разных топологий его построить

--
для высоких порядков сравнить скорости выполнения на cpu и gpu

Нужно доказать, что LMOptimizer работает быстрее, чем IsospectralFlowOptimizer и NevegradOptimizer, и что он находит больше уникальных решений за меньшее время

"""


reference_filter_6 = CoupledMatrix("MatrixExamples/6-order.txt")
reference_filter_8 = CoupledMatrix(
    "MatrixExamples/filter-8-izotov.txt")
reference_filter_10 = CoupledMatrix("MatrixExamples/10-order.txt")
reference_filter_12 = CoupledMatrix("MatrixExamples/12-order.txt")
reference_filter_14 = CoupledMatrix("MatrixExamples/14-order.txt")
reference_filter_16 = CoupledMatrix("MatrixExamples/16-order.txt")
reference_filter_18 = CoupledMatrix("MatrixExamples/18-order.txt")
reference_filter_20 = CoupledMatrix("MatrixExamples/20-order.txt")

reference_matrixes = {
    "6": reference_filter_6,
    "8": reference_filter_8,
    "10": reference_filter_10,
    "12": reference_filter_12,
    "14": reference_filter_14,
    "16": reference_filter_16,
    "18": reference_filter_18,
    "20": reference_filter_20
}


class BenchmarkRun:
    def __init__(self,
        optimizer_class=LMOptimizer,
        device="cpu",
        seed=20260817,
        orders=(12, 14, 16, 18, 20),
        examples_per_order: int=10,
        generate: bool = False
        ):

        self.optimizer_class = optimizer_class
        self.device = device
        self.generated_topology_seed = seed
        self.examples_per_order = examples_per_order
        if isinstance(orders, int):
            self.orders = (orders,)
        else:
            self.orders = tuple(orders)

        if generate:
            self.topology_examples_generated = self.generate_dataset()
        else:
            self.topology_examples_generated = {}

        self.results = []

    def generate_dataset(self) -> dict:
        self.topology_examples_generated = generate_topology_dataset(
            orders=self.orders,
            examples_per_order=self.examples_per_order,
            seed=self.generated_topology_seed
        )
        return self.topology_examples_generated


    def insert_results(self, path, encoding="utf-8", add=False) -> None:
        # Возможность прочесть с файла результаты бенчмарка и добавить или перезаписать их в self.results
        if add:
            self.results += read_benchmark_results(path, encoding=encoding)
        else:
            self.results = read_benchmark_results(path, encoding=encoding)


    def run(self,
            max_iterations=1000,
            max_batch=1000,
            number_of_points=300,
            verbose=False
            ):

        if not self.topology_examples_generated:
            self.generate_dataset()

        iteration_values = np.unique(
            np.geomspace(1, max_iterations, number_of_points).astype(int)
        ).tolist()
        batch_values = np.unique(
            np.geomspace(1, max_batch, number_of_points).astype(int)
        ).tolist()

        now_time = datetime.now()
        formatted_date = now_time.strftime("%d.%m.%Y %H-%M-%S")

        for key, value in self.topology_examples_generated.items():
            print(f"Обработка топологий {key} порядка")
            count = 0
            for mask in value:
                count_unique_solutions_vs_iterations = []
                time_unique_solutions_vs_iterations = []
                count_unique_solutions_vs_batch = []
                time_unique_solutions_vs_batch = []
                count += 1
                print(f"Топология {count}/{len(value)}")
                matrix = reference_matrixes[key]
                mask = MaskMatrix(mask)
                order = int(key)
                start_time = time.perf_counter()

                for iteration_param in iteration_values:
                    start_time_iter = time.perf_counter()
                    result_iter = self.optimizer_class(
                        matrix=matrix,
                        mask=mask,
                        device=self.device,
                        runs=max_batch,
                        max_iterations=iteration_param,
                        seed=self.generated_topology_seed
                    ).optimize_many(
                        #full_coincidences=True,
                        #link_tolerance=GENERATION_LINK_TOLERANCE,
                    )
                    end_time_iter = time.perf_counter()

                    count_unique_solutions_vs_iterations.append(len(result_iter))
                    time_unique_solutions_vs_iterations.append(end_time_iter - start_time_iter)

                for batch_param in batch_values:
                    start_time_batch = time.perf_counter()
                    result_batch = self.optimizer_class(
                        matrix=matrix,
                        mask=mask,
                        device=self.device,
                        runs=batch_param,
                        max_iterations=max_iterations,
                        seed=self.generated_topology_seed
                    ).optimize_many(
                        #full_coincidences=True,
                        #link_tolerance=GENERATION_LINK_TOLERANCE,
                    )
                    end_time_batch = time.perf_counter()

                    count_unique_solutions_vs_batch.append(len(result_batch))
                    time_unique_solutions_vs_batch.append(end_time_batch - start_time_batch)

                if verbose:
                    print(f"Время на обработку топологии {count}/{len(value)}: {time.perf_counter() - start_time}")

                fig, axs = plt.subplots(2, 2, figsize=(10, 8))

                axs[0, 0].plot(iteration_values, count_unique_solutions_vs_iterations)
                axs[0, 0].set_xlabel("Итерации")
                axs[0, 0].set_ylabel("Уникальные решения")

                axs[0, 1].plot(batch_values, count_unique_solutions_vs_batch)
                axs[0, 1].set_xlabel("Размер пачки")
                axs[0, 1].set_ylabel("Уникальные решения")

                axs[1, 0].plot(iteration_values, time_unique_solutions_vs_iterations)
                axs[1, 0].set_xlabel("Итерации")
                axs[1, 0].set_ylabel("Время на поиск уникальных решений (сек)")

                axs[1, 1].plot(batch_values, time_unique_solutions_vs_batch)
                axs[1, 1].set_xlabel("Размер пачки")
                axs[1, 1].set_ylabel("Время на поиск уникальных решений (сек)")

                for ax in axs.flatten():
                    ax.grid(True, linestyle=':')

                plt.tight_layout()
                # plt.show()

                main_directory_path = Path(__file__).parent / "Benchmarks"
                current_directory_path = main_directory_path / f"bm {formatted_date}"
                current_directory_path.mkdir(parents=True, exist_ok=True)
                txt_path = current_directory_path / f"data.txt"

                fig.savefig(str(current_directory_path / f"{order}_order_{count}.png"))
                plt.close(fig)

                result = BenchmarkResult(
                    order=order,
                    current_number=count,
                    numbers=len(value),
                    iteration_values=iteration_values,
                    batch_values=batch_values,
                    count_unique_solutions_vs_iterations=count_unique_solutions_vs_iterations,
                    count_unique_solutions_vs_batch=count_unique_solutions_vs_batch,
                    time_unique_solutions_vs_iterations=time_unique_solutions_vs_iterations,
                    time_unique_solutions_vs_batch=time_unique_solutions_vs_batch
                )
                self.results.append(result)

                with open(txt_path, "a") as f:
                    f.write(str(result))



    def analyze(self) -> None:
        """
        Создаём словарь с BenchmarkResult по порядкам этих результатов
        Для каждого порядка вычисляем find_iterations_for_95_percent_solutions
        Строим график, по x просто числа от 1 до n, по y число итераций, необходимое для достижения 95% верных решений
        Пунктиром строим прямую, аппроксимирующую график по МНК
        В названии указываем средние арифметическое и геометрическое, а также медиану
        Графиков создаётся столько же, сколько порядков в словаре
        каждый график имеет легенду и название сверху "N порядок
        Графики сохраняются в Benchmarks/bm research [день время]
        """
        now_time = datetime.now()
        formatted_date = now_time.strftime("%d.%m.%Y %H-%M-%S")
        save_path = Path(__file__).parent / "Benchmarks" / f"bm research {formatted_date}"
        save_path.mkdir(parents=True, exist_ok=True)

        results_dict = {}
        for result in self.results:
            if result.order not in results_dict:
                results_dict[result.order] = []
            results_dict[result.order].append(result)

        for order, results in sorted(results_dict.items()):
            iterations_for_95_percent_solutions = []
            for result in results:
                iterations_for_95_percent_solutions.append(
                    result.find_iterations_for_95_percent_solutions()
                )

            topology_numbers = list(range(1, len(results) + 1))
            approximation = iterations_for_95_percent_solutions
            if len(results) > 1:
                coefficients = np.polyfit(
                    topology_numbers,
                    iterations_for_95_percent_solutions,
                    1
                )
                approximation = np.polyval(coefficients, topology_numbers)

            arithmetic_mean = np.mean(iterations_for_95_percent_solutions)
            geometric_mean = np.exp(
                np.mean(np.log(iterations_for_95_percent_solutions))
            )
            median = np.median(iterations_for_95_percent_solutions)

            fig, ax = plt.subplots(figsize=(10, 8))
            ax.plot(
                topology_numbers,
                iterations_for_95_percent_solutions,
                label="95% решений"
            )
            ax.plot(
                topology_numbers,
                approximation,
                color="red",
                linestyle="--",
                label="Аппроксимация МНК"
            )
            ax.set_xlabel("Номер топологии")
            ax.set_ylabel("Число итераций")
            ax.set_title(
                f"{order} порядок\n"
                f"Среднее арифметическое: {arithmetic_mean:.2f}; "
                f"среднее геометрическое: {geometric_mean:.2f}; "
                f"медиана: {median:.2f}"
            )
            ax.grid(True, linestyle=':')
            ax.legend()

            plt.tight_layout()
            fig.savefig(str(save_path / f"{order}_order.png"))
            plt.close(fig)


"""
Структура записи прогона ОДНОЙ топологии в файл:
0 строчка: Топология {count}/{len(value)} {key} порядка
1 строчка: Итерационные значения [int, int, ..., int]
2 строчка: Значения размеров пачек [int, int, ..., int]
3 строчка: Уникальные решения от числа итераций [int, int, ..., int]
4 строчка: Уникальные решения от размера пачки
5 строчка: Время на поиск уникальных решений от числа итераций
6 строчка: Время на поиск уникальных решений от размера пачки
7 строчка: Пустая
"""


@dataclass
class BenchmarkResult:
    order: int
    current_number: int
    numbers: int
    iteration_values: list
    batch_values: list
    count_unique_solutions_vs_iterations: list
    count_unique_solutions_vs_batch: list
    time_unique_solutions_vs_iterations: list
    time_unique_solutions_vs_batch: list

    def __str__(self):
        return (f"Топология {self.current_number}/{self.numbers} {self.order} порядка\n"
                f"{self.iteration_values}\n"
                f"{self.batch_values}\n"
                f"{self.count_unique_solutions_vs_iterations}\n"
                f"{self.count_unique_solutions_vs_batch}\n"
                f"{self.time_unique_solutions_vs_iterations}\n"
                f"{self.time_unique_solutions_vs_batch}\n\n")


    # Функция, которая находит число итераций, при котором находится 95% решений
    def find_iterations_for_95_percent_solutions(self):
        max_solutions = max(self.count_unique_solutions_vs_iterations)

        for solution in self.count_unique_solutions_vs_iterations:
            if solution >= 0.95 * max_solutions:
                index = self.count_unique_solutions_vs_iterations.index(solution)
                return self.iteration_values[index]
        return None


def read_benchmark_results(file_path, encoding="utf-8"):
    # Читаем с файла и возвращаем список объектов BenchmarkResult
    results = []
    with open(file_path, "r", encoding=encoding) as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        if lines[i].startswith("Топология"):
            order_info = lines[i].strip().split()
            order = int(order_info[-2])
            current_number, numbers = map(int, order_info[1].split("/"))
            iteration_values = eval(lines[i + 1].strip())
            batch_values = eval(lines[i + 2].strip())
            count_unique_solutions_vs_iterations = eval(lines[i + 3].strip())
            count_unique_solutions_vs_batch = eval(lines[i + 4].strip())
            time_unique_solutions_vs_iterations = eval(lines[i + 5].strip())
            time_unique_solutions_vs_batch = eval(lines[i + 6].strip())

            result = BenchmarkResult(
                order=order,
                current_number=current_number,
                numbers=numbers,
                iteration_values=iteration_values,
                batch_values=batch_values,
                count_unique_solutions_vs_iterations=count_unique_solutions_vs_iterations,
                count_unique_solutions_vs_batch=count_unique_solutions_vs_batch,
                time_unique_solutions_vs_iterations=time_unique_solutions_vs_iterations,
                time_unique_solutions_vs_batch=time_unique_solutions_vs_batch
            )
            results.append(result)
            i += 8  # Move to the next block
        else:
            i += 1

    return results


def benchmark_hystogram(matrix,
                        mask,
                        max_iterations=200,
                        bin_width=10,
                        device="cpu",
                        seed=2026):
    batch_size = 1000

    if (
        isinstance(max_iterations, bool)
        or not isinstance(max_iterations, int)
        or max_iterations <= 0
    ):
        raise ValueError(
            "max_iterations должен быть положительным целым числом"
        )
    if (
        isinstance(bin_width, bool)
        or not isinstance(bin_width, int)
        or bin_width <= 0
    ):
        raise ValueError("bin_width должен быть положительным целым числом")

    iterations_to_solution = LMOptimizer(
        matrix=matrix,
        mask=mask,
        device=device,
        runs=batch_size,
        max_iterations=max_iterations,
        seed=seed,
    ).optimize_iterations()

    if (
        len(iterations_to_solution) != batch_size
        or not all(
            type(iteration) is int
            and -1 <= iteration <= max_iterations
            for iteration in iterations_to_solution
        )
    ):
        raise RuntimeError("Некорректная статистика итераций LMOptimizer")

    successful_iterations = [
        iteration
        for iteration in iterations_to_solution
        if iteration >= 0
    ]
    failed_count = iterations_to_solution.count(-1)

    upper_bounds = list(range(bin_width, max_iterations, bin_width))
    upper_bounds.append(max_iterations)

    bin_labels = []
    bin_counts = []
    lower_bound = 0
    for upper_bound in upper_bounds:
        bin_labels.append(f"{lower_bound}-{upper_bound}")
        bin_counts.append(sum(
            lower_bound <= iteration <= upper_bound
            for iteration in successful_iterations
        ))
        lower_bound = upper_bound + 1

    if sum(bin_counts) + failed_count != batch_size:
        raise RuntimeError("Не все начальные матрицы попали в гистограмму")

    labels = bin_labels + ["Не сошлись"]
    counts = bin_counts + [failed_count]
    colors = ["tab:blue"] * len(bin_counts) + ["tab:red"]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.bar(labels, counts, color=colors)
    ax.bar_label(bars, padding=3)
    ax.set_xlabel("Число итераций до первого решения")
    ax.set_ylabel("Количество начальных матриц")
    ax.set_title(
        f"Распределение {batch_size} начальных матриц по сходимости\n"
        f"max_iterations={max_iterations}"
    )
    ax.grid(True, axis="y", linestyle=":")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.show()

    return {
        "iterations_to_solution": iterations_to_solution,
        "bin_labels": bin_labels,
        "bin_counts": bin_counts,
        "failed_count": failed_count,
    }


def _solution_key(result, compare_accuracy: int) -> bytes | None:
    """Ключ решения совпадает с правилом удаления дублей в LMOptimizer."""
    if result.matrix_object is None:
        return None

    matrix = np.asarray(result.matrix_object.M_ext)
    return np.abs(np.round(matrix, decimals=compare_accuracy)).tobytes()


def _is_full_topology_solution(
        result,
        mask: MaskMatrix,
        target_error: float,
        link_tolerance: float,
) -> bool:
    """Проверка одна для всех оптимизаторов, а не только для LM."""
    if result.matrix_object is None:
        return False

    matrix = np.asarray(result.matrix_object.M_ext, dtype=float)
    if not np.isfinite(matrix).all():
        return False

    allowed = np.asarray(mask.M_ext, dtype=bool)
    topology_error = np.square(matrix[~allowed]).sum()
    required_links = allowed & ~np.eye(mask.ORDER + 2, dtype=bool)
    return (
        topology_error <= target_error
        and np.all(np.abs(matrix[required_links]) > link_tolerance)
    )


def benchmark_time_to_known_solution_count(
        matrix: CoupledMatrix,
        mask: MaskMatrix,
        target_solutions: int = 44,
        device: str = "cpu",
        seed: int = 2026,
        lm_runs: int = 1000,
        lm_max_iterations: int = 100,
        lbfgs_runs: int = 1000,
        lbfgs_budget: int = 1000,
        lbfgs_learning_rate: float = 0.01,
        isoflow_matrices: int = 1000,
        isoflow_iterations: int = 40000,
        isoflow_delta: float = 1e-1,
        nevergrad_budget: int = 1000,
        max_attempts: int = 100,
        max_seconds: float | None = 3600,
        compare_accuracy: int = 2,
        target_error: float = 1e-12,
        link_tolerance: float = 1e-6,
        show: bool = False,
) -> dict:
    """
    Сравнивает время до нахождения ``target_solutions`` уникальных решений.

    LM, LBFGS и Isoflow возвращают все валидные уникальные решения своей
    пачки. Nevergrad возвращает одно лучшее решение за попытку. Каждая новая
    внешняя попытка получает новый seed. Проверка топологии и накопление
    решений выполняются здесь одинаково для всех оптимизаторов.

    Если оптимизатор не достиг цели до ``max_attempts`` или ``max_seconds``,
    его время считается неизвестным: столбец на графике не рисуется.
    """
    if isinstance(target_solutions, bool) or target_solutions <= 0:
        raise ValueError("target_solutions должен быть положительным целым числом")
    if isinstance(max_attempts, bool) or max_attempts <= 0:
        raise ValueError("max_attempts должен быть положительным целым числом")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds должен быть положительным числом или None")

    optimizers = {
        "LM": lambda current_seed: LMOptimizer(
            matrix=matrix,
            mask=mask,
            device=device,
            runs=lm_runs,
            max_iterations=lm_max_iterations,
            target_error=target_error,
            seed=current_seed,
        ).optimize_many(
            compare_accuracy=compare_accuracy,
            full_coincidences=True,
            link_tolerance=link_tolerance,
        ),
        "LBFGS": lambda current_seed: LBFGSOptimizer(
            matrix=matrix,
            mask=mask,
            device=device,
            runs=lbfgs_runs,
            budget=lbfgs_budget,
            learning_rate=lbfgs_learning_rate,
            target_error=target_error,
            seed=current_seed,
        ).optimize_many(
            compare_accuracy=compare_accuracy,
            full_coincidences=True,
            link_tolerance=link_tolerance,
        ),
        "Isoflow": lambda current_seed: IsospectralFlowOptimizer(
            matrix=matrix,
            mask=mask,
            device=device,
            seed=current_seed,
        ).optimize_many(
            number_of_matrices=isoflow_matrices,
            iterations=isoflow_iterations,
            delta=isoflow_delta,
            target_error=target_error,
            compare_accuracy=compare_accuracy,
            link_tolerance=link_tolerance,
        ),
        "Nevergrad": lambda current_seed: [NevergradOptimizer(
            matrix=matrix,
            mask=mask,
            device=device,
            budget=nevergrad_budget,
            seed=current_seed,
        ).optimize()],
    }

    results = {}
    for name, optimize_once in optimizers.items():
        started = time.perf_counter()
        solution_keys = set()
        attempts = 0
        minimum_topology_error = np.inf

        while len(solution_keys) < target_solutions and attempts < max_attempts:
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                break

            attempts += 1
            batch_results = optimize_once(seed + attempts - 1)
            for result in batch_results:
                if (
                    result.topology_error is not None
                    and np.isfinite(result.topology_error)
                ):
                    minimum_topology_error = min(
                        minimum_topology_error,
                        result.topology_error
                    )

                if not _is_full_topology_solution(
                    result, mask, target_error, link_tolerance
                ):
                    continue

                key = _solution_key(result, compare_accuracy)
                if key is not None:
                    solution_keys.add(key)
                if len(solution_keys) >= target_solutions:
                    break

        elapsed = time.perf_counter() - started
        reached_target = len(solution_keys) >= target_solutions
        results[name] = {
            "time_seconds": elapsed if reached_target else None,
            "found_solutions": len(solution_keys),
            "attempts": attempts,
            "reached_target": reached_target,
            "elapsed_seconds": elapsed,
            "minimum_topology_error": (
                minimum_topology_error
                if np.isfinite(minimum_topology_error)
                else None
            ),
        }
        minimum_error_text = (
            f"{minimum_topology_error:.3e}"
            if np.isfinite(minimum_topology_error)
            else "не вычислена"
        )
        print(
            f"{name}: {len(solution_keys)}/{target_solutions} решений, "
            f"{elapsed:.2f} с, внешних попыток: {attempts}, "
            f"минимальная ошибка: {minimum_error_text}"
        )

    now_time = datetime.now().strftime("%d.%m.%Y %H-%M-%S")
    save_path = Path(__file__).parent / "Benchmarks" / f"bm all solutions {now_time}"
    save_path.mkdir(parents=True, exist_ok=True)

    names = list(results)
    times = [
        results[name]["time_seconds"] if results[name]["reached_target"] else np.nan
        for name in names
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.bar(
        names,
        times,
        color=["tab:blue", "tab:purple", "tab:orange", "tab:green"]
    )
    for bar, name in zip(bars, names):
        result = results[name]
        if result["reached_target"]:
            ax.annotate(
                f"{result['time_seconds']:.2f} с",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
            )
        else:
            minimum_error = result["minimum_topology_error"]
            minimum_error_text = (
                f"{minimum_error:.3e}"
                if minimum_error is not None
                else "не вычислена"
            )
            ax.annotate(
                f"не найдено\n{result['found_solutions']}/{target_solutions}\n"
                f"min ошибка: {minimum_error_text}",
                (bar.get_x() + bar.get_width() / 2, 0),
                ha="center",
                va="bottom",
            )

    ax.set_xlabel("Оптимизатор")
    ax.set_ylabel(f"Время нахождения всех {target_solutions} решений, с")
    ax.set_title(f"Время до {target_solutions} уникальных решений")
    ax.grid(True, axis="y", linestyle=":")
    plt.tight_layout()
    figure_path = save_path / f"time_to_{target_solutions}_solutions.png"
    fig.savefig(figure_path)
    if show:
        plt.show()
    plt.close(fig)

    results["figure_path"] = figure_path
    return results
