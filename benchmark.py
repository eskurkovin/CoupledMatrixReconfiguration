from dataclasses import dataclass

from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from Optimizers.LMOptimizer import LMOptimizer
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

    def approximate(self):
        # Нужно посчитать, какой процент топологий имеет конечное число решений, а какой бесконечное

        self._approximate_solution_iterations()
        self._approximate_solution_batch()
        self._approximate_time_iterations()
        self._approximate_time_batch()

    def _approximate_solution_iterations(self):
        pass

    def _approximate_solution_batch(self):
        pass

    def _approximate_time_iterations(self):
        pass

    def _approximate_time_batch(self):
        pass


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
                        mask):
    batch_size_max = 1000
    iterations_size_max = 1000
    number_of_points = 100

    batch_points = np.unique(
        np.geomspace(1, batch_size_max, number_of_points).round().astype(int)
    ).tolist()
    iterations_points = np.unique(
        np.geomspace(1, iterations_size_max, number_of_points).round().astype(int)
    ).tolist()

    successful_iterations = []
    successful_runs = []
    success_rate_vs_iterations = []
    success_rate_vs_batch = []

    for i in iterations_points:
        for b in batch_points:
            result, success_rate = LMOptimizer(matrix=matrix,
                                               mask=mask,
                                               runs=b,
                                               max_iterations=i).optimize_many(
                success_rate=True
            )

            if result:
                successful_iterations.append(i)
                successful_runs.append(b)

            if b == batch_points[-1]:
                success_rate_vs_iterations.append(success_rate)

            if i == iterations_points[-1]:
                success_rate_vs_batch.append(success_rate)

    fig, axs = plt.subplots(3, 1, figsize=(10, 15))

    axs[0].scatter(successful_iterations, successful_runs, s=20)
    axs[0].set_xlabel("Число итераций")
    axs[0].set_ylabel("Число runs")
    axs[0].set_title("Пары, для которых найдено хотя бы одно решение")

    axs[1].plot(iterations_points, success_rate_vs_iterations, marker="o")
    axs[1].set_xlabel("Число итераций")
    axs[1].set_ylabel("Коэффициент успеха")
    axs[1].set_title(f"Коэффициент успеха при runs={batch_points[-1]}")
    axs[1].set_ylim(0, 1.05)

    axs[2].plot(batch_points, success_rate_vs_batch, marker="o")
    axs[2].set_xlabel("Размер пачки (runs)")
    axs[2].set_ylabel("Коэффициент успеха")
    axs[2].set_title(
        f"Коэффициент успеха при max_iterations={iterations_points[-1]}"
    )
    axs[2].set_ylim(0, 1.05)

    for ax in axs:
        ax.grid(True, linestyle=":")

    plt.tight_layout()
    plt.show()
