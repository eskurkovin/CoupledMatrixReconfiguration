from dataclasses import dataclass

from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from Optimizers.LMOptimizer import LMOptimizer
from topology_examples import *
from topology_examples_generated import *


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


def benchmark(device="cpu", verbose=False):
    max_iterations = 1000
    max_batch = 1000
    number_of_points = 300

    iteration_values = np.unique(
        np.geomspace(1, max_iterations, number_of_points).astype(int)
    ).tolist()
    batch_values = np.unique(
        np.geomspace(1, max_batch, number_of_points).astype(int)
    ).tolist()

    now_time = datetime.now()
    formatted_date = now_time.strftime("%d.%m.%Y %H-%M-%S")

    for key, value in topology_examples_generated.items():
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

            for iteration_param, batch_param in zip(
                iteration_values,
                batch_values,
            ):
                start_time_iter = time.perf_counter()
                result_iter = LMOptimizer(
                    matrix=matrix,
                    mask=mask,
                    device=device,
                    runs=max_batch,
                    max_iterations=iteration_param
                ).optimize_many(
                    full_coincidences=True,
                    link_tolerance=GENERATION_LINK_TOLERANCE,
                )
                end_time_iter = time.perf_counter()

                start_time_batch = time.perf_counter()
                result_batch = LMOptimizer(
                    matrix=matrix,
                    mask=mask,
                    device=device,
                    runs=batch_param,
                    max_iterations=max_iterations
                ).optimize_many(
                    full_coincidences=True,
                    link_tolerance=GENERATION_LINK_TOLERANCE,
                )
                end_time_batch = time.perf_counter()

                count_unique_solutions_vs_iterations.append(len(result_iter))
                count_unique_solutions_vs_batch.append(len(result_batch))

                time_unique_solutions_vs_iterations.append(end_time_iter - start_time_iter)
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
            #plt.show()



            main_directory_path = Path(__file__).parent / "Benchmarks"
            current_directory_path = main_directory_path / f"bm {formatted_date}"
            current_directory_path.mkdir(parents=True, exist_ok=True)
            txt_path = current_directory_path / f"data.txt"

            plt.savefig(str(current_directory_path / f"{order}_order_{count}.png"))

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

            with open(txt_path, "a") as f:
                f.write(str(result))


def read_benchmark_results(file_path):
    # Читаем с файла и возвращаем список объектов BenchmarkResult
    results = []
    with open(file_path, "r") as f:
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

