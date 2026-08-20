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

reference_matrixes = {
    "6": reference_filter_6,
    "8": reference_filter_8,
    "10": reference_filter_10,
    "12": reference_filter_12,
    "14": reference_filter_14,
    "16": reference_filter_16,
    "18": reference_filter_18
}


def benchmark_test():
    mask = MaskMatrix(topology_examples_generated["8"][7])


    mask2 = MaskMatrix(topology_examples["8"][0])
    mask.debug()
    mask2.debug()
    res = LMOptimizer(
        matrix=reference_matrixes["8"],
        mask=mask,
        runs=150,
        max_iterations=150
    ).optimize_many(
        full_coincidences=True,
        link_tolerance=GENERATION_LINK_TOLERANCE,
    )
    if not res:
        print("LM не нашёл полного совпадения с топологией")
        return
    res[0].matrix_object.debug()


def benchmark():
    max_iterations = 1000
    max_batch = 1000
    number_of_points = max_iterations

    iteration_values = np.unique(
        np.linspace(1, max_iterations, number_of_points).astype(int)
    ).tolist()
    batch_values = np.unique(
        np.linspace(1, max_batch, number_of_points).astype(int)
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

            for iteration_param, batch_param in zip(
                iteration_values,
                batch_values,
            ):
                start_time_iter = time.perf_counter()
                result_iter = LMOptimizer(
                    matrix=matrix,
                    mask=mask,
                    device="mps",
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
                    device="mps",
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



            with open(txt_path, "a") as f:
                f.write(f"Топология {count}/{len(value)} {key} порядка\n")
                f.write(f"Итерации: {iteration_values}\n")
                f.write(f"Уникальные решения от числа итераций: {count_unique_solutions_vs_iterations}\n")
                f.write(f"Время на поиск уникальных решений от числа итераций: {time_unique_solutions_vs_iterations}\n")
                f.write(f"Размер пачки: {batch_values}\n")
                f.write(f"Уникальные решения от размера пачки: {count_unique_solutions_vs_batch}\n")
                f.write(f"Время на поиск уникальных решений от размера пачки: {time_unique_solutions_vs_batch}\n\n")

























