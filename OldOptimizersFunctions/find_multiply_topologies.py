from OldOptimizersFunctions.transform_topology import *


def find_multiply_topologies(matrix,
                             mask,
                             iterations=10,
                             verbose=True,
                             plot_save=False,
                             compare_accuracy = 2):

    if matrix.ORDER != mask.ORDER:
        raise ValueError("Порядок матрицы и маски не совпадают")

    if verbose:
        print(f"Идёт поиск решений для заданной топологии {matrix.ORDER} порядка")
        print("--------------------------------------------------")

    seen = set()
    unique_solutions = []

    #Считаем решения параллельно на разных ядрах CPU
    processes = os.cpu_count() - 4
    with ProcessPoolExecutor(max_workers=processes) as executor:
        evolution_number = 0
        find_solution_number = 0

        futures = [
            executor.submit(run_one_transformation,
                            matrix,
                            mask,
                            i,
                            plot_save=plot_save)
            for i in range(iterations)
        ]

        for future in as_completed(futures):
            evolution_number += 1
            result = future.result()
            if result is None:
                if verbose:
                    print(f"Эволюция {evolution_number}: Решение не найдено. Найдено решений: {find_solution_number}")
                continue

            #Округляем все значения до какого-то знака после запятой и берём их абсолютные значения
            rounded_result = torch.round(result, decimals=compare_accuracy).abs()
            #Создаём строку байт из матрицы
            solution_bytes = (
                rounded_result
                .detach()
                .cpu()
                .contiguous()
                .numpy()
                .tobytes()
            )
            #Буквально: если байтовый код упрощённого решения не в множестве, считаем решение уникальным
            if solution_bytes not in seen:
                find_solution_number += 1
                unique_solutions.append(result)
                seen.add(solution_bytes)

    return unique_solutions


def run_one_transformation(matrix,
                           mask,
                           iteration,
                           plot_save=False):
    #Одна функция - одно ядро
    torch.set_num_threads(1)
    #Не повторяем случайные значения
    torch.manual_seed(rd.randint(1, 10000) + iteration * 1000003)

    result = transform_topology(
        matrix,
        mask,
        population_size=1000,
        max_generations=100,
        verbose=False,
        plot=False,
        plot_save=plot_save,
    )

    return result