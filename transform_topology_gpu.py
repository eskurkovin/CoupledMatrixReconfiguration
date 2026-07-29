from __future__ import annotations

import math
import time
from pathlib import Path

import torch


"""
Батчевый поиск нескольких преобразований топологии.

В отличие от transform_topology.py здесь есть две независимые оси:

    population: (runs_in_batch, population_size, order, order)

Первая ось содержит независимые эволюции. Pareto-фронт, выбор родителей,
мутация и отбор выполняются отдельно внутри каждой эволюции.

Глобальный поиск выполняется на MPS в float32, если MPS доступен. Лучший
кандидат каждой эволюции переносится на CPU и батчево доводится методом
Левенберга-Марквардта в float64. Это сохраняет прежние строгие пороги
качества, недостижимые или нестабильные для части задач в float32.
"""


@torch.no_grad()
def transform_topology_gpu(
        matrix,
        mask,
        runs=10,
        population_size=1000,
        max_generations=100,
        F=0.5,
        CR=0.9,
        run_batch_size=32,
        compare_accuracy=2,
        verbose=True,
        device=None,
        dtype=None,
        seed=None,
        plot=False,
        plot_save=False,
        plot_run=0,
        plot_frames_dir="plot_frames",
        lm_max_iterations=500,
        topology_error_limit=1e-12,
        orthogonality_error_limit=1e-6,
):
    """
    Запускает ``runs`` независимых эволюций и возвращает уникальные решения.

    Возвращаемое значение — ``list[torch.Tensor]``. Каждый элемент списка
    является преобразованной расширенной матрицей
    ``M_new = Q.transpose(-2, -1) @ M_ext @ Q`` на CPU в float64.

    ``run_batch_size`` ограничивает число одновременно находящихся в памяти
    эволюций. Это не меняет их независимость: Pareto и отбор никогда не
    смешивают оси runs и population.

    Если ``device`` не задан, сначала выбирается MPS, затем CUDA, затем CPU.
    На ускорителе по умолчанию используется float32, на CPU — float64.
    Финальная LM-доводка и проверка качества всегда выполняются на CPU
    в float64.
    """

    _validate_transform_arguments(
        matrix=matrix,
        mask=mask,
        runs=runs,
        population_size=population_size,
        max_generations=max_generations,
        F=F,
        CR=CR,
        run_batch_size=run_batch_size,
        compare_accuracy=compare_accuracy,
        plot=plot,
        plot_run=plot_run,
        seed=seed,
        lm_max_iterations=lm_max_iterations,
        topology_error_limit=topology_error_limit,
        orthogonality_error_limit=orthogonality_error_limit,
    )

    if runs == 0:
        return []

    search_device = resolve_search_device(device)
    search_dtype = resolve_search_dtype(search_device, dtype)
    order = matrix.ORDER
    extended_order = order + 2

    matrix_search = torch.as_tensor(matrix.M_ext).to(
        device=search_device,
        dtype=search_dtype,
    )
    matrix_refinement = torch.as_tensor(
        matrix.M_ext,
        device="cpu",
        dtype=torch.float64,
    )
    if not torch.isfinite(matrix_refinement).all():
        raise ValueError("Исходная матрица содержит NaN или Inf")
    if (
            search_dtype == torch.float32
            and matrix_refinement.abs().max().item()
            > torch.finfo(torch.float32).max
    ):
        raise ValueError(
            "Значения исходной матрицы не помещаются в float32"
        )

    forbidden_pairs_cpu = torch.as_tensor(
        mask.get_forbidden_links(),
        device="cpu",
        dtype=torch.long,
    ).reshape(-1, 2)
    forbidden_pairs_search = forbidden_pairs_cpu.to(device=search_device)

    eye_search = torch.eye(
        extended_order,
        device=search_device,
        dtype=search_dtype,
    )
    eye_refinement = torch.eye(
        extended_order,
        device="cpu",
        dtype=torch.float64,
    )

    if seed is not None:
        torch.manual_seed(seed)

    seen = set()
    unique_solutions = []
    accepted_total = 0
    started_at = time.perf_counter()

    if verbose:
        print(
            f"Идёт поиск решений для заданной топологии {order} порядка: "
            f"{runs} независимых эволюций"
        )
        print(
            f"Эволюция: {search_device.type}/{str(search_dtype).removeprefix('torch.')}; "
            "Левенберг-Марквардт: cpu/float64"
        )
        print("--------------------------------------------------")

    for batch_start in range(0, runs, run_batch_size):
        batch_end = min(batch_start + run_batch_size, runs)
        batch_runs = batch_end - batch_start

        population = (
            torch.rand(
                (batch_runs, population_size, order, order),
                device=search_device,
                dtype=search_dtype,
            ) * 2.0 - 1.0
        )

        errors = find_target_functions_batched(
            population,
            matrix_search,
            forbidden_pairs_search,
            eye_search,
        )

        best_centers = None

        for generation in range(max_generations):
            pareto_mask = find_pareto_mask_batched(errors)

            if plot and batch_start <= plot_run < batch_end:
                local_plot_run = plot_run - batch_start
                plot_generation(
                    errors=errors[local_plot_run],
                    pareto_mask=pareto_mask[local_plot_run],
                    generation=generation,
                    run_number=plot_run,
                    plot_save=plot_save,
                    plot_frames_dir=plot_frames_dir,
                )

            if generation + 1 == max_generations:
                best_indices = select_best_pareto_indices_batched(
                    errors,
                    pareto_mask,
                )
                best_centers = gather_population(
                    population,
                    best_indices[:, None],
                )[:, 0].clone()
                continue

            population, errors = evolve_population_MCCDE_batched(
                population=population,
                errors=errors,
                pareto_mask=pareto_mask,
                matrix_tensor=matrix_search,
                forbidden_pairs_tensor=forbidden_pairs_search,
                eye=eye_search,
                F=F,
                CR=CR,
            )

        if best_centers is None:
            raise RuntimeError("Не удалось выбрать лучшие решения эволюций")

        # Нельзя объединять перенос MPS -> CPU и преобразование в float64
        # в одном Tensor.to(...): MPS не поддерживает float64, и на части
        # размеров такой вызов вместо ошибки возвращает тензор с NaN.
        # Сначала копируем центральные блоки на CPU без смены dtype, затем
        # уже на CPU переводим их в float64 и строим полный Q.
        best_centers_cpu = best_centers.to(device="cpu")
        best_centers_cpu = best_centers_cpu.to(dtype=torch.float64)
        best_Q_cpu = build_Q_batched(best_centers_cpu)

        refined_Q = levenberg_optimization_batched(
            best_Q_cpu,
            matrix_refinement,
            forbidden_pairs_cpu,
            max_iterations=lm_max_iterations,
        )

        refined_errors = find_target_functions_batched(
            refined_Q[:, 1:-1, 1:-1].unsqueeze(1),
            matrix_refinement,
            forbidden_pairs_cpu,
            eye_refinement,
        )[:, 0]

        solutions = (
            refined_Q.transpose(-2, -1)
            @ matrix_refinement
            @ refined_Q
        )

        valid = (
            torch.isfinite(refined_Q).all(dim=(-2, -1))
            & torch.isfinite(refined_errors).all(dim=-1)
            & torch.isfinite(solutions).all(dim=(-2, -1))
            & (refined_errors[:, 0] <= topology_error_limit)
            & (refined_errors[:, 1] <= orthogonality_error_limit)
        )

        accepted_in_batch = int(valid.sum().item())
        accepted_total += accepted_in_batch

        # Дедупликация повторяет контракт find_multiply_topologies.py:
        # сравниваются абсолютные округлённые значения, а возвращается
        # исходная неокруглённая матрица.
        for solution in solutions[valid]:
            result = solution.detach().clone().contiguous()
            solution_key = (
                torch.round(result, decimals=compare_accuracy)
                .abs()
                .contiguous()
                .numpy()
                .tobytes()
            )

            if solution_key not in seen:
                seen.add(solution_key)
                unique_solutions.append(result)

        if verbose:
            elapsed = time.perf_counter() - started_at
            print(
                f"Обработано эволюций: {batch_end}/{runs}; "
                f"качественных в пачке: {accepted_in_batch}/{batch_runs}; "
                f"уникальных всего: {len(unique_solutions)}; "
                f"время: {elapsed:.2f} с"
            )

    if verbose:
        print("--------------------------------------------------")
        print(
            f"Найдено качественных решений: {accepted_total}; "
            f"уникальных: {len(unique_solutions)}"
        )

    return unique_solutions


def resolve_search_device(device=None):
    """Выбирает устройство поиска, не полагаясь на DEVICE из config.py."""

    if device is not None:
        selected = torch.device(device)
        if selected.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError(
                "Запрошено устройство MPS, но torch.backends.mps.is_available() "
                "вернул False"
            )
        if selected.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "Запрошено устройство CUDA, но torch.cuda.is_available() "
                "вернул False"
            )
        return selected

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_search_dtype(device, dtype=None):
    """MPS не поддерживает требуемый проекту путь вычислений в float64."""

    if dtype is None:
        return torch.float64 if device.type == "cpu" else torch.float32

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("dtype должен быть torch.float32 или torch.float64")
    if device.type == "mps" and dtype == torch.float64:
        raise ValueError("Для MPS необходимо использовать torch.float32")
    return dtype


@torch.no_grad()
def find_target_functions_batched(
        population,
        matrix_tensor,
        forbidden_pairs_tensor,
        eye=None,
):
    """
    Считает две целевые функции.

    population: (runs, population_size, order, order)
    result:     (runs, population_size, 2)
    """

    if population.ndim != 4:
        raise ValueError(
            "population должен иметь форму "
            "(runs, population_size, order, order)"
        )

    runs, population_size, order, second_order = population.shape
    if order != second_order:
        raise ValueError("Центральные блоки Q должны быть квадратными")

    extended_order = order + 2
    if matrix_tensor.shape != (extended_order, extended_order):
        raise ValueError(
            "Размер matrix_tensor не соответствует размеру population"
        )

    if eye is None:
        eye = torch.eye(
            extended_order,
            dtype=population.dtype,
            device=population.device,
        )

    Q = (
        eye.view(1, 1, extended_order, extended_order)
        .expand(runs, population_size, -1, -1)
        .clone()
    )
    Q[:, :, 1:-1, 1:-1] = population

    M_new = Q.transpose(-2, -1) @ matrix_tensor @ Q

    if forbidden_pairs_tensor.numel() == 0:
        topology_error = torch.zeros(
            (runs, population_size),
            dtype=population.dtype,
            device=population.device,
        )
    else:
        topology_error = (
            M_new[
                ...,
                forbidden_pairs_tensor[:, 0],
                forbidden_pairs_tensor[:, 1],
            ]
            .square()
            .sum(dim=-1)
        )

    orthogonality_error = torch.linalg.matrix_norm(
        Q.transpose(-2, -1) @ Q - eye,
        dim=(-2, -1),
    )

    return torch.stack(
        (topology_error, orthogonality_error),
        dim=-1,
    )


@torch.no_grad()
def find_pareto_mask_batched(errors):
    """
    Точный Pareto-фронт для двух целей за O(runs * P * log(P)).

    Полное попарное сравнение потребовало бы временный тензор
    (runs, P, P, 2). Стабильная лексикографическая сортировка оставляет
    потребление памяти линейным по размеру популяции.
    """

    if errors.ndim != 3 or errors.shape[-1] != 2:
        raise ValueError(
            "errors должен иметь форму (runs, population_size, 2)"
        )

    runs, population_size, _ = errors.shape
    if population_size == 0:
        return torch.zeros(
            (runs, 0),
            dtype=torch.bool,
            device=errors.device,
        )
    # Стабильная сортировка сначала по второй цели, затем по первой
    # даёт лексикографический порядок (error_0, error_1).
    order_by_second = torch.argsort(
        errors[..., 1],
        dim=1,
        stable=True,
    )
    errors_by_second = torch.gather(
        errors,
        1,
        order_by_second[..., None].expand(-1, -1, 2),
    )
    order_by_first_in_second = torch.argsort(
        errors_by_second[..., 0],
        dim=1,
        stable=True,
    )
    lexicographic_indices = torch.gather(
        order_by_second,
        1,
        order_by_first_in_second,
    )
    sorted_errors = torch.gather(
        errors,
        1,
        lexicographic_indices[..., None].expand(-1, -1, 2),
    )

    first = sorted_errors[..., 0]
    second = sorted_errors[..., 1]
    prefix_min_second = torch.cummin(second, dim=1).values

    new_record = torch.ones_like(second, dtype=torch.bool)
    new_record[:, 1:] = (
        second[:, 1:] < prefix_min_second[:, :-1]
    )

    record_first = torch.cummax(
        torch.where(
            new_record,
            first,
            torch.full_like(first, -torch.inf),
        ),
        dim=1,
    ).values

    # Сохраняет все полные дубликаты Pareto-точки, но отбрасывает:
    # - большую error_1 при одинаковой error_0;
    # - большую error_0 при одинаковой error_1.
    pareto_in_sorted_order = (
        (second == prefix_min_second)
        & (first == record_first)
    )

    pareto_mask = torch.zeros(
        (runs, population_size),
        dtype=torch.bool,
        device=errors.device,
    )
    pareto_mask.scatter_(
        1,
        lexicographic_indices,
        pareto_in_sorted_order,
    )
    return pareto_mask


@torch.no_grad()
def select_best_pareto_indices_batched(errors, pareto_mask):
    """Возвращает индекс одного лучшего Pareto-кандидата для каждого run."""

    if errors.shape[:2] != pareto_mask.shape:
        raise ValueError("Формы errors и pareto_mask не согласованы")

    scores = errors.sum(dim=-1)
    infinity = torch.full_like(scores, torch.inf)
    pareto_scores = torch.where(pareto_mask, scores, infinity)
    best_scores = pareto_scores.amin(dim=1, keepdim=True)

    score_ties = pareto_mask & (scores == best_scores)
    topology_for_ties = torch.where(
        score_ties,
        errors[..., 0],
        infinity,
    )

    # argmin выбирает первый индекс и тем самым детерминированно разрешает
    # полный дубль после двух предусмотренных критериев.
    return torch.argmin(topology_for_ties, dim=1)


@torch.no_grad()
def evolve_population_MCCDE_batched(
        population,
        errors,
        pareto_mask,
        matrix_tensor,
        forbidden_pairs_tensor,
        eye,
        F,
        CR,
):
    """Одно поколение MCCDE независимо для каждого элемента оси runs."""

    runs, population_size, order, _ = population.shape

    # В каждой строке multinomial видит только Pareto-фронт своего run.
    pareto_choices = torch.multinomial(
        pareto_mask.to(dtype=population.dtype),
        num_samples=population_size,
        replacement=True,
    )
    r1 = torch.randint(
        population_size,
        (runs, population_size),
        device=population.device,
    )
    r2 = torch.randint(
        population_size,
        (runs, population_size),
        device=population.device,
    )

    pareto_parents = gather_population(population, pareto_choices)
    parents_r1 = gather_population(population, r1)
    parents_r2 = gather_population(population, r2)

    mutants = (
        pareto_parents + F * (parents_r1 - parents_r2)
    ).clamp(-1.0, 1.0)

    crossover_mask = torch.rand_like(population) < CR
    children = torch.where(crossover_mask, mutants, population)

    child_errors = find_target_functions_batched(
        children,
        matrix_tensor,
        forbidden_pairs_tensor,
        eye,
    )

    child_dominates_parent = (
        (child_errors <= errors).all(dim=-1)
        & (child_errors < errors).any(dim=-1)
    )

    new_population = torch.where(
        child_dominates_parent[..., None, None],
        children,
        population,
    )
    new_errors = torch.where(
        child_dominates_parent[..., None],
        child_errors,
        errors,
    )

    if new_population.shape != (
            runs,
            population_size,
            order,
            order,
    ):
        raise RuntimeError("Нарушена форма батча после эволюции")

    return new_population, new_errors


@torch.no_grad()
def levenberg_optimization_batched(
        A,
        matrix_tensor,
        forbidden_pairs_tensor,
        lambda0=1e-2,
        nu=2,
        max_iterations=500,
        target_error=1e-16,
        step_tolerance=1e-10,
        gradient_tolerance=1e-10,
        topology_weight=1.0,
        orthogonality_weight=1.0,
):
    """
    Батчевый Левенберг-Марквардт с отдельным damping для каждого run.

    A имеет форму (runs, order, order) или
    (runs, order + 2, order + 2). Все линейные системы решаются одним
    батчевым вызовом. В transform_topology_gpu эта функция намеренно
    получает CPU/float64 тензоры.
    """

    if A.ndim != 3:
        raise ValueError("A должен иметь отдельную ось runs")
    if matrix_tensor.ndim != 2 or matrix_tensor.shape[0] != matrix_tensor.shape[1]:
        raise ValueError("matrix_tensor должен быть квадратной матрицей")

    extended_order = matrix_tensor.shape[0]
    order = extended_order - 2
    runs = A.shape[0]

    A_tensor = A.to(
        dtype=matrix_tensor.dtype,
        device=matrix_tensor.device,
    )

    if A_tensor.shape[1:] == (extended_order, extended_order):
        Q_center = A_tensor[:, 1:-1, 1:-1]
    elif A_tensor.shape[1:] == (order, order):
        Q_center = A_tensor
    else:
        raise ValueError(
            "A должен содержать центральные блоки Q размера "
            f"({order}, {order}) или полные Q размера "
            f"({extended_order}, {extended_order})"
        )

    device = matrix_tensor.device
    dtype = matrix_tensor.dtype
    variables = order * order

    x = Q_center.detach().clone().reshape(runs, variables)
    forbidden_pairs_tensor = forbidden_pairs_tensor.to(
        device=device,
        dtype=torch.long,
    ).reshape(-1, 2)
    eye = torch.eye(extended_order, dtype=dtype, device=device)
    variables_eye = torch.eye(variables, dtype=dtype, device=device)

    damping = torch.full(
        (runs,),
        lambda0,
        dtype=dtype,
        device=device,
    )
    nu_tensor = torch.as_tensor(nu, dtype=dtype, device=device)

    variable_rows = (
        torch.arange(1, order + 1, dtype=torch.long, device=device)
        .repeat_interleave(order)
    )
    variable_cols = (
        torch.arange(1, order + 1, dtype=torch.long, device=device)
        .repeat(order)
    )
    orthogonality_rows = (
        torch.arange(extended_order, dtype=torch.long, device=device)
        .repeat_interleave(extended_order)
    )
    orthogonality_cols = (
        torch.arange(extended_order, dtype=torch.long, device=device)
        .repeat(extended_order)
    )

    if forbidden_pairs_tensor.numel() == 0:
        forbidden_rows = forbidden_pairs_tensor.new_empty(0)
        forbidden_cols = forbidden_pairs_tensor.new_empty(0)
        topology_first_coefficient = x.new_empty(0, variables)
        topology_second_coefficient = x.new_empty(0, variables)
    else:
        forbidden_rows = forbidden_pairs_tensor[:, 0]
        forbidden_cols = forbidden_pairs_tensor[:, 1]
        topology_first_coefficient = (
            variable_cols.unsqueeze(0)
            == forbidden_rows.unsqueeze(1)
        ).to(dtype=dtype)
        topology_second_coefficient = (
            variable_cols.unsqueeze(0)
            == forbidden_cols.unsqueeze(1)
        ).to(dtype=dtype)

    orthogonality_first_coefficient = (
        variable_cols.unsqueeze(0)
        == orthogonality_rows.unsqueeze(1)
    ).to(dtype=dtype)
    orthogonality_second_coefficient = (
        variable_cols.unsqueeze(0)
        == orthogonality_cols.unsqueeze(1)
    ).to(dtype=dtype)

    def build_Q_from_vectors(vectors):
        return build_Q_batched(vectors.reshape(runs, order, order))

    def residual(vectors):
        Q = build_Q_from_vectors(vectors)
        M_new = Q.transpose(-2, -1) @ matrix_tensor @ Q

        if forbidden_pairs_tensor.numel() == 0:
            topology_residual = vectors.new_empty(runs, 0)
        else:
            topology_residual = (
                M_new[..., forbidden_rows, forbidden_cols]
                * topology_weight
            )

        orthogonality_residual = (
            Q.transpose(-2, -1) @ Q - eye
        ).reshape(runs, -1) * orthogonality_weight

        return torch.cat(
            (topology_residual, orthogonality_residual),
            dim=1,
        )

    def residual_and_jacobian(vectors):
        Q = build_Q_from_vectors(vectors)
        MQ = matrix_tensor @ Q
        QTM = Q.transpose(-2, -1) @ matrix_tensor
        M_new = QTM @ Q

        if forbidden_pairs_tensor.numel() == 0:
            topology_residual = vectors.new_empty(runs, 0)
            topology_jacobian = vectors.new_empty(
                runs,
                0,
                variables,
            )
        else:
            topology_residual = (
                M_new[..., forbidden_rows, forbidden_cols]
                * topology_weight
            )
            topology_jacobian = (
                topology_first_coefficient.unsqueeze(0)
                * MQ[
                    :,
                    variable_rows.unsqueeze(0),
                    forbidden_cols.unsqueeze(1),
                ]
                + topology_second_coefficient.unsqueeze(0)
                * QTM[
                    :,
                    forbidden_rows.unsqueeze(1),
                    variable_rows.unsqueeze(0),
                ]
            ) * topology_weight

        orthogonality = Q.transpose(-2, -1) @ Q - eye
        orthogonality_residual = (
            orthogonality.reshape(runs, -1)
            * orthogonality_weight
        )
        orthogonality_jacobian = (
            orthogonality_first_coefficient.unsqueeze(0)
            * Q[
                :,
                variable_rows.unsqueeze(0),
                orthogonality_cols.unsqueeze(1),
            ]
            + orthogonality_second_coefficient.unsqueeze(0)
            * Q[
                :,
                variable_rows.unsqueeze(0),
                orthogonality_rows.unsqueeze(1),
            ]
        ) * orthogonality_weight

        return (
            torch.cat(
                (topology_residual, orthogonality_residual),
                dim=1,
            ),
            torch.cat(
                (topology_jacobian, orthogonality_jacobian),
                dim=1,
            ),
        )

    best_x = x.clone()
    best_loss = torch.full(
        (runs,),
        torch.inf,
        dtype=dtype,
        device=device,
    )
    active = torch.ones(runs, dtype=torch.bool, device=device)

    for _ in range(max_iterations):
        current_residual, jacobian = residual_and_jacobian(x)
        current_loss = current_residual.square().sum(dim=1)
        current_finite = (
            torch.isfinite(current_loss)
            & torch.isfinite(current_residual).all(dim=1)
            & torch.isfinite(jacobian).all(dim=(1, 2))
        )

        better_current = current_finite & (current_loss < best_loss)
        best_loss = torch.where(
            better_current,
            current_loss.detach(),
            best_loss,
        )
        best_x = torch.where(
            better_current[:, None],
            x.detach(),
            best_x,
        )

        jacobian_transposed = jacobian.transpose(-2, -1)
        gradient = (
            jacobian_transposed
            @ current_residual.unsqueeze(-1)
        ).squeeze(-1)
        gradient_norm = torch.linalg.vector_norm(gradient, dim=1)

        active = (
            active
            & current_finite
            & (current_loss > target_error)
            & (gradient_norm > gradient_tolerance)
            & torch.isfinite(damping)
        )
        if not bool(active.any()):
            break

        jtj = jacobian_transposed @ jacobian
        lhs = jtj + damping[:, None, None] * variables_eye
        rhs = -gradient

        # Неактивные строки заменяются системой I * step = 0.
        lhs = torch.where(
            active[:, None, None],
            lhs,
            variables_eye.expand(runs, -1, -1),
        )
        rhs = torch.where(active[:, None], rhs, torch.zeros_like(rhs))

        step, solve_ok = solve_linear_systems_batched(lhs, rhs)
        step_finite = torch.isfinite(step).all(dim=1) & solve_ok
        step_norm = torch.linalg.vector_norm(step, dim=1)
        x_norm = torch.linalg.vector_norm(x.detach(), dim=1)
        small_step = (
            step_norm
            <= step_tolerance * (x_norm + step_tolerance)
        )

        candidate_x = x.detach() + step
        candidate_residual = residual(candidate_x)
        candidate_loss = candidate_residual.square().sum(dim=1)
        candidate_finite = (
            torch.isfinite(candidate_x).all(dim=1)
            & torch.isfinite(candidate_residual).all(dim=1)
            & torch.isfinite(candidate_loss)
        )

        attempted_step = (
            active
            & step_finite
            & ~small_step
        )
        improved = (
            attempted_step
            & candidate_finite
            & (candidate_loss < current_loss)
        )

        better_candidate = improved & (candidate_loss < best_loss)
        best_loss = torch.where(
            better_candidate,
            candidate_loss.detach(),
            best_loss,
        )
        best_x = torch.where(
            better_candidate[:, None],
            candidate_x.detach(),
            best_x,
        )

        x = torch.where(improved[:, None], candidate_x, x.detach())
        damping = torch.where(
            improved,
            damping / nu_tensor,
            torch.where(
                attempted_step,
                damping * nu_tensor,
                damping,
            ),
        )
        active = attempted_step

    return build_Q_batched(best_x.reshape(runs, order, order))


@torch.no_grad()
def solve_linear_systems_batched(lhs, rhs):
    """
    Решает батч систем и не даёт одной плохой системе уронить все runs.

    solve_ex сообщает статус отдельно для каждого элемента батча. Для
    неуспешных CPU-систем используется lstsq.
    """

    solution, info = torch.linalg.solve_ex(
        lhs,
        rhs.unsqueeze(-1),
        check_errors=False,
    )
    solution = solution.squeeze(-1)
    solve_ok = (info == 0) & torch.isfinite(solution).all(dim=1)

    failed_indices = torch.nonzero(
        ~solve_ok,
        as_tuple=False,
    ).flatten()

    for index in failed_indices.tolist():
        try:
            fallback = torch.linalg.lstsq(
                lhs[index],
                rhs[index].unsqueeze(-1),
            ).solution.squeeze(-1)
        except RuntimeError:
            continue

        if torch.isfinite(fallback).all():
            solution[index] = fallback
            solve_ok[index] = True

    return solution, solve_ok


def build_Q_batched(Q_center):
    """Расширяет (runs, order, order) до (runs, order + 2, order + 2)."""

    if Q_center.ndim != 3 or Q_center.shape[-2] != Q_center.shape[-1]:
        raise ValueError(
            "Q_center должен иметь форму (runs, order, order)"
        )

    runs, order, _ = Q_center.shape
    extended_order = order + 2
    Q = torch.zeros(
        (runs, extended_order, extended_order),
        dtype=Q_center.dtype,
        device=Q_center.device,
    )
    Q[:, 0, 0] = 1.0
    Q[:, -1, -1] = 1.0
    Q[:, 1:-1, 1:-1] = Q_center
    return Q


def gather_population(population, indices):
    """
    Выбирает индивидов только внутри соответствующей строки runs.

    population: (runs, population_size, order, order)
    indices:    (runs, selections)
    """

    if population.ndim != 4 or indices.ndim != 2:
        raise ValueError("Некорректные формы population или indices")
    if population.shape[0] != indices.shape[0]:
        raise ValueError("Оси runs у population и indices не совпадают")

    order = population.shape[-1]
    return torch.gather(
        population,
        1,
        indices[..., None, None].expand(-1, -1, order, order),
    )


def plot_generation(
        errors,
        pareto_mask,
        generation,
        run_number,
        plot_save,
        plot_frames_dir,
):
    """Рисует один выбранный run; при plot=False эта функция не вызывается."""

    import matplotlib.pyplot as plt

    errors_cpu = errors.detach().cpu().numpy()
    pareto_cpu = pareto_mask.detach().cpu().numpy()

    figure = plt.figure()
    plt.scatter(errors_cpu[:, 0], errors_cpu[:, 1], c="c")
    plt.scatter(
        errors_cpu[pareto_cpu, 0],
        errors_cpu[pareto_cpu, 1],
        c="r",
    )
    plt.axis("equal")
    plt.xlim(0, 5)
    plt.ylim(0, 5)
    plt.grid()
    plt.title(
        f"Эволюция {run_number}, поколение {generation}"
    )

    if plot_save:
        frames_directory = Path(plot_frames_dir)
        frames_directory.mkdir(parents=True, exist_ok=True)
        figure.savefig(
            frames_directory
            / f"run_{run_number:05d}_frame_{generation:05d}.png",
            dpi=120,
        )
        plt.close(figure)
    else:
        plt.show()


def format_verbose_number(value):
    value = float(value)
    if abs(value) <= 0.9:
        return f"{value:.3e}"
    return f"{value:.6f}"


def _validate_transform_arguments(
        matrix,
        mask,
        runs,
        population_size,
        max_generations,
        F,
        CR,
        run_batch_size,
        compare_accuracy,
        plot,
        plot_run,
        seed,
        lm_max_iterations,
        topology_error_limit,
        orthogonality_error_limit,
):
    if matrix.ORDER != mask.ORDER:
        raise ValueError(
            "Порядок матрицы и маски не совпадают\n"
            f"Порядок матрицы: {matrix.ORDER}, "
            f"порядок маски: {mask.ORDER}"
        )
    if not isinstance(runs, int) or runs < 0:
        raise ValueError("runs должен быть целым неотрицательным числом")
    if not isinstance(population_size, int) or population_size <= 0:
        raise ValueError("population_size должен быть положительным целым")
    if not isinstance(max_generations, int) or max_generations <= 0:
        raise ValueError("max_generations должен быть положительным целым")
    if not isinstance(run_batch_size, int) or run_batch_size <= 0:
        raise ValueError("run_batch_size должен быть положительным целым")
    if not isinstance(compare_accuracy, int):
        raise ValueError("compare_accuracy должен быть целым числом")
    if not math.isfinite(F) or F < 0:
        raise ValueError("F должен быть неотрицательным")
    if not math.isfinite(CR) or not 0 <= CR <= 1:
        raise ValueError("CR должен лежать в диапазоне [0, 1]")
    if not isinstance(plot_run, int):
        raise ValueError("plot_run должен быть целым числом")
    if seed is not None and not isinstance(seed, int):
        raise ValueError("seed должен быть целым числом или None")
    if not isinstance(lm_max_iterations, int) or lm_max_iterations <= 0:
        raise ValueError("lm_max_iterations должен быть положительным целым")
    if (
            not math.isfinite(topology_error_limit)
            or not math.isfinite(orthogonality_error_limit)
            or topology_error_limit < 0
            or orthogonality_error_limit < 0
    ):
        raise ValueError("Пороги ошибок должны быть неотрицательными")
    if plot and not 0 <= plot_run < runs:
        raise ValueError("plot_run должен указывать на существующий run")


__all__ = [
    "transform_topology_gpu",
    "resolve_search_device",
    "resolve_search_dtype",
    "find_target_functions_batched",
    "find_pareto_mask_batched",
    "select_best_pareto_indices_batched",
    "evolve_population_MCCDE_batched",
    "levenberg_optimization_batched",
    "build_Q_batched",
]
