from config import *
from CoupledMatrix import CoupledMatrix


'''
Дифференциальная эволюция + подгонка Левенберга-Марквардта
Ошибка оценивается по двум функциям, лучшие индивиды выбираются по Pareto
Эта функция возвратит нам одного лучшего индивида. Для того, чтобы найти несколько решений, будет использоваться другая функция
'''
@torch.no_grad()
def transform_topology(
        matrix,
        mask,
        population_size=1000,
        max_generations=100,
        F=0.5,
        CR=0.9,
        verbose=False,
        plot=False,
        plot_save=False,
        plot_frames_dir="plot_frames"
):

    if matrix.ORDER != mask.ORDER:
        raise ValueError("Порядок матрицы и маски не совпадают\n"
                         "Порядок матрицы: {}, порядок маски: {}".format(matrix.ORDER, mask.ORDER))
    order = matrix.ORDER



    '''
    Создаём массив массивов. Это изначальная популяция. Массивы, содержащиеся в нём - векторы, которые будем оптимизировать. Это построчно элементы матрицы A 
    из формулы M'=Q^T*M*Q
    A = Q без 1 строки, 1 столбца, последней строки, последнего столбца
    Они инвариантны
    '''

    population = torch.rand(population_size, order, order, dtype=DTYPE, device=DEVICE) * 2 - 1
    forbidden_pairs_tensor = torch.as_tensor(
        mask.get_forbidden_links(),
        dtype=torch.long,
        device=DEVICE
    )
    eye = torch.eye(order + 2, dtype=DTYPE, device=DEVICE)

    best_pareto_solution = None
    best_pareto_errors = None

    #Цикл, в котором итерация = 1 поколение
    #Тут производится эволюция
    for generation in range(max_generations):
        #Считаем ошибки для всей популяции
        errors = find_target_functions(population, matrix, mask, forbidden_pairs_tensor, eye)

        #Считаем pareto фронт
        #Это индивиды, к которым будут тянуться мутанты
        pareto_indices = find_pareto_front(errors)

        best_pareto_index = select_best_pareto_index(errors, pareto_indices)
        best_pareto_solution = build_Q(population[best_pareto_index].clone())
        best_pareto_errors = errors[best_pareto_index]

        population = evolve_population_MCCDE(
            population,
            errors,
            pareto_indices,
            matrix,
            mask,
            forbidden_pairs_tensor,
            eye,
            F=F,
            CR=CR
        )

        if plot:
            os.makedirs(plot_frames_dir, exist_ok=True)
            plot_frames_dir = Path(plot_frames_dir)

            errors_cpu = errors.detach().cpu().numpy()
            pareto_indices_cpu = pareto_indices.detach().cpu().numpy()
            plt.figure()
            plt.scatter(errors_cpu[:, 0], errors_cpu[:, 1], c='c')
            plt.scatter(errors_cpu[pareto_indices_cpu, 0], errors_cpu[pareto_indices_cpu, 1], c='r')
            plt.axis('equal')
            plt.xlim(0, 5)
            plt.ylim(0, 5)
            plt.grid()
            plt.title(f"Поколение {generation}")
            '''
            if plot_save:
                plt.savefig(plot_frames_dir / f"frame_{generation:05d}.png", dpi=120)
                plt.close()
            else:
                plt.show()
            '''
            plt.show()

        if verbose:
            print(f"Поколение {generation}: найдено {len(pareto_indices):03d} недоминируемых решений, ошибки "
                  f"лучшего "
                  f"{format_verbose_number(best_pareto_errors[0].item())} "
                  f"{format_verbose_number(best_pareto_errors[1].item())}")




    #Догонка результатов алгоритмом Левенберга
    if best_pareto_solution is None:
        raise ValueError("Что-то очень сильно пошло не так")

    if verbose:
        print("Начинается подгонка решений алгоритмом Левенберга-Марквардта")

    refined_solution = levenberg_optimization(
        best_pareto_solution,
        matrix,
        mask
    )
    best_errors = find_target_functions(
        refined_solution[1:-1, 1:-1].unsqueeze(0),
        matrix,
        mask,
        forbidden_pairs_tensor,
        eye
    )[0]
    best_solution = refined_solution.T @ matrix.M_ext_tensor @ refined_solution

    if verbose:
        print("Ошибки после Левенберга "
              f"{format_verbose_number(best_errors[0].item())} "
              f"{format_verbose_number(best_errors[1].item())}")

    topology_error_limit = 1e-12
    orthogonality_error_limit = 1e-6

    if (
            best_errors[0].item() > topology_error_limit
            or best_errors[1].item() > orthogonality_error_limit
    ):
        if verbose:
            print("Решение отброшено: ошибки "
                  f"{format_verbose_number(best_errors[0].item())} "
                  f"{format_verbose_number(best_errors[1].item())}")
        return None


    if verbose:
        print("Лучшее решение: ошибки "
              f"{format_verbose_number(best_errors[0].item())} "
              f"{format_verbose_number(best_errors[1].item())}")


    return best_solution


@torch.no_grad()
def evolve_population_MCCDE(
        population,
        errors,
        pareto_indices,
        matrix,
        mask,
        forbidden_pairs_tensor,
        eye,
        F,
        CR
):
    population_size = len(population)

    population_tensor = population.to(dtype=DTYPE, device=DEVICE)
    errors_tensor = errors.to(dtype=DTYPE, device=DEVICE)

    pareto_choice = pareto_indices[
        torch.randint(0, len(pareto_indices), (population_size,), device=DEVICE)
    ]

    r1 = torch.randint(0, population_size, (population_size,), device=DEVICE)
    r2 = torch.randint(0, population_size, (population_size,), device=DEVICE)

    mutants = population_tensor[pareto_choice] + F * (population_tensor[r1] - population_tensor[r2])
    mutants = mutants.clamp(-1.0, 1.0)

    crossover_mask = torch.rand_like(population_tensor) < CR
    children = torch.where(crossover_mask, mutants, population_tensor)

    child_errors = find_target_functions(children, matrix, mask, forbidden_pairs_tensor, eye)

    child_dominates_parent = (
            (child_errors <= errors_tensor).all(dim=1)
            & (child_errors < errors_tensor).any(dim=1)
    )

    new_population = torch.where(
        child_dominates_parent[:, None, None],
        children,
        population_tensor
    )

    return new_population

@torch.no_grad()
def find_pareto_front(errors):
    errors = errors.to(dtype=DTYPE, device=DEVICE)

    current_errors = errors[:, None, :]
    candidate_errors = errors[None, :, :]

    not_worse = (candidate_errors <= current_errors).all(dim=2)
    strictly_better = (candidate_errors < current_errors).any(dim=2)
    dominates = not_worse & strictly_better

    dominated = dominates.any(dim=1)
    pareto_indices = torch.nonzero(~dominated, as_tuple=False).flatten()

    return pareto_indices

@torch.no_grad()
def select_best_pareto_index(errors, pareto_indices):
    if len(pareto_indices) == 0:
        raise ValueError("Pareto фронт пуст")

    pareto_errors = errors[pareto_indices]
    pareto_scores = pareto_errors.sum(dim=1)
    best_score = pareto_scores.min()
    best_positions = torch.nonzero(pareto_scores == best_score, as_tuple=False).flatten()

    if len(best_positions) > 1:
        best_position = best_positions[
            torch.argmin(pareto_errors[best_positions, 0])
        ]
    else:
        best_position = best_positions[0]

    return pareto_indices[best_position]


#Функция возвращает массив ошибок (по числу на каждый элемент популяции). Чем больше ошибка, тем меньше индивид соответствует маске
@torch.no_grad()
def find_target_functions(population, matrix, mask, forbidden_pairs_tensor=None, eye=None):
    population_size, order, _ = population.shape
    extended_order = order + 2

    Q = torch.zeros(
        (population_size, extended_order, extended_order),
        dtype=DTYPE,
        device=DEVICE
    )
    Q[:, 0, 0] = 1.0
    Q[:, -1, -1] = 1.0
    Q[:, 1:-1, 1:-1] = population

    M_new = Q.transpose(-1, -2) @ matrix.M_ext_tensor @ Q

    if forbidden_pairs_tensor is None:
        forbidden_pairs_tensor = torch.as_tensor(
            mask.get_forbidden_links(),
            dtype=torch.long,
            device=DEVICE
        )

    if forbidden_pairs_tensor.numel() == 0:
        topology_error = torch.zeros(population_size, dtype=DTYPE, device=DEVICE)
    else:
        topology_error = (
                M_new[:, forbidden_pairs_tensor[:, 0], forbidden_pairs_tensor[:, 1]]
                .square()
                .sum(dim=1)
        )

    if eye is None:
        eye = torch.eye(extended_order, dtype=DTYPE, device=DEVICE)

    orthogonality_error = torch.linalg.matrix_norm(
        Q.transpose(-1, -2) @ Q - eye,
        dim=(-2, -1)
    )

    objectives = torch.stack(
        (topology_error, orthogonality_error),
        dim=1
    )

    return objectives


def levenberg_optimization(
        A,
        matrix,
        mask,
        lambda0=1e-2,
        nu=2,
        max_iterations=500,
        target_error=1e-16,
        step_tolerance=1e-10,
        gradient_tolerance=1e-10,
        topology_weight=1.0,
        orthogonality_weight=1.0,
):

    order = matrix.ORDER

    A_tensor = A if isinstance(A, torch.Tensor) else torch.as_tensor(A, dtype=DTYPE, device=DEVICE)
    A_tensor = A_tensor.to(dtype=DTYPE, device=DEVICE)

    if A_tensor.shape == (order + 2, order + 2):
        Q_center = A_tensor[1:-1, 1:-1]
    elif A_tensor.shape == (order, order):
        Q_center = A_tensor
    else:
        raise ValueError(
            "A должен быть центральным блоком Q размера ({0}, {0}) "
            "или полной матрицей Q размера ({1}, {1})".format(order, order + 2)
        )

    x = Q_center.detach().clone().reshape(-1)
    forbidden_pairs_tensor = torch.as_tensor(
        mask.get_forbidden_links(),
        dtype=torch.long,
        device=DEVICE
    )
    eye = torch.eye(order + 2, dtype=DTYPE, device=DEVICE)
    damping = torch.as_tensor(lambda0, dtype=DTYPE, device=DEVICE)
    nu_tensor = torch.as_tensor(nu, dtype=DTYPE, device=DEVICE)
    extended_order = order + 2
    variable_rows = torch.arange(1, order + 1, dtype=torch.long, device=DEVICE).repeat_interleave(order)
    variable_cols = torch.arange(1, order + 1, dtype=torch.long, device=DEVICE).repeat(order)
    orthogonality_rows = torch.arange(extended_order, dtype=torch.long, device=DEVICE).repeat_interleave(extended_order)
    orthogonality_cols = torch.arange(extended_order, dtype=torch.long, device=DEVICE).repeat(extended_order)

    def build_Q_from_vector(vector):
        return build_Q(vector.reshape(order, order))

    def residual(vector):
        Q = build_Q_from_vector(vector)
        M_new = Q.T @ matrix.M_ext_tensor @ Q

        if forbidden_pairs_tensor.numel() == 0:
            topology_residual = vector.new_empty(0)
        else:
            topology_residual = M_new[
                forbidden_pairs_tensor[:, 0],
                forbidden_pairs_tensor[:, 1]
            ] * topology_weight

        orthogonality_residual = (
                (Q.T @ Q - eye).reshape(-1) * orthogonality_weight
        )

        return torch.cat((topology_residual, orthogonality_residual))

    def residual_and_jacobian(vector):
        Q = build_Q_from_vector(vector)
        MQ = matrix.M_ext_tensor @ Q
        QTM = Q.T @ matrix.M_ext_tensor
        M_new = QTM @ Q

        if forbidden_pairs_tensor.numel() == 0:
            topology_residual = vector.new_empty(0)
            topology_jacobian = vector.new_empty(0, vector.numel())
        else:
            forbidden_rows = forbidden_pairs_tensor[:, 0]
            forbidden_cols = forbidden_pairs_tensor[:, 1]
            topology_residual = M_new[forbidden_rows, forbidden_cols] * topology_weight
            topology_jacobian = (
                (variable_cols.unsqueeze(0) == forbidden_rows.unsqueeze(1)).to(dtype=DTYPE)
                * MQ[variable_rows.unsqueeze(0), forbidden_cols.unsqueeze(1)]
                + (variable_cols.unsqueeze(0) == forbidden_cols.unsqueeze(1)).to(dtype=DTYPE)
                * QTM[forbidden_rows.unsqueeze(1), variable_rows.unsqueeze(0)]
            ) * topology_weight

        orthogonality = Q.T @ Q - eye
        orthogonality_residual = orthogonality.reshape(-1) * orthogonality_weight
        orthogonality_jacobian = (
            (variable_cols.unsqueeze(0) == orthogonality_rows.unsqueeze(1)).to(dtype=DTYPE)
            * Q[variable_rows.unsqueeze(0), orthogonality_cols.unsqueeze(1)]
            + (variable_cols.unsqueeze(0) == orthogonality_cols.unsqueeze(1)).to(dtype=DTYPE)
            * Q[variable_rows.unsqueeze(0), orthogonality_rows.unsqueeze(1)]
        ) * orthogonality_weight

        return (
            torch.cat((topology_residual, orthogonality_residual)),
            torch.cat((topology_jacobian, orthogonality_jacobian), dim=0)
        )

    best_x = x.clone()
    best_loss = torch.inf

    for _ in range(max_iterations):
        current_residual, jacobian = residual_and_jacobian(x)
        current_loss = current_residual.square().sum()

        if current_loss < best_loss:
            best_loss = current_loss.detach()
            best_x = x.detach().clone()

        if current_loss <= target_error:
            break

        jtj = jacobian.T @ jacobian
        gradient = jacobian.T @ current_residual

        if torch.linalg.vector_norm(gradient) <= gradient_tolerance:
            break

        lhs = jtj + damping * torch.eye(x.numel(), dtype=DTYPE, device=DEVICE)
        rhs = -gradient

        try:
            step = torch.linalg.solve(lhs, rhs)
        except RuntimeError:
            try:
                step = torch.linalg.lstsq(lhs, rhs).solution
            except RuntimeError:
                step = torch.linalg.lstsq(lhs.cpu(), rhs.cpu()).solution.to(device=DEVICE)

        if torch.linalg.vector_norm(step) <= step_tolerance * (torch.linalg.vector_norm(x.detach()) + step_tolerance):
            break

        candidate_x = x.detach() + step
        candidate_loss = residual(candidate_x).square().sum()

        if torch.isfinite(candidate_loss) and candidate_loss < current_loss:
            x = candidate_x
            if candidate_loss < best_loss:
                best_loss = candidate_loss.detach()
                best_x = candidate_x.detach().clone()
            damping = damping / nu_tensor
        else:
            x = x.detach()
            damping = damping * nu_tensor

    Q = build_Q(best_x.reshape(order, order))

    return Q



def build_Q(Q_center):
    order = len(Q_center)

    Q = torch.zeros(
        (order+2, order+2),
        dtype=DTYPE,
        device=DEVICE,
    )

    Q[0, 0] = 1.0
    Q[-1, -1] = 1.0
    Q[1:-1, 1:-1] = Q_center

    return Q


def format_verbose_number(value):
    value = float(value)
    if abs(value) <= 0.9:
        return f"{value:.3e}"
    return f"{value:.6f}"
