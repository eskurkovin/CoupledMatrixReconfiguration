from Optimizers.Optimizer import *


class IsospectralFlowOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="cpu",
                 dtype: torch.dtype=torch.float64,
                 verbose: bool=False,
                 plot: bool=False,
                 seed: int=2026):
        super().__init__(
            matrix=matrix,
            mask=mask,
            device=device,
            dtype=dtype,
            verbose=verbose,
            plot=plot
        )

        self.seed = seed


    def optimize(self,
                 number_of_matrices: int=500,
                 iterations: int=500,
                 delta: float = 1e-0,
                 target_error: float = 1e-12):
        matrices, errors = self._run_flow(
            number_of_matrices=number_of_matrices,
            iterations=iterations,
            delta=delta,
            target_error=target_error
        )

        best_index = torch.argmin(errors)
        best_matrix = matrices[best_index]
        best_error = errors[best_index]

        result = OptimizerResult(
            matrix_tensor=best_matrix,
            matrix_object=CoupledMatrix(best_matrix, is_M_ext=True),
            topology_error=float(best_error),
            orthogonal_error=None
        )

        return result


    def optimize_many(self,
                      number_of_matrices: int=500,
                      iterations: int=500,
                      delta: float=1e-0,
                      target_error: float=1e-12,
                      compare_accuracy: int=2,
                      link_tolerance: float=1e-6) -> list[OptimizerResult]:
        matrices, errors = self._run_flow(
            number_of_matrices=number_of_matrices,
            iterations=iterations,
            delta=delta,
            target_error=target_error
        )

        off_diagonal = ~torch.eye(
            self.extended_order,
            dtype=torch.bool,
            device=self.device
        )
        required_links = self.mask.M_ext_tensor.bool() & off_diagonal
        valid = (
            torch.isfinite(matrices).all(dim=(-2, -1))
            & torch.isfinite(errors)
            & (errors <= target_error)
            & (matrices[:, required_links].abs() > link_tolerance).all(dim=1)
        )

        matrices = matrices[valid]
        errors = errors[valid]
        if matrices.shape[0] == 0:
            return []

        matrices_cpu = matrices.cpu()
        errors_cpu = errors.cpu()
        unique_indices = []
        solution_keys = set()

        for index, matrix in enumerate(matrices_cpu):
            key = np.abs(
                np.round(matrix.numpy(), decimals=compare_accuracy)
            ).tobytes()
            if key not in solution_keys:
                solution_keys.add(key)
                unique_indices.append(index)

        return [
            OptimizerResult(
                matrix_tensor=matrices[index].clone(),
                matrix_object=CoupledMatrix(
                    matrices_cpu[index],
                    is_M_ext=True
                ),
                topology_error=float(errors_cpu[index]),
                orthogonal_error=None
            )
            for index in unique_indices
        ]


    def _run_flow(self,
                  number_of_matrices: int,
                  iterations: int,
                  delta: float,
                  target_error: float) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(self.seed)
        delta_limit = 1e-12

        I = torch.eye(self.extended_order,
                      device=self.device,
                      dtype=self.dtype) \
            .unsqueeze(0) \
            .repeat(number_of_matrices, 1, 1)

        Q = I.detach().clone()

        Q_res = torch.eye(
            self.order,
            device=self.device,
            dtype=self.dtype
        ).unsqueeze(0).repeat(number_of_matrices, 1, 1)
        angles = torch.rand(
            number_of_matrices,
            self.number_of_parameters,
            device=self.device,
            dtype=self.dtype
        ) * (2 * np.pi)
        angle_index = 0
        for i in range(self.order - 1):
            for j in range(i + 1, self.order):
                cosine = torch.cos(angles[:, angle_index])[:, None]
                sine = torch.sin(angles[:, angle_index])[:, None]
                column_i = Q_res[:, :, i].clone()
                column_j = Q_res[:, :, j].clone()
                Q_res[:, :, i] = cosine * column_i + sine * column_j
                Q_res[:, :, j] = -sine * column_i + cosine * column_j
                angle_index += 1

        Q[:, 1:-1, 1:-1] = Q_res

        # Тензор индивидуальных ошибок
        delta_tensor = torch.full(
            (number_of_matrices,),
            delta,
            device=self.device,
            dtype=self.dtype
        )

        # Логический тензор: какие ошибки продолжаем двигать? Изначально все
        active = torch.ones(
            number_of_matrices,
            device=self.device,
            dtype=torch.bool
        )

        M_before = Q.transpose(-2, -1) @ self.matrix.M_ext_tensor @ Q

        # Принудительно вырежем из матрицы запрещённые связи
        # Найдём матрицу, содержащую ТОЛЬКО запрещённые элементы
        X_before = M_before * (1 - self.mask.M_ext_tensor)

        # Найдём сумму квадратов запрещённых связей до преобразования
        errors_before = torch.sum(X_before.square(), dim=(1, 2))

        # Единственный цикл
        for iteration in range(iterations):

            active &= (
                    (errors_before >= target_error)
                    & (delta_tensor >= delta_limit)
            )

            if not active.any():
                break

            active_indices = torch.nonzero(active, as_tuple=False).flatten()
            Q_active = Q[active_indices]
            M_active = M_before[active_indices]
            X_active = X_before[active_indices]
            I_active = I[active_indices]
            delta_active = delta_tensor[active_indices]

            # Градиент
            g = 4 * (M_active @ X_active - X_active @ M_active)

            # Зануляем угловые элементы, чтобы формула совпала
            g[:, 0, :] = g[:, :, 0] = 0
            g[:, -1, :] = g[:, :, -1] = 0

            Q_after = Q_active @ (
                I_active - delta_active[:, None, None] * g
            )
            Q_res_after, _ = torch.linalg.qr(
                Q_after[:, 1:-1, 1:-1]
            )

            Q_after = I_active.detach().clone()

            Q_after[:, 1:-1, 1:-1] = Q_res_after

            # Считаем новую матрицу
            M_after = Q_after.transpose(-2, -1) @ self.matrix.M_ext_tensor @ Q_after
            X_after = M_after * (1 - self.mask.M_ext_tensor)
            errors_after = torch.sum(X_after.square(), dim=(1, 2))

            improved = errors_after < errors_before[active_indices]
            accepted_indices = active_indices[improved]
            rejected_indices = active_indices[~improved]

            Q[accepted_indices] = Q_after[improved]
            M_before[accepted_indices] = M_after[improved]
            X_before[accepted_indices] = X_after[improved]
            errors_before[accepted_indices] = errors_after[improved]

            delta_tensor[accepted_indices] = torch.clamp(
                delta_tensor[accepted_indices] * 1.1,
                max=delta
            )
            delta_tensor[rejected_indices] *= 0.5

        return M_before, errors_before

    def __str__(self) -> str:
        return "IsospectralFlowOptimizer"








