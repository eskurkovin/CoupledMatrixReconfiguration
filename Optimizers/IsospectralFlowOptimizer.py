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
                 delta: float = 1e-0):
        torch.manual_seed(self.seed)
        error_limit = 1e-12
        delta_limit = 1e-12

        I = torch.eye(self.extended_order,
                      device=self.device,
                      dtype=self.dtype) \
            .unsqueeze(0) \
            .repeat(number_of_matrices, 1, 1)

        Q = I.detach().clone()

        A = torch.rand(number_of_matrices, self.order, self.order, device=self.device, dtype=self.dtype) * 2 - 1

        Q_res, _ = torch.linalg.qr(A)
        Q[:, 1:-1, 1:-1] = Q_res

        # Тензор индивидуальных ошибок
        delta_tensor = torch.full(
            (number_of_matrices,),
            delta,
            device=DEVICE,
            dtype=DTYPE
        )

        # Логический тензор: какие ошибки продолжаем двигать? Изначально все
        active = torch.ones(number_of_matrices, device=DEVICE, dtype=torch.bool)

        M_before = Q.transpose(-2, -1) @ self.matrix.M_ext_tensor @ Q

        # Принудительно вырежем из матрицы запрещённые связи
        # Найдём матрицу, содержащую ТОЛЬКО запрещённые элементы
        X_before = M_before * (1 - self.mask.M_ext_tensor)

        # Найдём сумму квадратов запрещённых связей до преобразования
        errors_before = torch.sum(X_before.square(), dim=(1, 2))

        # Единственный цикл
        for iteration in range(iterations):

            active &= (
                    (errors_before >= error_limit)
                    & (delta_tensor >= delta_limit)
            )

            if not active.any():
                break

            # Градиент
            g = 4 * (M_before @ X_before - X_before @ M_before)

            # Зануляем угловые элементы, чтобы формула совпала
            g[:, 0, :] = g[:, :, 0] = 0
            g[:, -1, :] = g[:, :, -1] = 0

            g = torch.where(
                active[:, None, None],
                g,
                torch.zeros_like(g)
            )

            Q_after = Q @ (I - delta_tensor[:, None, None] * g)
            Q_res_after, _ = torch.linalg.qr(
                Q_after[:, 1:-1, 1:-1]
            )

            Q_after = I.detach().clone()

            Q_after[:, 1:-1, 1:-1] = Q_res_after

            # Считаем новую матрицу
            M_after = Q_after.transpose(-2, -1) @ self.matrix.M_ext_tensor @ Q_after
            X_after = M_after * (1 - self.mask.M_ext_tensor)
            errors_after = torch.sum(X_after.square(), dim=(1, 2))

            improved = errors_after < errors_before
            accepted = active & improved

            Q = torch.where(
                accepted[:, None, None],
                Q_after,
                Q
            )

            accepted_matrix = accepted[:, None, None]

            M_before = torch.where(
                accepted_matrix,
                M_after,
                M_before
            )

            X_before = torch.where(
                accepted_matrix,
                X_after,
                X_before
            )

            errors_before = torch.where(
                accepted,
                errors_after,
                errors_before
            )

            delta_tensor = torch.where(
                accepted,
                torch.clamp(delta_tensor * 1.1, max=delta),
                torch.where(
                    active,
                    delta_tensor * 0.5,
                    delta_tensor
                )
            )

        M_transformed = M_before
        errors = errors_before

        best_index = torch.argmin(errors)
        best_matrix = M_transformed[best_index]
        best_Q = Q[best_index]
        best_error = errors[best_index]

        result = OptimizerResult(
            matrix_tensor = best_matrix,
            matrix_object = CoupledMatrix(best_matrix, is_M_ext=True),
            topology_error = float(best_error),
            orthogonal_error = None
        )

        return result

    def __str__(self) -> str:
        return "IsospectralFlowOptimizer"














