from Optimizers.Optimizer import *


class LMOptimizer(Optimizer):
    """
    Батчевый multi-start Levenberg-Marquardt на ортогональной группе.

    Каждый из ``runs`` запусков хранит собственную ортогональную матрицу Q.
    LM ищет шаг только по независимым направлениям вращения:
    order * (order - 1) // 2 параметров вместо order**2 элементов Q.
    """

    def __init__(
        self,
        matrix: CoupledMatrix,
        mask: MaskMatrix,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        verbose: bool = False,
        plot: bool = False,
        runs: int = 100,
        max_iterations: int = 100,
        lambda0: float = 1e-2,
        nu: float = 2.0,
        target_error: float = 1e-12,
        step_tolerance: float = 1e-10,
        gradient_tolerance: float = 1e-10,
        seed: int=2026
    ):
        super().__init__(
            matrix=matrix,
            mask=mask,
            device=device,
            dtype=dtype,
            verbose=verbose,
            plot=plot,
        )

        self.runs = runs
        self.max_iterations = max_iterations
        self.lambda0 = lambda0
        self.nu = nu
        self.target_error = target_error
        self.step_tolerance = step_tolerance
        self.gradient_tolerance = gradient_tolerance
        self.seed = seed

        self._validate_lm_arguments()
        self._correct_hyperparameters()


    def _correct_hyperparameters(self):
        # В зависимости от порядка фильтра решаем, сколько итераций необходимо потратить на оптимизацию
        if self.order < 8 :
            pass
        elif self.order == 8:
            pass
        elif self.order == 10:
            pass
        elif self.order == 12:
            pass
        elif self.order == 14:
            pass
        elif self.order == 16:
            pass
        elif self.order == 18:
            pass
        elif self.order == 20:
            pass
        else:
            pass

        return 0


    @torch.no_grad()
    def optimize(self) -> OptimizerResult:
        # Запускает весь батч ``runs`` и возвращает лучшее решение

        if self.verbose:
            print("Запущен оптимизатор LMOptimizer")
            print(f"Размер пачки: {self.runs}, число итераций: {self.max_iterations}")


        matrices, topology_errors, orthogonality_errors = self._run_lm()
        best_index = torch.argmin(topology_errors)
        best_matrix = matrices[best_index]
        best_matrix_cpu = best_matrix.cpu()
        best_errors_cpu = torch.stack(
            (
                topology_errors[best_index],
                orthogonality_errors[best_index],
            )
        ).cpu()

        return OptimizerResult(
            matrix_tensor=best_matrix,
            matrix_object=CoupledMatrix(best_matrix_cpu, is_M_ext=True),
            topology_error=float(best_errors_cpu[0]),
            orthogonal_error=float(best_errors_cpu[1]),
        )


    @torch.no_grad()
    def optimize_many(self,
                      compare_accuracy: int = 2,
                      full_coincidences: bool = False,
                      link_tolerance: float | None = None,
                      visualize: bool = False,
                      success_rate: bool = False
                      ) -> list[OptimizerResult] | tuple[list[OptimizerResult], float]:
        """
        Запускает один батч ``runs`` и возвращает валидные уникальные решения.

        Поиск не повторяется в Python-цикле. Дубликаты сравниваются по
        округлённым абсолютным значениям элементов матриц.

        Параметр full_coincidences указывает, должны ли решения полностью
        соответствовать маске. link_tolerance задаёт минимальный модуль
        обязательной связи; по умолчанию он согласован с target_error.

        Если success_rate=True, вторым значением возвращается доля
        валидных запусков от общего числа runs. Доля считается
        до удаления дубликатов.
        """

        if not isinstance(compare_accuracy, int) or compare_accuracy < 0:
            raise ValueError(
                "compare_accuracy должен быть неотрицательным целым числом"
            )
        if not isinstance(full_coincidences, bool):
            raise ValueError("full_coincidences должен быть bool")
        if not isinstance(success_rate, bool):
            raise ValueError("success_rate должен быть bool")
        if link_tolerance is None:
            link_tolerance = self._default_link_tolerance()
        elif (
            isinstance(link_tolerance, bool)
            or not isinstance(link_tolerance, (int, float))
            or not np.isfinite(link_tolerance)
            or link_tolerance < 0
        ):
            raise ValueError(
                "link_tolerance должен быть конечным неотрицательным числом"
            )
        else:
            link_tolerance = float(link_tolerance)

        matrices, topology_errors, orthogonality_errors = self._run_lm()

        if full_coincidences:
            off_diagonal = ~torch.eye(
                self.extended_order,
                dtype=torch.bool,
                device=self.device,
            )

            required_links = (
                self.mask.M_ext_tensor.bool() & off_diagonal
            )

            is_full_coincidences = (
                matrices[:, required_links].abs() > link_tolerance
            ).all(dim=1)

            valid = (
                torch.isfinite(matrices).all(dim=(-2, -1))
                & torch.isfinite(topology_errors)
                & torch.isfinite(orthogonality_errors)
                & (topology_errors <= self.target_error)
                & is_full_coincidences
                & (
                    orthogonality_errors
                    <= self._orthogonality_tolerance()
                )
            )

        else:
            valid = (
                torch.isfinite(matrices).all(dim=(-2, -1))
                & torch.isfinite(topology_errors)
                & torch.isfinite(orthogonality_errors)
                & (topology_errors <= self.target_error)
                & (
                    orthogonality_errors
                    <= self._orthogonality_tolerance()
                )
            )

        success_coefficient = float(valid.sum().item() / self.runs)

        matrices = matrices[valid]
        topology_errors = topology_errors[valid]
        orthogonality_errors = orthogonality_errors[valid]

        if matrices.shape[0] == 0:
            if success_rate:
                return [], success_coefficient
            return []

        unique_indices = self._unique_indices(
            matrices,
            compare_accuracy
        )
        matrices = matrices[unique_indices]
        topology_errors = topology_errors[unique_indices]
        orthogonality_errors = orthogonality_errors[unique_indices]

        # Один пакетный перенос вместо CUDA-синхронизации для каждого
        # отдельного результата.
        matrices_cpu = matrices.cpu()
        errors_cpu = torch.stack(
            (topology_errors, orthogonality_errors),
            dim=1,
        ).cpu()

        results = [
            OptimizerResult(
                matrix_tensor=matrices[index].clone(),
                matrix_object=CoupledMatrix(
                    matrices_cpu[index],
                    is_M_ext=True,
                ),
                topology_error=float(errors_cpu[index, 0]),
                orthogonal_error=float(errors_cpu[index, 1]),
            )
            for index in range(matrices.shape[0])
            ]

        if visualize:
            # Вывод в терминал всех найденных матриц с проверкой маски и подсчёт их числа
            counter = 0
            for result in results:
                result.matrix_object.check_mask(self.mask)
                counter += 1
            print(f"Найдено решений: {counter}")

        if success_rate:
            return results, success_coefficient
        return results


    @torch.no_grad()
    def optimize_iterations(self) -> list[int]:
        """
        Возвращает число итераций до первого решения для каждого запуска.

        0 означает, что начальная матрица уже удовлетворяла ограничениям,
        -1 означает, что запуск завершился без решения или исчерпал
        max_iterations.
        """
        (
            matrices,
            topology_errors,
            orthogonality_errors,
            iterations_to_solution,
        ) = self._run_lm(return_iterations=True)

        valid = (
            torch.isfinite(matrices).all(dim=(-2, -1))
            & torch.isfinite(topology_errors)
            & torch.isfinite(orthogonality_errors)
            & (topology_errors <= self.target_error)
            & (
                orthogonality_errors
                <= self._orthogonality_tolerance()
            )
        )
        iterations_to_solution = torch.where(
            valid,
            iterations_to_solution,
            -1,
        )
        return iterations_to_solution.cpu().tolist()


    @torch.no_grad()
    def _run_lm(
        self,
        return_iterations: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Выполняет LM одновременно для всех запусков.

        В точке Q направление E_p задаёт Q(t) = Q exp(t E_p). Поэтому
        производная M' = Q^T M Q равна M' E_p - E_p M'. Шаг обновляет Q
        преобразованием Кэли, которое сохраняет ортогональность.
        """

        forbidden_rows, forbidden_cols = self._forbidden_indices()
        center_basis, extended_basis = self._skew_bases()
        center_eye = torch.eye(
            self.order,
            dtype=self.dtype,
            device=self.device,
        )
        extended_eye = torch.eye(
            self.extended_order,
            dtype=self.dtype,
            device=self.device,
        )
        parameters_eye = torch.eye(
            self.number_of_parameters,
            dtype=self.dtype,
            device=self.device,
        )

        Q = self._random_orthogonal_Q()
        best_Q = Q.clone()
        best_loss = torch.full(
            (self.runs,),
            torch.inf,
            dtype=self.dtype,
            device=self.device,
        )
        damping = torch.full(
            (self.runs,),
            self.lambda0,
            dtype=self.dtype,
            device=self.device,
        )
        active = torch.ones(
            self.runs,
            dtype=torch.bool,
            device=self.device,
        )
        iterations_to_solution = None
        if return_iterations:
            iterations_to_solution = torch.full(
                (self.runs,),
                -1,
                dtype=torch.long,
                device=self.device,
            )
        step_limit = self.step_tolerance * (
            np.sqrt(self.number_of_parameters)
            + self.step_tolerance
        )
        stop_check_interval = (
            1 if torch.device(self.device).type == "cpu" else 16
        )

        for iteration in range(self.max_iterations):
            transformed, residual = self._transform_and_residual(
                Q,
                forbidden_rows,
                forbidden_cols,
            )
            loss = residual.square().sum(dim=1)
            jacobian = self._topology_jacobian(
                transformed,
                extended_basis,
                forbidden_rows,
                forbidden_cols,
            )

            finite = (
                torch.isfinite(loss)
                & torch.isfinite(residual).all(dim=1)
                & torch.isfinite(jacobian).all(dim=(1, 2))
            )
            if iterations_to_solution is not None:
                current_topology_error = (
                    transformed * (1 - self.mask.M_ext_tensor)
                ).square().sum(dim=(-2, -1))
                current_success = (
                    torch.isfinite(transformed).all(dim=(-2, -1))
                    & (current_topology_error <= self.target_error)
                    & (iterations_to_solution < 0)
                )
                iterations_to_solution.masked_fill_(
                    current_success,
                    iteration,
                )
            better = finite & (loss < best_loss)
            best_loss = torch.where(better, loss, best_loss)
            best_Q = torch.where(
                better[:, None, None],
                Q,
                best_Q,
            )

            jacobian_t = jacobian.transpose(-2, -1)
            gradient = (
                jacobian_t @ residual.unsqueeze(-1)
            ).squeeze(-1)
            active &= (
                finite
                & (2 * loss > self.target_error)
                & (
                    torch.linalg.vector_norm(gradient, dim=1)
                    > self.gradient_tolerance
                )
                & torch.isfinite(damping)
            )

            lhs = (
                jacobian_t @ jacobian
                + damping[:, None, None] * parameters_eye
            )
            rhs = -gradient
            lhs = torch.where(
                active[:, None, None],
                lhs,
                parameters_eye.expand(self.runs, -1, -1),
            )
            rhs = torch.where(
                active[:, None],
                rhs,
                torch.zeros_like(rhs),
            )

            step, solve_info = torch.linalg.solve_ex(
                lhs,
                rhs.unsqueeze(-1),
                check_errors=False,
            )
            step = step.squeeze(-1)
            solve_ok = (
                (solve_info == 0)
                & torch.isfinite(step).all(dim=1)
            )
            step = torch.where(
                (active & solve_ok)[:, None],
                step,
                torch.zeros_like(step),
            )
            attempted = (
                active
                & solve_ok
                & (
                    torch.linalg.vector_norm(step, dim=1)
                    > step_limit
                )
            )

            candidate_Q, cayley_solve_ok = self._cayley_update(
                Q,
                step,
                center_basis,
                center_eye,
            )
            attempted &= cayley_solve_ok
            (
                candidate_transformed,
                candidate_residual,
            ) = self._transform_and_residual(
                candidate_Q,
                forbidden_rows,
                forbidden_cols,
            )
            candidate_loss = candidate_residual.square().sum(dim=1)
            improved = (
                attempted
                & torch.isfinite(candidate_loss)
                & (candidate_loss < loss)
            )
            if iterations_to_solution is not None:
                candidate_topology_error = (
                    candidate_transformed * (1 - self.mask.M_ext_tensor)
                ).square().sum(dim=(-2, -1))
                candidate_success = (
                    improved
                    & torch.isfinite(candidate_transformed).all(dim=(-2, -1))
                    & (candidate_topology_error <= self.target_error)
                    & (iterations_to_solution < 0)
                )
                iterations_to_solution.masked_fill_(
                    candidate_success,
                    iteration + 1,
                )

            better_candidate = improved & (
                candidate_loss < best_loss
            )
            best_loss = torch.where(
                better_candidate,
                candidate_loss,
                best_loss,
            )
            best_Q = torch.where(
                better_candidate[:, None, None],
                candidate_Q,
                best_Q,
            )
            Q = torch.where(
                improved[:, None, None],
                candidate_Q,
                Q,
            )
            damping = torch.where(
                improved,
                damping / self.nu,
                torch.where(
                    attempted,
                    damping * self.nu,
                    damping,
                ),
            )
            active = attempted

            # На ускорителе active.any() синхронизирует устройство с CPU.
            # Редкая проверка сохраняет раннюю остановку без синхронизации
            # на каждой итерации.
            if (
                (iteration + 1) % stop_check_interval == 0
                and not bool(active.any())
            ):
                break

        transformed, _ = self._transform_and_residual(
            best_Q,
            forbidden_rows,
            forbidden_cols,
        )
        topology_errors = (
            transformed * (1 - self.mask.M_ext_tensor)
        ).square().sum(dim=(-2, -1))
        orthogonality_errors = (
            best_Q.transpose(-2, -1) @ best_Q - extended_eye
        ).square().sum(dim=(-2, -1))

        if self.verbose:
            valid = (
                (topology_errors <= self.target_error)
                & (
                    orthogonality_errors
                    <= self._orthogonality_tolerance()
                )
            ).sum().item()
            print(f"LM: {valid}/{self.runs} валидных запусков")

            if valid <= 0:
                print("Не было найдено ни одного валидного решения")

        result = (
            transformed.detach(),
            topology_errors.detach(),
            orthogonality_errors.detach(),
        )
        if iterations_to_solution is not None:
            return result + (iterations_to_solution.detach(),)
        return result


    def _transform_and_residual(
        self,
        Q: torch.Tensor,
        forbidden_rows: torch.Tensor,
        forbidden_cols: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        transformed = (
            Q.transpose(-2, -1)
            @ self.matrix.M_ext_tensor
            @ Q
        )
        residual = transformed[
            :,
            forbidden_rows,
            forbidden_cols,
        ]
        return transformed, residual


    @staticmethod
    def _topology_jacobian(
        transformed: torch.Tensor,
        basis: torch.Tensor,
        forbidden_rows: torch.Tensor,
        forbidden_cols: torch.Tensor,
    ) -> torch.Tensor:
        # Возвращает d(ME - EM) только для запрещённых связей.

        return (
            torch.einsum(
                "rfk,pkf->rfp",
                transformed[:, forbidden_rows, :],
                basis[:, :, forbidden_cols],
            )
            - torch.einsum(
                "pfk,rkf->rfp",
                basis[:, forbidden_rows, :],
                transformed[:, :, forbidden_cols],
            )
        )


    def _cayley_update(
        self,
        Q: torch.Tensor,
        step: torch.Tensor,
        center_basis: torch.Tensor,
        center_eye: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        skew_step = torch.einsum(
            "rp,pij->rij",
            step,
            center_basis,
        )
        half_step = 0.5 * skew_step
        rotation, solve_info = torch.linalg.solve_ex(
            center_eye - half_step,
            center_eye + half_step,
            check_errors=False,
        )
        solve_ok = solve_info == 0
        rotation = torch.where(
            solve_ok[:, None, None],
            rotation,
            center_eye,
        )
        center = Q[:, 1:-1, 1:-1] @ rotation
        return self._extend_Q(center), solve_ok


    def _random_orthogonal_Q(self) -> torch.Tensor:
        torch.manual_seed(self.seed)
        center = torch.rand(
            (self.runs, self.order, self.order),
            dtype=self.dtype,
            device=self.device
        ) * 2 - 1
        center, _ = torch.linalg.qr(center)
        return self._extend_Q(center)


    def _skew_bases(self) -> tuple[torch.Tensor, torch.Tensor]:
        rows, cols = torch.triu_indices(
            self.order,
            self.order,
            offset=1,
            device=self.device,
        )
        indices = torch.arange(
            self.number_of_parameters,
            device=self.device,
        )
        center_basis = torch.zeros(
            (
                self.number_of_parameters,
                self.order,
                self.order,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        center_basis[indices, rows, cols] = 1
        center_basis[indices, cols, rows] = -1

        extended_basis = torch.zeros(
            (
                self.number_of_parameters,
                self.extended_order,
                self.extended_order,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        extended_basis[:, 1:-1, 1:-1] = center_basis
        return center_basis, extended_basis


    def _forbidden_indices(self) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = torch.as_tensor(
            self.mask.get_forbidden_links(),
            dtype=torch.long,
            device=self.device,
        ).reshape(-1, 2)
        return pairs[:, 0], pairs[:, 1]


    def _extend_Q(self, center: torch.Tensor) -> torch.Tensor:
        Q = torch.zeros(
            (
                center.shape[0],
                self.extended_order,
                self.extended_order,
            ),
            dtype=center.dtype,
            device=center.device,
        )
        Q[:, 0, 0] = 1
        Q[:, -1, -1] = 1
        Q[:, 1:-1, 1:-1] = center
        return Q


    @staticmethod
    def _unique_indices(
        matrices: torch.Tensor,
        compare_accuracy: int,
    ) -> torch.Tensor:
        keys = torch.round(
            matrices,
            decimals=compare_accuracy,
        ).abs().flatten(start_dim=1)
        _, inverse = torch.unique(
            keys,
            dim=0,
            return_inverse=True,
        )
        order = torch.argsort(inverse, stable=True)
        sorted_inverse = inverse[order]
        first = torch.cat(
            (
                torch.ones(
                    1,
                    dtype=torch.bool,
                    device=matrices.device,
                ),
                sorted_inverse[1:] != sorted_inverse[:-1],
            )
        )
        return order[first]


    def _orthogonality_tolerance(self) -> float:
        eps = torch.finfo(self.dtype).eps
        numerical_floor = (
            100 * eps * eps * self.extended_order * self.extended_order
        )
        return max(self.target_error, numerical_floor)


    def _default_link_tolerance(self) -> float:
        matrix_scale = max(1.0, float(np.abs(self.matrix.M_ext).max()))
        numerical_floor = (
            100 * torch.finfo(self.dtype).eps * matrix_scale
        )
        return max(float(np.sqrt(self.target_error)), numerical_floor)


    def _validate_lm_arguments(self) -> None:
        if self.dtype == torch.float16:
            raise ValueError("LMOptimizer не поддерживает float16")
        if not isinstance(self.runs, int) or self.runs <= 0:
            raise ValueError("runs должен быть положительным целым числом")
        if not isinstance(self.max_iterations, int) or self.max_iterations <= 0:
            raise ValueError(
                "max_iterations должен быть положительным целым числом"
            )
        if self.lambda0 <= 0:
            raise ValueError("lambda0 должен быть больше нуля")
        if self.nu <= 1:
            raise ValueError("nu должен быть больше единицы")
        if self.target_error < 0:
            raise ValueError("target_error не может быть отрицательным")
        if self.step_tolerance < 0:
            raise ValueError("step_tolerance не может быть отрицательным")
        if self.gradient_tolerance < 0:
            raise ValueError("gradient_tolerance не может быть отрицательным")

    def __str__(self) -> str:
        return "LMOptimizer"
