from Optimizers.Optimizer import *


class LBFGSOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="cpu",
                 dtype: torch.dtype=torch.float64,
                 verbose: bool=False,
                 plot: bool=False,
                 runs: int=100,
                 budget: int=1000,
                 learning_rate: float=1.0,
                 tolerance_grad: float=1e-12,
                 tolerance_change: float=1e-15,
                 history_size: int=100,
                 target_error: float=1e-12,
                 seed:int=2026
                 ):
        super().__init__(
            matrix=matrix,
            mask=mask,
            device=device,
            dtype=dtype,
            verbose=verbose,
            plot=plot
        )

        self.runs = runs
        self.budget = budget
        self.learning_rate = learning_rate
        self.tolerance_grad = tolerance_grad
        self.tolerance_change = tolerance_change
        self.history_size = history_size
        self.target_error = target_error
        self.seed = seed

        if (
            isinstance(self.runs, bool)
            or not isinstance(self.runs, int)
            or self.runs <= 0
        ):
            raise ValueError("runs должен быть положительным целым числом")
        if (
            isinstance(self.budget, bool)
            or not isinstance(self.budget, int)
            or self.budget <= 0
        ):
            raise ValueError("budget должен быть положительным целым числом")


    def optimize(self):
        parameters = self._initial_parameters(1)[0]
        return self._optimize_parameters(parameters)


    def optimize_many(self,
                      compare_accuracy: int=2,
                      full_coincidences: bool=False,
                      link_tolerance: float | None=None,
                      success_rate: bool=False,
                      visualize: bool=False,
                      check_errors: bool=False
                      ) -> list[OptimizerResult] | tuple[list[OptimizerResult], float]:
        if not isinstance(compare_accuracy, int) or compare_accuracy < 0:
            raise ValueError(
                "compare_accuracy должен быть неотрицательным целым числом"
            )
        if link_tolerance is None:
            link_tolerance = max(
                np.sqrt(self.target_error),
                100 * torch.finfo(self.dtype).eps
                * float(self.matrix.M_ext_tensor.abs().max())
            )

        initial_parameters = self._initial_parameters(self.runs)
        results = [
            self._optimize_parameters(parameters)
            for parameters in initial_parameters
        ]

        required_links = (
            self.mask.M_ext.astype(bool)
            & ~np.eye(self.extended_order, dtype=bool)
        )
        eps = torch.finfo(self.dtype).eps
        orthogonality_tolerance = max(
            self.target_error,
            100 * eps * eps * self.extended_order * self.extended_order
        )
        valid_results = []
        for result in results:
            matrix = result.matrix_object.M_ext
            valid = (
                np.isfinite(matrix).all()
                and np.isfinite(result.topology_error)
                and np.isfinite(result.orthogonal_error)
                and result.topology_error <= self.target_error
                and result.orthogonal_error <= orthogonality_tolerance
            )
            if full_coincidences:
                valid = valid and np.all(
                    np.abs(matrix[required_links]) > link_tolerance
                )
            if valid:
                valid_results.append(result)

        success_coefficient = len(valid_results) / self.runs
        unique_results = []
        solution_keys = set()
        for result in valid_results:
            key = np.abs(np.round(
                result.matrix_object.M_ext,
                decimals=compare_accuracy
            )).tobytes()
            if key not in solution_keys:
                solution_keys.add(key)
                unique_results.append(result)


        if visualize:
            # Вывод в терминал всех найденных матриц с проверкой маски и подсчёт их числа
            counter = 0
            for result in unique_results:
                result.matrix_object.check_mask(self.mask)
                counter += 1
            print(f"Найдено решений: {counter}")

        if success_rate:
            return unique_results, success_coefficient
        return unique_results


    def _initial_parameters(self, runs):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        parameters = torch.empty(
            (runs, self.number_of_parameters),
            dtype=self.dtype,
            device="cpu"
        ).uniform_(
            -1.0,
            1.0,
            generator=generator
        ).to(self.device)
        return parameters


    def _optimize_parameters(self, initial_parameters):
        parameters = initial_parameters.detach().clone().requires_grad_()

        optimizer = torch.optim.LBFGS(
            [parameters],
            lr=self.learning_rate,
            max_iter=self.budget,
            max_eval=self.budget * 2,
            tolerance_grad=self.tolerance_grad,
            tolerance_change=self.tolerance_change,
            history_size=self.history_size,
            line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            loss = self.loss_function(parameters)
            loss.backward()
            return loss

        optimizer.step(closure)

        with torch.no_grad():
            Q = self._build_Q(parameters)
            M = Q.T @ self.matrix.M_ext_tensor @ Q
            topology_error = self.loss_function(parameters)
            orthogonal_error = (
                Q.T @ Q - torch.eye(
                    self.extended_order,
                    dtype=self.dtype,
                    device=self.device
                )
            ).square().sum()

        result = OptimizerResult(
            matrix_tensor=M,
            matrix_object=CoupledMatrix(M, is_M_ext=True),
            topology_error=float(topology_error),
            orthogonal_error=float(orthogonal_error)
        )

        return result


    def _build_Q(self, parameters):
        if parameters.shape != (self.number_of_parameters,):
            raise ValueError(
                "Ожидался вектор параметров формы "
                f"({self.number_of_parameters},), получена {parameters.shape}"
            )

        K = torch.zeros(
            (self.order, self.order),
            dtype=self.dtype,
            device=self.device
        )
        upper_indices = torch.triu_indices(
            self.order,
            self.order,
            offset=1,
            device=self.device
        )
        K[upper_indices[0], upper_indices[1]] = parameters
        K[upper_indices[1], upper_indices[0]] = -parameters

        A = torch.matrix_exp(K)
        Q = torch.zeros(
            (self.extended_order, self.extended_order),
            dtype=self.dtype,
            device=self.device
        )
        Q[0, 0] = 1.0
        Q[-1, -1] = 1.0
        Q[1:-1, 1:-1] = A

        return Q


    def loss_function(self, parameters):
        Q = self._build_Q(parameters)

        # Ошибки топологии
        M = Q.T @ self.matrix.M_ext_tensor @ Q
        M_forbidden = M * (1 - self.mask.M_ext_tensor)
        errors_topology = M_forbidden.square().sum()

        return errors_topology

    def __str__(self) -> str:
        return "LBFGSOptimizer"
