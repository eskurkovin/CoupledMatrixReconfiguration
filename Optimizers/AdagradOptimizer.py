from Optimizers.Optimizer import *


class AdagradOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="cpu",
                 dtype: torch.dtype=torch.float64,
                 verbose: bool=False,
                 plot: bool=False,
                 budget: int=1000,
                 learning_rate: float=0.1,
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

        self.budget = budget
        self.learning_rate = learning_rate
        self.seed = seed


    def optimize(self):
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        parameters = torch.empty(
            self.number_of_parameters,
            dtype=self.dtype,
            device="cpu"
        ).uniform_(
            -1.0,
            1.0,
            generator=generator
        ).to(self.device).requires_grad_()

        optimizer = torch.optim.Adagrad(
            [parameters],
            lr=self.learning_rate
        )

        for _ in range(self.budget):
            optimizer.zero_grad()
            loss = self.loss_function(parameters)
            loss.backward()
            optimizer.step()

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
        return "AdagradOptimizer"
