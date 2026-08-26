import nevergrad as ng
from Optimizers.Optimizer import *


class NevergradOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="cpu",
                 dtype: torch.dtype=torch.float64,
                 verbose: bool=False,
                 plot: bool=False,
                 budget: int=1000,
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
        self.seed = seed


    @torch.no_grad()
    def optimize(self):
        rng = np.random.default_rng(self.seed)
        param = ng.p.Array(
            init=rng.uniform(
                low=-1.0,
                high=1.0,
                size=self.number_of_parameters
            )
        )
        param.random_state.seed(self.seed)

        optimizer = ng.optimizers.NGOpt(
            parametrization=param,
            budget=self.budget
        )

        result_ng = optimizer.minimize(self.loss_function)
        Q = self._build_Q(result_ng.value)

        M = Q.T @ self.matrix.M_ext @ Q
        orthogonal_error = np.square(
            Q.T @ Q - np.eye(self.extended_order)
        ).sum()

        result = OptimizerResult(
            matrix_tensor=None,
            matrix_object=CoupledMatrix(M, is_M_ext=True),
            topology_error=self.loss_function(result_ng.value),
            orthogonal_error=float(orthogonal_error)
        )

        return result


    def _build_Q(self, parameters):
        parameters = np.asarray(parameters, dtype=float)
        if parameters.shape != (self.number_of_parameters,):
            raise ValueError(
                "Ожидался вектор параметров формы "
                f"({self.number_of_parameters},), получена {parameters.shape}"
            )

        K = np.zeros((self.order, self.order))
        upper_indices = np.triu_indices(self.order, k=1)
        K[upper_indices] = parameters
        K[(upper_indices[1], upper_indices[0])] = -parameters

        A = expm(K)
        Q = np.zeros((self.extended_order,
                     self.extended_order))
        Q[0, 0] = 1.0
        Q[-1, -1] = 1.0
        Q[1:-1, 1:-1] = A

        return Q


    def loss_function(self, parameters):
        Q = self._build_Q(parameters)

        # Ошибки топологии
        M = Q.T @ self.matrix.M_ext @ Q
        M_forbidden = M * (1 - self.mask.M_ext)
        errors_topology = np.square(M_forbidden).sum()

        return errors_topology

    def __str__(self) -> str:
        return "NevergradOptimizer"