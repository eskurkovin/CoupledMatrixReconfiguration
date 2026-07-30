from Optimizers.Optimizer import *

# НЕ ДОДЕЛАННЫЙ, НЕ РАБОТАЕТ
class EvolutionLMOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="mps",
                 dtype: torch.dtype=torch.float32,
                 verbose: bool=False,
                 plot: bool=False,
                 runs: int=10,
                 population_size: int=50,
                 max_generations: int=1,
                 F: float=0.5,
                 CR: float=0.9):
        super().__init__(
            matrix=matrix,
            mask=mask,
            device=device,
            dtype=dtype,
            verbose=verbose,
            plot=plot
        )

        self.F = F
        self.CR = CR
        self.runs = runs
        self.max_generations = max_generations
        self.population_size = population_size


    @torch.no_grad()
    def optimize(self):
        population = torch.rand(
            (self.runs,
             self.population_size,
             self.order,
             self.order),
            device=self.device,
            dtype=self.dtype
        ) * 2 - 1

        I = torch.eye(
            self.extended_order,
            device=self.device,
            dtype=self.dtype
        )

        for generation in range(self.max_generations):
            errors = self._find_target_functions(population, I)
            pareto_mask = self._find_pareto_front(errors)

            print(pareto_mask)




        return 0


    def _mutate_population(self, population, errors):


        return population.clone()



    def _find_target_functions(self, population, I):
        Q = torch.zeros(self.runs,
                        self.population_size,
                        self.extended_order,
                        self.extended_order,
                        device=self.device,
                        dtype=self.dtype)
        Q[:, :, 0, 0] = 1.0
        Q[:, :, -1, -1] = 1.0
        Q[:, :, 1:-1, 1:-1] = population

        # Ошибки топологии
        M = Q.transpose(-2, -1) @ self.matrix.M_ext_tensor @ Q
        M_forbidden = M * (1 - self.mask.M_ext_tensor)
        errors_topology = M_forbidden.square().sum(dim=(-2, -1))

        # Ошибки ортогональности
        errors_orthogonality = (
                Q.transpose(-2, -1) @ Q - I
        ).square().sum(dim=(-2, -1))

        errors_tensor = torch.stack(
            (errors_topology, errors_orthogonality),
            dim=-1,
        )

        return errors_tensor


    @torch.no_grad()
    def _find_pareto_front(self, errors):
        current_errors = errors[:, :, None, :]
        candidate_errors = errors[:, None, :, :]

        not_worse = (candidate_errors <= current_errors).all(dim=-1)
        strictly_better = (candidate_errors < current_errors).any(dim=-1)
        dominates = not_worse & strictly_better

        dominated = dominates.any(dim=-1)
        pareto_mask = ~dominated

        return pareto_mask


    def _format_verbose_number(self, value):
        value = float(value)
        if abs(value) <= 0.9:
            return f"{value:.3e}"
        return f"{value:.6f}"
