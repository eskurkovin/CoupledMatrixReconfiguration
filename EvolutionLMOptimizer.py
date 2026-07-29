from Optimizer import *


class EvolutionLMOptimizer(Optimizer):
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="mps",
                 dtype: torch.dtype=torch.float32,
                 verbose: bool=False,
                 plot: bool=False):
        super().__init__(
            matrix=matrix,
            mask=mask,
            device=device,
            dtype=dtype,
            verbose=verbose,
            plot=plot
        )

    def optimize(self):

        return 0