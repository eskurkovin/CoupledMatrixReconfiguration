from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix


class Optimizer:
    def __init__(self,
                 matrix: CoupledMatrix,
                 mask: MaskMatrix,
                 device: str | torch.device="cpu",
                 dtype: torch.dtype=torch.float64,
                 verbose: bool=False,
                 plot: bool=False):

        self.matrix = matrix
        self.mask = mask
        self.order = matrix.ORDER
        self.device = device
        self.dtype = dtype
        self.verbose = verbose
        self.plot = plot
        self.number_of_parameters = self.order * (self.order - 1) // 2

        self._validate_arguments()
        self._validate_torch_settings()

        self.extended_order = matrix.ORDER + 2
        self.matrix.M_ext_tensor = self.matrix.M_ext_tensor.detach().clone().to(
            dtype=self.dtype,
            device=self.device,
        )
        self.mask.M_ext_tensor = self.mask.M_ext_tensor.detach().clone().to(
            dtype=self.dtype,
            device=self.device,
        )


    @torch.no_grad()
    def optimize(self):
        if self.verbose:
            print("Оптимизатор не выбран. Это родительский объект")

        result = OptimizerResult(
            matrix_tensor=None,
            matrix_object=None,
            topology_error=None,
            orthogonal_error=None
        )

        return result



    def _validate_torch_settings(self) -> None:
        if isinstance(self.device, str):
            self.device = torch.device(self.device)

        if not isinstance(self.device, torch.device):
            raise TypeError("Устройство должно быть экземпляром класса torch.device или str")

        if self.dtype not in (str, torch.float16, torch.float32, torch.float64):
            raise TypeError("Тип данных должен быть экземпляром класса torch.dtype или str")

        if self.device.type == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS недоступен")

            if self.dtype == torch.float64:
                if self.verbose:
                    print("MPS не поддерживает float64. Тип данных был изменён на float32")
                self.dtype = torch.float32

        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA недоступна")


    def _validate_arguments(self) -> None:
        if not isinstance(self.matrix, CoupledMatrix):
            raise TypeError("Исходная матрица должна быть экземпляром класса CoupledMatrix")

        if not isinstance(self.mask, MaskMatrix):
            raise TypeError("Маска должна быть экземпляром класса MaskMatrix")

        if self.matrix.ORDER != self.mask.ORDER:
            raise ValueError("Порядок матрицы и маски не совпадают\n"
                             "Порядок матрицы: {}, порядок маски: {}".format(self.matrix.ORDER, self.mask.ORDER))

        if not isinstance(self.verbose, bool):
            raise ValueError("Параметр verbose должен быть bool")

        if not isinstance(self.plot, bool):
            print("Параметр plot должен быть bool")



# Любой оптимизатор передаёт решение как экземпляр данного класса
@dataclass
class OptimizerResult:
    matrix_tensor: torch.Tensor | None
    matrix_object: CoupledMatrix | None
    topology_error: float | None
    orthogonal_error: float| None

    def __str__(self):
        return f"OptimizerResult:\n"f"matrix_tensor: {self.matrix_tensor}\n"f"topology_error: {self.topology_error}\n"f"orthogonal_error: {self.orthogonal_error}"

