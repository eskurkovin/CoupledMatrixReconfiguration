from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from transform_topology_gpu import transform_topology_gpu
from topology_examples import topology_examples
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from Optimizers.EvolutionLMOptimizer import EvolutionLMOptimizer
from Optimizers.NevergradOptimizer import NevergradOptimizer


def time_counter(func):
	def wrapper(*args, **kwargs):
		start_time = time.perf_counter()
		result = func(*args, **kwargs)
		end_time = time.perf_counter()
		print(f"Время выполнения {func.__name__}: {end_time - start_time:.2f} секунд")
		return result
	return wrapper


@time_counter
def main():
	matrix = CoupledMatrix("coupledMatrixesFromCST/filter-8-izotov.txt")
	mask = MaskMatrix(topology_examples["8"][0])


	result = NevergradOptimizer(
		matrix=matrix,
		mask=mask
	).optimize()

	result.matrix_object.check_mask(mask)
	result.matrix_object.cut_mask(mask)

	#result.matrix_object.s_parameters()







if __name__ == '__main__':
	main()
