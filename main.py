from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from transform_topology_gpu import transform_topology_gpu
from topology_examples import topology_examples
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from Optimizers.EvolutionLMOptimizer import EvolutionLMOptimizer
from Optimizers.NevergradOptimizer import NevergradOptimizer
from Optimizers.LMOptimizer import LMOptimizer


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
	matrix = CoupledMatrix("coupledMatrixesFromCST/12-order.txt")
	mask = MaskMatrix(topology_examples["12"][0])


	result = LMOptimizer(
		matrix=matrix,
		mask=mask,
		device="cpu",
		runs=100,
		max_iterations=100,
		verbose=False
	).optimize_many()


	for i in range(len(result)):
		result[i].matrix_object.check_mask(mask)
		#result[i].matrix_object.s_parameters()

	print(len(result))





	#result.matrix_object.s_parameters()







if __name__ == '__main__':
	main()
