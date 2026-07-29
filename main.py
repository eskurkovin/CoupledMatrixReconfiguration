from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from transform_topology_gpu import transform_topology_gpu
from topology_examples import topology_examples
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer


def main():
	start_time = time.perf_counter()
	matrix = CoupledMatrix("coupledMatrixesFromCST/filter-8-izotov.txt")
	mask = MaskMatrix(topology_examples["8"][0])


	result = IsospectralFlowOptimizer(
		matrix,
		mask).optimize(iterations=1000)

	result.matrix_object.cut_mask(mask)
	result.matrix_object.check_mask(mask)
	result.matrix_object.s_parameters()

	end_time = time.perf_counter()
	print(f"Время выполнения: {end_time - start_time:.2f} секунд")



if __name__ == '__main__':
	main()
