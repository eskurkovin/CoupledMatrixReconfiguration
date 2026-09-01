from Optimizers.LBFGSOptimizer import LBFGSOptimizer
from Optimizers.AdagradOptimizer import AdagradOptimizer
from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from topology_examples import topology_examples
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from Optimizers.EvolutionLMOptimizer import EvolutionLMOptimizer
from Optimizers.NevergradOptimizer import NevergradOptimizer
from Optimizers.LMOptimizer import LMOptimizer
from benchmark import (
	BenchmarkRun,
	benchmark_hystogram,
	benchmark_time_to_known_solution_count,
)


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
	matrix = CoupledMatrix("MatrixExamples/10-order-2016.txt")
	mask = MaskMatrix(topology_examples["10"][2])
	#matrix.s_parameters()
	#benchmark_hystogram(matrix, mask)




	res = benchmark_time_to_known_solution_count(
		matrix=matrix,
		mask=mask,
		target_solutions=44,
		device="cpu",
		seed=2026,
		lm_runs=1000,
		lm_max_iterations=1000,
		isoflow_matrices=1000,
		isoflow_iterations=40000,
		isoflow_delta=1e-1,
		nevergrad_budget=1000,
		max_attempts=100,
		max_seconds=3600,
		show=True,
	)
	return



	'''

	#print(run1.results[0].find_iterations_for_95_percent_solutions())
	#run1.insert_results("Benchmarks/bm 24.08.2026 15-15-41/data.txt")
	#run1.analyze()

	dataset_full = BenchmarkRun(generate=False)
	dataset_full.insert_results("data_12_20_100.txt", encoding="cp1251")
	dataset_full.analyze()

	bm_orders = (12, 14, 16, 18, 20)

	bm_lm = BenchmarkRun(
		optimizer_class=LMOptimizer,
		orders=bm_orders
	)
	bm_lm.run(
		max_iterations=500,
		max_batch=100,
		number_of_points=50
	)

	bm_isospectral = BenchmarkRun(
		optimizer_class=IsospectralFlowOptimizer,
		orders=bm_orders,
		examples_per_order=100,
		seed=536478
	)
	bm_isospectral.run(
		max_iterations=2000,
		max_batch=200,
		number_of_points=50
	)
	'''








if __name__ == '__main__':
	main()
