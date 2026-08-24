from config import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from topology_examples import topology_examples
from Optimizers.IsospectralFlowOptimizer import IsospectralFlowOptimizer
from Optimizers.EvolutionLMOptimizer import EvolutionLMOptimizer
from Optimizers.NevergradOptimizer import NevergradOptimizer
from Optimizers.LMOptimizer import LMOptimizer
from benchmark import BenchmarkRun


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
	matrix = CoupledMatrix("MatrixExamples/10-order.txt")
	mask = MaskMatrix(topology_examples["10"][1])
	#matrix.s_parameters()

	run1 = BenchmarkRun(orders=(8), examples_per_order=1)
	#run1.run(max_iterations=100, max_batch=100)


	#print(run1.results[0].find_iterations_for_95_percent_solutions())
	run1.insert_results("Benchmarks/bm 24.08.2026 15-15-41/data.txt")
	run1.analyze()

	# Соберём










if __name__ == '__main__':
	main()
