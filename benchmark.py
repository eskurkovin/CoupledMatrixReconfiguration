from topology_examples import *
from CoupledMatrix import CoupledMatrix
from MaskMatrix import MaskMatrix
from OldOptimizersFunctions.transform_topology import transform_topology


reference_filter_6 = CoupledMatrix("coupledMatrixesFromCST/6-order.txt")
reference_filter_8 = CoupledMatrix("coupledMatrixesFromCST/filter-8-izotov.txt")
reference_filter_12 = CoupledMatrix("coupledMatrixesFromCST/12-order.txt")
reference_filter_14 = CoupledMatrix("coupledMatrixesFromCST/14-order.txt")
reference_filter_18 = CoupledMatrix("coupledMatrixesFromCST/18-order.txt")



def benchmark(reference_filter, topologies):
    order = reference_filter.ORDER
    print(f"Бенчмарк топологий {order} порядка: {len(topologies)} штук")
    counter = 0
    for topology in topologies:
        counter += 1
        mask = MaskMatrix(topology)

        start_time = time.perf_counter()
        res = transform_topology(reference_filter, mask, verbose=True)
        print(res)
        end_time = time.perf_counter()

        print(f"Топология {counter}/{len(topologies)} Время выполнения: {end_time - start_time} секунд")


def multiply_transform(
		matrix,
		target_links):

    #matrix.debug()
    #matrix.s_parameters()
    mask = MaskMatrix(target_links)
    mask.debug()
    start_time = time.perf_counter()
    solutions = transform_topology_gpu(
    	matrix,
    	mask,
    	runs=500,
    	population_size=1000,
    	max_generations=100,
    	run_batch_size=32,
    	compare_accuracy=1,
    	verbose=True,
    	device="mps",
    	dtype=torch.float32,
    	plot=False,
    	plot_save=False)
    print(len(solutions))
    #for solution in solutions:
    	#result_ = CoupledMatrix(solution, is_M_ext=True)
    	#result_.cut_mask(mask)
    	#result_.check_mask(mask)
    	#result_.s_parameters()
    end_time = time.perf_counter()
    print(f"Время выполнения: {end_time - start_time:.2f} секунд")
    return solutions



benchmark(reference_filter_12, topology_examples["12"])
