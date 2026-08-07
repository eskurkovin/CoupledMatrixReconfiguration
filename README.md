# Coupling Matrix Reconfiguration

## Структура

## Оптимизаторы

**LMOptimizer**


**IsospectralFlowOptimizer**



Основан на статье:
S. Pfluger, C. Waldschmidt, и V. Ziegler, «Coupling Matrix Extraction and Reconfiguration Using a Generalized Isospectral Flow Method», IEEE Trans. Microwave Theory Techn., т. 64, вып. 1, сс. 148–157, янв. 2016, doi: 10.1109/TMTT.2015.2498188.


**NevergradOptimizer**

Для подбора матрицы использует универсальный оптимизатор библиотеки Nevergrad

**EvolutionLMOptimizer**

Заброшен и не работает по причине более эффективного LM (без эволюционной части)

## Пример использования

```python
matrix = CoupledMatrix("coupledMatrixesFromCST/12-order-2.txt")
mask = MaskMatrix(topology_examples["12"][1])

result = LMOptimizer(
		matrix=matrix,
		mask=mask,
		device="cpu",
		runs=200,
		max_iterations=100,
		verbose=True
	).optimize_many()

for i in range(len(result)):
		result[i].matrix_object.check_mask(mask)
		result[i].matrix_object.cut_mask(mask)
		result[i].matrix_object.s_parameters()
