# Coupling Matrix Reconfiguration

Проект реализует преобразование матрицы связей СВЧ-фильтра из исходной топологии в заданную с сохранением электродинамических характеристик.

## Структура

*main.py* -- точка входа.

*config.py* -- подключает все нужные библиотеки.

*CoupledMatrix* -- объект матрицы связей. Позволяет создавать её из экспортированного файла CST. Методы позволяют менять связи, выводить всю информацию, считать S-параметры, проверять соответствие маске и пр.

*MaskMatrix* -- объект маски для реконфигурации. Наследуется от CoupledMatrix. 

*topology_examples* -- содержит примеры целевых топологий различных порядков.

## Оптимизаторы

Поиск различных решений производится с помощью PyTorch, одновременном прогоне независимых оптимизаций.

**LMOptimizer**

Метод Левенберга-Марквардта. Наиболее эффективен.

**IsospectralFlowOptimizer**

Осуществляет небольшие градиентные вращения матрицы и "уходит" туда, где ошибка уменьшается.

Основан на статье:
S. Pfluger, C. Waldschmidt, и V. Ziegler, «Coupling Matrix Extraction and Reconfiguration Using a Generalized Isospectral Flow Method», IEEE Trans. Microwave Theory Techn., т. 64, вып. 1, сс. 148–157, янв. 2016, doi: 10.1109/TMTT.2015.2498188.

**NevergradOptimizer**

Для подбора матрицы использует универсальный оптимизатор библиотеки Nevergrad.

**EvolutionLMOptimizer**

Заброшен и не работает по причине более эффективного LM (без эволюционной части).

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
