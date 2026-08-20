from config import *
from CoupledMatrix import CoupledMatrix


class MaskMatrix(CoupledMatrix):
    def __init__(self, argument):
        super().__init__(file = None)
        """
        Есть два способа задания маски.
        Первый - на вход подаётся массив кортежей, каждый кортеж - это связь между резонаторами. Например, ("S", 1) - связь между источником и первым резонатором, (2, 5) - связь между вторым и пятым резонаторами.
        Второй - на вход подаётся матрица связи. Маска заменяет все ненулевые значения на единицы
        """
        if isinstance(argument, list):
            self.links = argument
            # Вычисляем порядок на основе максимального номера резонатора в links
            max_resonator = 0
            for a, b in argument:
                for item in [a, b]:
                    if isinstance(item, int):
                        max_resonator = max(max_resonator, item)
            self.ORDER = max_resonator
            self.M_ext = self.create_mask()
        elif isinstance(argument, CoupledMatrix):
            self.M_ext = argument.M_ext.copy() + np.eye(argument.ORDER + 2)
            self.M_ext[abs(self.M_ext) > 0] = 1
            self.M_ext[abs(self.M_ext) <= 0] = 0
            self.ORDER = argument.ORDER
        else:
            raise TypeError("Типом аргумента должен быть массив кортежей или CoupledMatrix")

        self.rewrite_matrix(self.M_ext)


    def rewrite_matrix(self, matrix) -> None:
        mask = np.copy(matrix)
        mask[abs(mask) > 0] = 1
        mask[abs(mask) <= 0] = 0
        super().rewrite_matrix(mask)

        # Пересобираем массив связей, чтобы он соответствовал новой маске
        self.links = []
        size = self.ORDER + 2
        for i in range(size):
            for j in range(i + 1, size):
                if self.M_ext[i, j] == 1:
                    self.links.append((self.find_name(i), self.find_name(j)))


    def create_mask(self) -> np.ndarray:
        size = self.ORDER + 2
        mask = np.eye(size, dtype=int)
        #mask = np.zeros((size, size), dtype=int)
        for a, b in self.links:
            i, j = self.find_id(a), self.find_id(b)
            mask[i, j] = 1
            mask[j, i] = 1
        return mask


    # Функция, находящая id элемента в матрице
    def find_id(self, x) -> int:
        if x == "S":
            return 0
        elif x == "L":
            return self.ORDER + 1
        else:
            return x  # резонаторы 1..N


    # Функция, находящая название элемента по id
    def find_name(self, x):
        if x == 0:
            return "S"
        elif x == self.ORDER + 1:
            return "L"
        else:
            return x


    def get_forbidden_links(self) -> list:
        # Возвращает запрещённые связи без дублей: только верхний треугольник без диагонали.
        forbidden_links = []
        size = self.ORDER + 2
        for i in range(size):
            for j in range(i + 1, size):
                if self.M_ext[i, j] == 0:
                    forbidden_links.append((i, j))
        return forbidden_links


    def debug(self) -> None:
        self.line(self.ORDER, style=2)
        print('Матрица маски:')
        self.matrix_visualise(self.M_ext.astype(float), 1)
        self.line(self.ORDER, style=2)
