from config import *


class CoupledMatrix:
    def __init__(self,
                 file = False,
                 order = 8,
                 matrix = None,
                 is_M_ext = None,
                 delta = DELTA):

        self.delta = delta
        #Проверяем, является ли первый аргумент массивом (вызов CoupledMatrix(np.ndarray))
        if isinstance(file, np.ndarray):
            matrix = file
            file = False

        if isinstance(file, torch.Tensor):
            matrix = file.cpu().numpy()


        #Создание из np.ndarray
        if isinstance(matrix, np.ndarray):
            if matrix.shape[0] == matrix.shape[1]:
                if matrix.shape[0] >= 3:  # Минимум 3x3 (1 резонатор + 2 порта)
                    # Если is_M_ext явно не указан, определяем по размеру
                    if is_M_ext is None:
                        # Предполагаем: если нечётный размер - это M_ext, иначе - M
                        is_M_ext = (matrix.shape[0] % 2 == 1)
                    
                    if is_M_ext:  # Матрица с портами (M_ext)
                        self.M_ext = np.copy(matrix)
                        self.ORDER = self.M_ext.shape[0] - 2
                    else:  # Матрица без портов (M)
                        self.ORDER = matrix.shape[0]
                        self.M = np.copy(matrix)
                        # Создаём M_ext из M
                        self.M_ext = np.zeros((self.ORDER+2, self.ORDER+2))
                        self.M_ext[1:-1, 1:-1] = self.M
                    
                    # Извлекаем q_s и q_l
                    self.q_s = self.M_ext[0, 1:-1]
                    self.q_l = self.M_ext[1:-1, -1]
                    # Если нужна M, извлекаем из M_ext
                    if not hasattr(self, 'M'):
                        self.M = np.copy(self.M_ext[1:-1, 1:-1])
                    self.M_ext_tensor = torch.tensor(
                        self.M_ext,
                        dtype=DTYPE,
                        device=DEVICE
                    )
                else:
                    raise ValueError("Матрица должна быть минимум 3x3")
            else:
                raise ValueError("Матрица должна быть квадратной")
            return

        #Читаем из файла матрицу N+2
        if file:
            self.file_name = file
            self.M, self.q_s, self.q_l = self.read_matrix(file, True)
            self.M_ext = self.read_matrix(file, False)
            self.M_ext_tensor = torch.tensor(
                self.M_ext,
                dtype=DTYPE,
                device=DEVICE)
            self.ORDER = len(self.M)
        else:
            self.ORDER = order
            self.M = np.zeros((self.ORDER, self.ORDER))
            self.M_ext = np.zeros((self.ORDER+2, self.ORDER+2))
            self.M_ext_tensor = torch.tensor(
                self.M_ext,
                dtype=DTYPE,
                device=DEVICE
            )
            self.q_s = self.M_ext[0, 1:-1]
            self.q_l = self.M_ext[1:-1, -1]


    # Читаем матрицу связи из файла
    def read_matrix(self,
                    file,
                    type=True) -> tuple[np.ndarray, np.ndarray, np.ndarray] | np.ndarray:
        with open(file) as matrix:
            m = np.array([list(map(float, row.split(','))) for row in matrix.readlines()])

            if type:
                # q_s - вектор связей источника (S в строке 0) со всеми резонаторами (столбцы 1 до -1)
                q_s = m[0, 1:-1]
                # q_l - вектор связей нагрузки (L в столбце -1) со всеми резонаторами (строки 1 до -1)
                q_l = m[1:-1, -1]
                # Матрица связей между резонаторами (удаляем первую и последнюю строки/столбцы)
                m1 = np.delete(m, [0, -1], axis=1)
                m1 = np.delete(m1, [0, -1], axis=0)
                return m1, q_s, q_l
            else:
                return m

    # Красивый вывод матрицы через Pandas
    def matrix_visualise(self,
                         matrix,
                         accuracy=5,
                         red_mask=None,
                         yellow_mask=None) -> None:
        matrix = np.asarray(matrix)
        order = len(matrix[0]) - 2
        red_start = '\033[91m'
        yellow_start = '\033[93m'
        red_end = '\033[0m'

        def print_format(x):
            if abs(x) > self.delta:
                return f'{x:.{accuracy - 1}f}'
            else:
                return '-'

        labels = ['S'] + list(range(1, order + 1)) + ['L']
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', None)

        if red_mask is None and yellow_mask is None:
            df = pd.DataFrame(matrix, index=labels, columns=labels)
            df_string = df.to_string(float_format=print_format)
        else:
            if red_mask is None:
                red_mask = np.zeros(matrix.shape, dtype=bool)
            else:
                red_mask = np.asarray(red_mask, dtype=bool)

            if yellow_mask is None:
                yellow_mask = np.zeros(matrix.shape, dtype=bool)
            else:
                yellow_mask = np.asarray(yellow_mask, dtype=bool)

            string_labels = [str(label) for label in labels]
            visualised_matrix = [[print_format(matrix[i, j]) for j in range(matrix.shape[1])]
                                 for i in range(matrix.shape[0])]
            index_width = max(len(label) for label in string_labels)
            column_widths = [
                max(len(string_labels[j]), *(len(row[j]) for row in visualised_matrix))
                for j in range(matrix.shape[1])
            ]

            rows = []
            header = ' ' * index_width + '  ' + '  '.join(
                string_labels[j].rjust(column_widths[j]) for j in range(matrix.shape[1])
            )
            rows.append(header)
            for i, row in enumerate(visualised_matrix):
                formatted_row = []
                for j, value in enumerate(row):
                    cell = value.rjust(column_widths[j])
                    if red_mask[i, j]:
                        cell = f'{red_start}{cell}{red_end}'
                    elif yellow_mask[i, j]:
                        cell = f'{yellow_start}{cell}{red_end}'
                    formatted_row.append(cell)
                rows.append(string_labels[i].rjust(index_width) + '  ' + '  '.join(formatted_row))
            df_string = '\n'.join(rows)

        self.line(order)
        print(df_string)
        self.line(order)


    def rewrite_matrix(self, matrix) -> None:
        # Данный метод получает на вход матрицу связи N+2 и меняет все свои ключевые параметры из __init__
        self.M_ext = np.copy(matrix)
        self.M_ext_tensor = torch.tensor(
            self.M_ext,
            dtype=DTYPE,
            device=DEVICE
        )
        # q_s - вектор связей источника (S в строке 0) со всеми резонаторами (столбцы 1 до -1)
        self.q_s = self.M_ext[0, 1:-1]
        # q_l - вектор связей нагрузки (L в столбце -1) со всеми резонаторами (строки 1 до -1)
        self.q_l = self.M_ext[1:-1, -1]
        self.ORDER = self.M_ext.shape[0] - 2

        # Создаём матрицу без портов путём удаления первой и последней строк/колонок
        self.M = np.copy(self.M_ext)
        self.M = np.delete(self.M, [0, -1], axis=1)
        self.M = np.delete(self.M, [0, -1], axis=0)


    def add_link(self, i, j, arg=1) -> None:
        #Меняем конкретный элемент матрицы связи и пересобираем её
        self.M_ext[i, j] = arg
        self.M_ext[j, i] = arg
        self.rewrite_matrix(self.M_ext)


    def remove_link(self, i, j) -> None:
        # Убираем связь, обнуляя элемент матрицы
        self.add_link(i, j, 0)


    def cut_mask(self, mask) -> None:
        # Вырезает из матрицы элементы, запрещённые маской
        # Обнуляем все элементы, запрещённые маской, и перезаписываем матрицу
        if not hasattr(mask, 'M') or not hasattr(mask, 'ORDER'):
            raise TypeError("Аргумент должен быть объектом MaskMatrix")

        if self.ORDER != mask.ORDER:
            raise ValueError("Порядок маски должен совпадать с порядком матрицы\n"
            "Порядок маски: {}, порядок матрицы: {}".format(mask.ORDER, self.ORDER))

        if self.M_ext.shape != mask.M_ext.shape:
            raise ValueError("Размер маски должен совпадать с размером матрицы\n"
            "Размер маски: {}, размер матрицы: {}".format(mask.M.shape, self.M_ext.shape))

        allowed_links = np.asarray(mask.M_ext, dtype=bool)
        self.rewrite_matrix(self.M_ext * allowed_links)


    def check_mask(self, mask) -> bool:
        #Выводит матрицу связи: жёлтым допустимые связи, красным запрещённые ненулевые связи.
        if not hasattr(mask, 'M') or not hasattr(mask, 'ORDER'):
            raise TypeError("Аргумент должен быть объектом MaskMatrix")

        if self.ORDER != mask.ORDER:
            raise ValueError("Порядок маски должен совпадать с порядком матрицы\n"
            "Порядок маски: {}, порядок матрицы: {}".format(mask.ORDER, self.ORDER))

        if self.M_ext.shape != mask.M_ext.shape:
            raise ValueError("Размер маски должен совпадать с размером матрицы\n"
            "Размер маски: {}, размер матрицы: {}".format(mask.M.shape, self.M_ext.shape))

        allowed_links = np.asarray(mask.M_ext, dtype=bool)
        matrix_links = np.abs(self.M_ext) > self.delta
        forbidden_links = matrix_links & ~allowed_links
        # Жёлтый цвет - разрешённые маской связи, красный - недопустимые
        self.matrix_visualise(self.M_ext, red_mask=forbidden_links, yellow_mask=allowed_links)
        return not np.any(forbidden_links)


    def export_matrix(self,
                      file=None,
                      directory="ExportedMatrixes") -> str:
        # Создаём .txt файл с матрицей связи N+2 в директории directory
        now_time = datetime.now()
        formatted_date = now_time.strftime("%d.%m.%Y %H-%M-%S")
        if file is None:
            file = f"export CM {self.ORDER} order {formatted_date}.txt"

        script_directory = Path(__file__).resolve().parent
        if directory is None:
            export_path = script_directory / file
        else:
            directory = Path(directory)
            if directory.suffix:
                export_path = directory
            else:
                export_path = script_directory / directory / file

        export_path.parent.mkdir(parents=True, exist_ok=True)

        matrix = np.copy(self.M_ext)
        matrix[matrix == 0] = 0.0
        np.savetxt(export_path, matrix, delimiter=", ", fmt="%.16g")
        return str(export_path)



    def s_parameters(self,
                     number_of_frequencies=10000,
                     f_0=0,
                     bw=1,
                     f_min=-3,
                     f_max=3,
                     label='S-parameters') -> None:

        frequencies = np.linspace(f_min, f_max, number_of_frequencies)

        f_0 = self.delta

        def db(x):
            return 20 * np.log10(abs(x) + self.delta)

        def normalized(freq):
            return 1j * (f_0 / bw) * (freq / f_0 - f_0 / freq)

        S11_modified = []
        S21_modified = []
        mS = self.M_ext[1:-1, 0].astype(complex)
        mL = self.M_ext[1:-1, -1].astype(complex)
        mSL = self.M_ext[0, -1]
        q = np.outer(mS, mS) + np.outer(mL, mL)
        I = np.eye(self.ORDER, dtype=complex)

        for f in frequencies:
            p = normalized(f)
            A = q + p * I + 1j * self.M
            A_inv = np.linalg.inv(A)
            S11 = 1 - 2 * (mS @ A_inv @ mS)
            #добавка от прямой связи
            S21 = -2 * (mL @ A_inv @ mS) + 2j * mSL
            S11_modified.append(db(S11))
            S21_modified.append(db(S21))

        plt.plot(frequencies, S11_modified, label="S11", linewidth=2)
        plt.plot(frequencies, S21_modified, label="S21", linewidth=2)
        plt.ylim(-80, 1)
        plt.grid()
        plt.legend()
        plt.title(label)
        plt.xlabel('Prototype frequency (rad/s)')
        plt.ylabel('|S_ij| (dB)')
        plt.show()



    def debug(self) -> None:
        self.line(self.ORDER, style=2)
        #print('FILTER DEBUG START')
        print('Порядок: ', self.ORDER)
        print('q_s (связь с портом Source для каждого резонатора):')
        for i, val in enumerate(self.q_s):
            if abs(val) > self.delta:
                print(f'  Резонатор {i+1}: {val:.3f}')
        print('q_l (связь с портом Load для каждого резонатора):')
        for i, val in enumerate(self.q_l):
            if abs(val) > self.delta:
                print(f'  Резонатор {i+1}: {val:.3f}')
        self.line(self.ORDER)
        print('Матрица связей:')
        self.matrix_visualise(self.M_ext)
        #print('FILTER DEBUG END')
        self.line(self.ORDER, style=2)


    # Разделитель вывода для дебага
    def line(self, order, style=1) -> None:
        if style == 1:
            print('-' * order * 15)
        else:
            print('@' * order * 15)
