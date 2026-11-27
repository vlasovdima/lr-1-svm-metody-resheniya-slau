"""Лабораторная работа №1 (СВМ), вариант 1: методы решения СЛАУ."""

from pathlib import Path
import sys
import numpy as np
import matplotlib

# Работаем без графического окна, чтобы графики сохранялись в файл на любом ПК
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_variant_1():
    """Возвращает матрицу A и вектор правой части b для варианта 1."""
    A = np.array([
        [10.35, -1.24, 2.18, 0.75],
        [1.12, 11.48, -1.35, 2.06],
        [2.31, -1.17, 12.63, -1.42],
        [0.84, 2.25, -1.16, 9.74],
    ], dtype=float)
    b = np.array([14.27, 18.64, 20.15, 12.83], dtype=float)
    return A, b


def validate_system(A, b):
    """Проверяет размеры матрицы A и вектора b, отсекает некорректные данные."""
    A_arr = np.asarray(A, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if A_arr.ndim != 2 or A_arr.shape[0] == 0 or A_arr.shape[0] != A_arr.shape[1]:
        raise ValueError("Матрица A должна быть непустой и квадратной (n x n).")
    if b_arr.ndim != 1 or b_arr.shape[0] != A_arr.shape[0]:
        raise ValueError("Длина вектора b должна совпадать с числом строк матрицы A.")
    if not (np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))):
        raise ValueError("Матрица A и вектор b не должны содержать NaN или бесконечности.")
    return A_arr, b_arr, A_arr.shape[0]


def check_system_properties(A):
    """Оценивает невырожденность, обусловленность, диагональное преобладание и rho(B)."""
    A_arr = np.asarray(A, dtype=float)
    n = A_arr.shape[0]
    det_val = float(np.linalg.det(A_arr))
    cond_val = float(np.linalg.cond(A_arr))

    # Для достаточного условия сходимости проверяем |a_ii| > сумма |a_ij| по каждой строке
    diag_margins = []
    for i in range(n):
        diag = float(abs(A_arr[i, i]))
        off_diag = float(sum(abs(A_arr[i, j]) for j in range(n) if j != i))
        diag_margins.append(round(diag - off_diag, 6))
    has_diag_dom = all(margin > 0 for margin in diag_margins)

    # Строим матрицу B для вида x = Bx + c, только если на диагонали нет нулей
    if np.any(np.abs(np.diag(A_arr)) <= 1e-15):
        spectral_radius = float("nan")
    else:
        B = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    B[i, j] = -A_arr[i, j] / A_arr[i, i]
        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(B))))

    return {
        "det": det_val,
        "cond": cond_val,
        "has_diag_dom": has_diag_dom,
        "diag_margins": diag_margins,
        "spectral_radius": spectral_radius,
    }


def calc_residual(A, x, b):
    """Вычисляет вектор невязки r = Ax - b и его евклидову норму."""
    r = A @ x - b
    return r, float(np.linalg.norm(r))


def compare_with_lib(x_method, x_lib):
    """Считает абсолютное и относительное отклонение решения от numpy.linalg.solve."""
    abs_err = float(np.linalg.norm(x_method - x_lib))
    lib_norm = float(np.linalg.norm(x_lib))
    rel_err = abs_err / lib_norm if lib_norm > 0 else abs_err
    return abs_err, rel_err


def solve_gauss(A, b):
    """Метод Гаусса с частичным выбором ведущего элемента по столбцу."""
    A_arr, b_arr, n = validate_system(A, b)
    # Копируем массивы, чтобы не портить исходную систему
    u = A_arr.copy()
    rhs = b_arr.copy()

    # Прямой ход: приводим матрицу к верхнетреугольному виду
    for k in range(n - 1):
        # Ищем строку с максимальным по модулю элементом среди ещё не обработанных
        p = k + int(np.argmax(np.abs(u[k:, k])))
        if abs(u[p, k]) <= 1e-15:
            raise ValueError(f"Матрица вырождена: ведущий элемент в столбце {k + 1} равен нулю.")
        if p != k:
            u[[k, p]] = u[[p, k]]
            rhs[[k, p]] = rhs[[p, k]]

        for i in range(k + 1, n):
            factor = u[i, k] / u[k, k]
            u[i, k:] = u[i, k:] - factor * u[k, k:]
            u[i, k] = 0.0
            rhs[i] = rhs[i] - factor * rhs[k]

    if abs(u[n - 1, n - 1]) <= 1e-15:
        raise ValueError("Матрица вырождена: последний диагональный элемент равен нулю.")

    # Обратный ход: находим неизвестные снизу вверх
    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        known_sum = float(np.dot(u[i, i + 1:], x[i + 1:]))
        x[i] = (rhs[i] - known_sum) / u[i, i]
    return x


def _prepare_iterative_inputs(A, b, x0, eps, max_iter):
    """Общая проверка параметров для итерационных методов."""
    A_arr, b_arr, n = validate_system(A, b)
    if eps <= 0:
        raise ValueError("Точность eps должна быть строго больше нуля.")
    if max_iter < 1:
        raise ValueError("Максимальное число итераций max_iter должно быть не меньше 1.")
    if np.any(np.abs(np.diag(A_arr)) <= 1e-15):
        raise ValueError("На главной диагонали есть ноль: нельзя выразить неизвестную.")

    if x0 is None:
        start = np.zeros(n, dtype=float)
    else:
        start = np.asarray(x0, dtype=float).copy()
        if start.ndim != 1 or start.shape[0] != n or not np.all(np.isfinite(start)):
            raise ValueError("Вектор начального приближения x0 имеет неверный размер или содержит NaN.")
    return A_arr, b_arr, n, start


def solve_simple_iteration(A, b, x0=None, eps=1e-6, max_iter=1000, verbose=False):
    """Метод простой итерации (Якоби) с сохранением истории шагов."""
    A_arr, b_arr, n, x_old = _prepare_iterative_inputs(A, b, x0, eps, max_iter)
    history = []

    for k in range(1, max_iter + 1):
        x_new = np.zeros(n, dtype=float)
        for i in range(n):
            # Берём все значения только с прошлой итерации x_old
            row_sum = sum(A_arr[i, j] * x_old[j] for j in range(n) if j != i)
            x_new[i] = (b_arr[i] - row_sum) / A_arr[i, i]

        if not np.all(np.isfinite(x_new)):
            if verbose:
                print(f"k={k}: переполнение значений, метод простой итерации расходится.")
            return x_old, k, False, history

        diff = float(np.linalg.norm(x_new - x_old))
        _, res_norm = calc_residual(A_arr, x_new, b_arr)
        history.append((k, x_new.copy(), diff, res_norm))

        if verbose:
            vec_str = ", ".join(f"{val:.8f}" for val in x_new)
            print(f"  k={k:2d} | x=[{vec_str}] | eps_k={diff:.3e}")

        if diff < eps:
            return x_new, k, True, history
        x_old = x_new

    print(f"[МПИ] Критерий остановки eps={eps:.1e} не достигнут за {max_iter} итераций.")
    return x_old, max_iter, False, history


def solve_seidel(A, b, x0=None, eps=1e-6, max_iter=1000, verbose=False):
    """Метод Зейделя с немедленным использованием новых компонент вектора."""
    A_arr, b_arr, n, x = _prepare_iterative_inputs(A, b, x0, eps, max_iter)
    history = []

    for k in range(1, max_iter + 1):
        x_old = x.copy()
        for i in range(n):
            # Для j < i уже лежат обновлённые компоненты, для j > i — ещё старые
            sum_new = sum(A_arr[i, j] * x[j] for j in range(i))
            sum_old = sum(A_arr[i, j] * x_old[j] for j in range(i + 1, n))
            x[i] = (b_arr[i] - sum_new - sum_old) / A_arr[i, i]

        if not np.all(np.isfinite(x)):
            if verbose:
                print(f"k={k}: переполнение значений, метод Зейделя расходится.")
            return x_old, k, False, history

        diff = float(np.linalg.norm(x - x_old))
        _, res_norm = calc_residual(A_arr, x, b_arr)
        history.append((k, x.copy(), diff, res_norm))

        if verbose:
            vec_str = ", ".join(f"{val:.8f}" for val in x)
            print(f"  k={k:2d} | x=[{vec_str}] | eps_k={diff:.3e}")

        if diff < eps:
            return x.copy(), k, True, history

    print(f"[Зейдель] Критерий остановки eps={eps:.1e} не достигнут за {max_iter} итераций.")
    return x.copy(), max_iter, False, history


def experiment_initial_approximations(A, b, x_lib, eps=1e-6):
    """Сравнивает сходимость МПИ и Зейделя при разных начальных приближениях."""
    n = A.shape[0]
    starts = [
        ("Нулевой (0, 0, 0, 0)", np.zeros(n)),
        ("Единичный (1, 1, 1, 1)", np.ones(n)),
        ("Близкий (1, 1.5, 1.5, 1)", np.array([1.0, 1.5, 1.5, 1.0])),
        ("Удалённый (100, -100, 100, -100)", np.array([100.0, -100.0, 100.0, -100.0])),
    ]
    results = []
    for label, x0 in starts:
        for method_name, solver in (("МПИ", solve_simple_iteration), ("Зейдель", solve_seidel)):
            x_sol, iters, ok, hist = solver(A, b, x0=x0, eps=eps, max_iter=1000)
            _, res_norm = calc_residual(A, x_sol, b)
            abs_err, _ = compare_with_lib(x_sol, x_lib)
            results.append({
                "label": label,
                "method": method_name,
                "x0": x0,
                "x": x_sol,
                "iters": iters,
                "converged": ok,
                "res_norm": res_norm,
                "lib_err": abs_err,
                "history": hist,
            })
    return results


def experiment_accuracies(A, b, x_lib, eps_list=(1e-2, 1e-4, 1e-6, 1e-8, 1e-12)):
    """Исследует влияние требуемой точности eps на число итераций и невязку."""
    x0 = np.zeros(A.shape[0])
    results = []
    for eps in eps_list:
        for method_name, solver in (("МПИ", solve_simple_iteration), ("Зейдель", solve_seidel)):
            x_sol, iters, ok, _ = solver(A, b, x0=x0, eps=eps, max_iter=1000)
            _, res_norm = calc_residual(A, x_sol, b)
            abs_err, _ = compare_with_lib(x_sol, x_lib)
            results.append({
                "eps": eps,
                "method": method_name,
                "iters": iters,
                "converged": ok,
                "res_norm": res_norm,
                "lib_err": abs_err,
            })
    return results


def experiment_rounding(A, b, x_ref, decimals_list=(4, 2, 1, 0)):
    """Проверяет чувствительность решения к округлению матрицы A и вектора b."""
    results = []
    for dec in decimals_list:
        A_r = np.round(A, dec)
        b_r = np.round(b, dec)
        x_r = solve_gauss(A_r, b_r)
        delta_x = float(np.linalg.norm(x_ref - x_r))
        _, res_orig = calc_residual(A, x_r, b)
        _, res_rounded = calc_residual(A_r, x_r, b_r)
        results.append({
            "decimals": dec,
            "det": float(np.linalg.det(A_r)),
            "cond": float(np.linalg.cond(A_r)),
            "x": x_r,
            "delta_x": delta_x,
            "res_orig": res_orig,
            "res_rounded": res_rounded,
        })
    return results


def plot_convergence(hist_si, hist_seidel, out_path):
    """Строит график убывания приращения и невязки для МПИ и Зейделя."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    k_si = [row[0] for row in hist_si]
    k_sd = [row[0] for row in hist_seidel]

    axes[0].semilogy(k_si, [row[2] for row in hist_si], "o-", label="Метод простой итерации")
    axes[0].semilogy(k_sd, [row[2] for row in hist_seidel], "s-", label="Метод Зейделя")
    axes[0].set_title("Убывание шага ||x^(k) - x^(k-1)||")
    axes[0].set_xlabel("Номер итерации k")
    axes[0].set_ylabel("Норма разности (лог. шкала)")
    axes[0].grid(True, which="both", alpha=0.35)
    axes[0].legend()

    axes[1].semilogy(k_si, [max(row[3], 1e-16) for row in hist_si], "o-", label="Метод простой итерации")
    axes[1].semilogy(k_sd, [max(row[3], 1e-16) for row in hist_seidel], "s-", label="Метод Зейделя")
    axes[1].set_title("Убывание невязки ||Ax^(k) - b||")
    axes[1].set_xlabel("Номер итерации k")
    axes[1].set_ylabel("Норма невязки (лог. шкала)")
    axes[1].grid(True, which="both", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_initial_and_accuracy(init_results, acc_results, out_path):
    """Строит сравнение числа итераций по начальным приближениям и по точности eps."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    labels = list(dict.fromkeys(r["label"] for r in init_results))
    short_labels = ["Нулевой", "Единичный", "Близкий", "Удалённый"]
    si_iters = [next(r["iters"] for r in init_results if r["label"] == lb and r["method"] == "МПИ") for lb in labels]
    sd_iters = [next(r["iters"] for r in init_results if r["label"] == lb and r["method"] == "Зейдель") for lb in labels]

    pos = np.arange(len(labels))
    w = 0.35
    axes[0].bar(pos - w / 2, si_iters, width=w, label="МПИ")
    axes[0].bar(pos + w / 2, sd_iters, width=w, label="Зейдель")
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylabel("Число итераций N")
    axes[0].set_title("Влияние начального приближения (eps = 1e-6)")
    axes[0].grid(axis="y", alpha=0.35)
    axes[0].legend()

    eps_vals = sorted(set(r["eps"] for r in acc_results), reverse=True)
    si_acc = [next(r["iters"] for r in acc_results if r["eps"] == e and r["method"] == "МПИ") for e in eps_vals]
    sd_acc = [next(r["iters"] for r in acc_results if r["eps"] == e and r["method"] == "Зейдель") for e in eps_vals]
    eps_labels = [f"{e:.0e}" for e in eps_vals]
    pos2 = np.arange(len(eps_vals))
    axes[1].plot(pos2, si_acc, "o-", label="МПИ")
    axes[1].plot(pos2, sd_acc, "s-", label="Зейдель")
    axes[1].set_xticks(pos2)
    axes[1].set_xticklabels(eps_labels)
    axes[1].set_xlabel("Требуемая точность eps")
    axes[1].set_ylabel("Число итераций N(eps)")
    axes[1].set_title("Рост числа итераций при уменьшении eps")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_rounding(round_results, out_path):
    """Строит график погрешности решения при округлении коэффициентов."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    decs = [f"{r['decimals']} зн." for r in round_results]
    deltas = [r["delta_x"] for r in round_results]
    conds = [r["cond"] for r in round_results]
    pos = np.arange(len(decs))

    axes[0].bar(pos, deltas, color="#2563EB", width=0.5)
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels(decs)
    axes[0].set_ylabel("Отклонение ||x - x_окр||")
    axes[0].set_title("Влияние округления коэффициентов на решение")
    axes[0].grid(axis="y", alpha=0.35)

    axes[1].plot(pos, conds, "D-", color="#DC2626")
    axes[1].set_xticks(pos)
    axes[1].set_xticklabels(decs)
    axes[1].set_ylabel("Число обусловленности cond(A)")
    axes[1].set_title("Изменение числа обусловленности при округлении")
    axes[1].grid(True, alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def print_base_comparison(A, b, x_lib, x_gauss, x_si, k_si, x_sd, k_sd):
    """Выводит сводную таблицу сравнения всех четырёх методов."""
    print("\n=== Сводное сравнение методов (x0 = 0, eps = 1e-6) ===")
    rows = [
        ("numpy.linalg.solve", x_lib, "-"),
        ("Метод Гаусса (выбор гл. эл.)", x_gauss, "-"),
        ("Метод простой итерации", x_si, str(k_si)),
        ("Метод Зейделя", x_sd, str(k_sd)),
    ]
    for name, x_sol, k_str in rows:
        _, r_norm = calc_residual(A, x_sol, b)
        abs_e, rel_e = compare_with_lib(x_sol, x_lib)
        vec_s = ", ".join(f"{v:.8f}" for v in x_sol)
        print(f"{name:30s} | итер: {k_str:>3s} | x=[{vec_s}] | ||r||={r_norm:.2e} | Δ={abs_e:.2e} | δ={rel_e:.2e}")


def main(save_plots=True):
    """Запускает полный цикл вычислений и экспериментов для варианта 1."""
    A, b = get_variant_1()
    props = check_system_properties(A)
    print("=== Лабораторная работа №1: Вариант 1 ===")
    print(f"Размер матрицы A: {A.shape}, det(A) = {props['det']:.4f}, cond(A) = {props['cond']:.4f}")
    print(f"Строгое диагональное преобладание: {props['has_diag_dom']}, запасы по строкам: {props['diag_margins']}")
    print(f"Спектральный радиус матрицы итераций rho(B) = {props['spectral_radius']:.6f} (< 1)")

    x_lib = np.linalg.solve(A, b)
    x_gauss = solve_gauss(A, b)

    print("\n--- Ход метода простой итерации (x0=0, eps=1e-6) ---")
    x_si, k_si, _, hist_si = solve_simple_iteration(A, b, x0=np.zeros(4), eps=1e-6, verbose=True)

    print("\n--- Ход метода Зейделя (x0=0, eps=1e-6) ---")
    x_sd, k_sd, _, hist_sd = solve_seidel(A, b, x0=np.zeros(4), eps=1e-6, verbose=True)

    print_base_comparison(A, b, x_lib, x_gauss, x_si, k_si, x_sd, k_sd)

    init_res = experiment_initial_approximations(A, b, x_lib, eps=1e-6)
    print("\n=== Эксперимент 1: Влияние начального приближения (eps = 1e-6) ===")
    for row in init_res:
        print(f"{row['label']:32s} | {row['method']:7s} | N={row['iters']:2d} | ||r||={row['res_norm']:.2e} | Δ={row['lib_err']:.2e}")

    acc_res = experiment_accuracies(A, b, x_lib)
    print("\n=== Эксперимент 2: Влияние требуемой точности eps (x0 = 0) ===")
    for row in acc_res:
        print(f"eps={row['eps']:7.1e} | {row['method']:7s} | N={row['iters']:2d} | ||r||={row['res_norm']:.2e} | Δ={row['lib_err']:.2e}")

    round_res = experiment_rounding(A, b, x_gauss)
    print("\n=== Эксперимент 3: Округление коэффициентов A и b ===")
    for row in round_res:
        vec_s = ", ".join(f"{v:.6f}" for v in row["x"])
        print(f"Знаков: {row['decimals']} | det={row['det']:10.2f} | cond={row['cond']:.4f} | Δx={row['delta_x']:.2e} | ||r_исх||={row['res_orig']:.2e} | x=[{vec_s}]")

    if save_plots:
        screens_dir = Path(__file__).resolve().parent.parent / "screenshots"
        screens_dir.mkdir(parents=True, exist_ok=True)
        plot_convergence(hist_si, hist_sd, screens_dir / "2_convergence_plot.png")
        plot_initial_and_accuracy(init_res, acc_res, screens_dir / "3_experiments_plot.png")
        plot_rounding(round_res, screens_dir / "4_rounding_plot.png")
        print(f"\nГрафики сохранены в {screens_dir}")


if __name__ == "__main__":
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
