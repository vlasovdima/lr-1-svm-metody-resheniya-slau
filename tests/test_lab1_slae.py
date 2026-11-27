"""Автотесты для ЛР №1 (вариант 1): проверка точности, граничных случаев и ручная сверка."""

from pathlib import Path
import sys
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import lab1_slae as lab


def test_variant_1_properties_and_gauss():
    A, b = lab.get_variant_1()
    A_orig, b_orig = A.copy(), b.copy()

    props = lab.check_system_properties(A)
    assert props["det"] != 0
    assert props["has_diag_dom"] is True
    assert props["spectral_radius"] < 1.0
    assert props["cond"] > 1.0

    x_lib = np.linalg.solve(A, b)
    x_gauss = lab.solve_gauss(A, b)

    assert np.allclose(x_gauss, x_lib, atol=1e-12)
    _, res_norm = lab.calc_residual(A, x_gauss, b)
    assert res_norm < 1e-12
    # Проверяем, что исходные массивы не изменились при перестановках строк
    assert np.array_equal(A, A_orig)
    assert np.array_equal(b, b_orig)


def test_manual_cross_check_2x2():
    """Независимая ручная проверка на системе 5x1 + x2 = 12, x1 + 4x2 = 10 (ответ: [2, 2])."""
    A = np.array([[5.0, 1.0], [1.0, 4.0]])
    b = np.array([12.0, 10.0])
    expected = np.array([2.0, 2.0])

    x_gauss = lab.solve_gauss(A, b)
    assert np.allclose(x_gauss, expected, atol=1e-12)

    # Сверяем первые две итерации МПИ с ручным расчётом из x0 = (0, 0)
    x_si, k_si, ok_si, hist_si = lab.solve_simple_iteration(A, b, x0=[0.0, 0.0], eps=1e-8)
    assert ok_si is True and k_si > 2
    assert np.allclose(hist_si[0][1], [2.4, 2.5], atol=1e-12)
    assert np.allclose(hist_si[1][1], [1.9, 1.9], atol=1e-12)
    assert np.allclose(x_si, expected, atol=1e-7)

    # Сверяем первые две итерации Зейделя с ручным расчётом из x0 = (0, 0)
    x_sd, k_sd, ok_sd, hist_sd = lab.solve_seidel(A, b, x0=[0.0, 0.0], eps=1e-8)
    assert ok_sd is True and k_sd <= k_si
    assert np.allclose(hist_sd[0][1], [2.4, 1.9], atol=1e-12)
    assert np.allclose(hist_sd[1][1], [2.02, 1.995], atol=1e-12)
    assert np.allclose(x_sd, expected, atol=1e-7)


def test_gauss_partial_pivoting_with_zero_and_tiny_pivot():
    """Проверяет перестановку строк при нулевом и слишком малом ведущем элементе."""
    A_zero = np.array([[0.0, 2.0], [3.0, 1.0]])
    b_zero = np.array([4.0, 5.0])
    assert np.allclose(lab.solve_gauss(A_zero, b_zero), [1.0, 2.0], atol=1e-12)

    A_tiny = np.array([[1e-12, 1.0], [10.0, 1.0]])
    b_tiny = np.array([2.0, 12.0])
    x_lib = np.linalg.solve(A_tiny, b_tiny)
    assert np.allclose(lab.solve_gauss(A_tiny, b_tiny), x_lib, atol=1e-12)


def test_iterative_methods_on_variant_1_and_zero_rhs():
    A, b = lab.get_variant_1()
    x_lib = np.linalg.solve(A, b)

    x_si, k_si, ok_si, _ = lab.solve_simple_iteration(A, b, x0=np.zeros(4), eps=1e-6)
    x_sd, k_sd, ok_sd, _ = lab.solve_seidel(A, b, x0=np.zeros(4), eps=1e-6)

    assert ok_si and ok_sd
    assert k_sd < k_si
    assert np.allclose(x_si, x_lib, atol=1e-6)
    assert np.allclose(x_sd, x_lib, atol=1e-6)

    # Нулевая правая часть должна давать нулевой вектор решения
    b_zero = np.zeros(4)
    assert np.allclose(lab.solve_gauss(A, b_zero), np.zeros(4), atol=1e-15)
    x_si_z, _, ok_z, _ = lab.solve_simple_iteration(A, b_zero, x0=np.ones(4), eps=1e-8)
    assert ok_z and np.allclose(x_si_z, np.zeros(4), atol=1e-7)


def test_experiments_consistency():
    A, b = lab.get_variant_1()
    x_lib = np.linalg.solve(A, b)
    x_gauss = lab.solve_gauss(A, b)

    init_res = lab.experiment_initial_approximations(A, b, x_lib, eps=1e-6)
    assert len(init_res) == 8
    assert all(r["converged"] and r["lib_err"] < 1e-6 for r in init_res)

    acc_res = lab.experiment_accuracies(A, b, x_lib)
    si_iters = [r["iters"] for r in acc_res if r["method"] == "МПИ"]
    sd_iters = [r["iters"] for r in acc_res if r["method"] == "Зейдель"]
    assert si_iters == sorted(si_iters)
    assert sd_iters == sorted(sd_iters)

    round_res = lab.experiment_rounding(A, b, x_gauss)
    by_dec = {r["decimals"]: r for r in round_res}
    assert by_dec[2]["delta_x"] == 0.0
    assert by_dec[4]["delta_x"] == 0.0
    assert by_dec[1]["delta_x"] > 0.0
    assert by_dec[0]["delta_x"] > by_dec[1]["delta_x"]


def test_divergence_and_invalid_inputs():
    # Недиагонально доминирующая система расходится и не должна зависать
    A_div = np.array([[1.0, 5.0], [5.0, 1.0]])
    b_div = np.array([6.0, 6.0])
    _, k_si, ok_si, _ = lab.solve_simple_iteration(A_div, b_div, x0=[0.0, 0.0], eps=1e-6, max_iter=15)
    assert ok_si is False and k_si <= 15

    # Вырожденная матрица
    with pytest.raises(ValueError):
        lab.solve_gauss(np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([3.0, 6.0]))

    # Пустая, неквадратная и несогласованная системы
    with pytest.raises(ValueError):
        lab.validate_system([], [])
    with pytest.raises(ValueError):
        lab.validate_system([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0])
    with pytest.raises(ValueError):
        lab.validate_system([[1.0, 0.0], [0.0, 1.0]], [1.0])

    # Неверные параметры итераций и NaN
    A_ok = np.eye(2)
    b_ok = np.ones(2)
    with pytest.raises(ValueError):
        lab.solve_simple_iteration(A_ok, b_ok, eps=0.0)
    with pytest.raises(ValueError):
        lab.solve_seidel(A_ok, b_ok, eps=-1e-3)
    with pytest.raises(ValueError):
        lab.solve_seidel(A_ok, b_ok, max_iter=0)
    with pytest.raises(ValueError):
        lab.solve_simple_iteration(A_ok, b_ok, x0=[1.0])
    with pytest.raises(ValueError):
        lab.solve_gauss([[np.nan, 0.0], [0.0, 1.0]], [1.0, 1.0])
    with pytest.raises(ValueError):
        lab.solve_simple_iteration([[0.0, 1.0], [1.0, 1.0]], [1.0, 1.0])


def test_end_to_end_main_runs_cleanly(capsys):
    lab.main(save_plots=False)
    out = capsys.readouterr().out
    assert "Вариант 1" in out
    assert "Сводное сравнение методов" in out
    assert "Эксперимент 3" in out
