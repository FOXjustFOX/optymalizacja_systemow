import numpy as np


def zadanie_1():
    # 1. Definicja parametrów
    x = np.array([-0.5, 1])  # Punkt startowy x(0)
    h = 0.1  # Długość kroku h(k)
    epsilon = 1e-1  # Kryterium stopu (0.01)
    max_iter = 2000  # Zabezpieczenie przed pętlą nieskończoną

    print(f"START: Punkt={x}, h={h}, epsilon={epsilon}\n")
    print(f"{'Iter':<5} | {'x1':<10} | {'x2':<10} | {'f(x)':<10} | {'||grad||':<10}")
    print("-" * 60)

    for k in range(max_iter):
        # 2. Obliczenie wartości funkcji i gradientu
        # f(x) = x1^2 + x2^2
        val = 2.5 * (x[0] ** 2 + x[1] ** 2) + (1 - x[1])

        # grad f(x) = [2*x1, 2*x2]
        grad = np.array([2 * x[0], 2 * x[1]])

        # Obliczenie normy gradientu (długość wektora)
        grad_norm = np.linalg.norm(grad)

        # Wyświetlanie postępu
        print(f"{k:<5} | {x[0]:.6f}   | {x[1]:.6f}   | {val:.6f}   | {grad_norm:.6f}")

        # 3. Sprawdzenie kryterium stopu
        # Stopujemy, jeśli gradient jest wystarczająco bliski 0
        if grad_norm < epsilon:
            print("-" * 60)
            print(f"\nKONIEC. Osiągnięto kryterium stopu w iteracji {k}.")
            print(f"Znalezione minimum: x = {x}")
            print(f"Wartość funkcji w minimum: f(x) = {val}")
            break

        # 4. Wykonanie kroku metody największego spadku
        # x_new = x_old - h * grad
        x = x - h * grad

    else:
        print("\nPrzekroczono maksymalną liczbę iteracji.")


def gradient_descent_solver(start_point, h, epsilon, case_name):
    """
    Funkcja wykonująca metodę największego spadku dla Zadania 2.
    Wyświetla pierwsze 3 i ostatnie 3 iteracje.
    """
    # Inicjalizacja
    x = np.array(start_point, dtype=float)
    max_iter = 10000  # Limit bezpieczeństwa

    # Lista do przechowywania iteracji do wyświetlenia
    iterations = []

    print(f"--- {case_name} ---")
    print(f"Start: x={x}, h={h}, epsilon={epsilon}")
    print(f"{'Iter':<5} | {'x1':<12} | {'x2':<12} | {'f(x)':<12} | {'||grad||':<12}")
    print("-" * 70)

    for k in range(max_iter):
        # 1. Wartość funkcji (dla podglądu)
        # f(x) = 2.5 * (x1^2 - x2)^2 + (1 - x1)^2
        val = 2.5 * (x[0] ** 2 - x[1]) ** 2 + (1 - x[0]) ** 2

        # 2. Obliczenie gradientu
        # dx1 = 10*x1*(x1^2 - x2) - 2*(1 - x1)
        dx1 = 10 * x[0] * (x[0] ** 2 - x[1]) - 2 * (1 - x[0])
        # dx2 = -5*(x1^2 - x2)
        dx2 = -5 * (x[0] ** 2 - x[1])

        grad = np.array([dx1, dx2])
        grad_norm = np.linalg.norm(grad)

        # Zapisz informacje o iteracji
        iter_info = {"k": k, "x": x.copy(), "val": val, "grad_norm": grad_norm}
        iterations.append(iter_info)

        # 3. Sprawdzenie stopu
        if grad_norm < epsilon:
            # Wyświetl pierwsze 3 iteracje
            for i in range(min(3, len(iterations))):
                info = iterations[i]
                print(
                    f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                )

            # Jeśli jest więcej niż 6 iteracji, pokaż separator i ostatnie 3
            if len(iterations) > 6:
                print("...")
                for i in range(len(iterations) - 3, len(iterations)):
                    info = iterations[i]
                    print(
                        f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )
            elif len(iterations) > 3:
                # Jeśli jest 4-6 iteracji, pokaż wszystkie
                for i in range(3, len(iterations)):
                    info = iterations[i]
                    print(
                        f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )

            print("-" * 70)
            print(f"STOP w iteracji {k}.")
            print(f"Wynik: x = [{x[0]:.6f}, {x[1]:.6f}]")
            print(f"Wartość funkcji: {val:.8f}")
            print(f"Norma gradientu: {grad_norm:.8f}\n")
            return

        # 4. Aktualizacja
        x = x - h * grad

        # Zabezpieczenie przed "wybuchem" wartości przy zbyt dużym kroku
        if np.any(np.abs(x) > 1e5):
            # Wyświetl dostępne iteracje
            for i in range(min(3, len(iterations))):
                info = iterations[i]
                print(
                    f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                )
            if len(iterations) > 6:
                print("...")
                for i in range(len(iterations) - 3, len(iterations)):
                    info = iterations[i]
                    print(
                        f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )
            print("-" * 70)
            print(f"BŁĄD: Rozbieżność (wartości zbyt duże) w iteracji {k}.\n")
            return

    # Jeśli przekroczono limit iteracji
    for i in range(min(3, len(iterations))):
        info = iterations[i]
        print(
            f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
        )
    if len(iterations) > 6:
        print("...")
        for i in range(len(iterations) - 3, len(iterations)):
            info = iterations[i]
            print(
                f"{info['k']:<5} | {info['x'][0]:<12.6f} | {info['x'][1]:<12.6f} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
            )
    print("-" * 70)
    print(f"Ostrzeżenie: Przekroczono limit {max_iter} iteracji.\n")


def compute_gradient_numerical(f, x, h=1e-5):
    """
    Oblicza gradient funkcji f w punkcie x używając różnic skończonych.

    Parameters:
    -----------
    f : callable
        Funkcja f(x) przyjmująca numpy array i zwracająca wartość skalarną
    x : numpy array
        Punkt, w którym obliczamy gradient
    h : float
        Krok dla różnic skończonych (domyślnie 1e-5)

    Returns:
    --------
    numpy array
        Gradient funkcji f w punkcie x
    """
    grad = np.zeros_like(x)
    fx = f(x)

    for i in range(len(x)):
        # Tworzymy kopię x z małą zmianą w i-tej współrzędnej
        x_plus_h = x.copy()
        x_plus_h[i] += h

        # Obliczamy pochodną cząstkową: (f(x + h*e_i) - f(x)) / h
        grad[i] = (f(x_plus_h) - fx) / h

    return grad


def gradient_descent_solver_uni(
    f, start_point, h, epsilon, case_name="Gradient Descent", max_iter=10000
):
    """
    Uniwersalna funkcja wykonująca metodę największego spadku.
    Automatycznie oblicza gradient używając różnic skończonych.

    Parameters:
    -----------
    f : callable
        Funkcja f(x) do minimalizacji, przyjmująca numpy array i zwracająca wartość skalarną
    start_point : array-like
        Punkt startowy
    h : float
        Długość kroku (learning rate)
    epsilon : float
        Kryterium stopu (norma gradientu)
    case_name : str
        Nazwa przypadku (do wyświetlenia)
    max_iter : int
        Maksymalna liczba iteracji

    Returns:
    --------
    tuple
        (x_opt, f_opt, num_iterations) - optymalny punkt, wartość funkcji, liczba iteracji
    """
    # Inicjalizacja
    x = np.array(start_point, dtype=float)

    # Lista do przechowywania iteracji do wyświetlenia
    iterations = []

    print(f"--- {case_name} ---")
    print(f"Start: x={x}, h={h}, epsilon={epsilon}")
    print(f"{'Iter':<5} | {'x':<30} | {'f(x)':<12} | {'||grad||':<12}")
    print("-" * 70)

    for k in range(max_iter):
        # 1. Wartość funkcji
        val = f(x)

        # 2. Obliczenie gradientu (automatyczne)
        grad = compute_gradient_numerical(f, x)
        grad_norm = np.linalg.norm(grad)

        # Zapisz informacje o iteracji
        iter_info = {"k": k, "x": x.copy(), "val": val, "grad_norm": grad_norm}
        iterations.append(iter_info)

        # 3. Sprawdzenie stopu
        if grad_norm < epsilon:
            # Wyświetl pierwsze 3 iteracje
            for i in range(min(3, len(iterations))):
                info = iterations[i]
                x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
                print(
                    f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                )

            # Jeśli jest więcej niż 6 iteracji, pokaż separator i ostatnie 3
            if len(iterations) > 6:
                print("...")
                for i in range(len(iterations) - 3, len(iterations)):
                    info = iterations[i]
                    x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
                    print(
                        f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )
            elif len(iterations) > 3:
                # Jeśli jest 4-6 iteracji, pokaż wszystkie
                for i in range(3, len(iterations)):
                    info = iterations[i]
                    x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
                    print(
                        f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )

            print("-" * 70)
            print(f"STOP w iteracji {k}.")
            print(f"Wynik: x = {x}")
            print(f"Wartość funkcji: {val:.8f}")
            print(f"Norma gradientu: {grad_norm:.8f}\n")
            return x, val, k

        # 4. Aktualizacja
        x = x - h * grad

        # Zabezpieczenie przed "wybuchem" wartości przy zbyt dużym kroku
        if np.any(np.abs(x) > 1e5):
            # Wyświetl dostępne iteracje
            for i in range(min(3, len(iterations))):
                info = iterations[i]
                x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
                print(
                    f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                )
            if len(iterations) > 6:
                print("...")
                for i in range(len(iterations) - 3, len(iterations)):
                    info = iterations[i]
                    x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
                    print(
                        f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
                    )
            print("-" * 70)
            print(f"BŁĄD: Rozbieżność (wartości zbyt duże) w iteracji {k}.\n")
            return x, val, k

    # Jeśli przekroczono limit iteracji
    for i in range(min(3, len(iterations))):
        info = iterations[i]
        x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
        print(
            f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
        )
    if len(iterations) > 6:
        print("...")
        for i in range(len(iterations) - 3, len(iterations)):
            info = iterations[i]
            x_str = f"[{', '.join(f'{xi:.6f}' for xi in info['x'])}]"
            print(
                f"{info['k']:<5} | {x_str:<30} | {info['val']:<12.6f} | {info['grad_norm']:<12.6f}"
            )
    print("-" * 70)
    print(f"Ostrzeżenie: Przekroczono limit {max_iter} iteracji.\n")
    return x, f(x), max_iter


def zadanie_2():
    start_point = [-0.5, 1.0]
    gradient_descent_solver(start_point, h=0.1, epsilon=1e-1, case_name="Zadanie 2")

    # Podpunkt a)
    gradient_descent_solver(start_point, h=0.1, epsilon=1e-2, case_name="Podpunkt a)")

    # Podpunkt b)
    gradient_descent_solver(start_point, h=0.01, epsilon=1e-3, case_name="Podpunkt b)")


if __name__ == "__main__":
    # zadanie_1()
    zadanie_2()
