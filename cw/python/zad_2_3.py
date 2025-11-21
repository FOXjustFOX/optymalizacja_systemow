import numpy as np
from scipy.optimize import linear_sum_assignment



#       Zlecenie 0  Zlecenie 1  Zlecenie 2  Zlecenie 3
C = np.array([
    [10, 7, 8, 2],   # Przedsiębiorstwo 0
    [7, 11, 10, 5],  # Przedsiębiorstwo 1
    [5, 4, 9, 6],   # Przedsiębiorstwo 2
    [8, 6, 12, 3]    # Przedsiębiorstwo 3
])

C = np.array([
    [1,10,10,10],   # Przedsiębiorstwo 0
    [10,1,10,10],  # Przedsiębiorstwo 1
    [10,10,1,10],   # Przedsiębiorstwo 2
    [10,10,10,1]    # Przedsiębiorstwo 3
])

print("--- Macierz Kosztów ---")
print(C)
print("-" * 30)

# algo wegierski
# row_ind[k] indeks przedsiębiorstwa 
# col_ind[k] indeks zlecenia przypisanego do tego przedsiębiorstwa
row_ind, col_ind = linear_sum_assignment(C)

# --- Wyświetlenie Wyników ---
print("--- Optymalny Przydział ---")

total_cost = 0
for i in range(len(row_ind)):
    row = row_ind[i]
    col = col_ind[i]
    
    cost = C[row, col]
    total_cost += cost
    
    print(f"Przedsiębiorstwo {row} -> Zlecenie {col} (Koszt: {cost})")

print("-" * 30)
print(f"ŁĄCZNY MINIMALNY KOSZT: {total_cost}")