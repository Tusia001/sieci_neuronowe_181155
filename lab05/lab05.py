
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

# ==============================================================================
# ZADANIE 1: Wczytanie danych (zbiór Iris)
# ==============================================================================
iris = load_iris()
X_raw = iris.data  # macierz cech (150 kwiatów, 4 cechy)
y_raw = iris.target  # wektor etykiet (150 wartości: 0, 1 lub 2)

# ==============================================================================
# ZADANIE 2: Analiza danych (liczba wierszy, liczba cech, podział na
# klasy, podstawowe statystyki cech: min, max, średnia, odchylenie)
# ==============================================================================
df = pd.DataFrame(X_raw, columns=iris.feature_names)
df['klasa'] = y_raw

print(f'Liczba wierszy (próbek): {X_raw.shape[0]}')
print(f'Liczba cech (wejść sieci): {X_raw.shape[1]}\n')

print('Podział na klasy (po ile kwiatów każdego gatunku):')
print(df['klasa'].value_counts(), '\n')

print('Podstawowe statystyki cech (min, max, średnia, odchylenie):')
# iloc[:, :-1] bierze wszystkie wiersze i wszystkie kolumny oprocz ostatniej ('klasa')
print(df.iloc[:, :-1].agg(['min', 'max', 'mean', 'std']).round(3))

# ==============================================================================
# ZADANIE 3: Normalizacja cech bez użycia gotowej funkcji normalizującej
# (własny kod, min-max)
# ==============================================================================
# wzór: x_norm = (x - min) / (max - min)
# axis=0 oznacza: policz min i max osobno dla każdej kolumny(cechy)
X_min = X_raw.min(axis=0)
X_max = X_raw.max(axis=0)
X_norm = (X_raw - X_min) / (X_max - X_min)

# ==============================================================================
# ZADANIE 4: Zakodowanie etykiet klas w postaci one-hot (własny kod)
# ==============================================================================
# Zamieniamy liczbę (np. 2) na wektor [0, 0, 1], żeby pasowała do 3 neuronów wyjściowych
liczba_klas = len(np.unique(y_raw))  # 3 klasy
y_onehot = np.zeros((len(y_raw), liczba_klas))  # pusta macierz zer (150, 3)

for i, etykieta in enumerate(y_raw):
  y_onehot[i, etykieta] = 1  # w wierszu 'i' na pozycji 'etykieta' wstawiamy 1

print('Pierwszy kwiat po normalizacji:', np.round(X_norm[0], 3))
print('Pierwsza etykieta jako liczba:', y_raw[0], '-> One-Hot:', y_onehot[0])

# ==============================================================================
# ZADANIE 5: Podział danych na zbiór uczący i testowy
# (70%/30%, z zachowaniem proporcji klas)
# ==============================================================================
# stratify=y_raw pilnuje równych proporcji klas; random_state=42 daje powtarzalność
X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y_onehot, test_size=0.3, random_state=42, stratify=y_raw
)

print('\nWymiary X_train:', X_train.shape, '| y_train:', y_train.shape)
print('Wymiary X_test: ', X_test.shape, '| y_test: ', y_test.shape)

# ==============================================================================
# ZADANIE 6: Utworzenie sieci – inicjalizacja macierzy wag i wektorów
# biasów małymi wartościami losowymi (dla ustalonego ziarna losowości)
# ==============================================================================
def init_network(n_inputs, n_hidden, n_outputs, seed=42):
  """Tworzy macierze wag i wektory biasów o odpowiednich wymiarach."""
  np.random.seed(seed)

  # małe losowe wagi z rozkładu normalnego (* 0.1) – nie mogą być zerami,
  # bo wtedy wszystkie neurony uczyłyby się dokładnie tego samego
  W_hid = np.random.randn(n_inputs, n_hidden) * 0.1  # wymiar (4, 5)
  b_hid = np.zeros((1, n_hidden))  # wymiar (1, 5)

  W_out = np.random.randn(n_hidden, n_outputs) * 0.1  # wymiar (5, 3)
  b_out = np.zeros((1, n_outputs))  # wymiar (1, 3)

  return W_hid, b_hid, W_out, b_out


# ==============================================================================
# ZADANIE 7: Implementacja funkcji aktywacji sigmoid i jej pochodnej
# ==============================================================================
def sigmoid(z):
  """Funkcja aktywacji sigmoid: zamienia dowolną liczbę na przedział (0, 1)."""
  return 1 / (1 + np.exp(-z))


def sigmoid_derivative(a):
  """
    Pochodna sigmoidy: sigma'(z) = sigma(z) * (1 - sigma(z)).
    Jako argument 'a' podajemy już obliczoną wartość sigmoid(z).
    """
  return a * (1 - a)


# sieć dla Iris: 4 wejścia, 5 neuronów ukrytych (parametr), 3 wyjścia
N_HIDDEN = 5
W_hid, b_hid, W_out, b_out = init_network(
    n_inputs=4, n_hidden=N_HIDDEN, n_outputs=3, seed=42
)

# ==============================================================================
# ZADANIE 8: Implementacja propagacji w przód – obliczenie wyjść
# warstwy ukrytej i wyjściowej dla pojedynczego przykładu, a następnie dla całej macierzy
# ==============================================================================
def forward_pass(X, W_hid, b_hid, W_out, b_out):
  """Przepuszcza dane od wejścia do wyjścia. Operator '@' to mnożenie macierzy."""
  # warstwa ukryta: z = X * W + b, a następnie aktywacja sigmoid
  z_hid = X @ W_hid + b_hid  # (N, 4) @ (4, 5) + (1, 5) -> (N, 5)
  a_hid = sigmoid(z_hid)  # wyjścia warstwy ukrytej (N, 5)

  # warstwa wyjściowa
  z_out = a_hid @ W_out + b_out  # (N, 5) @ (5, 3) + (1, 3) -> (N, 3)
  y_pred = sigmoid(z_out)  # predykcje sieci (N, 3)

  return a_hid, y_pred


# test 1: pojedynczy przykład (wycinek [0:1] zachowuje kształt macierzy (1, 4))
x_jeden = X_train[0:1]
a_hid_1, y_pred_1 = forward_pass(x_jeden, W_hid, b_hid, W_out, b_out)
print('Wyjście warstwy ukrytej (1 przykład):', np.round(a_hid_1, 4))
print('Wyjście sieci y_pred (1 przykład):   ', np.round(y_pred_1, 4))

# test 2: cała macierz danych treningowych
a_hid_all, y_pred_all = forward_pass(X_train, W_hid, b_hid, W_out, b_out)
print('Kształt predykcji dla całej macierzy:', y_pred_all.shape)


# ==============================================================================
# ZADANIE 9: Implementacja funkcji kosztu (MSE) i sprawdzenie jej
# wartości dla sieci z losowymi wagami (powinna wynosić ok. 0,2–0,3)
# ==============================================================================
def mse_loss(y_true, y_pred):
  """Błąd średniokwadratowy (Mean Squared Error)."""
  return np.mean((y_pred - y_true) ** 2)


koszt_poczatkowy = mse_loss(y_train, y_pred_all)
print(
    f'\nPoczątkowy koszt MSE (oczekiwane ok. 0.2 - 0.3): {koszt_poczatkowy:.4f}'
)

def backward_pass(X, y_true, a_hid, y_pred, W_out):
  """Oblicza błędy (delty) oraz gradienty wag i biasów z reguły łańcuchowej."""

  # ==========================================================================
  # ZADANIE 11: Obliczenie błędu (delty) warstwy wyjściowej
  # wzór z instrukcji: delta_out = (y_pred - y) * y_pred * (1 - y_pred)
  # ==========================================================================
  delta_out = (y_pred - y_true) * sigmoid_derivative(y_pred)  # wymiar (N, 3)

  # ==========================================================================
  # ZADANIE 12: Propagacja błędu do warstwy ukrytej
  # wzór z instrukcji: delta_hid = (delta_out @ W_out.T) * a_hid * (1 - a_hid)
  # ==========================================================================
  delta_hid = (delta_out @ W_out.T) * sigmoid_derivative(a_hid)  # wymiar (N, 5)

  # ==========================================================================
  # ZADANIE 13: Obliczenie gradientów wag i biasów dla obu warstw
  # ==========================================================================
  # Czynnik (2 / y_true.size) pochodzi z pochodnej MSE = (1 / (N*C)) * sum((y_pred - y)^2)
  # Dzięki niemu gradient analityczny zgadza się idealnie z numerycznym w Zadaniu 5
  scale = 2 / y_true.size

  dW_out = scale * (a_hid.T @ delta_out)  # (5, N) @ (N, 3) -> (5, 3)
  db_out = scale * np.sum(
      delta_out, axis=0, keepdims=True
  )  # sumowanie po próbkach -> (1, 3)

  dW_hid = scale * (X.T @ delta_hid)  # (4, N) @ (N, 5) -> (4, 5)
  db_hid = scale * np.sum(delta_hid, axis=0, keepdims=True)  # -> (1, 5)

  return dW_hid, db_hid, dW_out, db_out


# ==============================================================================
# ZADANIE 14: Implementacja aktualizacji wag: w = w - eta * gradient
# ==============================================================================
def update_weights(
    W_hid, b_hid, W_out, b_out, dW_hid, db_hid, dW_out, db_out, eta
):
  """Aktualizacja wag metodą spadku gradientu."""
  W_hid = W_hid - eta * dW_hid
  b_hid = b_hid - eta * db_hid
  W_out = W_out - eta * dW_out
  b_out = b_out - eta * db_out
  return W_hid, b_hid, W_out, b_out

# ==============================================================================
# ZADANIE 15: Sprawdzenie poprawności gradientów metodą numeryczną
# (gradient checking): porównanie gradientu analitycznego z
# (J(w+eps) - J(w-eps)) / (2*eps) dla kilku losowo wybranych wag (różnica <= 1e-6)
# ==============================================================================
eps = 1e-5

#  gradienty analityczne po backward_pass
a_hid, y_pred = forward_pass(X_train, W_hid, b_hid, W_out, b_out)
dW_hid, db_hid, dW_out, db_out = backward_pass(
    X_train, y_train, a_hid, y_pred, W_out
)


def check_gradient(W_matrix, dW_matrix, nazwa):
  np.random.seed(0)
  print(f'--- Gradient checking dla {nazwa} ---')
  for _ in range(3):  # losujemy 3 wagi do sprawdzenia
    i = np.random.randint(0, W_matrix.shape[0])
    j = np.random.randint(0, W_matrix.shape[1])

    stara_waga = W_matrix[i, j]

    # Krok w prawo: w + eps
    W_matrix[i, j] = stara_waga + eps
    _, y_plus = forward_pass(X_train, W_hid, b_hid, W_out, b_out)
    J_plus = mse_loss(y_train, y_plus)

    # Krok w lewo: w - eps
    W_matrix[i, j] = stara_waga - eps
    _, y_minus = forward_pass(X_train, W_hid, b_hid, W_out, b_out)
    J_minus = mse_loss(y_train, y_minus)

    # przywrócenie oryginalnej wagi, żeby nie zmienić stanu sieci
    W_matrix[i, j] = stara_waga

    grad_num = (J_plus - J_minus) / (2 * eps)
    grad_ana = dW_matrix[i, j]
    roznica = abs(grad_ana - grad_num)

    print(
        f'Waga [{i},{j}] | analityczny: {grad_ana:.8f} | numeryczny:'
        f' {grad_num:.8f} | różnica: {roznica:.2e}'
    )


check_gradient(W_hid, dW_hid, 'W_hid')
check_gradient(W_out, dW_out, 'W_out')

# ==============================================================================
# ZADANIE 16: Test działania na prostym problemie XOR
# (sieć 2-3-1 powinna osiągnąć błąd < 0,01)
# ==============================================================================
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([[0], [1], [1], [0]])

# Sieć 2-3-1: 2 wejścia, 3 neurony ukryte, 1 wyjście
np.random.seed(42)
Wh_xor = np.random.randn(2, 3) * 0.5
bh_xor = np.zeros((1, 3))
Wo_xor = np.random.randn(3, 1) * 0.5
bo_xor = np.zeros((1, 1))

eta_xor = 2.0  # współczynnik uczenia
epochs_xor = 10000

for epoch in range(epochs_xor):
  a_h, y_p = forward_pass(X_xor, Wh_xor, bh_xor, Wo_xor, bo_xor)
  dWh, dbh, dWo, dbo = backward_pass(X_xor, y_xor, a_h, y_p, Wo_xor)
  Wh_xor, bh_xor, Wo_xor, bo_xor = update_weights(
      Wh_xor, bh_xor, Wo_xor, bo_xor, dWh, dbh, dWo, dbo, eta_xor
  )

_, y_pred_xor = forward_pass(X_xor, Wh_xor, bh_xor, Wo_xor, bo_xor)
blad_xor = mse_loss(y_xor, y_pred_xor)

print(f'Końcowy błąd MSE dla XOR (wymagane < 0.01): {blad_xor:.6f}')
print('Oczekiwane -> Predykcje sieci:')
for wejscie, cel, pred in zip(X_xor, y_xor, y_pred_xor):
  print(f'  {wejscie} -> cel: {cel[0]} | sieć: {pred[0]:.4f}')

# ==============================================================================
# ZADANIE 17: Połączenie elementów w jedną pętlę uczącą (1 epoka =
# 1 przebieg po zbiorze uczącym) i uruchomienie jej – koszt powinien maleć
# ==============================================================================
# Resetowanie sieci dla zbioru Iris (architektura 4-5-3)
W_hid, b_hid, W_out, b_out = init_network(4, N_HIDDEN, 3, seed=42)

eta = 1.5  # współczynnik uczenia
epochs = 2000  # liczba epok
historia_bledu = []

for epoch in range(epochs):
  # 1. propagacja w przód
  a_hid, y_pred = forward_pass(X_train, W_hid, b_hid, W_out, b_out)

  # 2. obliczenie i zapisanie błędu
  loss = mse_loss(y_train, y_pred)
  historia_bledu.append(loss)

  # 3. propagacja wsteczna
  dW_hid, db_hid, dW_out, db_out = backward_pass(
      X_train, y_train, a_hid, y_pred, W_out
  )

  # 4. aktualizacja wag
  W_hid, b_hid, W_out, b_out = update_weights(
      W_hid, b_hid, W_out, b_out, dW_hid, db_hid, dW_out, db_out, eta
  )

  # pokazujemy pierwsze 5 epok (widać od razu spadek kosztu), a potem co 400
  if epoch < 5 or (epoch + 1) % 400 == 0:
    print(f'Epoka {epoch+1:4d} | MSE: {loss:.6f}')

# ewaluacja wytrenowanej sieci na zbiorze testowym
_, y_test_pred = forward_pass(X_test, W_hid, b_hid, W_out, b_out)

# np.argmax wybiera indeks największej wartości w wierszu (np. [0.02, 0.96, 0.01] -> klasa 1)
y_pred_klasy = np.argmax(y_test_pred, axis=1)
y_true_klasy = np.argmax(y_test, axis=1)

acc = accuracy_score(y_true_klasy, y_pred_klasy)
print(f'\nDokładność (Accuracy) na zbiorze testowym: {acc * 100:.2f}%')
print(
    'Macierz pomyłek (Confusion Matrix):\n',
    confusion_matrix(y_true_klasy, y_pred_klasy),
)

plt.figure(figsize=(8, 4))
plt.plot(historia_bledu)
plt.title('Spadek funkcji kosztu (MSE) w trakcie uczenia sieci na zbiorze Iris')
plt.xlabel('Epoka')
plt.ylabel('MSE')
plt.grid(True)
plt.show()
