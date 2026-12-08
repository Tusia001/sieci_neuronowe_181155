"""Funkcje i klasy pomocnicze dla sieci samoorganizującej SOM (lab 1/2)."""

from itertools import product
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


def load_and_analyze_iris(show_details=True):
  # Wczytanie gotowego zbioru Iris ze sklearn (150 próbek, 4 cechy, 3 klasy)
  iris = load_iris()
  X = iris.data
  y = iris.target
  feature_names = iris.feature_names
  target_names = iris.target_names

  df = pd.DataFrame(X, columns=feature_names)
  df["gatunek"] = pd.Categorical.from_codes(y, target_names)

  if show_details:
    print(f"Liczba próbek (wierszy): {X.shape[0]}")
    print(f"Liczba cech (wejść sieci): {X.shape[1]}")
    print("\nPodział na klasy:")
    print(df["gatunek"].value_counts())
    print("\nPodstawowe statystyki cech:")
    #wszystkie kolumny oprócz ostatniej ('gatunek') i liczymy min, max, średnią, std
    print(df.iloc[:, :-1].agg(["min", "max", "mean", "std"]).round(3))

  return X, y, df, feature_names, target_names


def normalize_minmax(X):
  # ręczna normalizacja min-max bez użycia gotowych funkcji ze sklearn (wymóg z instrukcji)
  # wzór: (x - min) / (max - min), liczone osobno dla każdej kolumny (axis=0)
  min_vals = np.min(X, axis=0)
  max_vals = np.max(X, axis=0)
  # Zabezpieczenie na wypadek gdyby jakaś cecha miała min == max (żeby nie dzielić przez zero)
  diff = np.where(max_vals - min_vals == 0, 1.0, max_vals - min_vals)
  return (X - min_vals) / diff


def init_neurons(n_neurons, n_features, seed=None):
  # Każdy neuron ma tyle wag, ile jest cech (tu 4). Losujemy z [0, 1], bo dane też są w [0, 1]
  rng = np.random.default_rng(seed)
  return rng.uniform(0.0, 1.0, size=(n_neurons, n_features))


def euclidean_distance(x, w):
  #odległość euklidesowa: pierwiastek z sumy kwadratów różnic
  return float(np.sqrt(np.sum((x - w) ** 2)))


def find_bmu(sample, weights):
  # BMU (Best Matching Unit) - liczymy odległość próbki od każdego neuronu i bierzemy indeks najbliższego
  distances = [euclidean_distance(sample, w) for w in weights]
  return int(np.argmin(distances))


# harmonogramy spadku współczynnika uczenia (dziedziczenie) 
# wykonanie klasy bazowej i 3 klasy pochodne, żeby łatwo podmieniać wzór na alpha(t)
class LearningRateSchedule:

  def __init__(self, initial_lr, epochs):
    self.initial_lr = initial_lr
    self.epochs = max(1, int(epochs))

  def __call__(self, epoch):
    raise NotImplementedError("Trzeba nadpisać w klasie pochodnej")


class LinearDecay(LearningRateSchedule):
  # Spadek liniowy z instrukcji: alpha(t) = alpha_0 * (1 - t / T)

  def __call__(self, epoch):
    return self.initial_lr * max(0.0, 1.0 - (epoch / self.epochs))


class ExponentialDecay(LearningRateSchedule):
  # Spadek wykładniczy: na początku uczy szybko, pod koniec bardzo delikatnie

  def __init__(self, initial_lr, epochs, decay_rate=2.0):
    super().__init__(initial_lr, epochs)
    self.decay_rate = decay_rate

  def __call__(self, epoch):
    return self.initial_lr * float(
        np.exp(-self.decay_rate * epoch / self.epochs)
    )


class InverseDecay(LearningRateSchedule):
  # Spadek odwrotny: alpha_0 / (1 + factor * t / T) - wolniej wygasa niż liniowy

  def __init__(self, initial_lr, epochs, inv_factor=3.0):
    super().__init__(initial_lr, epochs)
    self.inv_factor = inv_factor

  def __call__(self, epoch):
    return self.initial_lr / (1.0 + self.inv_factor * (epoch / self.epochs))


def create_lr_schedule(decay_type, initial_lr, epochs, decay_rate=2.0, inv_factor=3.0):
  # wybór odpowiedniej klasy po nazwie z config.py
  schedules = {
      "linear": lambda: LinearDecay(initial_lr, epochs),
      "exponential": lambda: ExponentialDecay(initial_lr, epochs, decay_rate),
      "inverse": lambda: InverseDecay(initial_lr, epochs, inv_factor),
  }
  if decay_type not in schedules:
    available = ", ".join(schedules.keys())
    raise ValueError(
        f"Nieznany typ funkcji '{decay_type}'. Dostępne: {available}"
    )
  return schedules[decay_type]()


def train_som(
    X_norm,
    initial_weights,
    epochs,
    lr_schedule,
    log_every=10,
    seed=None,
    verbose=True,
):
  # kopiowanie wagi, żeby nie nadpisać początkowych (przydadzą się jeszcze na wykresie przed/po)
  weights = initial_weights.copy()
  rng = np.random.default_rng(seed)
  lr_history = []

  if verbose:
    print("Wartości współczynnika uczenia:")

  for t in range(epochs):
    alpha_t = lr_schedule(t)
    lr_history.append(alpha_t)

    # wypisanie alpha co N epok (w instrukcji co 10) + w ostatniej epoce
    if verbose and ((log_every and t % log_every == 0) or t == epochs - 1):
      print(f"  Epoka {t:3d}/{epochs} -> alpha(t) = {alpha_t:.4f}")

    # mieszanie kolejnosci próbek w każdej epoce, żeby sieć nie uczyła się kolejności klas z pliku
    indices = rng.permutation(len(X_norm))
    for idx in indices:
      sample = X_norm[idx]
      bmu_idx = find_bmu(sample, weights)
      # przesunięcie wagi zwycięskiego neuronu w stronę aktualnej próbki: w += alpha * (x - w)
      weights[bmu_idx] += alpha_t * (sample - weights[bmu_idx])

  return weights, lr_history


def assign_neurons(X_norm, weights):
  # po zakończonym uczeniu sprawdzeniey, do którego neuronu trafia każda ze 150 próbek
  return np.array([find_bmu(x, weights) for x in X_norm])


def build_assignment_matrix(assigned_neurons, species_series, n_neurons):
  # tabelka: wiersze N1, N2, N3, kolumny Setosa, Versicolor, Virginica
  neuron_labels = [f"N{i + 1}" for i in assigned_neurons]
  matrix = pd.crosstab(
      pd.Series(neuron_labels, name="Neuron"),
      pd.Series(species_series, name="Gatunek"),
  )
  # upewnieniesię, że zawsze są wszystkie wiersze N1..N3 i wszystkie 3 gatunki (nawet jak wyjdzie 0)
  expected_neurons = [f"N{i + 1}" for i in range(n_neurons)]
  matrix = matrix.reindex(index=expected_neurons, fill_value=0)
  matrix = matrix.reindex(
      columns=["setosa", "versicolor", "virginica"], fill_value=0
  )
  matrix.columns = ["Setosa", "Versicolor", "Virginica"]
  return matrix


def run_experiments(
    X_norm,
    species_series,
    n_neurons,
    epochs_list,
    lrs_list,
    decays_list,
    decay_rate=2.0,
    inv_factor=3.0,
    seed=42,
):
  # losowanie raz te same wagi startowe, żeby porównanie różnych parametrów było uczciwe
  initial_weights = init_neurons(n_neurons, X_norm.shape[1], seed=seed)
  results = []

  # product zamiast 3 zagnieżdżonych pętli for, żeby nie robić "matrioszki"
  for epochs, lr, decay in product(epochs_list, lrs_list, decays_list):
    schedule = create_lr_schedule(
        decay, lr, epochs, decay_rate=decay_rate, inv_factor=inv_factor
    )
    trained_w, _ = train_som(
        X_norm,
        initial_weights,
        epochs=epochs,
        lr_schedule=schedule,
        log_every=0,
        seed=seed,
        verbose=False,
    )
    assigned = assign_neurons(X_norm, trained_w)
    matrix = build_assignment_matrix(assigned, species_series, n_neurons)

    # purity: w każdym neuronie bierzemy najliczniejszy gatunek, sumujemy i dzielimy przez 150
    purity = float(matrix.max(axis=1).sum() / len(X_norm))
    results.append({
        "epoki": epochs,
        "alpha_0": lr,
        "funkcja": decay,
        "czystosc": round(purity, 4),
    })

  return pd.DataFrame(results)


def plot_lr_schedules(epochs, initial_lr, decay_rate=2.0, inv_factor=3.0):
  # Wykres porównujący, jak szybko maleją 3 różne funkcje alpha(t)
  t_vals = np.arange(epochs)
  schedules = {
      "Liniowy: alpha_0 * (1 - t/T)": LinearDecay(initial_lr, epochs),
      f"Wykładniczy: alpha_0 * exp(-{decay_rate}t/T)": ExponentialDecay(
          initial_lr, epochs, decay_rate
      ),
      f"Odwrotny: alpha_0 / (1 + {inv_factor}t/T)": InverseDecay(
          initial_lr, epochs, inv_factor
      ),
  }

  plt.figure(figsize=(9, 4))
  styles = ["-", "--", "-."]
  for (label, sched), style in zip(schedules.items(), styles):
    vals = [sched(int(t)) for t in t_vals]
    plt.plot(t_vals, vals, label=label, linewidth=2, linestyle=style)

  plt.title("Porównanie dynamiki spadku współczynnika uczenia alpha(t)")
  plt.xlabel("Epoka (t)")
  plt.ylabel("Wartość współczynnika alpha")
  plt.grid(True, linestyle=":", alpha=0.6)
  plt.legend()
  plt.tight_layout()
  plt.show()


def plot_som_neurons(
    X_norm,
    y,
    initial_weights,
    trained_weights,
    feature_names,
    target_names,
    feat_x=2,
    feat_y=3,
    epochs=50,
):
  # dwa wykresy obok siebie: gdzie były neurony na starcie, a gdzie po treningu
  # bierzemy 2 cechy (domyślnie długość i szerokość płatka), bo w 4D nie da się narysować
  fig, axes = plt.subplots(1, 2, figsize=(14, 5))
  colors = ["purple", "teal", "gold"]
  x_label = feature_names[feat_x]
  y_label = feature_names[feat_y]

  titles = [
      "Przed uczeniem: losowe wagi neuronów",
      f"Po uczeniu ({epochs} epok): neurony dopasowane do klastrów",
  ]

  for ax, title, w_mat in zip(axes, titles, [initial_weights, trained_weights]):
    for idx, sp in enumerate(target_names):
      mask = y == idx
      ax.scatter(
          X_norm[mask, feat_x],
          X_norm[mask, feat_y],
          label=sp,
          color=colors[idx],
          alpha=0.5,
          edgecolors="none",
      )
    ax.scatter(
        w_mat[:, feat_x],
        w_mat[:, feat_y],
        color="red",
        marker="*",
        s=250,
        edgecolor="black",
        linewidth=1.5,
        label="Neurony",
    )
    for i, (wx, wy) in enumerate(zip(w_mat[:, feat_x], w_mat[:, feat_y])):
      ax.annotate(
          f"N{i + 1}",
          (wx, wy),
          textcoords="offset points",
          xytext=(8, 8),
          fontweight="bold",
          fontsize=11,
      )
    ax.set_title(title)
    ax.set_xlabel(f"{x_label} (norm)")
    ax.set_ylabel(f"{y_label} (norm)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

  plt.tight_layout()
  plt.show()
