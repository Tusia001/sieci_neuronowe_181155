"""Funkcje i klasy pomocnicze dla rekurencyjnej sieci Hopfielda"""

from itertools import product
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits

# 10 wzorców bazowych cyfr w formacie macierzy 8x8 (Lab 3)
DIGITS_RAW = {
    0: [
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [1, 1, 0, 0, 0, 0, 1, 1],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ],
    1: [
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0, 0],
        [0, 1, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
    ],
    2: [
        [0, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ],
    3: [
        [1, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
    ],
    4: [
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0],
        [0, 0, 1, 0, 1, 1, 0, 0],
        [0, 1, 0, 0, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
    ],
    5: [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
    ],
    6: [
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ],
    7: [
        [1, 1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 0, 0, 0, 1, 1],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
        [0, 0, 1, 1, 0, 0, 0, 0],
    ],
    8: [
        [0, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 0, 0],
    ],
    9: [
        [0, 0, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [1, 1, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 0, 0, 0, 0, 1, 1, 0],
        [0, 1, 1, 0, 0, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 0, 0],
    ],
}


def load_hopfield_patterns(source="digits_raw", samples_per_digit=1):
  """wczytuje wzorce cyfr 8x8 w kodowaniu bipolarnym (-1, +1)."""
  if source == "digits_raw":
    patterns = []
    labels = []
    for digit in range(10):
      grid = np.array(DIGITS_RAW[digit], dtype=int)
      bipolar = np.where(grid == 1, 1, -1).flatten()
      patterns.append(bipolar)
      labels.append(digit)
    return np.array(patterns), np.array(labels)

  if source == "load_digits":
    digits = load_digits()
    patterns_raw = (digits.data > 8).astype(int)
    bipolar_all = np.where(patterns_raw == 0, -1, 1)

    selected_patterns = []
    selected_labels = []
    for digit in range(10):
      idx = np.where(digits.target == digit)[0][:samples_per_digit]
      selected_patterns.append(bipolar_all[idx])
      selected_labels.extend([digit] * len(idx))
    return np.vstack(selected_patterns), np.array(selected_labels)

  raise ValueError(
      f"Nieznane źródło danych '{source}'. Dostępne: 'digits_raw', 'load_digits'."
  )


def add_noise(pattern, noise_level, rng=None):
  # odwracamy losowo zadany procent pikseli (1 -> -1, -1 -> 1)
  # replace=False gwarantuje, że nie odwrócimy tego samego piksela dwa razy
  if rng is None:
    rng = np.random.default_rng()
  noisy = pattern.copy()
  num_pixels = len(pattern)
  num_to_flip = int(np.round(num_pixels * noise_level))
  if num_to_flip > 0:
    flip_indices = rng.choice(num_pixels, size=num_to_flip, replace=False)
    noisy[flip_indices] *= -1
  return noisy


# reguły uczenia (dziedziczenie, żeby łatwo podmieniać w configu bez zmian w reszcie kodu)
class HopfieldLearningRule:
  """klasa bazowa dla reguł uczenia sieci Hopfielda."""

  name = "base"

  def compute_weights(self, patterns):
    """wyznacza surową macierz wag na podstawie macierzy wzorców X (P x N)."""
    raise NotImplementedError("trzeba nadpisać w klasie pochodnej.")

  def fit(self, patterns):
    # wspólny krok dla każdej reguły: liczymy wagi i zerujemy przekątną (neuron nie łączy się sam ze sobą)
    patterns = np.asarray(patterns, dtype=float)
    weights = self.compute_weights(patterns)
    np.fill_diagonal(weights, 0.0)
    return weights


class HebbRule(HopfieldLearningRule):
  # klasyczny Hebb: suma iloczynów zewnętrznych X^T * X, dzielona przez N żeby wagi nie rosły za bardzo

  name = "hebb"

  def __init__(self, normalize=True):
    self.normalize = normalize

  def compute_weights(self, patterns):
    _, n_neurons = patterns.shape
    weights = patterns.T @ patterns
    if self.normalize:
      weights = weights / float(n_neurons)
    return weights


class PseudoinverseRule(HopfieldLearningRule):
  # reguła pseudoinwersji z Lab 4: W = X^T * (X * X^T)^+ * X
  # radzi sobie lepiej od Hebba kiedy wzorce są do siebie podobne (skorelowane)

  name = "pseudoinverse"

  def compute_weights(self, patterns):
    xxt = patterns @ patterns.T
    inv_xxt = np.linalg.pinv(xxt)
    return patterns.T @ inv_xxt @ patterns


class StorkeyRule(HopfieldLearningRule):
  # reguła Storkeya z Lab 4: uczy wzorce po kolei i odejmuje wpływ tego co sieć już pamięta (pole h)

  name = "storkey"

  def compute_weights(self, patterns):
    _, n_neurons = patterns.shape
    weights = np.zeros((n_neurons, n_neurons), dtype=float)

    for xi in patterns:
      # na przekątnej W są zera, więc W @ xi daje od razu pole lokalne bez składnika i=k
      local_field = weights @ xi
      delta_w = (1.0 / n_neurons) * (
          np.outer(xi, xi)
          - np.outer(xi, local_field)
          - np.outer(local_field, xi)
      )
      weights += delta_w
      # zerujemy przekątną po każdym wzorcu żeby nie psuć kolejnego kroku
      np.fill_diagonal(weights, 0.0)

    return weights


def create_learning_rule(rule_type, hebb_normalize=True):
  # wybór odpowiedniej klasy po nazwie z hopfield_config.py
  rules = {
      "hebb": lambda: HebbRule(normalize=hebb_normalize),
      "pseudoinverse": PseudoinverseRule,
      "storkey": StorkeyRule,
  }
  if rule_type not in rules:
    available = ", ".join(rules.keys())
    raise ValueError(
        f"Nieznana reguła uczenia '{rule_type}'. Dostępne: {available}"
    )
  return rules[rule_type]()


# Sieć Hopfielda
class HopfieldNetwork:
  """Rekurencyjna sieć neuronowa Hopfielda z aktualizacją po epokach."""

  def __init__(self, n_neurons=64, learning_rule=None):
    self.n_neurons = n_neurons
    self.learning_rule = learning_rule or HebbRule()
    self.W = np.zeros((n_neurons, n_neurons), dtype=float)

  def train(self, patterns):
    # wagi liczymy wybraną regułą (Hebb / Pseudoinwersja / Storkey)
    self.W = self.learning_rule.fit(patterns)
    return self.W

  def check_weights(self, atol=1e-8):
    # sprawdzenie warunków z instrukcji: symetria W == W^T i zera na przekątnej w_ii == 0
    is_symmetric = bool(np.allclose(self.W, self.W.T, atol=atol))
    diagonal_is_zero = bool(np.allclose(np.diag(self.W), 0.0, atol=atol))
    return is_symmetric, diagonal_is_zero

  def calculate_local_field(self, state, neuron_idx):
    # pole lokalne neuronu: h_i = suma_j (w_ij * s_j)
    return float(np.dot(self.W[neuron_idx], state))

  def update_neuron(self, state, neuron_idx):
    # funkcja progowa z Lab 3: >0 daje +1, <0 daje -1, przy 0 zostawiamy stary stan
    h_i = self.calculate_local_field(state, neuron_idx)
    if h_i > 0:
      return 1
    if h_i < 0:
      return -1
    return int(state[neuron_idx])

  def energy(self, state):
    # energia sieci E = -0.5 * s^T * W * s (podczas odtwarzania powinna spadać albo zostać stała)
    return float(-0.5 * (state.T @ self.W @ state))

  def recall(
      self,
      initial_state,
      max_epochs=20,
      mode="async",
      seed=None,
      log_every=0,
      verbose=False,
  ):
    # kopiujemy stan startowy żeby nie nadpisać oryginalnego zaszumionego obrazka
    current_state = initial_state.copy()
    rng = np.random.default_rng(seed)
    energy_history = [self.energy(current_state)]
    epochs_run = 0

    for epoch in range(max_epochs):
      previous_state = current_state.copy()
      if mode == "async":
        # w każdej epoce aktualizujemy po jednym neuronie w losowej kolejności
        order = rng.permutation(self.n_neurons)
        for idx in order:
          current_state[idx] = self.update_neuron(current_state, idx)
      elif mode == "sync":
        # tryb synchroniczny: wszystkie neurony liczą się naraz na podstawie poprzedniego stanu
        fields = self.W @ current_state
        next_state = current_state.copy()
        next_state[fields > 0] = 1
        next_state[fields < 0] = -1
        current_state = next_state
      else:
        raise ValueError(
            f"Nieznany tryb aktualizacji '{mode}'. Dostępne: 'async', 'sync'."
        )

      epochs_run = epoch + 1
      current_energy = self.energy(current_state)
      energy_history.append(current_energy)

      if verbose and log_every and (epoch % log_every == 0 or epoch == max_epochs - 1):
        print(f"  Epoka {epochs_run:3d}/{max_epochs} -> E = {current_energy:.4f}")

      # jak przez całą epokę nic się nie zmieniło, to sieć weszła w stan stabilny i kończymy wcześniej
      if np.array_equal(current_state, previous_state):
        if verbose:
          print(f"  Zbieżność osiągnięta po {epochs_run} epokach (E = {current_energy:.4f})")
        break

    return current_state, epochs_run, energy_history


# weryfikacja i eksperymenty porównawcze
def evaluate_clean_recall(network, patterns, digit_labels, max_epochs=20, mode="async", seed=42):
  """sprawdza odtwarzanie niezaszumionych wzorców"""
  rows = []
  for pattern, label in zip(patterns, digit_labels):
    recalled, epochs_used, _ = network.recall(
        pattern, max_epochs=max_epochs, mode=mode, seed=seed
    )
    rows.append({
        "cyfra": int(label),
        "odtworzony_idealnie": bool(np.array_equal(pattern, recalled)),
        "epoki": epochs_used,
    })
  return pd.DataFrame(rows)


def compare_rules_on_noisy_samples(
    patterns,
    digit_labels,
    rules_list,
    noise_levels,
    hebb_normalize=True,
    max_epochs=20,
    mode="async",
    seed=42,
):
  """porównuje odtwarzanie tych samych zaszumionych obrazów przez różne reguły"""
  rng = np.random.default_rng(seed)
  n_neurons = patterns.shape[1]

  # przygotowanie tych samych zaszumionych kopii dla uczciwego porównania reguł
  noisy_cases = []
  for pattern, label in zip(patterns, digit_labels):
    for nl in noise_levels:
      noisy_cases.append((int(label), nl, pattern, add_noise(pattern, nl, rng=rng)))

  records = []
  trained_nets = {}
  for rule_name in rules_list:
    rule = create_learning_rule(rule_name, hebb_normalize=hebb_normalize)
    net = HopfieldNetwork(n_neurons=n_neurons, learning_rule=rule)
    net.train(patterns)
    is_sym, diag_zero = net.check_weights()
    trained_nets[rule_name] = net

    for label, nl, orig, noisy in noisy_cases:
      recalled, epochs_used, _ = net.recall(
          noisy, max_epochs=max_epochs, mode=mode, seed=seed
      )
      pixel_acc = float(np.mean(recalled == orig))
      exact = bool(np.array_equal(recalled, orig))
      records.append({
          "regula": rule_name,
          "symetria": is_sym,
          "zera_diag": diag_zero,
          "cyfra": label,
          "szum": nl,
          "dokladnosc_pikseli": round(pixel_acc, 4),
          "idealne_odtworzenie": exact,
          "epoki": epochs_used,
      })

  return pd.DataFrame(records), trained_nets, noisy_cases


def run_hopfield_experiments(
    all_patterns,
    rules_list,
    pattern_counts,
    noise_levels,
    trials=20,
    hebb_normalize=True,
    max_epochs=20,
    mode="async",
    seed=42,
):
  """Eksperyment porównujący reguły uczenia dla różnej liczby wzorców i poziomów szumu."""
  rng = np.random.default_rng(seed)
  n_neurons = all_patterns.shape[1]
  results = []

  for p_count, rule_name in product(pattern_counts, rules_list):
    subset = all_patterns[:p_count]
    rule = create_learning_rule(rule_name, hebb_normalize=hebb_normalize)
    net = HopfieldNetwork(n_neurons=n_neurons, learning_rule=rule)
    net.train(subset)

    for nl in noise_levels:
      pixel_accs = []
      exact_matches = []
      epochs_list = []

      for _ in range(trials):
        for orig in subset:
          noisy = add_noise(orig, nl, rng=rng)
          recalled, ep, _ = net.recall(
              noisy, max_epochs=max_epochs, mode=mode, seed=seed
          )
          pixel_accs.append(float(np.mean(recalled == orig)))
          exact_matches.append(float(np.array_equal(recalled, orig)))
          epochs_list.append(ep)

      results.append({
          "liczba_wzorcow": p_count,
          "regula": rule_name,
          "szum": round(float(nl), 2),
          "sr_dokladnosc": round(float(np.mean(pixel_accs)), 4),
          "odsetek_idealnych": round(float(np.mean(exact_matches)), 4),
          "sr_epok": round(float(np.mean(epochs_list)), 2),
      })

  return pd.DataFrame(results)


# wizualizacje
def plot_noise_preview(pattern, digit_label, noise_levels, shape=(8, 8), seed=42):
  """Wyświetla oryginalny wzorzec oraz jego zaszumione wersje (Lab 3)."""
  rng = np.random.default_rng(seed)
  levels = [0.0] + list(noise_levels)
  fig, axes = plt.subplots(1, len(levels), figsize=(3 * len(levels), 3))

  for ax, nl in zip(axes, levels):
    img = pattern if nl == 0.0 else add_noise(pattern, nl, rng=rng)
    ax.imshow(img.reshape(shape), cmap="binary")
    title = f"Oryginał ({digit_label})" if nl == 0.0 else f"Szum {int(nl * 100)}%"
    ax.set_title(title)
    ax.axis("off")

  plt.suptitle("Przygotowanie danych: wzorzec i poziomy zaszumienia")
  plt.tight_layout()
  plt.show()


def plot_rules_reconstruction(
    patterns,
    digit_labels,
    trained_nets,
    noise_level=0.20,
    shape=(8, 8),
    max_epochs=20,
    mode="async",
    seed=42,
):
  """Porównuje wizualnie odtworzenie zaszumionych cyfr dla wszystkich reguł uczenia."""
  rng = np.random.default_rng(seed)
  rule_names = list(trained_nets.keys())
  n_cols = 2 + len(rule_names)
  n_rows = len(patterns)

  fig, axes = plt.subplots(
      n_rows, n_cols, figsize=(2.6 * n_cols, 2.6 * n_rows), squeeze=False
  )

  for row_idx, (orig, label) in enumerate(zip(patterns, digit_labels)):
    noisy = add_noise(orig, noise_level, rng=rng)

    axes[row_idx, 0].imshow(orig.reshape(shape), cmap="binary")
    axes[row_idx, 0].set_title(f"Oryginał {int(label)}")
    axes[row_idx, 0].axis("off")

    axes[row_idx, 1].imshow(noisy.reshape(shape), cmap="binary")
    axes[row_idx, 1].set_title(f"Szum {int(noise_level * 100)}%")
    axes[row_idx, 1].axis("off")

    for col_idx, r_name in enumerate(rule_names, start=2):
      recalled, _, _ = trained_nets[r_name].recall(
          noisy, max_epochs=max_epochs, mode=mode, seed=seed
      )
      ok = np.array_equal(orig, recalled)
      axes[row_idx, col_idx].imshow(recalled.reshape(shape), cmap="binary")
      axes[row_idx, col_idx].set_title(f"{r_name} -> {'OK' if ok else 'BŁĄD'}")
      axes[row_idx, col_idx].axis("off")

  plt.suptitle(
      f"Porównanie odtwarzania wzorców (szum {int(noise_level * 100)}%, tryb {mode})"
  )
  plt.tight_layout()
  plt.show()


def plot_experiments_comparison(exp_df):
  """Rysuje wykresy porównujące dokładność odtwarzania dla reguł i pojemności sieci."""
  pattern_counts = sorted(exp_df["liczba_wzorcow"].unique())
  fig, axes = plt.subplots(
      1, len(pattern_counts), figsize=(5.5 * len(pattern_counts), 4.2), sharey=True
  )
  if len(pattern_counts) == 1:
    axes = [axes]

  markers = {"hebb": "o--", "pseudoinverse": "s-", "storkey": "^-."}

  for ax, p_count in zip(axes, pattern_counts):
    sub = exp_df[exp_df["liczba_wzorcow"] == p_count]
    for rule_name, group in sub.groupby("regula"):
      style = markers.get(rule_name, "o-")
      ax.plot(
          group["szum"],
          group["sr_dokladnosc"],
          style,
          label=rule_name,
          linewidth=2,
      )
    ax.set_title(f"P = {p_count} wzorców")
    ax.set_xlabel("Poziom zaszumienia")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

  axes[0].set_ylabel("Średnia dokładność pikseli")
  plt.suptitle("Porównanie reguł uczenia Hopfielda (Hebb, Pseudoinwersja, Storkey)")
  plt.tight_layout()
  plt.show()
