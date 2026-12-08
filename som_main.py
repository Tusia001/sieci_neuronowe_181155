"""Główny skrypt uruchamiający sieć SOM (Lab 1 i Lab 2) z parametrami z config.py."""

import numpy as np

import config
from som_functions import (
    assign_neurons,
    build_assignment_matrix,
    create_lr_schedule,
    init_neurons,
    load_and_analyze_iris,
    normalize_minmax,
    plot_lr_schedules,
    plot_som_neurons,
    run_experiments,
    train_som,
)


def main():
  # 1. Wczytanie i analiza zbioru danych Iris (Lab 1)
  print("=== 1. WCZYTANIE I ANALIZA DANYCH (IRIS) ===")
  X, y, df, feature_names, target_names = load_and_analyze_iris(
      show_details=True
  )

  # 2. Normalizacja min-max do zakresu [0, 1], żeby cechy o większych liczbach nie zdominowały odległości
  print("\n=== 2. NORMALIZACJA MIN-MAX ===")
  X_norm = normalize_minmax(X)
  print("Pierwsza próbka po normalizacji:", np.round(X_norm[0], 4))

  # 3. Tworzenie 3 neurony z losowymi wagami startowymi
  n_features = X_norm.shape[1]
  initial_weights = init_neurons(
      n_neurons=config.N_NEURONS,
      n_features=n_features,
      seed=config.RANDOM_SEED,
  )

  # 4. Uruchamienie uczenie na tylu epokach i z takim spadkiem alpha, jakie ustawiliśmy w config.py
  print(
      f"\n=== 3. UCZENIE SOM ({config.EPOCHS} epok, "
      f"alpha_0={config.INITIAL_LR}, funkcja={config.LR_DECAY_TYPE}) ==="
  )
  lr_schedule = create_lr_schedule(
      decay_type=config.LR_DECAY_TYPE,
      initial_lr=config.INITIAL_LR,
      epochs=config.EPOCHS,
      decay_rate=config.LR_DECAY_RATE,
      inv_factor=config.LR_INV_FACTOR,
  )
  trained_weights, _ = train_som(
      X_norm=X_norm,
      initial_weights=initial_weights,
      epochs=config.EPOCHS,
      lr_schedule=lr_schedule,
      log_every=config.LOG_EVERY_N_EPOCHS,
      seed=config.RANDOM_SEED,
      verbose=True,
  )
  print("\nKońcowe wagi neuronów:\n", np.round(trained_weights, 4))

  # 5. Przypisanie wszystkie 150 kwiatów do najbliższych neuronów i robimy macierz podziału
  print("\n=== 4. PRZYPISANIE PRÓBEK I MACIERZ ROZKŁADU KLAS ===")
  assigned = assign_neurons(X_norm, trained_weights)
  print(f"Liczba przypisanych próbek: {len(assigned)}")
  matrix = build_assignment_matrix(
      assigned, df["gatunek"], n_neurons=config.N_NEURONS
  )
  print(matrix)

  # 6. Testowanie różnych kombinacji epok, alpha_0 i funkcji spadku (zadanie 5 z Lab 2)
  print("\n=== 5. EKSPERYMENTY (EPOKI, ALPHA_0, FUNKCJE SPADKU) ===")
  exp_df = run_experiments(
      X_norm=X_norm,
      species_series=df["gatunek"],
      n_neurons=config.N_NEURONS,
      epochs_list=config.EXPERIMENT_EPOCHS,
      lrs_list=config.EXPERIMENT_LRS,
      decays_list=config.EXPERIMENT_DECAYS,
      decay_rate=config.LR_DECAY_RATE,
      inv_factor=config.LR_INV_FACTOR,
      seed=config.RANDOM_SEED,
  )
  # Sortowanie od najwyższej czystości, żeby od razu widzieć najlepsze ustawienia
  print(
      exp_df.sort_values(by="czystosc", ascending=False).to_string(index=False)
  )

  # 7. Wizualizacja wyników
  if config.SHOW_PLOTS:
    plot_lr_schedules(
        epochs=config.EPOCHS,
        initial_lr=config.INITIAL_LR,
        decay_rate=config.LR_DECAY_RATE,
        inv_factor=config.LR_INV_FACTOR,
    )
    plot_som_neurons(
        X_norm=X_norm,
        y=y,
        initial_weights=initial_weights,
        trained_weights=trained_weights,
        feature_names=feature_names,
        target_names=target_names,
        feat_x=config.PLOT_FEAT_X,
        feat_y=config.PLOT_FEAT_Y,
        epochs=config.EPOCHS,
    )


if __name__ == "__main__":
  main()
