"""Główny skrypt uruchamiający sieć Hopfielda z parametrami z hopfield_config.py."""

import hopfield_config as cfg
from hopfield_functions import (
    HopfieldNetwork,
    add_noise,
    compare_rules_on_noisy_samples,
    create_learning_rule,
    evaluate_clean_recall,
    load_hopfield_patterns,
    plot_experiments_comparison,
    plot_noise_preview,
    plot_rules_reconstruction,
    run_hopfield_experiments,
)
import numpy as np


def main():
  # 1. Wczytanie wzorców 8x8 w kodowaniu bipolarnym (-1, +1)
  print("=== 1. WCZYTANIE WZORCÓW CYFR 8x8 ===")
  all_patterns, all_labels = load_hopfield_patterns(
      source=cfg.DATA_SOURCE,
      samples_per_digit=cfg.SAMPLES_PER_DIGIT,
  )
  print(
      f"Źródło: {cfg.DATA_SOURCE} | Wczytano {all_patterns.shape[0]} wzorców "
      f"po {all_patterns.shape[1]} neuronów."
  )

  # bierzemy tylko wybrane cyfry z configu (np. 0, 1, 2), żeby na start nie przekroczyć pojemności sieci
  mask = np.isin(all_labels, cfg.DIGITS_TO_LEARN)
  base_patterns = all_patterns[mask]
  base_labels = all_labels[mask]

  # 2. Podgląd jak wygląda przykładowa cyfra przy 10%, 20% i 30% szumu
  if cfg.SHOW_PLOTS:
    preview_idx = np.where(all_labels == cfg.SAMPLE_DIGIT_NOISE_PREVIEW)[0][0]
    plot_noise_preview(
        all_patterns[preview_idx],
        digit_label=cfg.SAMPLE_DIGIT_NOISE_PREVIEW,
        noise_levels=cfg.NOISE_LEVELS,
        shape=cfg.IMAGE_SHAPE,
        seed=cfg.RANDOM_SEED,
    )

  # 3. Uczenie głównej sieci regułą ustawioną w hopfield_config.py i sprawdzenie wymagań z Lab 3
  print(
      f"\n=== 2. UCZENIE GŁÓWNEJ SIECI (reguła={cfg.LEARNING_RULE}, "
      f"tryb={cfg.RECALL_MODE}, max_epok={cfg.MAX_EPOCHS}) ==="
  )
  main_rule = create_learning_rule(
      cfg.LEARNING_RULE, hebb_normalize=cfg.HEBB_NORMALIZE
  )
  main_net = HopfieldNetwork(
      n_neurons=cfg.N_NEURONS, learning_rule=main_rule
  )
  main_net.train(base_patterns)

  # sprawdzamy czy wagi są symetryczne i czy na przekątnej są zera
  is_sym, diag_zero = main_net.check_weights()
  print(f"Symetria macierzy wag (W == W^T): {is_sym}")
  print(f"Zera na przekątnej (w_ii == 0):    {diag_zero}")

  # najpierw test na czystych wzorcach (sieć nie powinna ich zepsuć)
  print("\nOdtwarzanie niezaszumionych wzorców:")
  clean_df = evaluate_clean_recall(
      main_net,
      base_patterns,
      base_labels,
      max_epochs=cfg.MAX_EPOCHS,
      mode=cfg.RECALL_MODE,
      seed=cfg.RANDOM_SEED,
  )
  print(clean_df.to_string(index=False))

  # pokazujemy w konsoli jak spada energia w kolejnych epokach przy odtwarzaniu zaszumionego wzorca
  print("\nPrzebieg odtwarzania zaszumionego wzorca (szum 20%):")
  rng = np.random.default_rng(cfg.RANDOM_SEED)
  noisy_demo = add_noise(base_patterns[0], 0.20, rng=rng)
  recalled_demo, _, _ = main_net.recall(
      noisy_demo,
      max_epochs=cfg.MAX_EPOCHS,
      mode=cfg.RECALL_MODE,
      seed=cfg.RANDOM_SEED,
      log_every=cfg.LOG_EVERY_N_EPOCHS,
      verbose=True,
  )
  print(
      f"Czy przywrócono cyfrę {base_labels[0]}? "
      f"{np.array_equal(base_patterns[0], recalled_demo)}"
  )

  # 4. Porównanie wszystkich 3 reguł na tych samych zaszumionych obrazkach (zadanie z Lab 4)
  print("\n=== 3. PORÓWNANIE REGUŁ NA ZASZUMIONYCH OBRAZACH (LAB 4) ===")
  comp_df, trained_nets, _ = compare_rules_on_noisy_samples(
      patterns=base_patterns,
      digit_labels=base_labels,
      rules_list=cfg.EXPERIMENT_RULES,
      noise_levels=cfg.NOISE_LEVELS,
      hebb_normalize=cfg.HEBB_NORMALIZE,
      max_epochs=cfg.MAX_EPOCHS,
      mode=cfg.RECALL_MODE,
      seed=cfg.RANDOM_SEED,
  )
  summary = (
      comp_df.groupby(["regula", "szum"], as_index=False)
      .agg(
          symetria=("symetria", "all"),
          zera_diag=("zera_diag", "all"),
          sr_dokladnosc=("dokladnosc_pikseli", "mean"),
          idealne=("idealne_odtworzenie", "mean"),
      )
      .round(4)
  )
  print(summary.to_string(index=False))

  if cfg.SHOW_PLOTS:
    plot_rules_reconstruction(
        patterns=base_patterns,
        digit_labels=base_labels,
        trained_nets=trained_nets,
        noise_level=0.20,
        shape=cfg.IMAGE_SHAPE,
        max_epochs=cfg.MAX_EPOCHS,
        mode=cfg.RECALL_MODE,
        seed=cfg.RANDOM_SEED,
    )

  # 5. Eksperymenty: sprawdzamy jak Hebb, Pseudoinwersja i Storkey radzą sobie przy 3, 6 i 10 wzorcach
  print("\n=== 4. EKSPERYMENTY PORÓWNAWCZE (POJEMNOŚĆ I SZUM) ===")
  exp_df = run_hopfield_experiments(
      all_patterns=all_patterns,
      rules_list=cfg.EXPERIMENT_RULES,
      pattern_counts=cfg.EXPERIMENT_PATTERN_COUNTS,
      noise_levels=cfg.EXPERIMENT_NOISE_LEVELS,
      trials=cfg.EXPERIMENT_TRIALS,
      hebb_normalize=cfg.HEBB_NORMALIZE,
      max_epochs=cfg.MAX_EPOCHS,
      mode=cfg.RECALL_MODE,
      seed=cfg.RANDOM_SEED,
  )
  agg_exp = (
      exp_df.groupby(["liczba_wzorcow", "regula"], as_index=False)
      .agg(
          sr_dokladnosc=("sr_dokladnosc", "mean"),
          odsetek_idealnych=("odsetek_idealnych", "mean"),
          sr_epok=("sr_epok", "mean"),
      )
      .round(4)
  )
  print(agg_exp.to_string(index=False))

  if cfg.SHOW_PLOTS:
    plot_experiments_comparison(exp_df)


if __name__ == "__main__":
  main()
