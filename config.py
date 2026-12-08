"""Parametry konfiguracyjne dla sieci samoorganizującej SOM (Lab 1 i Lab 2)."""

#ustawienia sieci i danych
N_NEURONS = 3        # 3 neurony, bo w zbiorze Iris mamy 3 gatunki kwiatów
RANDOM_SEED = 42     # ustawiam seed, żeby za każdym razem losowało te same wagi (łatwiej porównać wyniki)

# ustawienia głównego uczenia (Lab 2) 
EPOCHS = 50               # liczba epok na start zgodnie z instrukcją
INITIAL_LR = 0.5          # początkowy współczynnik uczenia (alpha_0)
LR_DECAY_TYPE = "linear"  # jak zmniejszamy alpha: "linear", "exponential" albo "inverse"
LR_DECAY_RATE = 2.0       # tempo spadku dla wersji wykładniczej
LR_INV_FACTOR = 3.0       # współczynnik przytłumienia dla wersji odwrotnej (1 / (1 + factor * t/T))
LOG_EVERY_N_EPOCHS = 10   # co ile epok wypisywać aktualne alpha(t) w konsoli

# prametry eksperymentów (Lab 2, zadanie 5)
EXPERIMENT_EPOCHS = [20, 50, 100]
EXPERIMENT_LRS = [0.2, 0.5, 0.8]
EXPERIMENT_DECAYS = ["linear", "exponential", "inverse"]

# Wykresy 
SHOW_PLOTS = True
PLOT_FEAT_X = 2  # indeks 2 to długość płatka (petal length) dobrze rozdziela klasy
PLOT_FEAT_Y = 3  # indeks 3 to szerokość płatka (petal width)
