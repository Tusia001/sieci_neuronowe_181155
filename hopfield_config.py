"""Parametry dla sieci Hopfielda"""

# ustawienia sieci i danych
N_NEURONS = 64          # 64 neurony bo obrazy cyfr mają 8x8 pikseli
IMAGE_SHAPE = (8, 8)    # kształt do rysowania z powrotem na wykresie
RANDOM_SEED = 42        # stały seed żeby za każdym razem wychodził ten sam szum przy porównaniach

# skąd bierzemy wzorce: "digits_raw" (ręczne 8x8 z Lab 3) albo "load_digits" (gotowy zbiór ze sklearn z Lab 4)
DATA_SOURCE = "digits_raw"
DIGITS_TO_LEARN = [0, 1, 2]  # na start 3 cyfry, bo klasyczny Hebb dla 64 neuronów pamięta sensownie do ok. 0.14*64 ~= 9 wzorców
SAMPLES_PER_DIGIT = 1        # dla load_digits: 1 daje 10 wzorców, a 3 daje 30 wzorców

# główne parametry uczenia i odtwarzania
LEARNING_RULE = "hebb"       # którą regułę odpalić jako główną: "hebb", "pseudoinverse" albo "storkey"
HEBB_NORMALIZE = True        # dzielenie przez N w Hebbie żeby wagi nie rosły za bardzo
RECALL_MODE = "async"        # "async" (po jednym neuronie, jak w Lab 3) albo "sync" (wszystkie naraz)
MAX_EPOCHS = 20              # maks. liczba epok odtwarzania, jak sieć się ustabilizuje wcześniej to przerywa
LOG_EVERY_N_EPOCHS = 5       # co ile epok wypisać energię sieci w konsoli

# poziomy zaszumienia dla testów wizualnych
NOISE_LEVELS = [0.10, 0.20, 0.30]
SAMPLE_DIGIT_NOISE_PREVIEW = 0  # na tej cyfrze pokazujemy jak wygląda szum na starcie

# parametry eksperymentów porównawczych
EXPERIMENT_RULES = ["hebb", "pseudoinverse", "storkey"]
EXPERIMENT_PATTERN_COUNTS = [3, 6, 10]  # sprawdzamy jak rośnie liczba błędów przy 3, 6 i 10 wzorcach
EXPERIMENT_NOISE_LEVELS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
EXPERIMENT_TRIALS = 20                  # ile razy powtarzamy losowanie szumu żeby uśrednić wynik

# wykresy (można dać False jak chcemy same tabelki w konsoli)
SHOW_PLOTS = True
