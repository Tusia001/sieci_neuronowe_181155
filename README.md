# Sieci neuronowe — Laboratoria

Repozytorium zawiera rozwiązania zadań laboratoryjnych z przedmiotu **Sieci neuronowe**, zrealizowane w języku Python z wykorzystaniem bibliotek `numpy`, `pandas`, `matplotlib` oraz `scikit-learn` (bez gotowych implementacji samych algorytmów sieci).

---

## Spis laboratoriów

| Lab | Temat | Plik |
| :---: | :--- | :--- |
| **Lab 1** | Podstawy sieci samoorganizującej SOM (Iris, normalizacja min-max, BMU) | [`lab01/SOM.ipynb`](lab01/SOM.ipynb) |
| **Lab 2** | Rozbudowa SOM: wygaszanie $\alpha(t)$, macierz rozkładu klas, eksperymenty | [`lab02/SOM_2.ipynb`](lab02/SOM_2.ipynb) |
| **Lab 1–2** | Modułowa wersja SOM (parametry / funkcje / główne wywołanie) | [`som_main.py`](som_main.py) |
| **Lab 3** | Sieć Hopfielda na binarnych wzorcach 8×8 i odtwarzanie zaszumionych obrazów | [`lab03/lab03 (1).ipynb`](lab03/lab03%20(1).ipynb) |
| **Lab 4** | Porównanie reguł uczenia Hopfielda (Hebb, pseudoinwersja, Storkey) na `load_digits()` | [`Lab_04.ipynb`](Lab_04.ipynb) |
| **Lab 5** | Sieć wielowarstwowa MLP (4–5–3), propagacja wsteczna, gradient checking i XOR | [`lab05.py`](lab05.py) |

---

## Struktura projektu

```text
sieci_neuronowe_181155/
├── config.py                  # Parametry dla SOM (epoki, alpha_0, funkcja spadku, seed)
├── som_functions.py           # Logika SOM: normalizacja, BMU, harmonogramy alpha(t), wykresy
├── som_main.py                # Główny skrypt uruchamiający SOM (Lab 1 + Lab 2)
├── lab05.py                   # Samodzielna implementacja MLP + backpropagation
├── lab01/SOM.ipynb            # Notatnik z Lab 1
├── lab02/SOM_2.ipynb          # Notatnik z Lab 2
├── lab03/lab03 (1).ipynb      # Notatnik z Lab 3
├── Lab_04.ipynb               # Notatnik z Lab 4
├── docs/
│   ├── sprawozdanie_som.md    # Sprawozdanie z SOM w Markdown
│   ├── sprawozdanie_som.docx  # Sprawozdanie z SOM w formacie Word (.docx)
│   └── img/                   # Wykresy do sprawozdania
├── pyproject.toml             # Zależności projektu (uv / Python >= 3.14)

```

---

## Jak działa modułowa wersja SOM (Lab 1–2)

Kod z laboratoriów 1 i 2 został rozdzielony na trzy warstwy, żeby zmiana parametrów (np. liczby epok czy funkcji wygaszania) wymagała edycji tylko w jednym miejscu:

```mermaid
flowchart LR
    A["config.py (parametry)"] --> C["som_main.py (przebieg programu)"]
    B["som_functions.py (funkcje i klasy alpha(t))"] --> C
    C --> D["Wyniki: wagi, macierz N1-N3, wykresy"]
```

- **Zmiana parametrów:** w [`config.py`](config.py) możesz szybko przestawić `EPOCHS`, `INITIAL_LR`, `LR_DECAY_TYPE` (`"linear"`, `"exponential"`, `"inverse"`) lub wyłączyć wykresy (`SHOW_PLOTS = False`).
- **Harmonogramy uczenia:** klasa bazowa `LearningRateSchedule` oraz klasy pochodne `LinearDecay`, `ExponentialDecay` i `InverseDecay` w [`som_functions.py`](som_functions.py).

---

## Wymagania i uruchomienie

Projekt wymaga **Pythona >= 3.14** oraz pakietów zdefiniowanych w [`pyproject.toml`](pyproject.toml):
`numpy`, `pandas`, `matplotlib`, `scikit-learn`.

### 1. Instalacja zależności (uv)

```powershell
uv sync
```

### 2. Uruchomienie skryptów

**SOM (Lab 1 i Lab 2):**
```powershell
.venv\Scripts\python.exe som_main.py
```

**MLP i propagacja wsteczna (Lab 5):**
```powershell
.venv\Scripts\python.exe lab05.py
```

---

## Sprawozdanie z SOM

Gotowe sprawozdanie z ćwiczeń **Lab 1 i Lab 2** (tabele wyników, porównanie funkcji $\alpha(t)$, macierze przypisań oraz wykresy) znajduje się w katalogu `sprawozdania/`:
- [`sprawozdania/sprawozdanie_som.pdf`](sprawozdania/sprawozdanie_som.pdf) — wersja PDF