import numpy as np
from sklearn.tree import DecisionTreeClassifier
import hickle as hkl
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt 

def normalize_data(x):
    """
    Normalizuje dane wejściowe do zakresu [-1, 1] względem każdej cechy.

    Parameters:
    x (numpy array): Dane wejściowe, gdzie każdy wiersz odpowiada próbce, a każda kolumna cechom.

    Returns:
    x_norm (numpy array): Znormalizowane dane wejściowe.
    """
    x_min = x.min(axis=1)  # Minimalne wartości dla każdej próbki
    x_max = x.max(axis=1)  # Maksymalne wartości dla każdej próbki
    x_norm_max = 1  # Górny zakres normalizacji
    x_norm_min = -1  # Dolny zakres normalizacji
    x_norm = np.zeros(x.shape)

    # Normalizacja każdej próbki
    for i in range(x.shape[0]):
        x_norm[i, :] = (x_norm_max - x_norm_min) / (x_max[i] - x_min[i]) * (x[i, :] - x_min[i]) + x_norm_min

    return x_norm

def sort_data(x_norm, y_t):
    """
    Sortuje dane wejściowe względem etykiet klas.

    Parameters:
    x_norm (numpy array): Znormalizowane dane wejściowe, gdzie każdy wiersz odpowiada próbce, a każda kolumna cechom.
    y_t (numpy array): Etykiety klas.

    Returns:
    x_n_s (numpy array): Posortowane dane wejściowe względem etykiet klas.
    y_t_s (numpy array): Posortowane etykiety klas.
    """
    y_t_s_ind = np.argsort(y_t)  # Indeksy sortujące etykiety klas
    x_n_s = np.zeros(x_norm.shape)
    y_t_s = np.zeros(y_t.shape)

    # Sortowanie danych względem etykiety klasy
    for i in range(x_norm.shape[1]):
        y_t_s[0, i] = y_t[0, y_t_s_ind[0, i]]
        x_n_s[:, i] = x_norm[:, y_t_s_ind[0, i]]
        
    # Wykres posortowanych etykiet klas
    plt.figure(figsize=(10, 6))
    plt.plot(y_t_s[0])
    plt.xlabel('Indeks próbki')
    plt.ylabel('Etykieta klasy')
    plt.title('Posortowane etykiety klas')
    plt.savefig('sorted_class_labels.png')  # Zapisanie wykresu do pliku
    plt.show()
    
    hkl.dump([x_norm, y_t, x_norm, x_n_s, y_t_s], 'zoo.hkl')  # Zapis danych za pomocą hickle

    return x_n_s, y_t_s

def load_data(filename):
    """
    Wczytuje dane z pliku tekstowego, normalizuje je i sortuje względem etykiet klas.

    Parameters:
    filename (str): Nazwa pliku z danymi.

    Returns:
    x (numpy array): Dane wejściowe.
    y_t (numpy array): Etykiety klas.
    x_norm (numpy array): Znormalizowane dane wejściowe.
    x_n_s (numpy array): Posortowane dane wejściowe względem etykiet klas.
    y_t_s (numpy array): Posortowane etykiety klas.
    """
    data = np.loadtxt(filename, delimiter=',', dtype=str)  # Wczytanie danych z pliku tekstowego
    x = data[:, 1:-1].astype(float).T  # Wyciągnięcie cech, transpozycja do odpowiedniego formatu
    y_t = data[:, -1].astype(float)
    y_t = y_t.reshape(1, y_t.shape[0])  # Wyciągnięcie etykiet klas, przekształcenie do odpowiedniego formatu
    x_norm = normalize_data(x)  # Normalizacja danych
    x_n_s, y_t_s = sort_data(x_norm, y_t)  # Sortowanie danych względem etykiet klas
    hkl.dump([x, y_t, x_norm, x_n_s, y_t_s], 'zoo.hkl')  # Zapis danych za pomocą hickle
    return x, y_t, x_norm, x_n_s, y_t_s

def evaluate_model(parameter_sets, param_names, data, target, skfold, model_class, **kwargs):
    """
    Ewaluuje model klasyfikatora na różnych kombinacjach parametrów za pomocą walidacji krzyżowej.

    Parameters:
    parameter_sets (dict): Słownik zawierający różne wartości parametrów do przetestowania.
    param_names (list): Lista zawierająca nazwy parametrów do testowania.
    data (numpy array): Dane wejściowe.
    target (numpy array): Etykiety klas.
    skfold (StratifiedKFold): Obiekt do walidacji krzyżowej.
    model_class (class): Klasa modelu klasyfikatora.
    **kwargs: Dodatkowe argumenty do przekazania do modelu.

    Returns:
    results (numpy array): Macierz wyników dla różnych kombinacji parametrów.
    """
    results = np.zeros([len(parameter_sets[param_names[0]]), len(parameter_sets[param_names[1]])])

    # Przechodzenie przez wszystkie kombinacje parametrów
    for i, val1 in enumerate(parameter_sets[param_names[0]]):
        for j, val2 in enumerate(parameter_sets[param_names[1]]):
            pk_vec = np.zeros(CVN)  # Wektor dla precyzji klasyfikacji
            for k, (train, test) in enumerate(skfold.split(data, target), start=0):
                x_train, x_test = data[train], data[test]  # Podział danych na zbiór treningowy i testowy
                y_train, y_test = target[train], target[test]
                model = model_class(random_state=0, **{param_names[0]: val1, param_names[1]: val2}, **kwargs)  # Inicjacja modelu z wybranymi parametrami
                model.fit(x_train, y_train)  # Trenowanie modelu
                result = model.predict(x_test)  # Predykcja na danych testowych
                n_test_samples = test.size
                pk_vec[k] = np.sum(result == y_test) / n_test_samples  # Obliczenie precyzji klasyfikacji
            results[i, j] = np.mean(pk_vec)  # Średnia precyzja klasyfikacji dla wszystkich podziałów
            print(f"{param_names[0]}: {val1} | {param_names[1]}: {val2} | PK: {results[i, j]}")  # Wyświetlenie wyników

    return results

def plot_results(results, param_names, param_values, filename):
    """
    Generuje wykres 3D przedstawiający wyniki ewaluacji modelu dla różnych kombinacji parametrów.

    Parameters:
    results (numpy array): Macierz wyników ewaluacji modelu.
    param_names (list): Lista zawierająca nazwy parametrów.
    param_values (dict): Słownik zawierający wartości parametrów.
    filename (str): Nazwa pliku do zapisu wygenerowanego wykresu.

    Returns:
    None
    """
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(np.arange(len(param_values[param_names[0]])), np.arange(len(param_values[param_names[1]])))
    surf = ax.plot_surface(X, Y, results.T, cmap='viridis')  # Tworzenie powierzchni 3D
    ax.set_xlabel(param_names[0])
    ax.set_xticks(np.arange(len(param_values[param_names[0]])))
    
    # Specjalne traktowanie wartości None tylko dla parametru max_features
    if param_names[0] == 'max_features':
        xticklabels = [str(val) if val is not None else 'None' for val in param_values[param_names[0]]]
    else:
        xticklabels = param_values[param_names[0]]
    ax.set_xticklabels(xticklabels)
    
    ax.set_ylabel(param_names[1])
    ax.set_yticks(np.arange(len(param_values[param_names[1]])))
    
    # Specjalne traktowanie wartości None tylko dla parametru max_features
    if param_names[1] == 'max_features':
        yticklabels = [str(val) if val is not None else 'None' for val in param_values[param_names[1]]]
    else:
        yticklabels = param_values[param_names[1]]
    ax.set_yticklabels(yticklabels)
    
    ax.set_zlabel('PK')
    ax.view_init(30, 200)  # Ustawienie widoku 3D
    plt.savefig(filename, bbox_inches='tight')  # Zapisanie wykresu do pliku
    plt.show()

# Wczytanie i przygotowanie danych
x, y_t, x_norm, x_n_s, y_t_s = load_data('zoo.data')  # Wczytanie i przygotowanie danych
y_t -= 1  # Zmniejszenie etykiet klas o 1 (indeksowanie od 0)
x = x.T  # Transpozycja danych wejściowych
y_t = np.squeeze(y_t)  # Usunięcie zbędnych wymiarów z etykiet klas

# Wyświetlenie dystrybucji klas
unique, counts = np.unique(y_t, return_counts=True)  # Obliczenie unikalnych klas i ich liczebności
class_distribution = dict(zip(unique, counts))  # Utworzenie słownika dystrybucji klas
print(f"Dystrybucja klas: {class_distribution}")  # Wyświetlenie dystrybucji klas

# Sprawdzenie minimalnej liczebności klasy
min_class_size = min(class_distribution.values())  # Znalezienie najmniejszej liczebności klasy
CVN = 3  # Liczba podziałów dla walidacji krzyżowej

# Parametry dla DecisionTreeClassifier
parameter_sets = {
    'criterion': ["gini", "entropy", "log_loss"],
    'max_depth': np.array(range(2, 11, 2)),
    'splitter': ["best", "random"],
    'min_samples_split': np.linspace(2, 50, 11, dtype=int),
    'min_samples_leaf': np.linspace(1, 45, 10, dtype=int),
    'min_weight_fraction_leaf': np.linspace(0.0, 0.5, 5, endpoint=True),
    'max_features': [None, "auto", "sqrt", "log2"],
    'max_leaf_nodes': np.array(range(2, 20, 2)),
    'ccp_alpha': np.linspace(0.0, 0.5, 5, endpoint=True),
    'min_impurity_decrease': np.linspace(0.0, 0.5, 5, endpoint=True)
}

# Walidacja krzyżowa
skfold = StratifiedKFold(n_splits=CVN)

# Ewaluacja i generowanie wyników dla różnych kombinacji parametrów
param_combinations = [
    (['criterion', 'max_depth'], {}),
    (['splitter', 'min_samples_split'], {}),
    (['min_samples_leaf', 'min_weight_fraction_leaf'], {}),
    (['max_features', 'max_leaf_nodes'], {}),
    (['ccp_alpha', 'min_impurity_decrease'], {})
]

for param_names, kwargs in param_combinations:
    results = evaluate_model(parameter_sets, param_names, x, y_t, skfold, DecisionTreeClassifier, **kwargs)  # Ewaluacja modelu
    plot_results(results, param_names, parameter_sets, f"Fig_dtree_CV_experiment_{param_names[0]}_{param_names[1]}.png")  # Generowanie wykresu
