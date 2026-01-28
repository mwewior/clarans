    Projekt MED 25Z
    [data oddania 28.01.2026]

# Implementacja algorytmu CLARANS

Autor:

Mikołaj Wewiór
</br> 318407




## Instrukcja użytkowania:

### Pobranie repozytorium:
```bash
git clone https://gitlab-stud.elka.pw.edu.pl/mwewior/med.git
cd med
```


### Przygotowanie repozytorium do uruchomienia:

1. Zainstalowanie *UV* (nowoczesny menadżer paczek i projektów dla języka Python)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
```bash
pipx install uv
```

2. Uruchomienie skryptu przygotowawczego. Uruchomienie czyści dotychczasowe środowisko wirtualne, uzupełnia brakujące foldery, tworzy nowe środowisko wirtualne i instaluje wymagane biblioteki.
```bash
make setup
```

3. Akywacja i dezaktywacja środowiska

- aktywacja

```bash
source ./.venv/bin/activate
```

- dezaktywacja

```bash
deactivate
```

---

### Uruchomienie projektu:

WYniki projektu zostały zaprezentowane w notebookach w folderze `notebooks`.
Alternatywnie rozwiązanie można zastosować importując klasę `CLARANS` w swoim skrypcie.

```python
from clarans.clarans_ import CLARANS

clarans_model = CLARNAS()
clarans_model.fit(X)
labels = clarans_model.labels_
```
