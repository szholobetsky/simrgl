# exp21.4 — словничок міток

| Мітка | Українською |
|---|---|
| Indexing | побудова: карта або індекс із коду |
| svitovyd index: the map from the code | побудова карти svitovyd |
| BM25: read the same files + index, names split | BM25: прочитати ті самі файли й побудувати індекс, імена розбито на частини |
| Once per start | один раз при запуску; командний рядок платить це щоразу |
| load the map / read the map | читання готової карти (`search` / `find`) |
| split every name of the map into words | поділ усіх імен карти на слова |
| One query, median of 40 | один запит, медіана з 40 |
| title / title + 60 words | запит — назва задачі / назва і 60 слів опису |
| svitovyd search: keyword extraction only | лише перша половина `search`: від слів запиту до імен у коді |
| svitovyd search: whole | `search` цілком |
| svitovyd find: as shipped | `find`, яким він був тоді у svitovyd |
| with an inverted index (fast.py) | `find` з оберненим індексом: від слова одразу до файлів (дослідний код) |
| s / ms | секунди / мілісекунди |
