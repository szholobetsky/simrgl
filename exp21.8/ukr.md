# exp21.8 — словничок міток

| Мітка | Українською |
|---|---|
| M | magura, як вона була: simargl, gamayun, svitovyd, boyan; слова boyan додаються до запиту решти |
| F | BM25F за запитом, як його написала людина |
| M + F | magura, де BM25F — ще один голос |
| boyan → F | ланцюжок: запит + 20 слів boyan, тоді BM25F |
| boyan → keyword → F | ще й з іменами з коду, які за цими словами знайшов svitovyd |
| magura → F | BM25F шукає за запитом і словами з перших п'яти файлів magura |
| M + … → F | той самий ланцюжок як ще один голос у магурі |
| the chain in magura / BM25F alone | ланцюжок у складі magura / сам BM25F, без magura |
| title+description | опис від розробника: назва і перші 60 слів |
| newcomer / qwen2.5-coder:3b | переказ новачка (Claude) / малої моделі (sqlfluff) |
| general (qwen3.6) / general (ministral3b) | переказ загальними словами більшої / малої моделі (SonarQube, Flink) |
| developers' text / paraphrases | текст розробника / перекази чужими словами |
| tasks with a right file in the top 10 | у скількох задачах є хоч один потрібний файл у десятці |
| right files | скільки потрібних файлів у десятках |
| MRR | середнє від 1 / місце першого потрібного файлу |
| right files per task against M: better / worse, p | у скількох задачах файлів більше / менше, ніж у M; p — імовірність випадковості |
| the size of the changes | на скільки файлів змінилася кожна задача (сума за трьома текстами) |
| tasks with 1-3 right files / with 4 and more | задачі, де потрібних файлів 1–3 / чотири й більше |
| RRF, k = 60 | рівне голосування за місцями: 1 / (60 + місце) |
| check | пробний запуск на кількох старіших задачах, перевірка скрипта |
