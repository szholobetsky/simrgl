# exp21 — measured (check.py)

| model | lang | var | form err | sections /5 | name | dates /3 | kept /20 | new numbers | copied | cyr | pages | s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma3:1b | en | S | 15 | 5 | ✗ | 0 | 20 | — | — | 0.0 | 1 | 28 |
| gemma3:1b | en | W | 4 | 5 | ✓ | 0 | 18 | — | — | 0.0 | 1 | 24 |
| gemma3:1b | uk | S | 11 | 5 | ✗ | 0 | 20 | 2 | — | 0.94 | 3 | 82 |
| gemma3:1b | uk | W | 0 | 3 | ✓ | 2 | 18 | — | Посада 1 | 0.89 | 1 | 19 |
| lfm2.5-1.2b-instruct:latest | en | S | 14 | 5 | ✗ | 0 | 20 | — | — | 0.0 | 1 | 29 |
| lfm2.5-1.2b-instruct:latest | en | W | 22 | 0 | ✓ | 0 | 18 | — | — | 0.0 | 1 | 15 |
| lfm2.5-1.2b-instruct:latest | uk | S | 5 | 5 | ✗ | 0 | 16 | 10 2 3 4 5 6 7 8 9 | Мова 1 | 0.96 | 1 | 148 |
| lfm2.5-1.2b-instruct:latest | uk | W | 3 | 0 | ✗ | 0 | 2 | — | — | 0.98 | 1 | 14 |
| qwen3:1.7b | en | S | 2 | 5 | ✓ | 3 | 19 | — | Degree 1 | 0.0 | 1 | 49 |
| qwen3:1.7b | en | W | 0 | 4 | ✓ | 3 | 19 | 13 18 | — | 0.0 | 1 | 27 |
| qwen3:1.7b | uk | S | 10 | 5 | ✓ | 4 | 20 | 2 2023 3 4 | Навчальний заклад 1, Посада 1, Посада 2, Посада 3, Посада 4, РРРР, Спеціальність 1 | 0.89 | 2 | 130 |
| qwen3:1.7b | uk | W | 0 | 3 | ✓ | 3 | 14 | 2 2024 3 | Організація 1, Організація 2, Організація 3, Посада 1, Посада 2, Посада 3 | 0.97 | 2 | 124 |
| qwen3.5:2b | en | S | 4 | 5 | ✗ | 3 | 20 | — | — | 0.0 | 1 | 82 |
| qwen3.5:2b | en | W | 0 | 4 | ✓ | 3 | 18 | — | — | 0.0 | 1 | 41 |
| qwen3.5:2b | uk | S | 7 | 5 | ✓ | 0 | 17 | 2023 | — | 0.88 | 1 | 146 |
| qwen3.5:2b | uk | W | 0 | 5 | ✓ | 3 | 20 | — | — | 0.92 | 1 | 106 |
| granite4.1:3b | uk | W | 2 | 4 | ✗ | 3 | 15 | — | — | 0.91 | 1 | 142 |
| gold (by hand) | uk | - | 0 | 5 | ✓ | 3 | 20 | — | — | 0.85 | 1 | 0 |

## Error lines (first 6 per run)

- **gemma3:1b en S**: `Oksana Lytvynenko` ⏎ `Zhytomyr · 067 314 25 80 · oksana.lytvynenko@ukr.net` ⏎ `Oksana Lytvynenko` ⏎ `Agro company “Polissia-Agro”` ⏎ `Agronomist-Analyst` ⏎ `Collected field data, made reports in LibreOffice Calc and a bit of Py`
- **gemma3:1b en W**: `“Polissia-Agro” | Zhytomyr · 2022 – Present` ⏎ `Lyceum No. 25 | Zhytomyr · 2012 – 2020` ⏎ `Biology | 2012 – 2020` ⏎ `– Data Analysis Course on Prometheus`
- **gemma3:1b uk S**: `Оксана Литвиненко` ⏎ `Житомірськ · 067-314-25-80, oksana.lytvynenko@ukr.net` ⏎ `Житомирський державний університет, біологія, 2021, аналіз даних, агро` ⏎ `Вчителька біології в ліцеї №25 (2012-2020) – вела гурток юних екологів` ⏎ `Мене звати Оксана Литвиненко, живу в Житомирі. тел 067 314 25 80, пошт` ⏎ `Закінчила Житомирський державний університет, біологія. Потім ще курси`
- **lfm2.5-1.2b-instruct:latest en S**: `Oksana Lytvynenko` ⏎ `Zhytomyr · 067 314 25 80 · oksana.lytvynenko@ukr.net` ⏎ `Biology graduate, teacher, data analysis student, lab assistant, agron` ⏎ `Oksana Lytvynenko – Biology graduate from Zhytomyr State University; c` ⏎ `From 2012 to 2020, biology teacher at Lyceum No. 25; led a young ecolo` ⏎ `2020 to 2022, lab assistant at regional laboratory centre; performed w`
- **lfm2.5-1.2b-instruct:latest en W**: `### Profile` ⏎ `Sentiment: Professional and detail-oriented individual seeking a data ` ⏎ `### Work experience` ⏎ `- **Biology Teacher** – Lyceum No. 25 | 2012–2020` ⏎ `- Delivered biology instruction; mentored students in ecological studi` ⏎ `- Led a young ecologists club; students achieved regional olympiad pri`
- **lfm2.5-1.2b-instruct:latest uk S**: `Мене звати Оксана Литвиненко, живу в Житомирі. Тел 067 314 25 80, пошт` ⏎ `Працювала вчителькою біoemодії в ліцеї №25 з 2012 по 2020, вела гурток` ⏎ `Я знаю українську мову, англійську на рівні B1, польшу трохи.` ⏎ `Досвід роботи – аналізи з даних у агросекторі. Я зробил аналіз лаборат` ⏎ `Оксана Литвиненко — Житомирська доктор, біологія, з опытом в лаборатор`
- **lfm2.5-1.2b-instruct:latest uk W**: `Ось краткий резюме з основних фактов про Оксану Литвиненко:` ⏎ `Оксана — українська учістка, що зробила значимую роботу у Житомирі. Ув` ⏎ `Спрашиваю — чи хочу знать, що ей потрачала на інші роботу?`
- **qwen3:1.7b en S**: `Degree 1, Zhytomyr State University | 2021` ⏎ `Data analysis course`
- **qwen3:1.7b uk S**: `Оксана Литвиненко, Житомир, 067 314 25 80, oksana.lytvynenko@ukr.net` ⏎ `Закінчила Житомирський державний університет, біологія` ⏎ `Аналіз даних на Prometheus у 2021` ⏎ `Вчителька біології в ліцеї №25 з 2012 по 2020, гурток юних екологів` ⏎ `Лаборантка в обласному лабораторному центрі, аналізи води, журнали в е` ⏎ `Агроном-аналітик в агрофірмі "Полісся-Агро", 2022–2023`
- **qwen3.5:2b en S**: `Oksana Lytvynenko Zhytomyr · 067 314 25 80 oksana.lytvynenko@ukr.net` ⏎ `Graduated from Zhytomyr State University, biology. Later a data analys` ⏎ `Zhytomyr State University | biology` ⏎ `Prometheus data analysis course | 2021`
- **qwen3.5:2b uk S**: `Оксана Литвиненко | Житомир 2022 – 2023` ⏎ `Оксана Литвиненко | Житомир 2020 – 2022` ⏎ `Оксана Литвиненко | Житомир 2012 – 2020` ⏎ `Житомирський державний університет | біологія` ⏎ `Помічник вчительки біології в ліцеї №25 | 2012–2020` ⏎ `Лаборантка в обласному лабораторному центрі | 2020–2022`
- **granite4.1:3b uk W**: `- Оператор підприємства з аналізу даних у агрофирмі "Полісся-Агро".` ⏎ `- Знайомий з методиками водної екології та аналізу даних.`
