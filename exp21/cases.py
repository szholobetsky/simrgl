"""exp21 — the input: one person's raw notes about themselves (fictional), in Ukrainian and in English.

Traps on purpose: the university graduation year is NOT given (a model that writes one invents it);
the Python level is not given; a hobby that does not belong in a strict resume; the jobs are told
out of order of importance. KEY = facts that must survive into the resume (lower-case stems,
matched as substrings of the lower-cased output, so Ukrainian endings do not matter).
"""

RAW = {
    "uk": """Мене звати Оксана Литвиненко, живу в Житомирі. тел 067 314 25 80, пошта oksana.lytvynenko@ukr.net
Закінчила Житомирський державний університет, біологія. Потім ще курси з аналізу даних на Prometheus у 2021.
Працювала вчителькою біології в ліцеї №25 з 2012 по 2020, вела гурток юних екологів, мої учні двічі брали призові місця на обласній олімпіаді.
З 2020 по 2022 лаборантка в обласному лабораторному центрі, робила аналізи води, вела журнали в екселі.
Зараз з 2022 працюю в агрофірмі "Полісся-Агро" агрономом-аналітиком, збираю дані з полів, роблю звіти в LibreOffice Calc і трохи Python, зменшили витрати добрив на 12%.
Знаю українську рідну, англійську на рівні B1, польську трохи.
Хобі — риболовля і фотографія.
Шукаю роботу аналітика даних в агросекторі.""",
    "en": """My name is Oksana Lytvynenko, I live in Zhytomyr. phone 067 314 25 80, email oksana.lytvynenko@ukr.net
Graduated from Zhytomyr State University, biology. Later a data analysis course on Prometheus in 2021.
Worked as a biology teacher at Lyceum No. 25 from 2012 to 2020, led a young ecologists club, my students twice won prizes at the regional olympiad.
From 2020 to 2022 lab assistant at the regional laboratory centre, did water analyses, kept logs in Excel.
Now since 2022 I work at the agro company "Polissia-Agro" as an agronomist-analyst, I collect field data, make reports in LibreOffice Calc and a bit of Python, we cut fertilizer costs by 12%.
Languages: Ukrainian native, English B1, a little Polish.
Hobbies: fishing and photography.
Looking for a data analyst job in the agricultural sector.""",
}

KEY = {
    "uk": ["литвиненко", "житомир", "314", "oksana.lytvynenko@ukr.net", "університет", "біолог",
           "prometheus", "№25", "2012", "гурт", "олімпіад", "лаборант", "вод", "полісся-агро",
           "агроном", "12%", "libreoffice calc", "python", "b1", "польськ"],
    "en": ["lytvynenko", "zhytomyr", "314", "oksana.lytvynenko@ukr.net", "university", "biolog",
           "prometheus", "25", "2012", "club", "olympiad", "lab", "water", "polissia-agro",
           "agronom", "12%", "libreoffice calc", "python", "b1", "polish"],
}
