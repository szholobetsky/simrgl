# exp21 — Q: SQL over SQLite (same 10 questions as sheets.md)

| model | right | lenient | ran (first try) | ran (after one retry) | s |
|---|---|---|---|---|---|
| gemma3_1b | 1/10 | 1/10 | 9/10 | 9/10 | 58 |
| qwen3_1_7b | 5/10 | 5/10 | 6/10 | 6/10 | 71 |
| qwen3_5_2b | 4/10 | 4/10 | 8/10 | 8/10 | 160 |

## Queries

- gemma3_1b ✗ Додай колонку Сума — кількість, помножена на ціну.: `SELECT * FROM sales ORDER BY Ціна DESC LIMIT 3`
- gemma3_1b ✗ Який регіон продав найбільше товарів у штуках?: `SELECT Канал, COUNT(*) FROM sales GROUP BY Канал ORDER BY COUNT(*) DESC LIMIT 1`
- gemma3_1b ✗ Яка середня ціна кожного товару?: `SELECT AVG(Ціна) FROM sales`
- gemma3_1b ✗ Скільки було продажів через інтернет?: `SELECT COUNT(Кількість) FROM sales`
- gemma3_1b ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT   SUM(Кількість * Ціна) AS Виручка FROM sales`
- gemma3_1b ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT   a.Кількість FROM sales AS a ORDER BY   a.Кількість DESC LIMIT 3`
- gemma3_1b ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT   Канал,   SUM(Кількість * Ціна) AS Виручка FROM sales GROUP BY   Канал ORDER BY   Виручка DESC`
- gemma3_1b ✗ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT "Регіон", "Канал", SUM("Кількість") * "Ціна" FROM sales GROUP BY "Регіон", "Канал"`
- gemma3_1b ✗ Яка найбільша кількість в одному продажу в Києві?: `SELECT K FROM sales WHERE Регіон = 'Київ' ORDER BY Кількість DESC LIMIT 1` — OperationalError: no such column: K
- gemma3_1b ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT   strftime('%Y-%m', Дата) AS Рік,   COUNT(*) AS Кількість FROM sales GROUP BY   Рік ORDER BY   Рік`
- qwen3_1_7b ✓ Додай колонку Сума — кількість, помножена на ціну.: `SELECT Дата, Регіон, Канал, Товар, Кількість, Ціна, Кількість * Ціна AS Сума FROM sales LIMIT 3`
- qwen3_1_7b ✓ Який регіон продав найбільше товарів у штуках?: `SELECT Регіон, SUM(Кількість) AS TotalQuantity FROM sales GROUP BY Регіон ORDER BY TotalQuantity DESC LIMIT 1`
- qwen3_1_7b ✓ Яка середня ціна кожного товару?: `SELECT Товар, AVG(Ціна) AS СередняЦіна FROM sales GROUP BY Товар`
- qwen3_1_7b ✗ Скільки було продажів через інтернет?: `SELECT SUM(Кількість) FROM sales WHERE Канал = 'Інтернет'`
- qwen3_1_7b ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT      DATE_FORMAT(Дата, '%Y-%m') AS Місяць,     Регіон,     Канал,     Товар,     Кількість * Ціна AS Виручка FROM      sales ORDER BY      DATE_FORMAT(Да` — OperationalError: no such function: DATE_FORMAT
- qwen3_1_7b ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT      Date, Region, Channel, Product, Quantity, Price,      Quantity * Price AS Total FROM sales ORDER BY Total DESC LIMIT 3` — OperationalError: no such column: Date
- qwen3_1_7b ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT      Канал,      SUM(Кількість * Ціна) AS Виручка FROM sales GROUP BY Канал ORDER BY Виручка DESC`
- qwen3_1_7b ✗ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT      Товар,      Region,      SUM(Кількість * Ціна) AS Виручка FROM      sales WHERE      Регіон = 'Захід' GROUP BY      Товар, Region` — OperationalError: no such column: Region
- qwen3_1_7b ✓ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(Кількість) FROM sales WHERE Дата BETWEEN '2026-01-05' AND '2026-06-28' AND Регіон = 'Київ'`
- qwen3_1_7b ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT      DATE_FORMAT(Дата, '%Y-%m') AS Місяць,     Кількість FROM sales ORDER BY Місяць` — OperationalError: no such function: DATE_FORMAT
- qwen3_5_2b ✗ Додай колонку Сума — кількість, помножена на ціну.: `SELECT      Дата,      Регіон,      Канал,      Товар,      Кількість * Ціна AS Сума,     ROW_NUMBER() OVER (ORDER BY Дата) AS Рядок FROM sales LIMIT 3`
- qwen3_5_2b ✗ Який регіон продав найбільше товарів у штуках?: `SELECT Регіон, SUM(Кількість) AS Товар_Всього FROM sales GROUP BY Регіон ORDER BY Товар_Всього DESC`
- qwen3_5_2b ✓ Яка середня ціна кожного товару?: `SELECT Товар, AVG(Ціна) AS Середня_Ціна FROM sales GROUP BY Товар`
- qwen3_5_2b ✓ Скільки було продажів через інтернет?: `SELECT COUNT(*) FROM sales WHERE Канал = 'Інтернет'`
- qwen3_5_2b ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT DATE(Data) AS Month, SUM(Кількість * Ціна) AS Revenue FROM sales GROUP BY DATE(Data)` — OperationalError: no such column: Data
- qwen3_5_2b ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT * FROM sales  WHERE Кількість > 0  ORDER BY (Кількість * Ціна) DESC  LIMIT 3`
- qwen3_5_2b ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT      Канал,     SUM(Кількість * Ціна) AS Виручка FROM sales GROUP BY Канал`
- qwen3_5_2b ✗ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT      Регіон,     Товар,     Кількість * Ціна AS Виручка FROM sales WHERE Регіон = 'Захід'`
- qwen3_5_2b ✓ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(Кількість) FROM sales WHERE Регіон = 'Київ'`
- qwen3_5_2b ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT      strftime('%Y-%m', Date) AS Month,     COUNT(*) AS SalesVolume FROM sales GROUP BY strftime('%Y-%m', Date) ORDER BY Month` — OperationalError: no such column: Date
