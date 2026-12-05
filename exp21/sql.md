# exp21 — Q: SQL over SQLite (same 10 questions as sheets.md)

| model | right | lenient | ran (first try) | ran (after one retry) | s |
|---|---|---|---|---|---|
| qwen3_1_7b U | 5/10 | 5/10 | 8/10 | 8/10 | 59 |
| qwen3_1_7b L | 6/10 | 7/10 | 10/10 | 10/10 | 43 |
| qwen3_5_2b U | 4/10 | 5/10 | 10/10 | 10/10 | 133 |
| qwen3_5_2b L | 3/10 | 4/10 | 10/10 | 10/10 | 116 |

## Queries

- qwen3_1_7b U ✓ Додай колонку Сума — кількість, помножена на ціну.: `SELECT Дата, Регіон, Канал, Товар, Кількість, Ціна, Кількість * Ціна AS Сума FROM sales LIMIT 3`
- qwen3_1_7b U ✓ Який регіон продав найбільше товарів у штуках?: `SELECT Регіон, SUM(Кількість) AS TotalQuantity FROM sales GROUP BY Регіон ORDER BY TotalQuantity DESC LIMIT 1`
- qwen3_1_7b U ✓ Яка середня ціна кожного товару?: `SELECT Товар, AVG(Ціна) AS СередняЦіна FROM sales GROUP BY Товар`
- qwen3_1_7b U ✓ Скільки було продажів через інтернет?: `SELECT COUNT(*)  FROM sales  WHERE Канал = 'Інтернет'`
- qwen3_1_7b U ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT      strftime('%m', Дата) AS місяць,     Регіон,     Канал,     Товар,     Кількість,     Ціна,     Кількість * Ціна AS виручка FROM sales ORDER BY strft`
- qwen3_1_7b U ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT      Date,      Region,      Channel,      Product,      Quantity * Price AS Total,      ROW_NUMBER() OVER (ORDER BY Quantity * Price DESC) AS Rank FROM ` — OperationalError: no such column: Date
- qwen3_1_7b U ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT      Канал,      SUM(Кількість * Ціна) AS Виручка FROM sales GROUP BY Канал ORDER BY Виручка DESC`
- qwen3_1_7b U ✗ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT      Товар,      Region,      SUM(Кількість * Ціна) AS Виручка FROM sales WHERE Регіон = 'Захід' GROUP BY Товар, Region` — OperationalError: no such column: Region
- qwen3_1_7b U ✗ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(Кількість) AS Максимальна_Кількість FROM sales WHERE Регіон = ' Київ'`
- qwen3_1_7b U ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT      strftime('%m', Дата) AS Місяць,     Кількість FROM sales GROUP BY Місяць ORDER BY Місяць`
- qwen3_1_7b L ✓ Додай колонку Сума — кількість, помножена на ціну.: `SELECT      sale_date,      region,      channel,      product,      qty,      price,      qty * price AS Сума  FROM sales  LIMIT 3`
- qwen3_1_7b L ✓ Який регіон продав найбільше товарів у штуках?: `SELECT region, SUM(qty) AS total_qty FROM sales GROUP BY region ORDER BY total_qty DESC LIMIT 1`
- qwen3_1_7b L ✓ Яка середня ціна кожного товару?: `SELECT product, AVG(price) AS avg_price FROM sales GROUP BY product`
- qwen3_1_7b L ✗ Скільки було продажів через інтернет?: `SELECT SUM(qty) FROM sales WHERE channel = 'Інтернет'`
- qwen3_1_7b L ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT      strftime('%m', sale_date) AS month,     region,     channel,     product,     qty,     price,     qty * price AS revenue,     SUM(qty * price) OVER `
- qwen3_1_7b L ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT      sale_date,      region,      channel,      product,      qty,      price,      qty * price AS total_sales,     ROW_NUMBER() OVER (ORDER BY SUM(qty *`
- qwen3_1_7b L ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT      channel,      SUM(qty * price) AS total_revenue FROM sales GROUP BY channel ORDER BY total_revenue DESC`
- qwen3_1_7b L ≈ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT      product,      region,      SUM(qty * price) AS total_revenue FROM      sales WHERE      region = 'Захід' GROUP BY      product, region`
- qwen3_1_7b L ✓ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(qty) FROM sales WHERE region = 'Київ'`
- qwen3_1_7b L ✓ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT      strftime('%m', sale_date) AS month,     SUM(qty) AS total_qty FROM sales GROUP BY month ORDER BY month`
- qwen3_5_2b U ✗ Додай колонку Сума — кількість, помножена на ціну.: `SELECT Дата, Регіон, Канал, Товар, Кількість * Ціна AS Сума,         ROW_NUMBER() OVER (ORDER BY Дата) as rn FROM sales LIMIT 3`
- qwen3_5_2b U ✗ Який регіон продав найбільше товарів у штуках?: `SELECT Регіон, SUM(Кількість) AS Товар_Всього FROM sales GROUP BY Регіон ORDER BY Товар_Всього DESC`
- qwen3_5_2b U ✓ Яка середня ціна кожного товару?: `SELECT Товар, AVG(Ціна) AS Середня_Ціна FROM sales GROUP BY Товар`
- qwen3_5_2b U ✓ Скільки було продажів через інтернет?: `SELECT COUNT(*) FROM sales WHERE Канал = 'Інтернет'`
- qwen3_5_2b U ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT strftime('%Y-%m', Дата) AS Месяць, SUM(Кількість * Ціна) AS Виробництво FROM sales`
- qwen3_5_2b U ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT * FROM sales  WHERE Регіон = 'Захід' OR Регіон = 'Київ' OR Регіон = 'Південь' OR Регіон = 'Схід' ORDER BY (Кількість * Ціна) DESC LIMIT 3`
- qwen3_5_2b U ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT      Канал,     SUM(Кількість * Ціна) AS Виручка FROM sales GROUP BY Канал`
- qwen3_5_2b U ≈ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT      Регіон,     Товар,     SUM(Кількість * Ціна) AS Виручка FROM sales WHERE Регіон = 'Захід' GROUP BY Регіон, Товар`
- qwen3_5_2b U ✓ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(Кількість) FROM sales WHERE Регіон = 'Київ'`
- qwen3_5_2b U ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT strftime('%Y-%m', Дата) AS Месяць,         COUNT(*) AS Продажі,        AVG(Кількість) AS Середня_продажа FROM sales GROUP BY Месяць ORDER BY Месяць`
- qwen3_5_2b L ✗ Додай колонку Сума — кількість, помножена на ціну.: `SELECT sale_date, region, channel, product, qty * price AS Sum_Qty_Price,        ROW_NUMBER() OVER (ORDER BY sale_date) AS rn FROM sales LIMIT 3`
- qwen3_5_2b L ✗ Який регіон продав найбільше товарів у штуках?: `SELECT region, SUM(qty) AS total_qty FROM sales GROUP BY region ORDER BY total_qty DESC`
- qwen3_5_2b L ✓ Яка середня ціна кожного товару?: `SELECT product, AVG(price) AS avg_price FROM sales GROUP BY product`
- qwen3_5_2b L ✗ Скільки було продажів через інтернет?: `SELECT SUM(qty) AS total_sales FROM sales WHERE channel = 'Інтернет'`
- qwen3_5_2b L ✗ Яка виручка (кількість × ціна) по місяцях?: `SELECT strftime('%Y-%m', sale_date) AS month, SUM(qty * price) AS revenue FROM sales GROUP BY month`
- qwen3_5_2b L ✗ Три найбільші продажі за сумою (кількість × ціна).: `SELECT sale_date, region, channel, product, qty * price AS total_sales FROM sales ORDER BY total_sales DESC LIMIT 3`
- qwen3_5_2b L ✓ Покажи на діаграмі виручку (кількість × ціна) по к: `SELECT channel, SUM(qty * price) AS revenue  FROM sales  GROUP BY channel`
- qwen3_5_2b L ≈ Яка виручка (кількість × ціна) регіону Захід по ко: `SELECT region, product, SUM(qty * price) AS revenue FROM sales WHERE region = 'Захід' GROUP BY region, product`
- qwen3_5_2b L ✓ Яка найбільша кількість в одному продажу в Києві?: `SELECT MAX(qty) FROM sales WHERE region = 'Київ'`
- qwen3_5_2b L ✗ Покажи на лінійній діаграмі продажі в штуках по мі: `SELECT strftime('%Y-%m', sale_date) AS month, qty AS sales_qty  FROM sales  ORDER BY month`
