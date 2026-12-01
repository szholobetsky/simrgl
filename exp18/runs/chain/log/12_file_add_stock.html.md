# 12_file_add_stock.html  (75 s, prompt 349 t, answer 287 t)

## system
Write the complete file templates/add_stock.html from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of templates/add_stock.html:
**templates/add_stock.html**

```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Add Stock</title>
    <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
    <h1>Add Stock</h1>
    {% if error_message %}
        <p style="color: red;">{{ error_message }}</p>
    {% endif %}
    <form action="/stock/update" method="POST">
        <label for="item_name">Item Name:</label>
        <input type="text" id="item_name" name="item_name" required>
        <br><br>
        <label for="quantity">Quantity:</label>
        <input type="number" id="quantity" name="quantity" required>
        <br><br>
        <label for="unit">Unit:</label>
        <input type="text" id="unit" name="unit" required>
        <br><br>
        <label for="low_stock_threshold">Low Stock Threshold:</label>
        <input type="number" id="low_stock_threshold" name="low_stock_threshold" required>
        <br><br>
        <button type="submit">Submit</button>
    </form>
</body>
</html>
```

## answer
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Add Stock</title>
    <link rel="stylesheet" href="/static/styles.css">
</head>
<body>
    <h1>Add Stock</h1>
    {% if error_message %}
        <p style="color: red;">{{ error_message }}</p>
    {% endif %}
    <form action="/stock/update" method="POST">
        <label for="item_name">Item Name:</label>
        <input type="text" id="item_name" name="item_name" required>
        <br><br>
        <label for="quantity">Quantity:</label>
        <input type="number" id="quantity" name="quantity" required>
        <br><br>
        <label for="unit">Unit:</label>
        <input type="text" id="unit" name="unit" required>
        <br><br>
        <label for="low_stock_threshold">Low Stock Threshold:</label>
        <input type="number" id="low_stock_threshold" name="low_stock_threshold" required>
        <br><br>
        <button type="submit">Submit</button>
    </form>
</body>
</html>
```
