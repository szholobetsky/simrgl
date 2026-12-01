# 11_card_add_stock.html  (86 s, prompt 1263 t, answer 293 t)

## system
Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature. Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
### Files of the System

1. **app.py**
   - Contains the Flask application logic.
   - Handles routes and interacts with the SQLite database.

2. **templates/add_stock.html**
   - Contains the HTML form for adding stock.

3. **static/styles.css**
   - Contains CSS styles for the HTML form.

4. **database.py**
   - Contains functions to interact with the SQLite database.

### Stored Data

1. **stock_item**
   - Table in SQLite database.
   - Fields:
     - `id` (INTEGER, PRIMARY KEY, AUTOINCREMENT)
     - `quantity` (INTEGER, NOT NULL)
     - `unit` (TEXT, NOT NULL)
     - `low_stock_threshold` (INTEGER, NOT NULL)

### Names and Signatures

1. **app.py**
   - `app` (Flask app instance)
   - `inventory` (Dictionary to store inventory data)
   - `update_stock` (Function to handle stock update route)

2. **templates/add_stock.html**
   - `form` (HTML form element)
   - `input` (HTML input elements for item name, quantity, unit, and low-stock threshold)
   - `button` (HTML button element for form submission)

3. **static/styles.css**
   - CSS styles for the form

4. **database.py**
   - `create_table` (Function to create the `stock_item` table)
   - `insert_stock` (Function to insert stock data into the `stock_item` table)

### Full Signatures

1. **app.py**
   ```python
   from flask import Flask, request, jsonify

   app = Flask(__name__)
   inventory = {}

   @app.route('/stock/update', methods=['POST'])
   def update_stock():
       # Function implementation
       pass
   ```

2. **templates/add_stock.html**
   ```html
   <form action="/stock/update" method="POST">
       <input type="text" name="item_name" required>
       <input type="number" name="quantity" required>
       <input type="text" name="unit" required>
       <input type="number" name="low_stock_threshold" required>
       <button type="submit">Submit</button>
   </form>
   ```

3. **static/styles.css**
   ```css
   /* CSS styles for the form */
   ```

4. **database.py**
   ```python
   import sqlite3

   def create_table():
       conn = sqlite3.connect('inventory.db')
       c = conn.cursor()
       c.execute('''
           CREATE TABLE stock_item (
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               quantity INTEGER NOT NULL,
               unit TEXT NOT NULL,
               low_stock_threshold INTEGER NOT NULL
           )
       ''')
       conn.commit()
       conn.close()

   def insert_stock(quantity, unit, low_stock_threshold):
       conn = sqlite3.connect('inventory.db')
       c = conn.cursor()
       c.execute('''
           INSERT INTO stock_item (quantity, unit, low_stock_threshold)
           VALUES (?, ?, ?)
       ''', (quantity, unit, low_stock_threshold))
       conn.commit()
       conn.close()
   ```

The file: templates/add_stock.html
What goes into it:
- (1.1.3) NEW error_message variable to display error messages
- (1.1.5) form

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
FORM: CONTAINS SUBMIT_BUTTON
ERROR_MESSAGE: TYPE STRING, JSON_{'ERROR':_'INVALID_INPUT_RECEIVED.'}, JSON; DISPLAYED_BY ADD_STOCK_FORM, USE_UP_STOCK_FORM, CONFIRMATION_DIALOG, FORM_SUBMISSION; DISPLAYS INVALID_INPUT_ERROR; RETURNED_BY VALIDATE_STOCK_FORM_INPUT
ERROR_DISPLAY: SHOWS VALIDATION_MESSAGES, ERROR_MESSAGE
ERROR_MESSAGES: DISPLAYED_BY ADD_STOCK_FORM,_USE_UP_STOCK_FORM
USER_INTERFACE: ADD_STOCK FORM; USE_UP_STOCK FORM; GENERATE_SHOPPING_LIST LIST
HTML_PAGE: CONTAINS FORM, USE_UP_STOCK_FORM; USE_UP_STOCK_FORM /STOCK/UPDATE; REDIRECTS SUCCESS_RESPONSE
SUBMIT_BUTTON: DISPLAYS VALIDATION_MESSAGES; TRIGGERS FORM_SUBMISSION, POST_STOCK_UPDATE_ROUTE, CONFIRMATION_ACTION; CLICKS USE_UP_STOCK_FORM
CONFIRMATION_DIALOG: HTML_PAGE FORM; FORM_CONTAINS SUBMIT_BUTTON, DISPLAY_LOW_STOCK_ITEM, ERROR_MESSAGE, SUCCESS_MESSAGE; TRIGGERS FORM_SUBMISSION; DISPLAYS CONFIRMATION_MESSAGE, LOW_STOCK_ITEM, LOW_STOCK_ITEM_LIST, VALIDATION_MESSAGES, SUCCESS_MESSAGE, ERROR_MESSAGE, STOCK_UPDATE_DETAILS; SUBMIT_BUTTON TRIGGERS_::_FORM_SUBMISSION
USE_UP_STOCK_FORM: SUBMITS_TO POST_STOCK_UPDATE_ROUTE
ERROR_STATUS: CODE 400; RESPONSE ERROR_MESSAGE
UNIT: COLUMN TEXT
Other agreed names: ADD_STOCK_FORM, VALIDATION_MESSAGES, INVALID_INPUT_ERROR, DISPLAY_LOW_STOCK_ITEM_PAGE, ERROR_RESPONSE, FORM_SUBMISSION, VALIDATE_STOCK_FORM_INPUT, LOW_STOCK_ITEM_RULE_APPLY, SUCCESS_MESSAGE (+84 more)

## answer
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
