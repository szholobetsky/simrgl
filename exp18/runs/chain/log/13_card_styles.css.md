# 13_card_styles.css  (63 s, prompt 1244 t, answer 189 t)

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

The file: static/styles.css
What goes into it:
- (1.1.5) CSS styles for the form

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
FORM: CONTAINS SUBMIT_BUTTON
USER_INTERFACE: ADD_STOCK FORM; USE_UP_STOCK FORM; GENERATE_SHOPPING_LIST LIST
HTML_PAGE: CONTAINS FORM, USE_UP_STOCK_FORM; USE_UP_STOCK_FORM /STOCK/UPDATE; REDIRECTS SUCCESS_RESPONSE
SUBMIT_BUTTON: DISPLAYS VALIDATION_MESSAGES; TRIGGERS FORM_SUBMISSION, POST_STOCK_UPDATE_ROUTE, CONFIRMATION_ACTION; CLICKS USE_UP_STOCK_FORM
CONFIRMATION_DIALOG: HTML_PAGE FORM; FORM_CONTAINS SUBMIT_BUTTON, DISPLAY_LOW_STOCK_ITEM, ERROR_MESSAGE, SUCCESS_MESSAGE; TRIGGERS FORM_SUBMISSION; DISPLAYS CONFIRMATION_MESSAGE, LOW_STOCK_ITEM, LOW_STOCK_ITEM_LIST, VALIDATION_MESSAGES, SUCCESS_MESSAGE, ERROR_MESSAGE, STOCK_UPDATE_DETAILS; SUBMIT_BUTTON TRIGGERS_::_FORM_SUBMISSION
DISPLAY_LOW_STOCK_ITEM_PAGE: CONTAINS LOW_STOCK_ITEM_LIST; TRIGGERS INVENTORY_QUERY, DISPLAY_LOW_STOCK_ITEM, LOW_STOCK_ITEM_RULE_APPLY, INVENTORY_UPDATE; RETURNS LOW_STOCK_ITEM_LIST; DISPLAYS LOW_STOCK_ITEM_LIST, VALIDATION_MESSAGES, ERROR_MESSAGES, LOW_STOCK_ITEM_ALERT; PASSED_TO SHOPPING_LIST_GENERATION; FILTERS INVENTORY_QUERY; RENDER_HTML LOW_STOCK_ITEM_LIST; RESPONSE LOW_STOCK_ITEM_LIST; PAGE LOW_STOCK_ITEM,_LOW_STOCK_ITEM_LIST,_DISPLAY_LOW_STOCK_ITEM
Other agreed names: FORM_SUBMISSION, LOW_STOCK_ITEM_RULE_APPLY, SUCCESS_MESSAGE, LOW_STOCK_ITEM_LIST_RULE, INVENTORY_UPDATE, ERROR_MESSAGE, STOCK_ITEM, ADD_STOCK_FORM, VALIDATION, SUCCESS_RESPONSE, DISPLAY_LOW_STOCK_ITEM (+87 more)

## answer
### static/styles.css

```css
/* CSS styles for the form */
form {
    display: flex;
    flex-direction: column;
    max-width: 300px;
    margin: 0 auto;
    padding: 20px;
    border: 1px solid #ccc;
    border-radius: 5px;
}

input[type="text"],
input[type="number"] {
    margin-bottom: 10px;
    padding: 8px;
    border: 1px solid #ccc;
    border-radius: 3px;
}

button[type="submit"] {
    padding: 10px;
    background-color: #007BFF;
    color: white;
    border: none;
    border-radius: 3px;
    cursor: pointer;
}

button[type="submit"]:hover {
    background-color: #0056b3;
}
```
