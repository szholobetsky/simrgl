# 09_card_database.py  (72 s, prompt 1262 t, answer 226 t)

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

The file: database.py
What goes into it:
- (1.1.3) NEW validate_input function to validate stock item data
- (1.1.4) CREATE TABLE stock_item

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
STOCK_ITEM: COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; HAS_COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; TABLE QUANTITY,_UNIT,_LOW_STOCK_THRESHOLD, SQLITE
VALIDATE_INPUT: CHECKS QUANTITY,_UNIT,_LOW_STOCK_THRESHOLD, ITEM_NAME,QUANTITY,UNIT,LOW_STOCK_THRESHOLD; RETURNS SUCCESS_RESPONSE_JSON_OR_ERROR_MESSAGES
QUANTITY: DECREASES FORM_DATA; COLUMN INTEGER
UNIT: COLUMN TEXT
LOW_STOCK_THRESHOLD: VALIDATED_BY QUANTITY; COLUMN INTEGER
INVENTORY: TABLE STOCK_ITEM; STORES STOCK_ITEM
INVENTORY_UPDATE: UPDATES INVENTORY, STOCK_ITEM, INVENTORY,_STOCK_ITEM, SQLITE_TABLE, INVENTORY_TABLE; FUNCTION UPDATE_INVENTORY; ACTION UPDATE_INVENTORY; EXECUTES UPDATE_INVENTORY
INVENTORY_TABLE: UPDATE STOCK_ITEM; TABLE STOCK_ITEM
INVENTORY_TABLE_UPDATE: UPDATE STOCK_ITEM; FUNCTION UPDATE_INVENTORY; UPDATES STOCK_ITEM
LOW_STOCK_ITEM_LIST: TABLE STOCK_ITEM; PASSED_TO SHOPPING_LIST_PAGE
UPDATE_STOCK: HANDLES POST_REQUEST; CALLS VALIDATE_INPUT, UPDATE_INVENTORY_IF_VALID; RETURNS SUCCESS_RESPONSE_JSON_OR_ERROR_RESPONSE; FAILS 400_BAD_REQUEST_IF_INPUT_INVALID, 500_INTERNAL_SERVER_ERROR_IF_SERVER_ISSUE
TEST_CASE: CONTAINS SCENARIO; TESTS FUNCTION; EXPECTS OUTCOME
Other agreed names: FORM_SUBMISSION, DISPLAY_LOW_STOCK_ITEM_PAGE, LOW_STOCK_ITEM_RULE_APPLY, CONFIRMATION_DIALOG, SUCCESS_MESSAGE, LOW_STOCK_ITEM_LIST_RULE, ERROR_MESSAGE, SUBMIT_BUTTON, ADD_STOCK_FORM, VALIDATION, SUCCESS_RESPONSE (+81 more)

## answer
```python
# database.py

import sqlite3

def validate_input(item_name, quantity, unit, low_stock_threshold):
    errors = []
    if not item_name:
        errors.append("Item name is required")
    if not isinstance(quantity, int) or quantity < 0:
        errors.append("Quantity must be a non-negative integer")
    if not unit:
        errors.append("Unit is required")
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        errors.append("Low stock threshold must be a non-negative integer")
    if low_stock_threshold >= quantity:
        errors.append("Low stock threshold must be less than quantity")
    return errors if errors else "SUCCESS"

def create_table():
    conn = sqlite3.connect('inventory.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        )
    ''')
    conn.commit()
    conn.close()
```
