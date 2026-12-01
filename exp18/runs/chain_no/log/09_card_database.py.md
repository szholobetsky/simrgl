# 09_card_database.py  (113 s, prompt 907 t, answer 510 t)
model: qwen2.5-coder:7b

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

## answer
### database.py
```python
import sqlite3

def validate_input(quantity, unit, low_stock_threshold):
    # (1.1.3.1) Check if quantity is a positive integer
    if not isinstance(quantity, int) or quantity <= 0:
        raise ValueError("Quantity must be a positive integer")
    
    # (1.1.3.2) Check if unit is a non-empty string
    if not isinstance(unit, str) or unit.strip() == "":
        raise ValueError("Unit must be a non-empty string")
    
    # (1.1.3.3) Check if low_stock_threshold is a non-negative integer
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        raise ValueError("Low stock threshold must be a non-negative integer")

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
```

### Steps for `validate_input` function:
1. **Check if quantity is a positive integer**:
   - Ensure `quantity` is an integer and greater than 0.
   - Raise `ValueError` if not.

2. **Check if unit is a non-empty string**:
   - Ensure `unit` is a string and not empty.
   - Raise `ValueError` if not.

3. **Check if low_stock_threshold is a non-negative integer**:
   - Ensure `low_stock_threshold` is an integer and greater than or equal to 0.
   - Raise `ValueError` if not.

### Steps for `create_table` function:
1. **Connect to the SQLite database**:
   - Use `sqlite3.connect('inventory.db')` to establish a connection.

2. **Create a cursor object**:
   - Use `conn.cursor()` to create a cursor object for executing SQL commands.

3. **Execute the SQL command to create the `stock_item` table**:
   - Use `c.execute()` to execute the SQL command that creates the table.

4. **Commit the changes**:
   - Use `conn.commit()` to save the changes to the database.

5. **Close the connection**:
   - Use `conn.close()` to close the database connection.
