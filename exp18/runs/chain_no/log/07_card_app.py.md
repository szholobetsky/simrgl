# 07_card_app.py  (116 s, prompt 1027 t, answer 491 t)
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

The file: app.py
What goes into it:
- (1.1.1) app (Flask app instance)
- (1.1.1) inventory (Dictionary to store inventory data)
- (1.1.1) update_stock (Function to handle stock update route)
- (1.1.1) if __name__ == '__main__':
- (1.1.3) NEW update_stock function to handle stock update route
- (1.1.3) NEW insert_stock function to insert stock data into the stock_item table
- (1.1.3) NEW validate_input function to validate stock item data
- (1.1.3) NEW update_stock function to handle stock update route
- (1.1.5) app

## answer
1. **app.py**
   - `app` (Flask app instance)
   - `inventory` (Dictionary to store inventory data)
   - `update_stock` (Function to handle stock update route)
   - `if __name__ == '__main__':`
   - `NEW update_stock function to handle stock update route`
   - `NEW insert_stock function to insert stock data into the stock_item table`
   - `NEW validate_input function to validate stock item data`
   - `NEW update_stock function to handle stock update route`
   - `app`

### Steps for `app.py`

1. **1.1.1** `app` (Flask app instance)
   - Create a Flask app instance.

2. **1.1.1** `inventory` (Dictionary to store inventory data)
   - Initialize an empty dictionary to store inventory data.

3. **1.1.1** `update_stock` (Function to handle stock update route)
   - Define a route `/stock/update` that handles POST requests.

4. **1.1.3** `NEW update_stock function to handle stock update route`
   - Retrieve form data from the request.
   - Validate the input using the `validate_input` function.
   - Insert the stock data into the database using the `insert_stock` function.
   - Return a JSON response indicating success or failure.

5. **1.1.3** `NEW insert_stock function to insert stock data into the stock_item table`
   - Connect to the SQLite database.
   - Insert the stock data into the `stock_item` table.
   - Commit the changes and close the connection.

6. **1.1.3** `NEW validate_input function to validate stock item data`
   - Check if the input data is valid (e.g., non-empty strings, positive integers).
   - Return `True` if valid, `False` otherwise.

7. **1.1.3** `NEW update_stock function to handle stock update route`
   - Retrieve form data from the request.
   - Validate the input using the `validate_input` function.
   - Insert the stock data into the database using the `insert_stock` function.
   - Return a JSON response indicating success or failure.

8. **1.1.5** `app`
   - Run the Flask app if the script is executed directly.
