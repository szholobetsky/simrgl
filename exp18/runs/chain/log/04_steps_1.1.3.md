# 04_steps_1.1.3  (174 s, prompt 1203 t, answer 700 t)

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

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

The part 1.1.3:
# EXAMPLE-1.1.3: SQLite Table for Stock

**WHO:** System

**WHAT:** The system should insert a new stock item into the `stock_item` table when the `ADD_STOCK_FORM` is submitted.

**DEPENDS ON:** None

**DESCRIPTION:**
The system will handle the submission of the `ADD_STOCK_FORM` which includes the `quantity`, `unit`, and `low_stock_threshold` fields. When the `SUBMIT_BUTTON` is clicked, the system will perform the following steps:

1. Extract the values from the `quantity`, `unit`, and `low_stock_threshold` fields in the `ADD_STOCK_FORM`.
2. Validate the input to ensure that the `quantity` is a positive integer and that the `low_stock_threshold` is less than the `quantity`.
3. If the input is valid, insert a new row into the `stock_item` table with the provided `quantity`, `unit`, and `low_stock_threshold`.
4. If the input is invalid, display an error message on the `ADD_STOCK_FORM` indicating the nature of the error.

**ACCEPTANCE CRITERIA:**
- **Success Condition:** When the `SUBMIT_BUTTON` is clicked with valid input, a new row is inserted into the `stock_item` table with the provided `quantity`, `unit`, and `low_stock_threshold`. The `ADD_STOCK_FORM` displays a success message.
- **Invalid-Input Condition:** When the `SUBMIT_BUTTON` is clicked with invalid input (e.g., non-integer `quantity`, `low_stock_threshold` greater than or equal to `quantity`), the `ADD_STOCK_FORM` displays an error message indicating the invalid input.

**BOUNDARIES:**
- The system will not handle input outside the specified constraints (e.g., negative numbers, non-integer values).

## answer
**FILE:** database.py | **NEW** `validate_input` function to validate stock item data

```python
def validate_input(quantity, unit, low_stock_threshold):
    if not isinstance(quantity, int) or quantity <= 0:
        return False, "Quantity must be a positive integer."
    if not isinstance(low_stock_threshold, int) or low_stock_threshold >= quantity:
        return False, "Low stock threshold must be less than quantity."
    return True, None
```

**FILE:** app.py | **NEW** `update_stock` function to handle stock update route

```python
@app.route('/stock/update', methods=['POST'])
def update_stock():
    item_name = request.form['item_name']
    quantity = int(request.form['quantity'])
    unit = request.form['unit']
    low_stock_threshold = int(request.form['low_stock_threshold'])

    is_valid, error_message = validate_input(quantity, unit, low_stock_threshold)
    if not is_valid:
        return jsonify({'error': error_message}), 400

    insert_stock(quantity, unit, low_stock_threshold)
    return jsonify({'message': 'Stock item added successfully.'}), 200
```

**FILE:** templates/add_stock.html | **NEW** `error_message` variable to display error messages

```html
<form action="/stock/update" method="POST">
    <input type="text" name="item_name" required>
    <input type="number" name="quantity" required>
    <input type="text" name="unit" required>
    <input type="number" name="low_stock_threshold" required>
    <button type="submit">Submit</button>
    {% if error_message %}
        <p style="color: red;">{{ error_message }}</p>
    {% endif %}
</form>
```

**FILE:** app.py | **NEW** `insert_stock` function to insert stock data into the `stock_item` table

```python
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

**FILE:** app.py | **NEW** `validate_input` function to validate stock item data

```python
def validate_input(quantity, unit, low_stock_threshold):
    if not isinstance(quantity, int) or quantity <= 0:
        return False, "Quantity must be a positive integer."
    if not isinstance(low_stock_threshold, int) or low_stock_threshold >= quantity:
        return False, "Low stock threshold must be less than quantity."
    return True, None
```

**FILE:** app.py | **NEW** `update_stock` function to handle stock update route

```python
@app.route('/stock/update', methods=['POST'])
def update_stock():
    item_name = request.form['item_name']
    quantity = int(request.form['quantity'])
    unit = request.form['unit']
    low_stock_threshold = int(request.form['low_stock_threshold'])

    is_valid, error_message = validate_input(quantity, unit, low_stock_threshold)
    if not is_valid:
        return jsonify({'error': error_message}), 400

    insert_stock(quantity, unit, low_stock_threshold
