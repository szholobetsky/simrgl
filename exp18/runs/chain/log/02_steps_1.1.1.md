# 02_steps_1.1.1  (163 s, prompt 1643 t, answer 310 t)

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

The part 1.1.1:
# EXAMPLE-1.1.1: Route for Adding Stock

**WHO:** Backend Developer

**WHAT:** Implement the `POST /stock/update` route to handle stock addition form submissions.

**DEPENDS ON:** None

**DESCRIPTION:**
The `POST /stock/update` route will handle the submission of the stock addition form. The route will receive data in JSON format, which will include the item name, quantity, unit of measurement, and low-stock threshold. The route will validate the input data and update the inventory accordingly.

### Implementation Steps:

1. **Receive the Request:** The route will receive a POST request with the following JSON payload:
    ```json
    {
        "item_name": "string",
        "quantity": number,
        "unit": "string",
        "low_stock_threshold": number
    }
    ```

2. **Validation:** The route will validate the input data to ensure that the `item_name` is not empty, the `quantity` is a positive number, the `unit` is not empty, and the `low_stock_threshold` is a non-negative number.

3. **Update Inventory:** If the input data is valid, the route will update the inventory by adding the new stock item. If the item already exists, the quantity will be incremented.

4. **Response:** The route will return a JSON response with a success message if the update is successful, or an error message if there is an issue.

### Edge Cases:

1. **Invalid Input:** If any of the input fields are missing or invalid, the route should return a 400 Bad Request response with an appropriate error message.
2. **Duplicate Item:** If the item already exists in the inventory, the route should update the quantity and return a success message.
3. **Low Stock Threshold:** If the quantity is less than the low-stock threshold, the route should update the low-stock status and return a success message.

### Error Handling:

- **400 Bad Request:** If the input data is invalid.
- **500 Internal Server Error:** If there is an issue with the server.

### Code Example:

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

inventory = {
    "item1": {
        "quantity": 10,
        "unit": "units",
        "low_stock_threshold": 5
    }
}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.get_json()
    
    item_name = data.get('item_name')
    quantity = data.get('quantity')
    unit = data.get('unit')
    low_stock_threshold = data.get('low_stock_threshold')
    
    if not item_name or quantity is None or unit is None or low_stock_threshold is None:
        return jsonify({"error": "Invalid input"}), 400
    
    if quantity <= 0 or low_stock_threshold < 0:
        return jsonify({"error": "Invalid input"}), 400
    
    if item_name in inventory:
        inventory[item_name]['quantity'] += quantity
    else:
        inventory[item_name] = {
            "quantity": quantity,
            "unit": unit,
            "low_stock_threshold": low_stock_threshold
        }
    
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    app.run(debug=True)
```

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:**
  - **Success:** 
    ```json
    {
        "message": "Stock updated successfully"
    }
    ```
    **Response Code:** 200 OK

- **Exact Invalid-Input Condition and Response:**
  - **Invalid Input:** 
    ```json
    {
        "error": "Invalid input"
    }
    ```
    **Response Code:** 400 Bad Request

**BOUNDARIES:**
- **Scope Excluded:** None

## answer
**FILE: app.py | app (Flask app instance)**

```python
from flask import Flask, request, jsonify

app = Flask(__name__)
```

**FILE: app.py | inventory (Dictionary to store inventory data)**

```python
inventory = {}
```

**FILE: app.py | update_stock (Function to handle stock update route)**

```python
@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.get_json()
    
    item_name = data.get('item_name')
    quantity = data.get('quantity')
    unit = data.get('unit')
    low_stock_threshold = data.get('low_stock_threshold')
    
    if not item_name or quantity is None or unit is None or low_stock_threshold is None:
        return jsonify({"error": "Invalid input"}), 400
    
    if quantity <= 0 or low_stock_threshold < 0:
        return jsonify({"error": "Invalid input"}), 400
    
    if item_name in inventory:
        inventory[item_name]['quantity'] += quantity
    else:
        inventory[item_name] = {
            "quantity": quantity,
            "unit": unit,
            "low_stock_threshold": low_stock_threshold
        }
    
    return jsonify({"message": "Stock updated successfully"}), 200
```

**FILE: app.py | if __name__ == '__main__':**

```python
if __name__ == '__main__':
    app.run(debug=True)
```
