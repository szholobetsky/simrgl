# 02_steps_1.1.1  (150 s, prompt 1929 t, answer 524 t)
model: ministral-3:3b

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
**System Files:**

1. **`app.py`**
   - Imports: `Flask`, `request`, `jsonify`
   - Contains:
     - Flask app instance
     - SQLite database connection (placeholder for future implementation)
     - Route definitions (`/stock/update`, `/stock/list`, `/stock/low`)
     - Database operations for stock management

2. **`config.py`**
   - Contains:
     - Database connection details (e.g., `DATABASE_URL`)

3. **`templates/index.html`**
   - Contains:
     - HTML form for adding stock (`ADD_STOCK_FORM`)
     - Display logic for low-stock alerts (`LOW_STOCK_ALERTS`)

4. **`static/js/script.js`**
   - Contains:
     - Client-side validation for the `ADD_STOCK_FORM`
     - AJAX handling for form submission

---

**Stored Data:**

### Database Schema (`stock_item` Table)
- **`id`** (Integer, Primary Key, Auto-increment)
  - Type: `INTEGER`
  - Description: Unique identifier for each stock item.

- **`item_name`** (String)
  - Type: `TEXT`
  - Description: Name of the stock item.

- **`quantity`** (Integer)
  - Type: `INTEGER`
  - Description: Current stock quantity.

- **`unit`** (String)
  - Type: `TEXT`
  - Description: Unit of measurement (e.g., "units", "kg").

- **`low_stock_threshold`** (Integer)
  - Type: `INTEGER`
  - Description: Minimum quantity threshold for low-stock alerts.

---

**File References:**

1. **`app.py` → `config.py`**
   - `DATABASE_URL` (String)
     - Type: `str`
     - Description: Path to SQLite database file.

2. **`app.py` → `templates/index.html`**
   - `ADD_STOCK_FORM` (HTML element)
     - Type: `string` (HTML markup)
     - Description: Form for adding/updating stock.

3. **`app.py` → `static/js/script.js`**
   - `validateStockForm` (Function)
     - Type: `function`
     - Description: Client-side validation for the `ADD_STOCK_FORM`.

4. **`app.py` → `stock_item` Table**
   - `insertStockItem` (Function)
     - Type: `function`
     - Description: Inserts a new stock item into the database.
     - Signature: `insertStockItem(item_name, quantity, unit, low_stock_threshold) -> bool`

   - `updateStockItem` (Function)
     - Type: `function`
     - Description: Updates an existing stock item.
     - Signature: `updateStockItem(item_name, quantity, unit, low_stock_threshold) -> bool`

   - `getStockItems` (Function)
     - Type: `function`
     - Description: Retrieves all stock items.
     - Signature: `getStockItems() -> list[dict]`

   - `getLowStockItems` (Function)
     - Type: `function`
     - Description: Retrieves items below their low-stock threshold.
     - Signature: `getLowStockItems() -> list[dict]`

5. **`templates/index.html` → `ADD_STOCK_FORM`**
   - `item_name` (Input field)
     - Type: `string`
     - Description: Item name input.

   - `quantity` (Input field)
     - Type: `number`
     - Description: Quantity input.

   - `unit` (Input field)
     - Type: `string`
     - Description: Unit input.

   - `low_stock_threshold` (Input field)
     - Type: `number`
     - Description: Low-stock threshold input.

6. **`templates/index.html` → `LOW_STOCK_ALERTS`**
   - Type: `list[dict]`
   - Description: List of items with low stock, returned from `getLowStockItems()`.

---
**Data Flow:**
- User submits `ADD_STOCK_FORM` → `script.js` validates input → `app.py` processes via `updateStockItem` → SQLite updates `stock_item` table.
- Database queries (`getStockItems`, `getLowStockItems`) populate `LOW_STOCK_ALERTS` in `index.html`.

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
**`app.py`**
```python
from flask import Flask, request, jsonify
```

**`app.py`**
```python
import sqlite3
```

**`app.py`**
```python
from config import DATABASE_URL
```

**`app.py`**
```python
def get_db_connection():
    conn = sqlite3.connect(DATABASE_URL)
    conn.row_factory = sqlite3.Row
    return conn
```

**`app.py`**
```python
@app.route('/stock/update', methods=['POST'])
def update_stock():
```

**`app.py`**
```python
    data = request.get_json()
```

**`app.py`**
```python
    item_name = data.get('item_name')
    quantity = data.get('quantity')
    unit = data.get('unit')
    low_stock_threshold = data.get('low_stock_threshold')
```

**`app.py`**
```python
    if not item_name or not unit or quantity is None or low_stock_threshold is None:
        return jsonify({"error": "Missing required fields"}), 400
```

**`app.py`**
```python
    if quantity <= 0 or low_stock_threshold < 0:
        return jsonify({"error": "Quantity and threshold must be positive"}), 400
```

**`app.py`**
```python
    conn = get_db_connection()
    try:
        cursor = conn.cursor()
```

**`app.py`**
```python
        cursor.execute("SELECT id FROM stock_item WHERE item_name = ?", (item_name,))
        existing_item = cursor.fetchone()
```

**`app.py`**
```python
        if existing_item:
            cursor.execute(
                "UPDATE stock_item SET quantity = quantity + ?, unit = ?, low_stock_threshold = ? WHERE id = ?",
                (quantity, unit, low_stock_threshold, existing_item[0])
            )
        else:
            cursor.execute(
                "INSERT INTO stock_item (item_name, quantity, unit, low_stock_threshold) VALUES (?, ?, ?, ?)",
                (item_name, quantity, unit, low_stock_threshold)
            )
```

**`app.py`**
```python
        conn.commit()
    except Exception as e:
        conn.rollback()
        return jsonify({"error": "Database operation failed"}), 500
```

**`app.py`**
```python
    finally:
        conn.close()
```

**`app.py`**
```python
    return jsonify({"message": "Stock updated successfully"}), 200
```
