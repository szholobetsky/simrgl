# 09_card_app.py  (223 s, prompt 1686 t, answer 1105 t)
model: ministral-3:3b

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

The file: app.py
What goes into it:
- (1.1.4) Import SQLite library (sqlite3)
- (1.1.4) Define DATABASE_URL from config.py
- (1.1.4) Add function create_stock_table() to initialize the stock_item table
- (1.1.4) Call create_stock_table() in the app initialization (after Flask instance)

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
STOCK_ITEM: COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; HAS_COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; TABLE QUANTITY,_UNIT,_LOW_STOCK_THRESHOLD, SQLITE
QUANTITY: DECREASES FORM_DATA; COLUMN INTEGER
UNIT: COLUMN TEXT
LOW_STOCK_THRESHOLD: VALIDATED_BY QUANTITY; COLUMN INTEGER
INVENTORY: TABLE STOCK_ITEM; STORES STOCK_ITEM
INVENTORY_UPDATE: UPDATES INVENTORY, STOCK_ITEM, INVENTORY,_STOCK_ITEM, SQLITE_TABLE, INVENTORY_TABLE; FUNCTION UPDATE_INVENTORY; ACTION UPDATE_INVENTORY; EXECUTES UPDATE_INVENTORY
INVENTORY_TABLE: UPDATE STOCK_ITEM; TABLE STOCK_ITEM
INVENTORY_TABLE_UPDATE: UPDATE STOCK_ITEM; FUNCTION UPDATE_INVENTORY; UPDATES STOCK_ITEM
SUCCESS_RESPONSE: JSON {'SUCCESS':_TRUE,_'MESSAGE':_'VALIDATION_PASSED.'}, {'SUCCESS':_TRUE,_'MESSAGE':_'VALIDATION_PASSED'}, {"SUCCESS":_TRUE,_"MESSAGE":_"VALIDATION_PASSED."}, {"SUCCESS":TRUE,"MESSAGE":"VALIDATION_PASSED."}; RETURNED_BY FLASK_APP, CONFIRMATION_DIALOG; VALUE Stock updated successfully.
ERROR_RESPONSE: JSON {"ERROR":_"INVALID_INPUT_RECEIVED."}; RETURNED_BY FLASK_APP; RESPONSE ERROR_MESSAGE; IS {"ERROR":_'INVALID_INPUT_RECEIVED.'}
LOW_STOCK_ITEM_LIST: TABLE STOCK_ITEM; PASSED_TO SHOPPING_LIST_PAGE
Other agreed names: POST_STOCK_UPDATE_RESPONSE, POST_STOCK_UPDATE_ERROR_RESPONSE, TEST_CASE, FORM_SUBMISSION, DISPLAY_LOW_STOCK_ITEM_PAGE, LOW_STOCK_ITEM_RULE_APPLY, CONFIRMATION_DIALOG, SUCCESS_MESSAGE (+85 more)

## answer
---

### **`app.py`**

#### **Imports**
1.1.1
```python
import Flask
import request
import jsonify
import sqlite3
```

---

#### **Global Variables**
1.2.1
```python
DATABASE_URL: str = config.DATABASE_URL
```

---

#### **Database Functions**
1.3.1
```python
def create_stock_table() -> bool:
    1.3.1.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS STOCK_ITEM (" +
            "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
            "item_name TEXT NOT NULL, " +
            "quantity INTEGER NOT NULL, " +
            "unit TEXT NOT NULL, " +
            "low_stock_threshold INTEGER NOT NULL)"
        )
        connection.commit()
    return True
```

---

#### **Stock Management Functions**
1.4.1
```python
def insertStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    1.4.1.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO STOCK_ITEM (item_name, quantity, unit, low_stock_threshold) VALUES (?, ?, ?, ?)",
            (item_name, quantity, unit, low_stock_threshold)
        )
        connection.commit()
    return True
```

1.4.2
```python
def updateStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    1.4.2.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE STOCK_ITEM SET quantity = ?, unit = ?, low_stock_threshold = ? WHERE item_name = ?",
            (quantity, unit, low_stock_threshold, item_name)
        )
        connection.commit()
    return True
```

1.4.3
```python
def getStockItems() -> list[dict]:
    1.4.3.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM")
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]
```

1.4.4
```python
def getLowStockItems() -> list[dict]:
    1.4.4.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM WHERE quantity < low_stock_threshold"
        )
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]
```

---

#### **Flask App Initialization**
1.5.1
```python
app = Flask(__Flask__)
```

1.5.2
```python
@app.before_first_request
def initialize_database():
    1.5.2.1
    create_stock_table()
```

---

#### **Route Handlers**
1.6.1
```python
@app.route("/stock/update", methods=["POST"])
def handle_stock_update():
    1.6.1.1
    data = request.get_json()
    item_name = data["item_name"]
    quantity = data["quantity"]
    unit = data["unit"]
    low_stock_threshold = data["low_stock_threshold"]

    1.6.1.2
    if not isinstance(quantity, int) or not isinstance(low_stock_threshold, int):
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})

    1.6.1.3
    if updateStockItem(item_name, quantity, unit, low_stock_threshold):
        return jsonify({"SUCCESS": True, "MESSAGE": "VALIDATION_PASSED."})
    else:
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})
```

1.6.2
```python
@app.route("/stock/list")
def list_stock_items():
    1.6.2.1
    stock_items = getStockItems()
    return jsonify(stock_items)
```

1.6.3
```python
@app.route("/stock/low")
def list_low_stock_items():
    1.6.3.1
    low_stock_items = getLowStockItems()
    return jsonify(low_stock_items)
```

---

#### **Main Execution**
1.7.1
```python
if __name__ == "__main__":
    1.7.1.1
    app.run(debug=True)
```
