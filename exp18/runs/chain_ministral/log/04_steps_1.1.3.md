# 04_steps_1.1.3  (31 s, prompt 1490 t, answer 135 t)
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
`app.py`
```python
# Import SQLite3 for database operations
import sqlite3
```

`app.py` → `stock_item` Table
```python
# Function to insert a new stock item into the database
def insertStockItem(item_name, quantity, unit, low_stock_threshold):
    conn = sqlite3.connect(DATABASE_URL)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO stock_item (item_name, quantity, unit, low_stock_threshold) VALUES (?, ?, ?, ?)",
        (item_name, quantity, unit, low_stock_threshold)
    )
    conn.commit()
    conn.close()
    return True
```
