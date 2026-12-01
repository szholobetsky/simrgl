# 03_steps_1.1.2  (81 s, prompt 1608 t, answer 412 t)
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

The part 1.1.2:
# EXAMPLE-1.1.2: HTML Form for Adding Stock

### Implementation Specification

**WHO:** USER_INTERFACE  
**WHAT:** Displays an HTML form for adding stock with fields for item name, quantity, unit of measurement, and low-stock threshold.  
**DEPENDS ON:** none  

**DESCRIPTION:**  
The HTML form for adding stock is a user interface element that allows family members or shop owners to input details about the stock they are adding. It includes fields for the item name, quantity, unit of measurement, and the low-stock threshold. The form is submitted to the `/stock/update` route via a POST request.

**Implementation Approach:**  
1. **HTML Form Creation:** Create an HTML form that includes the following fields:
   - Item Name: input field with type="text" and required.
   - Quantity: input field with type="number" and required.
   - Unit of Measurement: input field with type="text" and required.
   - Low-Stock Threshold: input field with type="number" and required.

2. **Form Submission Handling:** When the form is submitted, it should trigger a POST request to the `/stock/update` route. The form data should be included in the request body.

3. **Validation:** Before submitting the form, validate the input fields to ensure they meet the required criteria (e.g., non-empty and correct data types).

4. **Error Handling:** If any validation fails, display an error message to the user. If the form is valid, display a success message.

**Edge Cases:**  
- Empty or invalid input for any of the fields should trigger an error.
- Large numbers or non-numeric values for quantity and low-stock threshold should be handled gracefully.

**ACCEPTANCE CRITERIA:**  
- **Exact Success Condition and Response:**
  - User fills out the form with valid data and submits it.
  - The form should submit a POST request to the `/stock/update` route.
  - A success message should be displayed to the user indicating that the stock was updated successfully.

- **Exact Invalid-Input Condition and Response:**
  - User fills out the form with invalid data (e.g., empty fields, non-numeric values) and submits it.
  - The form should display an error message indicating that the input is invalid.

**BOUNDARIES:**  
- The scope does not include handling user authentication or authorization.

## answer
```python
app.py → NEW: Imports Flask, request, jsonify from flask
```

```python
templates/index.html → NEW: <form id="ADD_STOCK_FORM" action="/stock/update" method="POST">
```

```python
templates/index.html → NEW: <div class="form-group">
```

```python
templates/index.html → NEW: <label for="item_name">Item Name:</label>
```

```python
templates/index.html → NEW: <input type="text" id="item_name" name="item_name" class="form-control" required>
```

```python
templates/index.html → NEW: <div class="form-group">
```

```python
templates/index.html → NEW: <label for="quantity">Quantity:</label>
```

```python
templates/index.html → NEW: <input type="number" id="quantity" name="quantity" class="form-control" required>
```

```python
templates/index.html → NEW: <div class="form-group">
```

```python
templates/index.html → NEW: <label for="unit">Unit:</label>
```

```python
templates/index.html → NEW: <input type="text" id="unit" name="unit" class="form-control" required>
```

```python
templates/index.html → NEW: <div class="form-group">
```

```python
templates/index.html → NEW: <label for="low_stock_threshold">Low-Stock Threshold:</label>
```

```python
templates/index.html → NEW: <input type="number" id="low_stock_threshold" name="low_stock_threshold" class="form-control" required>
```

```python
templates/index.html → NEW: </form>
```

```python
templates/index.html → NEW: <div id="stockUpdateSuccess" class="alert alert-success" style="display: none;"></div>
```

```python
templates/index.html → NEW: <div id="stockUpdateError" class="alert alert-danger" style="display: none;"></div>
```
