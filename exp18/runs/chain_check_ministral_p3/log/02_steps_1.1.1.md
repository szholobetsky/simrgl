# 02_steps_1.1.1  (18 s, prompt 1662 t, answer 489 t)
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
### **System Files and Data Structure**

---

#### **1. Database File**
**File:** `inventory.db`
**Contents:**
- A single SQLite database table named `items` with the following schema:

| **Field Name** | **Type**       | **Description**                     |
|----------------|---------------|-------------------------------------|
| `item_id`      | INTEGER (PK)  | Unique identifier for the item.      |
| `name`         | TEXT          | Name of the item.                   |
| `quantity`     | INTEGER       | Current stock quantity.             |
| `unit`         | TEXT          | Unit of measurement (e.g., "kg").    |
| `low_stock_threshold` | INTEGER | Minimum quantity before triggering a low-stock alert. |

---

#### **2. Flask Application File**
**File:** `app.py`
**Contents:**
- Imports:
  - `Flask` from `flask`
  - `sqlite3` from `sqlite3`
  - `WTF` (for form validation) from `flask_wtf`
  - `Flask-WTF` from `flask_wtf`
- Database setup:
  - Creates the `items` table if it does not exist.
- Routes:
  - `/` (GET): Displays the main inventory page.
  - `/add_stock` (POST): Handles stock updates.
- Form:
  - `ADD_STOCK_FORM` with fields `item_id` and `quantity`.

---

#### **3. Static HTML File**
**File:** `templates/index.html`
**Contents:**
- HTML form for adding stock (`ADD_STOCK_FORM`):
  ```html
  <form method="POST" action="/add_stock">
      <input type="text" name="item_id" placeholder="Item ID" required>
      <input type="number" name="quantity" placeholder="Quantity" required>
      <button type="submit">Add Stock</button>
  </form>
  ```
- Displays error messages if validation fails.

---

### **Stored Data Names and Signatures**

---

#### **Database Table: `items`**
- **Fields:**
  - `item_id` (INTEGER, PRIMARY KEY): `EXACT_NAME = "item_id"`, `EXACT_TYPE = "INTEGER"`.
  - `name` (TEXT): `EXACT_NAME = "name"`, `EXACT_TYPE = "TEXT"`.
  - `quantity` (INTEGER): `EXACT_NAME = "quantity"`, `EXACT_TYPE = "INTEGER"`.
  - `unit` (TEXT): `EXACT_NAME = "unit"`, `EXACT_TYPE = "TEXT"`.
  - `low_stock_threshold` (INTEGER): `EXACT_NAME = "low_stock_threshold"`, `EXACT_TYPE = "INTEGER"`.

---

#### **Flask Application (`app.py`)**
- **Imports:**
  - `Flask` from `flask`: `EXACT_NAME = "Flask"`, `EXACT_TYPE = "module"`.
  - `sqlite3` from `sqlite3`: `EXACT_NAME = "sqlite3"`, `EXACT_TYPE = "module"`.
  - `Flask-WTF` from `flask_wtf`: `EXACT_NAME = "FlaskWTFCustomForm"`, `EXACT_TYPE = "module"` (for form validation).

- **Database Setup:**
  - Calls `EXACT_FUNCTION = "create_table"` on `items` table: `EXACT_NAME = "create_table"`, `EXACT_TYPE = "function"`.
    - Uses `EXACT_NAME = "items"` table name.
    - Uses `EXACT_NAME = "item_id"` as primary key.
    - Uses `EXACT_NAME = "name"`, `EXACT_NAME = "quantity"`, etc., as column names.

- **Routes:**
  - `/` (GET): `EXACT_NAME = "main_inventory_page"`, `EXACT_TYPE = "route"`.
  - `/add_stock` (POST): `EXACT_NAME = "add_stock_route"`, `EXACT_TYPE = "route"`.
    - Uses `EXACT_NAME = "ADD_STOCK_FORM"` as form name.

- **Form (`ADD_STOCK_FORM`):**
  - Fields:
    - `item_id` (TEXT): `EXACT_NAME = "item_id"`, `EXACT_TYPE = "field"`.
    - `quantity` (INTEGER): `EXACT_NAME = "quantity"`, `EXACT_TYPE = "field"`.

---

#### **Static HTML (`templates/index.html`)**
- **Form Submission:**
  - `EXACT_NAME = "ADD_STOCK_FORM"`: `EXACT_TYPE = "form"`.
  - `EXACT_NAME = "item_id"`: `EXACT_TYPE = "input_field"`.
  - `EXACT_NAME = "quantity"`: `EXACT_TYPE = "input_field"`.
  - `EXACT_NAME = "action="/add_stock"`: `EXACT_TYPE = "form_action"`.

---

### **Dependencies Between Files**
| **File/Component**       | **Uses**                                                                 |
|--------------------------|--------------------------------------------------------------------------|
| `app.py`                 | `Flask`, `sqlite3`, `FlaskWTFCustomForm`, `items` table.                  |
| `items` table            | `app.py` for database operations.                                         |
| `ADD_STOCK_FORM`         | `app.py` for form handling.                                              |
| `main_inventory_page`    | `app.py` for rendering the inventory page.                                |
| `add_stock_route`        | `app.py` for processing stock updates.                                    |

---
**Note:** All exact names and types are finalized now. No alternatives allowed.

The part 1.1.1:
# EXAMPLE-1.1.1: Route and HTTP Method

**WHO:** Server

**WHAT:** Process the form data submitted via the `/add_stock` route using the `POST` HTTP method.

**DEPENDS ON:** None

**DESCRIPTION:**
The server will handle the `POST /add_stock` request, which is initiated by the user submitting the `ADD_STOCK_FORM`. The form data will include `item_id` and `quantity`. The server will update the inventory for the specified item by adding the submitted `quantity` to the existing quantity. After processing the form data, the server will redirect the user back to the main inventory page (`/`).

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:**
  - The server processes the form data successfully.
  - The inventory for the specified item is updated by adding the submitted quantity.
  - The server redirects the user to the main inventory page (`/`).
  
- **Exact Invalid-Input Condition and Response:**
  - The server detects invalid input (e.g., non-numeric `quantity`, non-existent `item_id`).
  - The server displays an error message on the same page, and the user is redirected back to the main inventory page (`/`).

**BOUNDARIES:**
- This implementation is limited to individual transactions (single-item stock additions).

## answer
FILE: `app.py`
`EXACT_FUNCTION = "add_stock_route"`, `EXACT_TYPE = "route handler"`, `EXACT_METHOD = "POST"`: `EXACT_NAME = "/add_stock"`, `EXACT_TYPE = "endpoint"`

FILE: `app.py`
`EXACT_FUNCTION = "validate_form_data"`, `EXACT_TYPE = "function"`: Checks if `item_id` exists in the database and `quantity` is a valid integer.

FILE: `app.py`
`EXACT_FUNCTION = "update_item_quantity"`, `EXACT_TYPE = "function"`: Increases the `quantity` of the specified `item_id` by the submitted `quantity`.

FILE: `app.py`
`EXACT_FUNCTION = "redirect_to_main_page"`, `EXACT_TYPE = "function"`: Redirects the user to `"/"` after processing the form.

FILE: `app.py`
`EXACT_FUNCTION = "handle_invalid_input"`, `EXACT_TYPE = "function"`: Sets an error message for invalid inputs (e.g., non-existent `item_id` or invalid `quantity`).

FILE: `app.py`
`EXACT_FUNCTION = "render_error_page"`, `EXACT_TYPE = "function"`: Renders the same page with an error message if validation fails.

FILE: `app.py`
`EXACT_FUNCTION = "process_form"`, `EXACT_TYPE = "route logic"`:
- Calls `validate_form_data()` with `form.data`.
- If valid, calls `update_item_quantity()` and `redirect_to_main_page()`.
- If invalid, calls `handle_invalid_input()` and `render_error_page()`.

FILE: `sqlite3` (via `app.py`)
`EXACT_FUNCTION = "fetch_item_by_id"`, `EXACT_TYPE = "database query"`: Retrieves the item with the given `item_id` from the `items` table.

FILE: `FlaskWTFCustomForm` (via `app.py`)
`EXACT_FUNCTION = "ADD_STOCK_FORM"`, `EXACT_TYPE = "form class"`: Defines the form with fields `item_id` and `quantity`.

FILE: `templates/index.html`
`EXACT_NAME = "error_message"`: `EXACT_TYPE = "dynamic HTML element"`: Displays error messages if validation fails.
