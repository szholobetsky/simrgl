# 04_steps_1.1.3  (16 s, prompt 1751 t, answer 581 t)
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

The part 1.1.3:
# EXAMPLE-1.1.3: SQLite Table and Columns

**WHO:** Server-side code

**WHAT:** Implement the `add_stock` action to update the `quantity` of an item in the SQLite database and redirect to the inventory page.

**DEPENDS ON:** none

**DESCRIPTION:**
The `add_stock` action will handle POST requests to the `/add_stock` route. It will update the `quantity` of the specified item by adding the provided `quantity` value. The action will include server-side validation to ensure the `item_id` and `quantity` are provided and are valid integers. If the validation fails, an error message will be displayed on the same page. Upon successful update, the user will be redirected to the main inventory page.

The implementation approach involves:
1. Parsing the incoming request to extract `item_id` and `quantity`.
2. Connecting to the SQLite database and retrieving the item with the given `item_id`.
3. Updating the `quantity` field of the item by adding the provided `quantity`.
4. Committing the changes to the database.
5. Redirecting the user to the main inventory page.

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:** The `quantity` of the specified item should be updated in the database, and the user should be redirected to the main inventory page (HTTP 302 status code with `Location: /`).
- **Exact Invalid-Input Condition and Response:** If the `item_id` is invalid or the `quantity` is not a valid integer, an error message should be displayed on the same page (HTTP 200 status code with an error message).

**BOUNDARIES:**
- **Scope Excluded:** Bulk transactions, multi-user access

## answer
FILE: `app.py`
`EXACT_FUNCTION = "add_stock_route"`, `EXACT_TYPE = "function"`, adds POST handler for `/add_stock` route with validation and database update logic.

FILE: `app.py`
`EXACT_NAME = "add_stock_route"`, `EXACT_TYPE = "route"`, maps `/add_stock` to the function.

FILE: `app.py`
`EXACT_FUNCTION = "validate_input"`, `EXACT_TYPE = "function"`, extracts `item_id` and `quantity` from POST data.

FILE: `app.py`
`EXACT_FUNCTION = "connect_db"`, `EXACT_TYPE = "function"`, creates a connection to the SQLite database (`inventory.db`).

FILE: `app.py`
`EXACT_FUNCTION = "get_item"`, `EXACT_TYPE = "function"`, queries the `items` table for the item with the given `item_id`.

FILE: `app.py`
`EXACT_FUNCTION = "update_quantity"`, `EXACT_TYPE = "function"`, updates the `quantity` of the item by adding the provided `quantity`.

FILE: `app.py`
`EXACT_FUNCTION = "commit_transaction"`, `EXACT_TYPE = "function"`, commits the database changes.

FILE: `app.py`
`EXACT_FUNCTION = "redirect_to_main"`, `EXACT_TYPE = "function"`, redirects to `/` with HTTP 302 status.

FILE: `app.py`
`EXACT_FUNCTION = "handle_invalid_input"`, `EXACT_TYPE = "function"`, displays error message if validation fails (HTTP 200).

FILE: `app.py`
`EXACT_FUNCTION = "add_stock_route"`, `EXACT_TYPE = "function"`, includes:
- `EXACT_FUNCTION = "validate_input"`, `EXACT_TYPE = "call"`,
- `EXACT_FUNCTION = "get_item"`, `EXACT_TYPE = "call"`,
- `EXACT_FUNCTION = "update_quantity"`, `EXACT_TYPE = "call"`,
- `EXACT_FUNCTION = "commit_transaction"`, `EXACT_TYPE = "call"`,
- `EXACT_FUNCTION = "redirect_to_main"`, `EXACT_TYPE = "call"` if valid,
- `EXACT_FUNCTION = "handle_invalid_input"`, `EXACT_TYPE = "call"` otherwise.

FILE: `templates/index.html`
`EXACT_NAME = "error_message"`, `EXACT_TYPE = "dynamic_content"`, adds error message to the page if validation fails.

FILE: `NEW` (No direct decision, but implied)
`app.py`:
`EXACT_FUNCTION = "render_template"`, `EXACT_TYPE = "function"`, includes `index.html` in the `/` route response.
