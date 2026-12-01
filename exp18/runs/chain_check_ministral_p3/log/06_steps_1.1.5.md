# 06_steps_1.1.5  (8 s, prompt 1740 t, answer 243 t)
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

The part 1.1.5:
# EXAMPLE-1.1.5: User Response

**WHO:** User  
**WHAT:** Submits the Add Stock form  
**DEPENDS ON:** none  

**DESCRIPTION:**  
The user fills out the Add Stock form with the item ID and the quantity to add. Upon submission, the form data is sent to the server via a POST request to the `/ADD_STOCK` route. The server-side processor (`SERVER_SIDE_PROCESSOR`) checks the validity of the form data (`FORM_VALIDATION`). If the data is valid, the server updates the inventory database (`INVENTORY_UPDATE`) by adding the specified quantity to the item's stock. Upon successful processing, the user is redirected to the main inventory page (`REDIRECT_TO_MAIN_INVENTORY_PAGE`). If there are any errors during the validation or processing, the error message is displayed on the same page (`ERROR_HANDLING`). The form includes client-side validation to ensure that the item ID and quantity are valid inputs.

**ACCEPTANCE CRITERIA:**  
- **Success Condition and Response:** The form is submitted with valid item ID and quantity. The server updates the inventory and redirects the user to the main inventory page.
  ```html
  <p>Stock updated successfully. Redirecting to inventory page...</p>
  ```
- **Invalid-Input Condition and Response:** The form is submitted with an invalid item ID or a non-numeric quantity. The server displays an error message on the same page.
  ```html
  <p>Error: Invalid item ID or quantity. Please try again.</p>
  ```

**BOUNDARIES:**  
- **Scope Excluded:** Bulk transactions, multi-user access

## answer
FILE: `templates/index.html`
NEW: `<p id="success_message" style="display:none;">Stock updated successfully. Redirecting to inventory page...</p>`
NEW: `<p id="error_message" style="display:none;">Error: Invalid item ID or quantity. Please try again.</p>`

FILE: `app.py`
NEW: `NEW: @app.route('/add_stock', methods=['POST'])`
NEW: `NEW: def add_stock_route():`
NEW: `NEW: form = ADD_STOCK_FORM(request.form)`
NEW: `NEW: if form.validate():`
NEW: `NEW: item_id = form.item_id.data`
NEW: `NEW: quantity = int(form.quantity.data)`
NEW: `NEW: cursor.execute("UPDATE items SET quantity = quantity + ? WHERE item_id = ?", (quantity, item_id))`
NEW: `NEW: db.commit()`
NEW: `NEW: return redirect(main_inventory_page)`
NEW: `NEW: else:`
NEW: `NEW: error_message = "Invalid item ID or quantity. Please try again."`
NEW: `NEW: return render_template('index.html', error_message=error_message)`
