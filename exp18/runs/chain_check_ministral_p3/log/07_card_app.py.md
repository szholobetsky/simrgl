# 07_card_app.py  (67 s, prompt 3122 t, answer 2000 t)
model: ministral-3:3b

## system
Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature, written as
<that file's or class's name>.<member>(<arguments>). Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out.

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

The file: app.py
What goes into it:
- (1.1.1) FILE: app.py EXACT_FUNCTION = "add_stock_route", EXACT_TYPE = "route handler", EXACT_METHOD = "POST": EXACT_NAME = "/add_stock", EXACT_TYPE = "endpoint"
- (1.1.1) FILE: app.py EXACT_FUNCTION = "validate_form_data", EXACT_TYPE = "function": Checks if item_id exists in the database and quantity is a valid integer.
- (1.1.1) FILE: app.py EXACT_FUNCTION = "update_item_quantity", EXACT_TYPE = "function": Increases the quantity of the specified item_id by the submitted quantity.
- (1.1.1) FILE: app.py EXACT_FUNCTION = "redirect_to_main_page", EXACT_TYPE = "function": Redirects the user to "/" after processing the form.
- (1.1.1) FILE: app.py EXACT_FUNCTION = "handle_invalid_input", EXACT_TYPE = "function": Sets an error message for invalid inputs (e.g., non-existent item_id or invalid quantity).
- (1.1.1) FILE: app.py EXACT_FUNCTION = "render_error_page", EXACT_TYPE = "function": Renders the same page with an error message if validation fails.
- (1.1.1) FILE: app.py EXACT_FUNCTION = "process_form", EXACT_TYPE = "route logic": - Calls validate_form_data() with form.data. - If valid, calls update_item_quantity() and redirect_to_main_page(). - If invalid, calls handle_invalid_input() and render_error_page().
- (1.1.1) FILE: sqlite3 (via app.py) EXACT_FUNCTION = "fetch_item_by_id", EXACT_TYPE = "database query": Retrieves the item with the given item_id from the items table.
- (1.1.1) FILE: FlaskWTFCustomForm (via app.py) EXACT_FUNCTION = "ADD_STOCK_FORM", EXACT_TYPE = "form class": Defines the form with fields item_id and quantity.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "add_stock_route", EXACT_TYPE = "function", adds POST handler for /add_stock route with validation and database update logic.
- (1.1.3) FILE: app.py EXACT_NAME = "add_stock_route", EXACT_TYPE = "route", maps /add_stock to the function.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "validate_input", EXACT_TYPE = "function", extracts item_id and quantity from POST data.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "get_item", EXACT_TYPE = "function", queries the items table for the item with the given item_id.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "update_quantity", EXACT_TYPE = "function", updates the quantity of the item by adding the provided quantity.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "commit_transaction", EXACT_TYPE = "function", commits the database changes.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "redirect_to_main", EXACT_TYPE = "function", redirects to / with HTTP 302 status.
- (1.1.3) FILE: app.py EXACT_FUNCTION = "handle_invalid_input", EXACT_TYPE = "function", displays error message if validation fails (HTTP 200).
- (1.1.3) FILE: app.py EXACT_FUNCTION = "add_stock_route", EXACT_TYPE = "function", includes: - EXACT_FUNCTION = "validate_input", EXACT_TYPE = "call", - EXACT_FUNCTION = "get_item", EXACT_TYPE = "call", - EXACT_FUNCTION = "update_quantity", EXACT_TYPE = "call", - EXACT_FUNCTION = "commit_transaction", EXACT_TYPE = "call", - EXACT_FUNCTION = "redirect_to_main", EXACT_TYPE = "call" if valid, - EXACT_FUNCTION
- (1.1.3) EXACT_FUNCTION = "render_template", EXACT_TYPE = "function", includes index.html in the / route response.
- (1.1.4) FILE: app.py EXACT_FUNCTION = "validate_and_update_stock" is called with item_id and quantity parameters, ensuring item_id is an integer and quantity is non-negative.
- (1.1.4) FILE: app.py EXACT_FUNCTION = "update_item_quantity" is called with item_id, quantity to add to the existing stock.
- (1.1.4) FILE: app.py EXACT_FUNCTION = "redirect_to_main_inventory_page" is called to redirect the user to / after successful stock update.
- (1.1.4) FILE: app.py EXACT_FUNCTION = "render_error_message" is called with an error message if validation fails, displaying it on the same page.
- (1.1.5) FILE: app.py NEW: NEW: @app.route('/add_stock', methods=['POST']) NEW: NEW: def add_stock_route(): NEW: NEW: form = ADD_STOCK_FORM(request.form) NEW: NEW: if form.validate(): NEW: NEW: item_id = form.item_id.data NEW: NEW: quantity = int(form.quantity.data) NEW: NEW: cursor.execute("UPDATE items SET quantity = quantity + ? WHERE item_id = ?", (quantity, item_id)) NEW: NEW: db.commit() NEW: NEW: re

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
APP: STORAGE one SQLite file inventory.db
ITEM: KEY ID; HAS_COLUMN NAME, QUANTITY, UNIT, LOW_THRESHOLD
ADD_STOCK: ROUTE POST /add_stock, POST /ADD_STOCK; OUT redirect /; SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE; UPDATES INVENTORY_DB; PERFORMS UPDATE_QUANTITY; AFFECTS INVENTORY_DB; TRIGGERS ADD_STOCK_ACTION
RESPONSES: FORMAT HTML
ITEM_ID: SAME_AS ID; TYPE TEXT, INTEGER, TEXT, INTEGER; IN INVENTORY_DB; CHECKS_IF VALID_ITEM_ID; VALIDATES EXIST_IN_DB; EXISTS_IN INVENTORY_DB; MUST_EXIST_IN INVENTORY_DB; EXISTS_IN_DB TRUE
REDIRECT: TO /, MAIN_INVENTORY_PAGE, INVENTORY_PAGE, ADD_STOCK_FORM; GOES_TO INVENTORY_PAGE; SAME_AS REDIRECT_TO_MAIN_INVENTORY_PAGE
INVENTORY: TABLE INVENTORY
FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, SERVER
ADD_STOCK_FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, USE_STOCK_ROUTE
INVENTORY_TABLE: HAS_COLUMN ID, QUANTITY, LOW_THRESHOLD, ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD; SAME_AS INVENTORY; HAS ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD; CONTAINS ITEM_ID, QUANTITY, LOW_THRESHOLD, NAME, UNIT; SHOWS ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD, LOW_STOCK_ITEMS; DISPLAYS LOW_STOCK_ITEMS; FILTERS LOW_STOCK_ITEMS
HTML_PAGE: STATUS 200_OK
Other agreed names: ADD_STOCK_ROUTE, REDIRECT_RESPONSE, ERROR_MESSAGE, INVENTORY_UPDATE, INVENTORY_PAGE, REDIRECT_TO_MAIN_INVENTORY_PAGE, FORM_VALIDATION, REDIRECT_TO_INVENTORY_PAGE, QUERY_DATABASE, QUERY_PARAMETERS (+85 more)

## answer
**app.py** *(Exact signatures and steps)*

---

### **Imports**
1.1.1 **FILE: app.py** EXACT_FUNCTION = "import_flask", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from flask import Flask"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "Flask"`.

1.1.2 **FILE: app.py** EXACT_FUNCTION = "import_sqlite3", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "import sqlite3 as db"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "sqlite3"`.

1.1.3 **FILE: app.py** EXACT_FUNCTION = "import_flask_wtf", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from flask_wtf import FlaskForm"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "FlaskForm"`.

1.1.4 **FILE: app.py** EXACT_FUNCTION = "import_WTF", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from wtforms import StringField, IntegerField"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "WTForms"`.

---

### **Database Setup**
1.1.5 **FILE: app.py** EXACT_FUNCTION = "initialize_database", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.5.1 Opens `inventory.db` with `EXACT_NAME = "db"`, `EXACT_TYPE = "connection"`, `EXACT_METHOD = "connect"`, `EXACT_PARAMETERS = (":memory:" or file path)`.
     1.1.5.2 Calls `EXACT_FUNCTION = "create_table"`, `EXACT_TYPE = "function"`, on `EXACT_NAME = "items"`, `EXACT_TYPE = "table"`:
       - Uses `EXACT_FUNCTION = "cursor.execute"`, `EXACT_TYPE = "execute"`, `EXACT_PARAMETERS = ("CREATE TABLE IF NOT EXISTS items ("` + `"item_id INTEGER PRIMARY KEY, "` + `"name TEXT, "` + `"quantity INTEGER, "` + `"unit TEXT, "` + `"low_stock_threshold INTEGER)"`).
     1.1.5.3 Commits changes with `EXACT_FUNCTION = "db.commit"`, `EXACT_TYPE = "commit"`.

---

### **Form Definition**
1.1.6 **FILE: app.py** EXACT_FUNCTION = "define_ADD_STOCK_FORM", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.6.1 Defines `EXACT_NAME = "ADD_STOCK_FORM"`, `EXACT_TYPE = "form class"`, inheriting from `EXACT_NAME = "FlaskForm"`, `EXACT_TYPE = "class"`.
     1.1.6.2 Adds `EXACT_NAME = "item_id"`, `EXACT_TYPE = "field"`, with `EXACT_FUNCTION = "StringField"`, `EXACT_TYPE = "field type"`, `EXACT_PARAMETERS = ("Item ID",)`.
     1.1.6.3 Adds `EXACT_NAME = "quantity"`, `EXACT_TYPE = "field"`, with `EXACT_FUNCTION = "IntegerField"`, `EXACT_TYPE = "field type"`, `EXACT_PARAMETERS = ("Quantity",)`.
     1.1.6.4 Returns `EXACT_NAME = "ADD_STOCK_FORM"`, `EXACT_TYPE = "form class"`.

---

### **Route Handlers**
1.1.7 **FILE: app.py** EXACT_FUNCTION = "setup_routes", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.7.1 Registers `EXACT_NAME = "main_inventory_page"`, `EXACT_TYPE = "route"`, with `EXACT_METHOD = "GET"`, `EXACT_PARAMETERS = ("/",)`.
     1.1.7.2 Registers `EXACT_NAME = "add_stock_route"`, `EXACT_TYPE = "route"`, with `EXACT_METHOD = "POST"`, `EXACT_PARAMETERS = ("/add_stock",)`.
     1.1.7.3 Calls `EXACT_FUNCTION = "render_template"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("index.html",)` for `EXACT_NAME = "main_inventory_page"`, `EXACT_TYPE = "route"`.

---

#### **`/add_stock` (POST) Route**
1.1.8 **FILE: app.py** EXACT_FUNCTION = "add_stock_route", EXACT_TYPE = "route handler":
   - Takes `EXACT_NAME = "request"`, `EXACT_TYPE = "request object"` as parameter.
   - Returns `None`.
   - Steps:
     1.1.8.1 Calls `EXACT_FUNCTION = "validate_form_data"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("request.form",)`.
       - Returns `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`, `EXACT_VALUE = "True"` if valid, else `EXACT_VALUE = "False"`.
     1.1.8.2 If `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`, `EXACT_VALUE = "True"`:
       1.1.8.2.1 Calls `EXACT_FUNCTION = "update_item_quantity"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("item_id", "quantity")`, where `item_id` and `quantity` are extracted from `request.form`.
       1.1.8.2.2 Calls `EXACT_FUNCTION = "commit_transaction"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("db",)`.
       1.1.8.2.3 Calls `EXACT_FUNCTION = "redirect_to_main_inventory_page"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("/",)`.
     1.1.8.3 Else (invalid form):
       1.1.8.3.1 Calls `EXACT_FUNCTION = "handle_invalid_input"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("error_message",)`.
       1.1.8.3.2 Returns `EXACT_NAME = "render_error_page"`, `EXACT_TYPE = "response"`, `EXACT_PARAMETERS = ("index.html",)` with `EXACT_NAME = "error_message"`.

---

#### **`validate_form_data`**
1.1.9 **FILE: app.py** EXACT_FUNCTION = "validate_form_data", EXACT_TYPE = "function":
   - Takes `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"` as parameter.
   - Returns `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`.
   - Steps:
     1.1.9.1 Extracts `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, `EXACT_PARAMETERS = ("item_id",)` from `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"`.
     1.1.9.2 Extracts `EXACT_NAME = "quantity"`, `EXACT_TYPE = "value"`, `EXACT_PARAMETERS = ("quantity",)` from `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"`.
     1.1.9.3 Checks if `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, is an integer with `EXACT_FUNCTION = "int(item_id)"`, `EXACT_TYPE = "conversion"`, `EXACT_PARAMETERS = ("item_id",)`.
       - If `EXACT_FUNCTION = "int(item_id)"`, `EXACT_TYPE = "conversion"`, fails, returns `EXACT_VALUE = "False"`.
     1.1.9.4 Checks if `EXACT_NAME = "quantity"`, `EXACT_TYPE = "value"`, is a non-negative integer with `EXACT_FUNCTION = "int(quantity) >= 0"`, `EXACT_TYPE = "check"`, `EXACT_PARAMETERS = ("quantity",)`.
       - If `EXACT_FUNCTION = "int(quantity) >= 0"`, `EXACT_TYPE = "check"`, fails, returns `EXACT_VALUE = "False"`.
     1.1.9.5 Checks if `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, exists in `EXACT_NAME = "items"`, `EXACT_TYPE = "table"` with `EXACT_FUNCTION = "fetch_item_by_id"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("item_id",)`
