# 11_card_inventory.db  (34 s, prompt 2002 t, answer 1185 t)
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

The file: inventory.db
What goes into it:
- (1.1.3) FILE: app.py EXACT_FUNCTION = "connect_db", EXACT_TYPE = "function", creates a connection to the SQLite database (inventory.db).

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
APP: STORAGE one SQLite file inventory.db
INVENTORY: TABLE INVENTORY
INVENTORY_DB: AFFECTS ITEM_QUANTITY; STORES ITEM_QUANTITY; RETURNS LOW_STOCK_ITEMS
SERVER_SIDE_PROCESSING: UPDATES INVENTORY; SAME_AS UPDATES_INVENTORY; AFFECTS INVENTORY_DB
INVENTORY_TABLE: HAS_COLUMN ID, QUANTITY, LOW_THRESHOLD, ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD; SAME_AS INVENTORY; HAS ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD; CONTAINS ITEM_ID, QUANTITY, LOW_THRESHOLD, NAME, UNIT; SHOWS ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD, LOW_STOCK_ITEMS; DISPLAYS LOW_STOCK_ITEMS; FILTERS LOW_STOCK_ITEMS
UPDATE_QUANTITY: AFFECTS INVENTORY_DB
ADD_STOCK: ROUTE POST /add_stock, POST /ADD_STOCK; OUT redirect /; SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE; UPDATES INVENTORY_DB; PERFORMS UPDATE_QUANTITY; AFFECTS INVENTORY_DB; TRIGGERS ADD_STOCK_ACTION
ITEM_ID: SAME_AS ID; TYPE TEXT, INTEGER, TEXT, INTEGER; IN INVENTORY_DB; CHECKS_IF VALID_ITEM_ID; VALIDATES EXIST_IN_DB; EXISTS_IN INVENTORY_DB; MUST_EXIST_IN INVENTORY_DB; EXISTS_IN_DB TRUE
INVENTORY_UPDATE: CHECKS VALID_DATA; AFFECTS INVENTORY_DB, DATABASE
ITEM_QUANTITY: DECREASED_BY QUANTITY
SERVER_PROCESSING: UPDATES INVENTORY_DB
Other agreed names: SERVER, ADD_STOCK_ACTION, DATABASE_UPDATE, ADD_STOCK_PROCESSOR, USE_STOCK_ACTION, DECREMENT_QUANTITY, SERVER_PROCESSOR, VALID_FORM, SERVER_SIDE_PROCESSOR, VIEW_SHOPPING_LIST, LOW_STOCK_ITEMS, REDIRECT_RESPONSE (+83 more)

## answer
### **File:** `inventory.db`
---
#### **Imports:**
- `EXACT_NAME = "sqlite3"`, `EXACT_TYPE = "module"` from `sqlite3`.

---

#### **Database Operations:**
1. **(1.1.1) EXACT_FUNCTION = "create_connection"**
   - `EXACT_NAME = "connect_db"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "sqlite3.Connection"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "db_name"`, `EXACT_TYPE = "str"`, `EXACT_VALUE = "inventory.db"`.
   - **Steps:**
     1. Opens a connection to the SQLite database file `inventory.db`.
     2. Returns a connection object for further database operations.

---

#### **Table Creation:**
2. **(1.1.2) EXACT_FUNCTION = "create_table_if_not_exists"**
   - `EXACT_NAME = "create_table"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "None"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
     - `EXACT_PARAMETER = "table_name"`, `EXACT_TYPE = "str"`, `EXACT_VALUE = "items"`.
   - **Steps:**
     1. Checks if the `items` table already exists in the database.
     2. If not, creates the `items` table with the following schema:
        - `EXACT_NAME = "item_id"`, `EXACT_TYPE = "INTEGER"`, `EXACT_ATTRIBUTE = "PRIMARY KEY"`.
        - `EXACT_NAME = "name"`, `EXACT_TYPE = "TEXT"`.
        - `EXACT_NAME = "quantity"`, `EXACT_TYPE = "INTEGER"`.
        - `EXACT_NAME = "unit"`, `EXACT_TYPE = "TEXT"`.
        - `EXACT_NAME = "low_stock_threshold"`, `EXACT_TYPE = "INTEGER"`.
     3. Commits the transaction to ensure the table is saved.

---

#### **Database Query Functions:**
3. **(1.1.3) EXACT_FUNCTION = "fetch_low_stock_items"**
   - `EXACT_NAME = "fetch_low_stock_items"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "list[dict]"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
   - **Steps:**
     1. Executes the SQL query:
        ```sql
        SELECT item_id, name, quantity, unit, low_stock_threshold
        FROM items
        WHERE quantity < low_stock_threshold;
        ```
     2. Returns a list of dictionaries, each representing a low-stock item with keys:
        - `EXACT_KEY = "item_id"`, `EXACT_TYPE = "int"`.
        - `EXACT_KEY = "name"`, `EXACT_TYPE = "str"`.
        - `EXACT_KEY = "quantity"`, `EXACT_TYPE = "int"`.
        - `EXACT_KEY = "unit"`, `EXACT_TYPE = "str"`.
        - `EXACT_KEY = "low_stock_threshold"`, `EXACT_TYPE = "int"`.

---

#### **Database Update Functions:**
4. **(1.1.4) EXACT_FUNCTION = "update_item_quantity"**
   - `EXACT_NAME = "update_item_quantity"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "bool"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
     - `EXACT_PARAMETER = "item_id"`, `EXACT_TYPE = "int"`, `EXACT_VALUE = "ITEM_ID"`.
     - `EXACT_PARAMETER = "new_quantity"`, `EXACT_TYPE = "int"`, `EXACT_VALUE = "QUANTITY"`.
   - **Steps:**
     1. Executes the SQL query:
        ```sql
        UPDATE items
        SET quantity = quantity + new_quantity
        WHERE item_id = item_id;
        ```
     2. Commits the transaction.
     3. Returns `True` if the update was successful, `False` otherwise.

---

#### **Database Close Function:**
5. **(1.1.5) EXACT_FUNCTION = "close_connection"**
   - `EXACT_NAME = "close_connection"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "None"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
   - **Steps:**
     1. Closes the database connection.
     2. No return value.

---
### **Dependencies:**
- Uses `EXACT_NAME = "connect_db"`, `EXACT_TYPE = "function"` from `app.py` (for connection).
- Uses `EXACT_NAME = "fetch_low_stock_items"`, `EXACT_TYPE = "function"` from `SERVER_SIDE_PROCESSING`.
- Uses `EXACT_NAME = "update_item_quantity"`, `EXACT_TYPE = "function"` from `SERVER_PROCESSING`.
