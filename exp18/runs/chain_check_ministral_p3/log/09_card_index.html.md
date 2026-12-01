# 09_card_index.html  (47 s, prompt 2334 t, answer 1612 t)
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

The file: templates/index.html
What goes into it:
- (1.1.1) FILE: templates/index.html EXACT_NAME = "error_message": EXACT_TYPE = "dynamic HTML element": Displays error messages if validation fails.
- (1.1.2) FILE: templates/index.html NEW <!DOCTYPE html> <html lang="en"> <head> <meta charset="UTF-8"> <meta name="viewport" content="width=device-width, initial-scale=1.0"> <title>Inventory Management</title> </head> <body> <h1>Inventory Management</h1> <form method="POST" action="/add_stock"> <div> <label for="item_id">Item ID:</label> <input type="text" id="item_id" name="item_id" placeholder="Item ID" 
- (1.1.2) FILE: templates/index.html <style> .error { color: red; } .success { color: green; } </style>;
- (1.1.2) FILE: templates/index.html <div id="error-message" class="error"></div>;
- (1.1.2) FILE: templates/index.html <div id="success-message" class="success"></div>;
- (1.1.3) FILE: templates/index.html EXACT_NAME = "error_message", EXACT_TYPE = "dynamic_content", adds error message to the page if validation fails.
- (1.1.4) FILE: templates/index.html EXACT_NAME = "error_message_div" (NEW) is added to display error messages dynamically.
- (1.1.5) FILE: templates/index.html NEW: <p id="success_message" style="display:none;">Stock updated successfully. Redirecting to inventory page...</p> NEW: <p id="error_message" style="display:none;">Error: Invalid item ID or quantity. Please try again.</p>

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
ITEM: KEY ID; HAS_COLUMN NAME, QUANTITY, UNIT, LOW_THRESHOLD
ADD_STOCK: ROUTE POST /add_stock, POST /ADD_STOCK; OUT redirect /; SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE; UPDATES INVENTORY_DB; PERFORMS UPDATE_QUANTITY; AFFECTS INVENTORY_DB; TRIGGERS ADD_STOCK_ACTION
ITEM_ID: SAME_AS ID; TYPE TEXT, INTEGER, TEXT, INTEGER; IN INVENTORY_DB; CHECKS_IF VALID_ITEM_ID; VALIDATES EXIST_IN_DB; EXISTS_IN INVENTORY_DB; MUST_EXIST_IN INVENTORY_DB; EXISTS_IN_DB TRUE
INVENTORY: TABLE INVENTORY
FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, SERVER
ADD_STOCK_FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, USE_STOCK_ROUTE
ERROR_MESSAGE: DISPLAYS_ON SAME_PAGE; SHOWS_ON SAME_PAGE; DISPLAYS INVALID_INPUT; DISPLAYED_IF INVALID_INPUT; LOGGED_FOR FURTHER_INVESTIGATION
INVENTORY_PAGE: DISPLAYS INVENTORY_TABLE; SAME_AS PAGE_SHOPPING_LIST
FORM_VALIDATION: CHECKS USER_INPUT, CLIENT_SIDE_VALIDATION, SERVER_SIDE_VALIDATION
INVENTORY_FORM: HAS ITEM_ID, QUANTITY
QUANTITY: TYPE NUMBER, INTEGER, NUMBER, INTEGER; MIN 0; CHECKS_IF VALID_QUANTITY; VALIDATES GREATER_THAN_OR_EQUAL_TO_ZERO, MIN_0; VALIDATE GREATER_THAN_OR_EQUAL_TO_ZERO
INVALID_INPUT: DISPLAYS ERROR_MESSAGE
Other agreed names: ADD_STOCK_ACTION, VALIDATION, INVENTORY_DB, INVENTORY_HTML, HTML_PAGE, ACTION, INVALID_FORM, ITEM_QUANTITY, ERROR, DISPLAY_ERROR_MESSAGE, LOW_THRESHOLD, RESPONSES, SUBMIT_BUTTON, SERVER_SIDE_PROCESSING, INVENTORY_TABLE (+79 more)

## answer
### **File: `templates/index.html`**

---

#### **Imports & Static Elements**
1.1.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "DOCTYPE_DECLARATION"**
     - **EXACT_TYPE = "HTML Declaration"**
     - **EXACT_VALUE = `<!DOCTYPE html>`**
     - **EXACT_PLACEMENT = "Top of file, before `<html>`"**

1.1.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "HTML_TAG"**
     - **EXACT_TYPE = "Root HTML Element"**
     - **EXACT_VALUE = `<html lang="en">`**
     - **EXACT_ATTRIBUTES = `{"lang": "en"}`**
     - **EXACT_PLACEMENT = "Immediately after `<!DOCTYPE html>`"**

1.1.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "HEAD_TAG"**
     - **EXACT_TYPE = "HTML Head Element"**
     - **EXACT_VALUE = `<head>`**
     - **EXACT_PLACEMENT = "Inside `<html>`"**

1.1.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "META_CHARSET"**
     - **EXACT_TYPE = "Meta Tag"**
     - **EXACT_VALUE = `<meta charset="UTF-8">`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.5 **FILE:** `templates/index.html`
   - **EXACT_NAME = "META_VIEWPORT"**
     - **EXACT_TYPE = "Meta Tag"**
     - **EXACT_VALUE = `<meta name="viewport" content="width=device-width, initial-scale=1.0">`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.6 **FILE:** `templates/index.html`
   - **EXACT_NAME = "TITLE_TAG"**
     - **EXACT_TYPE = "Title Tag"**
     - **EXACT_VALUE = `<title>`**
     - **EXACT_CONTENT = `Inventory Management`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.7 **FILE:** `templates/index.html`
   - **EXACT_NAME = "BODY_TAG"**
     - **EXACT_TYPE = "HTML Body Element"**
     - **EXACT_VALUE = `<body>`**
     - **EXACT_PLACEMENT = "Inside `<html>`"**

1.1.8 **FILE:** `templates/index.html`
   - **EXACT_NAME = "STYLE_TAG"**
     - **EXACT_TYPE = "CSS Inline Tag"**
     - **EXACT_VALUE = `<style>`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.9 **FILE:** `templates/index.html`
   - **EXACT_NAME = "CSS_STYLES"**
     - **EXACT_TYPE = "CSS Rules"**
     - **EXACT_CONTENT = `.error { color: red; } .success { color: green; }`**
     - **EXACT_PLACEMENT = "Inside `<style>`"**

---

#### **Dynamic Error/Success Messages**
1.2.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_DIV"**
     - **EXACT_TYPE = "Dynamic Error Container"**
     - **EXACT_VALUE = `<div id="error_message" class="error"></div>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_DIV"**
     - **EXACT_TYPE = "Dynamic Success Container"**
     - **EXACT_VALUE = `<div id="success_message" class="success"></div>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_TEXT"**
     - **EXACT_TYPE = "Dynamic Error Text"**
     - **EXACT_VALUE = `<p id="error_message" style="display:none;">Error: Invalid item ID or quantity. Please try again.</p>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_TEXT"**
     - **EXACT_TYPE = "Dynamic Success Text"**
     - **EXACT_VALUE = `<p id="success_message" style="display:none;">Stock updated successfully. Redirecting to inventory page...</p>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

---

#### **Form for Adding Stock**
1.3.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "FORM_TAG"**
     - **EXACT_TYPE = "HTML Form"**
     - **EXACT_VALUE = `<form method="POST" action="/add_stock">`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.3.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ITEM_ID_INPUT"**
     - **EXACT_TYPE = "Input Field"**
     - **EXACT_VALUE = `<input type="text" name="item_id" placeholder="Item ID" required>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

1.3.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "QUANTITY_INPUT"**
     - **EXACT_TYPE = "Input Field"**
     - **EXACT_VALUE = `<input type="number" name="quantity" placeholder="Quantity" required>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

1.3.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUBMIT_BUTTON"**
     - **EXACT_TYPE = "Submit Button"**
     - **EXACT_VALUE = `<button type="submit">Add Stock</button>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

---

#### **Dynamic Error Handling Logic**
1.4.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_DISPLAY"**
     - **EXACT_TYPE = "Conditional Rendering"**
     - **EXACT_LOGIC = `If validation fails, display <p id="error_message">`**
     - **EXACT_PLACEMENT = "Inside `<body>` (after form)"**

1.4.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_DISPLAY"**
     - **EXACT_TYPE = "Conditional Rendering"**
     - **EXACT_LOGIC = `If stock update succeeds, show <p id="success_message">`**
     - **EXACT_PLACEMENT = "Inside `<body>` (after form)"**

---
#### **Dependencies**
- **Uses:** `templates/index.html` (self-contained HTML structure).
- **Relies on:** `FlaskWTFCustomForm` (for form validation logic in `app.py`).
- **Affects:** `ADD_STOCK_ROUTE` (POST `/add_stock`) for form submission.
