# 03_steps_1.1.2  (8 s, prompt 1816 t, answer 265 t)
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

The part 1.1.2:
# EXAMPLE-1.1.2: HTML Page or Form

**WHO:** Developer  
**WHAT:** Implement the HTML form for adding stock, which submits data to the `/add_stock` route using the `POST` method.  
**DEPENDS ON:** None  

**DESCRIPTION:**
The HTML form for adding stock will include a text field for entering the item ID and a number input for specifying the quantity of items to add. The form will be submitted to the `/add_stock` route using the `POST` method. The form submission will trigger the `add_stock` action, which will update the item's quantity in the inventory database. After the update, the user will be redirected to the main inventory page.

- **Form Fields:**
  - **Item ID:** Text field, required. Must be a valid integer.
  - **Quantity:** Number input, required. Must be a valid integer greater than 0.

- **Validation:**
  - **Client-Side Validation:** Check if the item ID and quantity are valid integers and that the quantity is greater than 0.
  - **Server-Side Validation:** Ensure that the item ID exists in the database and that the quantity is a valid integer.

- **Error Handling:**
  - If the item ID is invalid or not found, display an error message on the same page.
  - If the quantity is invalid (non-integer or less than 1), display an error message on the same page.
  - If the update is successful, redirect the user to the main inventory page.

**ACCEPTANCE CRITERIA:**
- **Success Condition:**
  - The form is submitted with valid item ID and quantity.
  - The server updates the inventory with the new quantity.
  - The user is redirected to the main inventory page with a success message.

- **Invalid-Input Condition:**
  - The form is submitted with an invalid item ID or quantity.
  - The user remains on the same page with an error message indicating the issue.

**BOUNDARIES:**
- **Out of Scope:** Bulk transactions, multi-user access.

## answer
FILE: `templates/index.html`
NEW `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Inventory Management</title>
</head>
<body>
    <h1>Inventory Management</h1>
    <form method="POST" action="/add_stock">
        <div>
            <label for="item_id">Item ID:</label>
            <input type="text" id="item_id" name="item_id" placeholder="Item ID" required>
        </div>
        <div>
            <label for="quantity">Quantity to Add:</label>
            <input type="number" id="quantity" name="quantity" placeholder="Quantity" required>
        </div>
        <button type="submit">Add Stock</button>
    </form>`;

FILE: `templates/index.html`
`<style>
    .error { color: red; }
    .success { color: green; }
</style>`;

FILE: `templates/index.html`
`<div id="error-message" class="error"></div>`;

FILE: `templates/index.html`
`<div id="success-message" class="success"></div>`;
