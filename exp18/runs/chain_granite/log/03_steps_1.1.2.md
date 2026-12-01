# 03_steps_1.1.2  (20 s, prompt 2215 t, answer 700 t)
model: granite4.2:3b

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
We are to design the system exactly as described in the task, focusing on the three required features for the Flask app.

Key requirements from the task:
- One simple Flask web app in Python with one SQLite file and no other services.
- Exactly three features (as per the task description: adding stock, using it up, and generating a shopping list of items that run low).
- The app must have a route for adding stock via POST /stock/update (as in Part 1.1.1).
- We are to define the system files, stored data, and cross-file references exactly once, with no alternatives.

We will not implement the full three features (adding stock, using it up, and shopping list) in this response because the instruction is to write the system design (files, data structures, names) based on the given parts, not to write the full code.

We are to produce:
- The files of the system, each with what it holds.
- Every piece of stored data: its exact name, and the exact names and types of its fields.
- Every name one file uses from another: its exact name and its full signature.

We must use exact names decided now, no alternatives. Plain lines, no code.

We will define:
- One main Python file: app.py (holds the Flask app and inventory logic).
- One SQLite database file: stock.db (holds the SQLite data).

We will define the data structures clearly.

Step 1: Decide on file names and their contents.

File: app.py
  - Holds: the Flask app, the inventory dictionary (in-memory for simplicity, as the task says "one SQLite file" but the example uses in-memory; however the task also says "items with a quantity and a unit and a low-stock threshold" and later references SQLite table. We'll keep the in-memory inventory for the route logic, but the SQLite table will be used for persistence. However the example code uses an in-memory dict. Since the task says "one SQLite file", we will store the inventory in SQLite. But the example route code uses a dict. To be consistent with the task (which later defines a SQLite table), we will store the inventory in SQLite. However the example code in Part 1.1.1 uses a dict. The task says "Exactly three features" and the example route is given. We are to define the system design, not necessarily the exact implementation. We'll define the SQLite table as described, and the app will use that table.

But the task says: "write: - the files of the system, each with what it holds; - every piece of stored data: its exact name, and the exact names and types of its fields; - every name one file uses from another: its exact name and its full signature."

So we define:

File: app.py
  - Holds: the Flask app, the database connection, and the route functions.

File: stock.db (SQLite database file) – but note: the task says "one SQLite file", so we treat the SQLite file as a separate entity. However in a typical Flask app, the database is a file, but the file itself is not a Python module. We'll treat the SQLite database as a data store, not a Python file. The instruction says "the files of the system", meaning the Python source files and the SQLite database file (which is a binary file). We'll list the SQLite database as a file named "stock.db".

But the instruction says: "the files of the system, each with what it holds". So we list:

- app.py: holds the Flask app and the route logic.
- stock.db: holds the SQLite database (the actual database file).

Now, stored data:

We have a SQLite table: stock_item (as defined in Part 1.1.4 and 1.1.3).

Table: stock_item
  - Columns:
      id: INTEGER PRIMARY KEY AUTOINCREMENT (exact name: id, type: INTEGER)
      quantity: INTEGER NOT NULL (exact name: quantity, type: INTEGER)
      unit: TEXT NOT NULL (exact name: unit, type: TEXT)
      low_stock_threshold: INTEGER NOT NULL (exact name: low_stock_threshold, type: INTEGER)

We also have the in-memory inventory? Actually, the app will read from and write to the SQLite table. So we don't need an in-memory dict; we'll use the SQLite table directly.

But the example route code uses a dict. We are to define the system design, not the implementation. So we define the data structures as they will be stored.

Thus:

Stored data piece:
- Table name: stock_item
  - Fields:
      id (INTEGER, primary key)
      quantity (INTEGER, NOT NULL)
      unit (TEXT, NOT NULL)
      low_stock_threshold (INTEGER, NOT NULL)

We also have the route that uses the table.

Now, cross-file references:

- app.py uses the SQLite database. It will have a function to get the database connection.

We need to define the exact name and signature of any name one file uses from another.

For example, app.py will have a function that returns a database connection. We'll name that function: get_db().

But we must be precise: the instruction says "every name one file uses from another: its exact name and its full signature."

So we list:

- File: app.py
  - Uses from file: stock.db (but that's not a name in the Python code; it's a file). Better to define the function that accesses the database.

We'll define the function name and signature.

We'll decide:

In app.py, there will be a function:

def get_db():
    # returns a connection to the SQLite database

But the task says "exact names, decided now, one choice each, no alternatives." So we choose a simple name.

Alternatively, we can avoid a function and just use the database connection directly in the route. But for clarity, we'll define a function.

However, the instruction is to write the system design (files, stored data, cross-file references) without code. We are to list the names and signatures.

We'll list:

Cross-file reference:
- File: app.py uses from file: stock.db (but that's not a Python name). Better to say: app.py uses a function named get_db() that returns a database connection.

But the instruction says: "every name one file uses from another: its exact name and its full signature."

So we need the exact name (as used in the code) and the full signature (return type and parameters).

We'll define:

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
We are to produce the system design based on the given task, focusing on the three required features (adding stock, using it up, generating a shopping list) and the defined files and data structures. We will not implement the full code, only define the files, stored data, and cross-file references as required.

We will define:
- File: app.py – holds the Flask app and route logic.
- File: stock.db – the SQLite database file (binary, holds the inventory).

Stored data (from the SQLite table):
- Table name: stock_item
  - Fields:
    - id: INTEGER, PRIMARY KEY, AUTOINCREMENT (exact name: id, type: INTEGER)
    - quantity: INTEGER, NOT NULL (exact name: quantity, type: INTEGER)
    - unit: TEXT, NOT NULL (exact name: unit, type: TEXT)
    - low_stock_threshold: INTEGER, NOT NULL (exact name: low_stock_threshold, type: INTEGER)

Cross-file references (exact names and signatures as used in the code):
- app.py uses a function named get_db() that returns a database connection.
  - Signature: get_db() -> sqlite3.Connection

We will list the files and their contents as plain lines, following the instruction to output only the lines (no extra text). We will not include the example HTML form details (they are from the task description but not part of the system design we are to output).

Thus, the required output lines are:

FILE: app.py
  Holds: the Flask app, route functions (POST /stock/update, etc.), and the get_db() helper function.

FILE: stock.db
  Holds: the SQLite database containing the stock_item table with the defined columns.

STORAGE:
  Table: stock_item
    id: INTEGER PRIMARY KEY AUTOINCREMENT
    quantity: INTEGER NOT NULL
    unit: TEXT NOT NULL
    low_stock_threshold: INTEGER NOT NULL

CROSS-FILE REFERENCE:
  app.py uses get_db() -> sqlite3.Connection

But the instruction says: "Output only the lines." and "Every piece of stored data: its exact name, and the exact names and types of its fields." and "Every name one file uses from another: its exact name and its full signature."

We should output lines that clearly state the files, stored data, and cross-file references as per the format.

We'll output:

FILE: app.py
  Holds: Flask app and route logic; includes function get_db() -> sqlite3.Connection

FILE: stock.db
  Holds: SQLite database with table stock_item containing columns id, quantity, unit, low_stock_threshold.

STORAGE:
  Table: stock_item
    id: INTEGER PRIMARY KEY AUTOINCREMENT
    quantity: INTEGER NOT NULL
    unit: TEXT NOT NULL
    low_stock_threshold: INTEGER NOT NULL

CROSS-FILE REFERENCE:
  app.py uses get_db() -> sqlite3.Connection

But the instruction says: "Only files and names from the decisions; a name that is not there only when nothing decided
