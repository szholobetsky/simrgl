# 04_steps_1.1.3  (19 s, prompt 2110 t, answer 700 t)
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
We are to produce the system design (files, stored data, cross-file references) based on the given task, without writing full code. We will define the files and data structures as described, using exact names decided now.

We will define:

- File: app.py
  - Holds: the Flask app, route definitions, and database connection handling.

- File: stock.db (SQLite database file)
  - Holds: the SQLite database containing the `stock_item` table.

Stored data pieces (exact names and field types):

- Table: stock_item
  - Fields:
    - id: INTEGER, PRIMARY KEY, AUTOINCREMENT (exact name: id, type: INTEGER)
    - quantity: INTEGER, NOT NULL (exact name: quantity, type: INTEGER)
    - unit: TEXT, NOT NULL (exact name: unit, type: TEXT)
    - low_stock_threshold: INTEGER, NOT NULL (exact name: low_stock_threshold, type: INTEGER)

Cross-file references (names used from one file in another, with exact name and full signature):

- app.py uses a function named get_db() that returns a database connection.
  - Signature: def get_db(): -> sqlite3.Connection

We will not include any other cross-file references.

Now, we list the required output as plain lines (only files and names from decisions, marked NEW if new). The instruction says: "Only files and names from the decisions; a name that is not there only when nothing decided fits, marked NEW."

We have decided on the files and names. We will output the lines as:

FILE: app.py | Holds: the Flask app and route logic.
FILE: stock.db | Holds: the SQLite database file.

But the instruction says: "Output only the lines." and "Every piece of stored data: its exact name, and the exact names and types of its fields." and "Every name one file uses from another: its exact name and its full signature."

We need to output lines that describe the files, stored data, and cross-file references. The example output format in the instruction is not fully specified, but we should output lines like:

FILE: app.py | Holds: the Flask app and route logic.

But the instruction says: "Output only the lines." and "Only files and names from the decisions; a name that is not there only when nothing decided fits, marked NEW."

We'll output three lines: one per file/data piece, following the pattern:

FILE: <file> | <what this step adds to that file, by the decided names>

But the instruction says: "Every piece of stored data: its exact name, and the exact names and types of its fields." and "Every name one file uses from another: its exact name and its full signature."

We should output lines that capture the required information clearly.

We'll produce:

FILE: app.py | Holds: the Flask app and route logic (including get_db() function).
FILE: stock.db | Holds: the SQLite database file containing the stock_item table.

But we also need to list stored data pieces
