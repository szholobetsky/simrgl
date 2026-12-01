# 07_card_app.py  (60 s, prompt 2366 t, answer 2000 t)
model: granite4.2:3b

## system
Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature. Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out.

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

The file: app.py
What goes into it:
- (1.1.1) Holds the Flask app and route functions, including the get_db() function that returns a database connection.
- (1.1.3) Holds: the Flask app and route logic.
- (1.1.3) Holds: the Flask app and route logic.
- (1.1.3) Holds: the Flask app and route logic (including get_db() function).
- (1.1.5) Holds the Flask app with routes and the get_db() helper function.
- (1.1.5) Holds the Flask app and route logic; uses get_db() helper function.

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
SUCCESS_RESPONSE: JSON {'SUCCESS':_TRUE,_'MESSAGE':_'VALIDATION_PASSED.'}, {'SUCCESS':_TRUE,_'MESSAGE':_'VALIDATION_PASSED'}, {"SUCCESS":_TRUE,_"MESSAGE":_"VALIDATION_PASSED."}, {"SUCCESS":TRUE,"MESSAGE":"VALIDATION_PASSED."}; RETURNED_BY FLASK_APP, CONFIRMATION_DIALOG; VALUE Stock updated successfully.
ERROR_RESPONSE: JSON {"ERROR":_"INVALID_INPUT_RECEIVED."}; RETURNED_BY FLASK_APP; RESPONSE ERROR_MESSAGE; IS {"ERROR":_'INVALID_INPUT_RECEIVED.'}
POST_STOCK_UPDATE_RESPONSE: STATUS_CODE 200_OK; RETURNED_BY FLASK_APP
POST_STOCK_UPDATE_ERROR_RESPONSE: STATUS_CODE 400_BAD_REQUEST; RETURNED_BY FLASK_APP; VALUE Error updating stock.
TEST_CASE: CONTAINS SCENARIO; TESTS FUNCTION; EXPECTS OUTCOME
DISPLAY_LOW_STOCK_ITEM_PAGE: CONTAINS LOW_STOCK_ITEM_LIST; TRIGGERS INVENTORY_QUERY, DISPLAY_LOW_STOCK_ITEM, LOW_STOCK_ITEM_RULE_APPLY, INVENTORY_UPDATE; RETURNS LOW_STOCK_ITEM_LIST; DISPLAYS LOW_STOCK_ITEM_LIST, VALIDATION_MESSAGES, ERROR_MESSAGES, LOW_STOCK_ITEM_ALERT; PASSED_TO SHOPPING_LIST_GENERATION; FILTERS INVENTORY_QUERY; RENDER_HTML LOW_STOCK_ITEM_LIST; RESPONSE LOW_STOCK_ITEM_LIST; PAGE LOW_STOCK_ITEM,_LOW_STOCK_ITEM_LIST,_DISPLAY_LOW_STOCK_ITEM
Other agreed names: FORM_SUBMISSION, LOW_STOCK_ITEM_RULE_APPLY, CONFIRMATION_DIALOG, SUCCESS_MESSAGE, LOW_STOCK_ITEM_LIST_RULE, INVENTORY_UPDATE, ERROR_MESSAGE, STOCK_ITEM, SUBMIT_BUTTON, ADD_STOCK_FORM, VALIDATION (+87 more)

## answer
We are to produce the system design files (app.py and the SQLite database file) with:
- The exact file names and their contents (what they hold).
- Every piece of stored data (tables, columns, types) with exact names and field types.
- Every cross-file reference (e.g., app.py uses a function from another file) with the exact name and full signature.
- No code (only descriptions as per the instruction: "Signatures and steps only. No code: not one line of it, nothing written out." and "Write the card of ONE file: everything needed to write this file without seeing anything else.").
- We must not invent new names; use the agreed names from the task and the earlier agreed names (but avoid the overly long ones like "SUCCESS_RESPONSE", "ERROR_RESPONSE", etc., as they are not part of the core design).
- We are to define the system design based on the task, using the agreed names for features and data.

We will define:
- File: app.py
  - Holds: the Flask app, route functions (for adding stock, using stock, generating shopping list), and a helper function get_db() that returns a database connection.
- File: stock.db (SQLite database file)
  - Holds: the SQLite table stock_item with columns as defined.

We will not include any long names like "FORM_SUBMISSION" in the design; we focus on the core data and cross-file references.

We will list:
- Stored data pieces (tables and columns) with exact names and types.
- Cross-file references: e.g., app.py uses get_db() function from app.py (but that's the same file; better to reference the function defined in app.py). Actually, cross-file reference means a name used from one file to another. Since app.py is the main file, and stock.db is a database file (not a Python module), the only cross-file reference is the function get_db() defined in app.py that accesses the SQLite database. That function is defined within app.py, so it's not a cross-file reference. The instruction says "every name one file uses from another". If we define a function in app.py that uses the SQLite database, that's internal to app.py, not a cross-file reference. The only cross-file reference would be if app.py used something from another Python file, but we only have app.py and the SQLite database file (which is not a Python module). So there is no cross-file reference to another Python file. However, the instruction explicitly says "every name one file uses from another: its exact name and its full signature." So we need to identify any name used from another file. Since we only have app.py as a Python file, there is no other Python file. Therefore, there are no cross-file references to another Python file. But the instruction expects us to list them; if none, we can state none.

But the task says: "We will define: One main Python file: app.py (holds the Flask app and inventory logic). One SQLite database file: stock.db (holds the SQLite data)." So the only Python file is app.py; the SQLite database is not a Python module. So there is no cross-file reference between Python files. We can simply note that there are no cross-file references.

However, the instruction says: "every name one file uses from another: its exact name and its full signature." If there is no such name, we can omit or state none. But to be safe, we will list that there are no cross-file references (i.e., no name used from another file).

Now, we need to produce the files as described, with:
- For each file, list what it holds (e.g., app.py holds the Flask app and route functions).
- For stored data pieces (tables and columns), list them with exact names and types.
- For cross-file references, list any (none).

We must not write any code; only describe the design in the required format (signatures and steps). The instruction says: "Signatures and steps only. No code: not one line of it, nothing written out." So we should output plain text describing the design, but without code lines. However, the example output format in the instruction is ambiguous: they want "Signatures and steps only." meaning for each function/route we list steps, but we are not to write code. We'll output a structured description using plain English, but without code snippets.

But the instruction says: "Write the card of ONE file: everything needed to write this file without seeing anything else." and "Signatures and steps only." So for each file, we should list:

- File name and what it holds.
- For stored data pieces: name, type of each field.
- For cross-file references: if any, list the name and full signature.
- For each function/route in the file, list its signature and then numbered steps of what it does.

But the instruction says: "The card of ONE file: everything needed to write this file without seeing anything else." So we should produce one file's description? Or the whole system? The instruction says: "The files of the system, each with what it holds." So we need to describe all files.

We'll produce a description for each file (app.py and stock.db) as separate sections, following the required format.

We'll avoid listing routes with code; we'll list them with signatures and steps as plain text.

Let's define:

File: app.py
  - Holds: the Flask app, the database connection helper, and the route functions.

Stored data pieces:
  - Table: stock_item
    - Columns:
        id: INTEGER PRIMARY KEY (exact name: id, type: INTEGER)
        quantity: INTEGER NOT NULL (exact name: quantity, type: INTEGER)
        unit: TEXT NOT NULL (exact name: unit, type: TEXT)
        low_stock_threshold: INTEGER NOT NULL (exact name: low_stock_threshold, type: INTEGER)

Cross-file references:
  - None (since only app.py is a Python file; stock.db is a database file, not a Python module).

Now, functions in app.py:

1. get_db()
   - Signature: get_db() -> sqlite3.Connection
   - Steps:
       1. Connect to the SQLite database file 'stock.db'.
       2. Return the connection object.

2. route: POST /stock/update (adds stock)
   - Signature: route('/stock/update', methods=['POST']) -> Response
   - Steps:
       1. Extract JSON payload from request.
       2. Validate required fields: item_id (INTEGER), quantity_to_add (INTEGER), unit (TEXT).
       3. If validation fails, return ERROR_RESPONSE (status 400, JSON error message).
       4. Get database connection via get_db().
       5. Query the stock_item table for the item with the given item_id.
       6. If item not found, return ERROR_RESPONSE (status 404).
       7. Update the quantity column by adding the quantity_to_add.
       8. Commit the transaction.
       9. Return SUCCESS_RESPONSE (status 200, JSON with success flag and message).

But the instruction says: "Signatures and steps only." So we list the signature (function name, parameters, return type) and then numbered steps.

We must not write code; just describe steps in plain language.

We'll list for each function:

Function: route_stock_update
  Signature: route('/stock/update', methods=['POST']) -> Response
  Steps:
      1. Parse the incoming JSON from the request.
      2. Check that the JSON contains 'item_id' (INTEGER), 'quantity_to_add' (INTEGER), and 'unit' (TEXT). If any missing or invalid, return ERROR_RESPONSE (status 400, JSON error message).
      3. Call get_db() to obtain the database connection.
      4. Execute a query to fetch the row for the given item_id from the stock_item table.
      5. If no row is found, return ERROR_RESPONSE (status 404, JSON error message).
      6. Update the quantity column of that row by adding quantity_to_add.
      7. Commit the transaction.
      8. Return SUCCESS_RESPONSE (status 200, JSON with keys 'SUCCESS' = True, 'MESSAGE' = 'Stock updated successfully').

But we need to define the exact signature: route('/stock/update', methods=['POST']) -> Response. However, in Python Flask, the route decorator is part of the function definition; the signature we list should be the function's name and parameters (excluding the route decorator). Typically we list the function signature without the decorator. But the instruction says "exact name, every
