# 07_card_app.py  (247 s, prompt 1348 t, answer 1267 t)
model: gemma4:e4b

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
Files:
app.py: Contains the Flask application setup, routes, and business logic for managing the inventory.
templates/index.html: Contains the main HTML template for displaying the inventory and the form for adding stock.

Data:
inventory: SQLite database file storing item stock information.

Cross-File References:
app.py uses templates/index.html for rendering HTML pages.
app.py uses inventory for database operations.

The file: app.py
What goes into it:
- (1.1.1) Add a route for POST /add_stock that processes form data for item_id and quantity, updates the inventory, and redirects to /.
- (1.1.1) Implement logic in the /add_stock route to handle successful stock additions and redirect.
- (1.1.1) Implement error handling in the /add_stock route for invalid input and redirect to /.
- (1.1.2) Implement the /add_stock route to handle POST requests from the new form.
- (1.1.2) Add server-side validation for item ID existence and quantity validity in the /add_stock route.
- (1.1.2) Implement the logic to update the item's quantity in the inventory database upon successful form submission.
- (1.1.2) Implement redirection to the main inventory page upon successful stock addition.
- (1.1.3) Implement the add_stock route to handle POST requests, validate input, update item quantity in inventory, and redirect on success.
- (1.1.3) Add logic to parse item_id and quantity from the request for the /add_stock route.
- (1.1.3) Implement database connection and update query for inventory using item_id and new quantity.
- (1.1.3) Add error handling for invalid item_id or non-integer quantity in the /add_stock route.
- (1.1.3) Add redirection logic to / upon successful stock addition.
- (1.1.4) Implement the logic for handling POST requests to /add_stock to update item stock.
- (1.1.4) Add input validation for item_id (integer) and quantity (non-negative integer) in the /add_stock route.
- (1.1.4) Update the SQLite database by adding the received quantity to the existing stock for the given item_id.
- (1.1.4) Redirect the user to the main inventory page (/) upon successful stock addition.
- (1.1.5) Implement the POST route for /ADD_STOCK to handle stock additions.
- (1.1.5) Implement logic to validate item ID and quantity from the form submission.
- (1.1.5) Implement database logic to update the stock quantity in the inventory SQLite file.
- (1.1.5) Implement redirection logic upon successful stock update.

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
ITEM: KEY ID; HAS_COLUMN NAME, QUANTITY, UNIT, LOW_THRESHOLD
ADD_STOCK: ROUTE POST /add_stock, POST /ADD_STOCK; OUT redirect /; SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE; UPDATES INVENTORY_DB; PERFORMS UPDATE_QUANTITY; AFFECTS INVENTORY_DB; TRIGGERS ADD_STOCK_ACTION
ITEM_ID: SAME_AS ID; TYPE TEXT, INTEGER, TEXT, INTEGER; IN INVENTORY_DB; CHECKS_IF VALID_ITEM_ID; VALIDATES EXIST_IN_DB; EXISTS_IN INVENTORY_DB; MUST_EXIST_IN INVENTORY_DB; EXISTS_IN_DB TRUE
REDIRECT: TO /, MAIN_INVENTORY_PAGE, INVENTORY_PAGE, ADD_STOCK_FORM; GOES_TO INVENTORY_PAGE; SAME_AS REDIRECT_TO_MAIN_INVENTORY_PAGE
ERROR_HANDLING: DISPLAYS_ON SAME_PAGE; DISPLAYS ERROR_MESSAGE; PERFORMS REDIRECT_ON_SUCCESS
INVENTORY: TABLE INVENTORY
FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, SERVER
ADD_STOCK_FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, USE_STOCK_ROUTE
ADD_STOCK_ROUTE: POST /ADD_STOCK; METHOD POST; HANDLES POST_REQUEST, ADD_STOCK_REQUEST; PERFORMS UPDATE_QUANTITY
SERVER_SIDE_VALIDATION: CHECKS FORM_DATA, ITEM_ID, QUANTITY, USER_INPUT, VALID_ITEM_ID, VALID_QUANTITY, FORM_DATA, ITEM_ID, QUANTITY, ITEM_ID, QUANTITY, VALID_ITEM_ID, VALID_QUANTITY, ITEM_ID, QUANTITY
Other agreed names: REDIRECT_ON_SUCCESS, ERROR_HANDLING_LOGIC, INVENTORY_UPDATE, INVENTORY_PAGE, REDIRECT_TO_MAIN_INVENTORY_PAGE, FORM_VALIDATION, SUCCESS_REDIRECT, REDIRECT_TO_INVENTORY_PAGE, QUERY_DATABASE, INVENTORY_FORM, QUANTITY (+85 more)

## answer
## app.py

**Imports:**
1. `from flask import Flask, render_template, request, redirect, url_for`
2. `import sqlite3`
3. `import os`

**Global Variables/Setup:**
1. `app`: A Flask application instance.
2. `DATABASE`: The name of the SQLite database file, "inventory.db".

**Functions/Methods:**

**`create_database()`**
1. Connects to the SQLite database specified by `DATABASE`.
2. Creates the `INVENTORY` table if it does not exist, with the following schema:
    a. `id` (TEXT PRIMARY KEY): The unique item identifier.
    b. `name` (TEXT NOT NULL): The name of the item.
    c. `quantity` (INTEGER NOT NULL): The current stock quantity.
    d. `unit` (TEXT NOT NULL): The unit of measure (e.g., "pcs", "litres").
    e. `low_threshold` (INTEGER NOT NULL): The minimum stock level before flagging.
3. Commits the changes to the database.
4. Closes the database connection.

**`get_db_connection()`**
1. Connects to the SQLite database specified by `DATABASE`.
2. Returns the connection object.

**`get_inventory_data()`**
1. Establishes a connection to the database.
2. Executes a SELECT query to retrieve all columns (`id`, `name`, `quantity`, `unit`, `low_threshold`) from the `INVENTORY` table.
3. Fetches all resulting rows as a list of tuples.
4. Closes the connection.
5. Returns the list of inventory records.

**`add_stock_to_inventory(item_id: str, quantity_to_add: int)`**
1. Establishes a connection to the database.
2. Executes a transaction:
    a. Executes a SELECT query to check if `item_id` exists in the `INVENTORY` table.
    b. If the item exists, it executes an UPDATE query: `UPDATE INVENTORY SET quantity = quantity + ? WHERE id = ?`, using `quantity_to_add` and `item_id`.
    c. If the item does not exist, it raises an exception (or handles it by assuming the calling route validates existence first, but for robustness, it should check). *Assumption based on requirements: The calling route ensures the item exists.*
    d. Commits the transaction.
3. Closes the connection.
4. Returns a boolean indicating success (True).

**`index()`**
1. Decorator: Marks the function as handling GET requests for the root path (`/`).
2. Retrieves the current inventory data by calling `get_inventory_data()`.
3. Renders the `index.html` template, passing the retrieved inventory data to it.
4. Returns the rendered HTML response.

**`add_stock_route()`**
1. Decorator: Marks the function as handling POST requests for the path `/add_stock`.
2. **Server-Side Validation:**
    a. Retrieves `item_id` from `request.form`.
    b. Retrieves `quantity` from `request.form`.
    c. **Validation Check 1 (Presence):** Checks if both `item_id` and `quantity` are present in `request.form`. If not, it sets an error message and skips further processing.
    d. **Validation Check 2 (Type/Format):** Attempts to convert `quantity` to an integer. If conversion fails, it sets an error message and skips.
    e. **Validation Check 3 (Value):** Checks if the resulting integer `quantity` is non-negative (>= 0). If not, it sets an error message and skips.
    f. **Validation Check 4 (Existence):** Checks if the provided `item_id` exists in the database by querying the `INVENTORY` table. If not, it sets an error message and skips.
3. **Processing:**
    a. If all validations pass:
        i. Calls `add_stock_to_inventory(item_id, quantity)` to update the database.
        ii. Sets a success message.
        iii. Performs a redirect to the root path (`/`).
    b. If any validation fails:
        i. Sets the appropriate error message based on the failure.
        ii. Renders the `index.html` template, passing the current inventory data, the error message, and the submitted form data (if applicable) to display the error on the same page.
4. Returns the appropriate response (redirect or rendered template).

**`__init__(self)`**
1. Initializes the Flask app instance.
2. Calls `create_database()` to ensure the database and table exist upon application startup.

**`run()`**
1. Runs the Flask application on the configured host and port.

***

## templates/index.html

**Template Structure:**
1. Contains the main HTML structure for the inventory management page.
2. Includes a form for adding stock, which submits to `/add_stock`.
3. Displays the current inventory table, listing all items retrieved from the server.
4. Displays any error or success messages passed from the server.

**Variables Used (Passed from `index()` or `add_stock_route()`):**
1. `inventory`: A list of dictionaries/objects representing the current stock items (each containing `id`, `name`, `quantity`, `unit`, `low_threshold`).
2. `error_message`: An optional string containing validation or processing errors.
3. `success_message`: An optional string confirming a successful action.
4. `form_data`: An optional dictionary containing previously submitted form values for repopulation.
