# 07_card_app.py  (185 s, prompt 1369 t, answer 820 t)
model: gemma4:e4b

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
```
app.py
```

Imports:
- flask.Flask: Class
- sqlite3.connect: Function
- os.path: Module

Functions/Methods:
- __init__(self): Method
    1. Initializes the Flask application instance.
    2. Sets the secret key for the application.
    3. Initializes the database connection and creates the necessary table if it doesn't exist.
    4. Calls the `setup_database` function to ensure the `INVENTORY` table exists.

- setup_database(self): Method
    1. Connects to the SQLite database file named `inventory.db`.
    2. Executes a SQL command to create the `INVENTORY` table if it does not already exist. The table must contain columns: `id` (TEXT PRIMARY KEY), `name` (TEXT NOT NULL), `quantity` (INTEGER NOT NULL), `unit` (TEXT NOT NULL), and `low_threshold` (INTEGER NOT NULL).
    3. Commits the changes to the database.
    4. Closes the database connection.

- get_inventory_data(self): Method
    1. Connects to the SQLite database file named `inventory.db`.
    2. Executes a SELECT query to retrieve all records from the `INVENTORY` table.
    3. Fetches all resulting rows.
    4. Closes the database connection.
    5. Returns a list of tuples, where each tuple represents an item's data (id, name, quantity, unit, low_threshold).

- add_stock_route(self): Route Handler
    1. Handles HTTP POST requests to the path `/add_stock`.
    2. Retrieves the submitted form data from the request arguments, expecting `item_id` and `quantity`.
    3. Performs server-side validation:
        a. Checks if both `item_id` and `quantity` are present in the form data.
        b. Validates that `item_id` can be converted to a non-empty string and that `quantity` can be converted to a non-negative integer.
        c. Checks if the provided `item_id` exists in the `INVENTORY` table by querying the database.
    4. If validation fails:
        a. Sets an error message in the session indicating the validation failure.
        b. Redirects the user to the main inventory page (`/`).
    5. If validation succeeds:
        a. Connects to the SQLite database file named `inventory.db`.
        b. Executes an SQL UPDATE query to increase the `quantity` of the item identified by `item_id` by the submitted `quantity`. The query must use the `item_id` and `quantity` parameters safely.
        c. Commits the changes to the database.
        d. Closes the database connection.
        e. Sets a success message in the session.
        f. Redirects the user to the main inventory page (`/`).

- index(self): Route Handler
    1. Handles HTTP GET requests to the root path (`/`).
    2. Calls `get_inventory_data()` to fetch the current stock levels from the database.
    3. Renders the `index.html` template, passing the fetched inventory data to it.
    4. Returns the rendered HTML response.

- __init__(self): Method (Flask App Initialization)
    1. Initializes the Flask application instance.
    2. Sets the secret key.
    3. Calls `setup_database()` to ensure the database structure is ready.
    4. Registers the `index` route handler for GET requests to `/`.
    5. Registers the `add_stock_route` handler for POST requests to `/add_stock`.
    6. Returns the configured Flask app object.
```
