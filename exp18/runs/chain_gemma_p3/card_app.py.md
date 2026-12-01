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