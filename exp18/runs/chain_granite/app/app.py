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

Functions in app.py:

1. get_db()
   - Signature: get_db() -> sqlite3.Connection
   - Steps:
       1. Connect to the SQLite database file 'stock.db'.
       2. Return the connection object.

2. route_stock_update
   - Signature: route_stock_update(item_id: INTEGER, quantity_to_add: INTEGER, unit: TEXT) -> Response
   - Steps:
       1. Parse the incoming JSON from the request.
       2. Check that the JSON contains 'item_id' (INTEGER), 'quantity_to_add' (INTEGER), and 'unit' (TEXT). If any missing or invalid, return ERROR_RESPONSE (status 400, JSON error message).
       3. Call get_db() to obtain the database connection.
       4. Execute a query to fetch the row for the given item_id from the stock_item table.
       5. If no row is found, return ERROR_RESPONSE (status 404, JSON error message).
       6. Update the quantity column of that row by adding quantity_to_add.
       7. Commit the transaction.
       8. Return SUCCESS_RESPONSE (status 200, JSON with keys 'SUCCESS' = True, 'MESSAGE' = 'Stock updated successfully').

3. route_use_stock
   - Signature: route_use_stock(item_id: INTEGER, quantity_to_use: INTEGER) -> Response
   - Steps:
       1. Parse the incoming JSON from the request.
       2. Check that the JSON contains 'item_id' (INTEGER) and 'quantity_to_use' (INTEGER). If any missing or invalid, return ERROR_RESPONSE (status 400, JSON error message).
       3. Call get_db() to obtain the database connection.
       4. Execute a query to fetch the row for the given item_id from the stock_item table.
       5. If no row is found, return ERROR_RESPONSE (status 404, JSON error message).
       6. Check if the quantity_to_use is greater than the current quantity. If so, return ERROR_RESPONSE (status 400, JSON error message).
       7. Update the quantity column of that row by subtracting quantity_to_use.
       8. Commit the transaction.
       9. Return SUCCESS_RESPONSE (status 200, JSON with keys 'SUCCESS' = True, 'MESSAGE' = 'Stock used successfully').

4. route_generate_shopping_list
   - Signature: route_generate_shopping_list() -> Response
   - Steps:
       1. Call get_db() to obtain the database connection.
       2. Execute a query to fetch all rows from the stock_item table where the quantity is less than the low_stock_threshold.
       3. If no rows are found, return SUCCESS_RESPONSE (status 200, JSON with key 'MESSAGE' = 'No items need to be reordered').
       4. Format the list of items that need to be reordered.
       5. Return SUCCESS_RESPONSE (status 200, JSON with key 'SHOPPING_LIST' containing the formatted list of items).
