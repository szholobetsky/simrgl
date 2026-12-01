# 11_file_app.py  (296 s, prompt 876 t, answer 1711 t)
model: gemma4:e4b

## system
Write the complete file app.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of app.py:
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

## answer
```python
import sqlite3
import os
from flask import Flask, render_template, request, redirect, url_for, session

class InventoryApp:
    def __init__(self):
        # 1. Initializes the Flask application instance.
        self.app = Flask(__name__)
        # 2. Sets the secret key for the application.
        self.app.secret_key = 'your_super_secret_key'
        
        # 3. Initializes the database connection and creates the necessary table if it doesn't exist.
        # 4. Calls the setup_database function to ensure the INVENTORY table exists.
        self.setup_database()

        # Register routes
        self.app.add_url_rule('/', view_func=self.index, methods=['GET'])
        self.app.add_url_rule('/add_stock', view_func=self.add_stock_route, methods=['POST'])
        
        return self.app

    def setup_database(self):
        """
        Connects to the SQLite database file named inventory.db and creates the INVENTORY table 
        if it does not already exist.
        """
        DB_NAME = 'inventory.db'
        conn = None
        try:
            # 1. Connects to the SQLite database file named inventory.db.
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            
            # 2. Executes a SQL command to create the INVENTORY table if it does not already exist.
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS INVENTORY (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    unit TEXT NOT NULL,
                    low_threshold INTEGER NOT NULL
                )
            """)
            
            # 3. Commits the changes to the database.
            conn.commit()
        except sqlite3.Error as e:
            print(f"Database error during setup: {e}")
        finally:
            # 4. Closes the database connection.
            if conn:
                conn.close()

    def get_inventory_data(self):
        """
        Retrieves all records from the INVENTORY table.
        Returns a list of tuples: (id, name, quantity, unit, low_threshold).
        """
        DB_NAME = 'inventory.db'
        conn = None
        try:
            # 1. Connects to the SQLite database file named inventory.db.
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            
            # 2. Executes a SELECT query to retrieve all records from the INVENTORY table.
            cursor.execute("SELECT id, name, quantity, unit, low_threshold FROM INVENTORY")
            
            # 3. Fetches all resulting rows.
            data = cursor.fetchall()
            return data
        except sqlite3.Error as e:
            print(f"Database error while fetching data: {e}")
            return []
        finally:
            # 4. Closes the database connection.
            if conn:
                conn.close()

    def index(self):
        """
        Handles HTTP GET requests to the root path (/).
        Fetches and renders the current inventory data.
        """
        # 2. Calls get_inventory_data() to fetch the current stock levels from the database.
        inventory_data = self.get_inventory_data()
        
        # 3. Renders the index.html template, passing the fetched inventory data to it.
        return render_template('index.html', inventory=inventory_data)

    def add_stock_route(self):
        """
        Handles HTTP POST requests to /add_stock.
        Updates the stock quantity for a given item ID.
        """
        # 1. Handles HTTP POST requests to the path /add_stock.
        
        # 2. Retrieves the submitted form data from the request arguments.
        item_id = request.form.get('item_id')
        quantity_str = request.form.get('quantity')
        
        # 3. Performs server-side validation:
        
        # a. Checks if both item_id and quantity are present in the form data.
        if not item_id or not quantity_str:
            session['error'] = "Both Item ID and Quantity are required."
            return redirect(url_for('index'))

        # b. Validates that item_id can be converted to a non-empty string and that quantity can be converted to a non-negative integer.
        try:
            # item_id validation (non-empty string)
            if not isinstance(item_id, str) or not item_id.strip():
                raise ValueError("Item ID must be a non-empty string.")
            
            # quantity validation (non-negative integer)
            quantity = int(quantity_str)
            if quantity < 0:
                raise ValueError("Quantity must be a non-negative integer.")
        except ValueError as e:
            session['error'] = f"Invalid input: {e}"
            return redirect(url_for('index'))

        # c. Checks if the provided item_id exists in the INVENTORY table by querying the database.
        DB_NAME = 'inventory.db'
        conn = None
        item_exists = False
        try:
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM INVENTORY WHERE id = ?", (item_id,))
            if cursor.fetchone():
                item_exists = True
        except sqlite3.Error as e:
            print(f"Database error during existence check: {e}")
            session['error'] = "A database error occurred while checking item existence."
            return redirect(url_for('index'))
        finally:
            if conn:
                conn.close()

        if not item_exists:
            session['error'] = f"Item ID '{item_id}' not found in inventory."
            return redirect(url_for('index'))

        # 5. If validation succeeds:
        conn = None
        try:
            # a. Connects to the SQLite database file named inventory.db.
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            
            # b. Executes an SQL UPDATE query to increase the quantity of the item identified by item_id by the submitted quantity.
            cursor.execute(
                "UPDATE INVENTORY SET quantity = quantity + ? WHERE id = ?", 
                (quantity, item_id)
            )
            
            # c. Commits the changes to the database.
            conn.commit()
            
            # e. Sets a success message in the session.
            session['success'] = f"Successfully added {quantity} units to item {item_id}."
            
        except sqlite3.Error as e:
            print(f"Database error during update: {e}")
            session['error'] = "A database error occurred while updating stock."
        finally:
            # d. Closes the database connection.
            if conn:
                conn.close()
        
        # f. Redirects the user to the main inventory page (/).
        return redirect(url_for('index'))

if __name__ == '__main__':
    # Initialize the application instance
    app_instance = InventoryApp()
    # Run the Flask app
    app_instance.app.run(debug=True)
```
