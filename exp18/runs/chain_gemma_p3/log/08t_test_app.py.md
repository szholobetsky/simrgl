# 08t_test_app.py  (455 s, prompt 1377 t, answer 2500 t)
model: gemma4:e4b

## system
Write the automated tests of the file app.py, from its card below, in the language and the
usual test framework of the task. One test per behaviour the card states, the failures too; each
test checks the exact result the card names. The tests run against the real file, they do not
rewrite it. Output: a line FILE: <path of the test file>, then the test file in one code block.

## user
The card of app.py:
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

## answer
FILE: test_app.py
```python
import unittest
import os
import sqlite3
from unittest.mock import patch, MagicMock

# Assuming app.py is in the same directory
import app

class TestInventoryApp(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Setup: Ensure the database file is clean before running tests
        cls.db_name = "inventory.db"
        if os.path.exists(cls.db_name):
            os.remove(cls.db_name)
        
        # Initialize the app and create the database structure
        app.app = app.Flask(__name__)
        app.app.config['SECRET_KEY'] = 'testing_secret_key' # Needed for Flask context
        app.create_database()

    @classmethod
    def tearDownClass(cls):
        # Cleanup: Remove the database file after all tests are done
        if os.path.exists(cls.db_name):
            os.remove(cls.db_name)

    def setUp(self):
        # Setup for each test: Ensure a clean state for database operations
        self.conn = sqlite3.connect(app.DATABASE)
        self.cursor = self.conn.cursor()
        self.cursor.execute("DELETE FROM INVENTORY")
        self.conn.commit()
        
        # Populate initial test data for most tests
        self.initial_items = [
            ("A101", "Screws", 100, "pcs", 20),
            ("B202", "Paint", 15, "litres", 10),
            ("C303", "Widget", 5, "pcs", 5)
        ]
        self.cursor.executemany(
            "INSERT INTO INVENTORY (id, name, quantity, unit, low_threshold) VALUES (?, ?, ?, ?, ?)",
            self.initial_items
        )
        self.conn.commit()

    def tearDown(self):
        # Teardown for each test
        self.conn.close()

    # --- Test create_database() ---
    def test_create_database_creates_table_if_not_exists(self):
        # Test setup already ensures the table exists, this tests the logic path
        # We rely on setUpClass to run this, but we can test the structure integrity.
        try:
            # Re-running the function logic to ensure it handles existing tables gracefully
            app.create_database()
            # Check if the table structure is correct by querying schema info (indirectly)
            cursor = sqlite3.connect(app.DATABASE).cursor()
            cursor.execute("PRAGMA table_info(INVENTORY)")
            columns = [col[1] for col in cursor.fetchall()]
            self.assertIn('id', columns)
            self.assertIn('name', columns)
            self.assertIn('quantity', columns)
            self.assertIn('unit', columns)
            self.assertIn('low_threshold', columns)
        finally:
            sqlite3.connect(app.DATABASE).close()

    # --- Test get_db_connection() ---
    def test_get_db_connection_returns_connection_object(self):
        conn = app.get_db_connection()
        self.assertIsInstance(conn, sqlite3.Connection)
        conn.close()

    # --- Test get_inventory_data() ---
    def test_get_inventory_data_retrieves_all_records(self):
        data = app.get_inventory_data()
        # Should return 3 records based on setUp
        self.assertEqual(len(data), 3)
        # Check structure of the first record
        self.assertIsInstance(data[0], tuple)
        self.assertEqual(len(data[0]), 5)
        # Check content integrity (e.g., the quantity of the first item)
        self.assertEqual(data[0][2], 100)

    # --- Test add_stock_to_inventory(item_id: str, quantity_to_add: int) ---
    def test_add_stock_to_inventory_updates_existing_item(self):
        item_id = "A101"
        initial_quantity = 100
        add_amount = 50
        
        # 1. Execute the function
        success = app.add_stock_to_inventory(item_id, add_amount)
        
        # 2. Assert success and new value
        self.assertTrue(success)
        
        # 3. Verify the update in the DB
        data = app.get_inventory_data()
        updated_record = next(r for r in data if r[0] == item_id)
        self.assertEqual(updated_record[2], initial_quantity + add_amount)

    def test_add_stock_to_inventory_handles_zero_addition(self):
        item_id = "B202"
        initial_quantity = 15
        add_amount = 0
        
        # 1. Execute the function
        success = app.add_stock_to_inventory(item_id, add_amount)
        
        # 2. Assert success and no change
        self.assertTrue(success)
        
        # 3. Verify the update in the DB
        data = app.get_inventory_data()
        updated_record = next(r for r in data if r[0] == item_id)
        self.assertEqual(updated_record[2], initial_quantity)

    # --- Test index() ---
    @patch('app.get_inventory_data')
    @patch('app.render_template')
    def test_index_renders_template_with_inventory(self, mock_render_template, mock_get_inventory_data):
        # Arrange: Mock the data retrieval
        mock_inventory = [
            ("X999", "TestItem", 50, "pcs", 10)
        ]
        mock_get_inventory_data.return_value = mock_inventory
        
        # Act
        response = app.index()
        
        # Assert
        mock_render_template.assert_called_once_with(
            'index.html', 
            inventory=mock_inventory, 
            error_message=None, 
            success_message=None, 
            form_data=None
        )
        self.assertEqual(response, mock_render_template.return_value)

    # --- Test add_stock_route() ---
    @patch('app.add_stock_to_inventory')
    @patch('app.get_inventory_data')
    @patch('app.render_template')
    def test_add_stock_route_success_redirects_and_updates(self, mock_render_template, mock_get_inventory_data, mock_add_stock_to_inventory):
        # Setup: Mock initial state and successful update
        mock_get_inventory_data.return_value = [("A101", "Screws", 100, "pcs", 20)]
        mock_add_stock_to_inventory.return_value = True
        
        # Mock request.form for POST simulation
        with patch('flask.request', MagicMock(form={'item_id': 'A101', 'quantity': '25'})):
            # Act
            response = app.add_stock_route()
        
        # Assert
        # 1. Check if the update function was called correctly
        mock_add_stock_to_inventory.assert_called_once_with('A101', 25)
        # 2. Check for redirect
        self.assertEqual(response, 'redirect') # Assuming redirect returns a string or specific response type
        
    @patch('app.add_stock_to_inventory')
    @patch('app.get_inventory_data')
    @patch('app.render_template')
    def test_add_stock_route_validation_missing_fields_shows_error(self, mock_render_template, mock_get_inventory_data, mock_add_stock_to_inventory):
        # Setup: Mock initial state
        mock_get_inventory_data.return_value = []
        
        # Mock request.form for missing data
        with patch('flask.request', MagicMock(form={'item_id': 'A101'})):
            # Act
            response = app.add_stock_route()
        
        # Assert
        # 1. Check that no database update occurred
        mock_add_stock_to_inventory.assert_not_called()
        # 2. Check that rendering occurred with an error message
        mock_render_template.assert_called_once()
        args, kwargs = mock_render_template.call_args
        self.assertIn('error_message', kwargs)
        self.assertIn('item_id and quantity must be provided', kwargs['error_message'])
        
    @patch('app.add_stock_to_inventory')
    @patch('app.get_inventory_data')
    @patch('app.render_template')
    def test_add_stock_route_validation_invalid_quantity_type_shows_error(self, mock_render_template, mock_get_inventory_data, mock_add_stock_to_inventory):
        # Setup: Mock initial state
        mock_get_inventory_data.return_value = []
        
        # Mock request.form for bad quantity type
        with patch('flask.request', MagicMock(form={'item_id': 'A101', 'quantity': 'abc'})):
            # Act
            response = app.add_stock_route()
        
        # Assert
        mock_add_stock_to_inventory.assert_not_called()
        mock_render_template.assert_called_once()
        args, kwargs = mock_render_template.call_args
        self.assertIn('error_message', kwargs)
        self.assertIn('quantity must be a valid integer', kwargs['error_message'])

    @patch('app.add_stock_to_inventory')
    @patch('app.get_inventory_data')
    @patch('app.render_template')
    def test_add_stock_route_validation_negative_quantity_shows_error(self, mock_render_template, mock_get_inventory_data, mock_add_stock_to_inventory):
        # Setup: Mock initial state
        mock_get_inventory_data.return_value = []
        
        # Mock request.form for negative quantity
        with patch('flask.request', MagicMock(form={'item_id': 'A101', 'quantity': '-5'})):

