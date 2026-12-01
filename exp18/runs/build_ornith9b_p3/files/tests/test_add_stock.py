import os
import sqlite3
import sys
import unittest
from io import StringIO
from unittest.mock import patch

# Add the project root to sys.path so we can import app.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app


class TestAddStockSuccess(unittest.TestCase):
    """
    Acceptance criterion:
    - Form submitted with valid item_id and quantity.
    - Server updates inventory with new quantity.
    - User is redirected to the main inventory page.
    """

    def setUp(self):
        # Use a unique, empty database file for each test
        self.db_path = f"inventory_test_{id(self)}.db"
        self.app = app.app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

        # Create the table
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            'CREATE TABLE IF NOT EXISTS INVENTORY '
            '(id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_threshold INTEGER)'
        )
        conn.commit()
        conn.close()

    def tearDown(self):
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_add_stock_valid_input_redirects_to_inventory(self):
        """
        HOW TO TEST:
        1. Insert a row into INVENTORY with a known id, name, quantity, unit, low_threshold.
        2. POST to /add_stock with valid item_id and quantity.
        3. Verify the response redirects (302) and the location is /inventory.
        4. Verify the new quantity is stored in the database.
        """
        # Insert a seed row
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            'INSERT INTO INVENTORY (id, name, quantity, unit, low_threshold) '
            'VALUES (1, "Apple", 10, "pcs", 5)'
        )
        conn.commit()
        conn.close()

        # POST valid form data
        response = self.client.post(
            '/add_stock',
            data={'item_id': '1', 'quantity': '5'},
            follow_redirects=False
        )

        # Acceptance: redirect to /inventory
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers['Location'], '/inventory')

        # Acceptance: quantity updated in DB
        conn = sqlite3.connect(self.db_path)
        row = conn.execute('SELECT quantity FROM INVENTORY WHERE id = 1').fetchone()
        conn.close()
        self.assertEqual(row[0], 15)

    def test_add_stock_invalid_item_id_stays_on_page(self):
        """
        HOW TO TEST:
        1. POST to /add_stock with a non-numeric item_id.
        2. Verify the response is 200 (same page).
        3. Verify the error message is rendered.
        """
        response = self.client.post(
            '/add_stock',
            data={'item_id': 'abc', 'quantity': '5'},
            follow_redirects=False
        )

        # Acceptance: stays on the same page (200)
        self.assertEqual(response.status_code, 200)

        # Acceptance: error message is shown
        self.assertIn(b'Invalid input. Please enter valid numbers.', response.data)

    def test_add_stock_invalid_quantity_stays_on_page(self):
        """
        HOW TO TEST:
        1. POST to /add_stock with a valid item_id but invalid quantity.
        2. Verify the response is 200 (same page).
        3. Verify the error message is rendered.
        """
        response = self.client.post(
            '/add_stock',
            data={'item_id': '1', 'quantity': 'xyz'},
            follow_redirects=False
        )

        # Acceptance: stays on the same page (200)
        self.assertEqual(response.status_code, 200)

        # Acceptance: error message is shown
        self.assertIn(b'Invalid input. Please enter valid numbers.', response.data)

    def test_add_stock_nonexistent_item_id_stays_on_page(self):
        """
        HOW TO TEST:
        1. POST to /add_stock with a valid numeric item_id that does not exist in DB.
        2. Verify the response is 200 (same page).
        3. Verify the error message indicates the item does not exist.
        """
        response = self.client.post(
            '/add_stock',
            data={'item_id': '999', 'quantity': '5'},
            follow_redirects=False
        )

        # Acceptance: stays on the same page (200)
        self.assertEqual(response.status_code, 200)

        # Acceptance: error message is shown
        self.assertIn(b'Item ID 999 does not exist.', response.data)

    def test_add_stock_zero_item_id_stays_on_page(self):
        """
        HOW TO TEST:
        1. POST to /add_stock with item_id = 0.
        2. Verify the response is 200 (same page).
        3. Verify the error message indicates item_id must be positive.
        """
        response = self.client.post(
            '/add_stock',
            data={'item_id': '0', 'quantity': '5'},
            follow_redirects=False
        )

        # Acceptance: stays on the same page (200)
        self.assertEqual(response.status_code, 200)

        # Acceptance: error message is shown
        self.assertIn(b'Item ID must be a positive integer.', response.data)

    def test_add_stock_zero_quantity_stays_on_page(self):
        """
        HOW TO TEST:
        1. POST to /add_stock with valid item_id but quantity = 0.
        2. Verify the response is 200 (same page).
        3. Verify the error message indicates quantity must be positive.
        """
        response = self.client.post(
            '/add_stock',
            data={'item_id': '1', 'quantity': '0'},
            follow_redirects=False
        )

        # Acceptance: stays on the same page (200)
        self.assertEqual(response.status_code, 200)

        # Acceptance: error message is shown
        self.assertIn(b'Quantity must be a positive integer.', response.data)


if __name__ == '__main__':
    unittest.main()
