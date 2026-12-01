import os
import unittest
from flask import Flask, render_template, request, redirect, url_for
import sqlite3

class TestShoppingListRoute(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.config['DEBUG'] = False
        self.app.config['TESTING'] = True
        self.app.config['DATABASE'] = 'inventory.db'
        self.app.db = sqlite3.connect(self.app.config['DATABASE'])
        self.app.db.execute('CREATE TABLE IF NOT EXISTS INVENTORY (id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_threshold INTEGER)')
        self.app.db.commit()

        self.client = self.app.test_client()
        self.client.get('/')

    def tearDown(self):
        self.app.db.close()

    def test_success_shopping_list(self):
        # Test successful form submission
        response = self.client.get('/shopping_list')
        self.assertEqual(response.status_code, 200)
        self.assertIn('Shopping List', str(response.data, 'utf-8'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], 5)

    def test_no_items_in_low_stock(self):
        # Test no items in low stock
        # Simulate inventory with quantity < low_threshold
        self.app.db.execute('UPDATE INVENTORY SET quantity = 1 WHERE id = 1')
        self.app.db.commit()

        response = self.client.get('/shopping_list')
        self.assertEqual(response.status_code, 200)
        self.assertIn('No items in low stock.', str(response.data, 'utf-8'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], 1)
