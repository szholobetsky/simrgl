import os
import unittest
from flask import Flask, render_template, request, redirect, url_for
import sqlite3

class TestUseStockRoute(unittest.TestCase):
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

    def test_success_use_stock(self):
        # Test successful form submission
        response = self.client.post('/use_stock', data={
            'item_id': '1',
            'quantity': '5'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, url_for('hello'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], 0)

    def test_invalid_quantity(self):
        # Test invalid quantity (non-numeric)
        response = self.client.post('/use_stock', data={
            'item_id': '1',
            'quantity': 'abc'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, url_for('hello'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 0)

    def test_invalid_item_id(self):
        # Test invalid item_id (non-positive)
        response = self.client.post('/use_stock', data={
            'item_id': '0',
            'quantity': '5'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, url_for('hello'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 0)

    def test_missing_item_id(self):
        # Test missing item_id
        response = self.client.post('/use_stock', data={
            'quantity': '5'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, url_for('hello'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 0)

    def test_missing_quantity(self):
        # Test missing quantity
        response = self.client.post('/use_stock', data={
            'item_id': '1'
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.location, url_for('hello'))

        # Check inventory table
        cur = self.app.db.execute('SELECT id, name, quantity FROM INVENTORY')
        rows = cur.fetchall()
        self.assertEqual(len(rows), 0)
