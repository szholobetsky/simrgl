import sqlite3
from app import app, get_db_connection, validate_item_id, validate_quantity

def test_add_stock_success():
    with app.test_client() as client:
        with client.session_transaction() as session:
            session['item_id'] = 1
            session['quantity'] = 10

        response = client.post('/add_stock', data={'item_id': 1, 'quantity': 10}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Stock added successfully.' in response.data

        conn = get_db_connection()
        item = conn.execute('SELECT * FROM INVENTORY WHERE id = ?', (1,)).fetchone()
        assert item['quantity'] == 10
        conn.close()

def test_add_stock_invalid_item_id():
    with app.test_client() as client:
        response = client.post('/add_stock', data={'item_id': 'abc', 'quantity': 10}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Invalid item ID. Must be a positive integer.' in response.data

def test_add_stock_invalid_quantity():
    with app.test_client() as client:
        response = client.post('/add_stock', data={'item_id': 1, 'quantity': 'abc'}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Invalid quantity. Must be a positive integer.' in response.data

def test_add_stock_negative_quantity():
    with app.test_client() as client:
        response = client.post('/add_stock', data={'item_id': 1, 'quantity': -1}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Invalid quantity. Must be a positive integer.' in response.data

def test_add_stock_nonexistent_item_id():
    with app.test_client() as client:
        response = client.post('/add_stock', data={'item_id': 999, 'quantity': 10}, follow_redirects=True)
        assert response.status_code == 200
        assert b'Invalid item ID. Must be a positive integer.' in response.data
