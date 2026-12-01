# 08_file_app.py  (50 s, prompt 445 t, answer 131 t)

## system
Write the complete file app.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of app.py:
### app.py
```python
from flask import Flask, request, jsonify
from database import create_table, insert_stock, validate_input

app = Flask(__name__)
inventory = {}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.json
    validation_messages = validate_input(data)
    if validation_messages:
        return jsonify(validation_messages), 400
    insert_stock(data['quantity'], data['unit'], data['low_stock_threshold'])
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    create_table()
    app.run(debug=True)
```

### database.py
```python
import sqlite3

def create_table():
    conn = sqlite3.connect('inventory.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

def insert_stock(quantity, unit, low_stock_threshold):
    conn = sqlite3.connect('inventory.db')
    c = conn.cursor()
    c.execute('''
        INSERT INTO stock_item (quantity, unit, low_stock_threshold)
        VALUES (?, ?, ?)
    ''', (quantity, unit, low_stock_threshold))
    conn.commit()
    conn.close()

def validate_input(data):
    if 'quantity' not in data or not isinstance(data['quantity'], int):
        return {"error": "Quantity must be an integer"}
    if 'unit' not in data or not isinstance(data['unit'], str):
        return {"error": "Unit must be a string"}
    if 'low_stock_threshold' not in data or not isinstance(data['low_stock_threshold'], int):
        return {"error": "Low stock threshold must be an integer"}
    return {}
```

## answer
```python
from flask import Flask, request, jsonify
from database import create_table, insert_stock, validate_input

app = Flask(__name__)
inventory = {}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.json
    validation_messages = validate_input(data)
    if validation_messages:
        return jsonify(validation_messages), 400
    insert_stock(data['quantity'], data['unit'], data['low_stock_threshold'])
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    create_table()
    app.run(debug=True)
```
