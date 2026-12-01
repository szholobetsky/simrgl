# 10_file_database.py  (59 s, prompt 278 t, answer 226 t)

## system
Write the complete file database.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of database.py:
```python
# database.py

import sqlite3

def validate_input(item_name, quantity, unit, low_stock_threshold):
    errors = []
    if not item_name:
        errors.append("Item name is required")
    if not isinstance(quantity, int) or quantity < 0:
        errors.append("Quantity must be a non-negative integer")
    if not unit:
        errors.append("Unit is required")
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        errors.append("Low stock threshold must be a non-negative integer")
    if low_stock_threshold >= quantity:
        errors.append("Low stock threshold must be less than quantity")
    return errors if errors else "SUCCESS"

def create_table():
    conn = sqlite3.connect('inventory.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        )
    ''')
    conn.commit()
    conn.close()
```

## answer
```python
# database.py

import sqlite3

def validate_input(item_name, quantity, unit, low_stock_threshold):
    errors = []
    if not item_name:
        errors.append("Item name is required")
    if not isinstance(quantity, int) or quantity < 0:
        errors.append("Quantity must be a non-negative integer")
    if not unit:
        errors.append("Unit is required")
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        errors.append("Low stock threshold must be a non-negative integer")
    if low_stock_threshold >= quantity:
        errors.append("Low stock threshold must be less than quantity")
    return errors if errors else "SUCCESS"

def create_table():
    conn = sqlite3.connect('inventory.db')
    c = conn.cursor()
    c.execute('''
        CREATE TABLE stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        )
    ''')
    conn.commit()
    conn.close()
```
