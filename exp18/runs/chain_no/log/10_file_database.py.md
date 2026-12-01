# 10_file_database.py  (81 s, prompt 562 t, answer 238 t)
model: qwen2.5-coder:7b

## system
Write the complete file database.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of database.py:
### database.py
```python
import sqlite3

def validate_input(quantity, unit, low_stock_threshold):
    # (1.1.3.1) Check if quantity is a positive integer
    if not isinstance(quantity, int) or quantity <= 0:
        raise ValueError("Quantity must be a positive integer")
    
    # (1.1.3.2) Check if unit is a non-empty string
    if not isinstance(unit, str) or unit.strip() == "":
        raise ValueError("Unit must be a non-empty string")
    
    # (1.1.3.3) Check if low_stock_threshold is a non-negative integer
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        raise ValueError("Low stock threshold must be a non-negative integer")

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
```

### Steps for `validate_input` function:
1. **Check if quantity is a positive integer**:
   - Ensure `quantity` is an integer and greater than 0.
   - Raise `ValueError` if not.

2. **Check if unit is a non-empty string**:
   - Ensure `unit` is a string and not empty.
   - Raise `ValueError` if not.

3. **Check if low_stock_threshold is a non-negative integer**:
   - Ensure `low_stock_threshold` is an integer and greater than or equal to 0.
   - Raise `ValueError` if not.

### Steps for `create_table` function:
1. **Connect to the SQLite database**:
   - Use `sqlite3.connect('inventory.db')` to establish a connection.

2. **Create a cursor object**:
   - Use `conn.cursor()` to create a cursor object for executing SQL commands.

3. **Execute the SQL command to create the `stock_item` table**:
   - Use `c.execute()` to execute the SQL command that creates the table.

4. **Commit the changes**:
   - Use `conn.commit()` to save the changes to the database.

5. **Close the connection**:
   - Use `conn.close()` to close the database connection.

## answer
```python
import sqlite3

def validate_input(quantity, unit, low_stock_threshold):
    # (1.1.3.1) Check if quantity is a positive integer
    if not isinstance(quantity, int) or quantity <= 0:
        raise ValueError("Quantity must be a positive integer")
    
    # (1.1.3.2) Check if unit is a non-empty string
    if not isinstance(unit, str) or unit.strip() == "":
        raise ValueError("Unit must be a non-empty string")
    
    # (1.1.3.3) Check if low_stock_threshold is a non-negative integer
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        raise ValueError("Low stock threshold must be a non-negative integer")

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
```
