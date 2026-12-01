# 15_file_inventory.db  (20 s, prompt 1236 t, answer 317 t)
model: qwen2.5-coder:7b-instruct

## system
Write the complete file inventory.db from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of inventory.db:
### **File:** `inventory.db`
---
#### **Imports:**
- `EXACT_NAME = "sqlite3"`, `EXACT_TYPE = "module"` from `sqlite3`.

---

#### **Database Operations:**
1. **(1.1.1) EXACT_FUNCTION = "create_connection"**
   - `EXACT_NAME = "connect_db"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "sqlite3.Connection"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "db_name"`, `EXACT_TYPE = "str"`, `EXACT_VALUE = "inventory.db"`.
   - **Steps:**
     1. Opens a connection to the SQLite database file `inventory.db`.
     2. Returns a connection object for further database operations.

---

#### **Table Creation:**
2. **(1.1.2) EXACT_FUNCTION = "create_table_if_not_exists"**
   - `EXACT_NAME = "create_table"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "None"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
     - `EXACT_PARAMETER = "table_name"`, `EXACT_TYPE = "str"`, `EXACT_VALUE = "items"`.
   - **Steps:**
     1. Checks if the `items` table already exists in the database.
     2. If not, creates the `items` table with the following schema:
        - `EXACT_NAME = "item_id"`, `EXACT_TYPE = "INTEGER"`, `EXACT_ATTRIBUTE = "PRIMARY KEY"`.
        - `EXACT_NAME = "name"`, `EXACT_TYPE = "TEXT"`.
        - `EXACT_NAME = "quantity"`, `EXACT_TYPE = "INTEGER"`.
        - `EXACT_NAME = "unit"`, `EXACT_TYPE = "TEXT"`.
        - `EXACT_NAME = "low_stock_threshold"`, `EXACT_TYPE = "INTEGER"`.
     3. Commits the transaction to ensure the table is saved.

---

#### **Database Query Functions:**
3. **(1.1.3) EXACT_FUNCTION = "fetch_low_stock_items"**
   - `EXACT_NAME = "fetch_low_stock_items"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "list[dict]"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
   - **Steps:**
     1. Executes the SQL query:
        ```sql
        SELECT item_id, name, quantity, unit, low_stock_threshold
        FROM items
        WHERE quantity < low_stock_threshold;
        ```
     2. Returns a list of dictionaries, each representing a low-stock item with keys:
        - `EXACT_KEY = "item_id"`, `EXACT_TYPE = "int"`.
        - `EXACT_KEY = "name"`, `EXACT_TYPE = "str"`.
        - `EXACT_KEY = "quantity"`, `EXACT_TYPE = "int"`.
        - `EXACT_KEY = "unit"`, `EXACT_TYPE = "str"`.
        - `EXACT_KEY = "low_stock_threshold"`, `EXACT_TYPE = "int"`.

---

#### **Database Update Functions:**
4. **(1.1.4) EXACT_FUNCTION = "update_item_quantity"**
   - `EXACT_NAME = "update_item_quantity"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "bool"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
     - `EXACT_PARAMETER = "item_id"`, `EXACT_TYPE = "int"`, `EXACT_VALUE = "ITEM_ID"`.
     - `EXACT_PARAMETER = "new_quantity"`, `EXACT_TYPE = "int"`, `EXACT_VALUE = "QUANTITY"`.
   - **Steps:**
     1. Executes the SQL query:
        ```sql
        UPDATE items
        SET quantity = quantity + new_quantity
        WHERE item_id = item_id;
        ```
     2. Commits the transaction.
     3. Returns `True` if the update was successful, `False` otherwise.

---

#### **Database Close Function:**
5. **(1.1.5) EXACT_FUNCTION = "close_connection"**
   - `EXACT_NAME = "close_connection"`, `EXACT_TYPE = "function"`, `EXACT_RETURN_TYPE = "None"`.
   - **Parameters:**
     - `EXACT_PARAMETER = "connection"`, `EXACT_TYPE = "sqlite3.Connection"`, `EXACT_VALUE = "connect_db" result`.
   - **Steps:**
     1. Closes the database connection.
     2. No return value.

---
### **Dependencies:**
- Uses `EXACT_NAME = "connect_db"`, `EXACT_TYPE = "function"` from `app.py` (for connection).
- Uses `EXACT_NAME = "fetch_low_stock_items"`, `EXACT_TYPE = "function"` from `SERVER_SIDE_PROCESSING`.
- Uses `EXACT_NAME = "update_item_quantity"`, `EXACT_TYPE = "function"` from `SERVER_PROCESSING`.

## answer
```python
import sqlite3

def connect_db(db_name="inventory.db"):
    """(1.1.1) EXACT_FUNCTION = "create_connection""""
    connection = sqlite3.connect(db_name)
    return connection

def create_table(connection, table_name="items"):
    """(1.1.2) EXACT_FUNCTION = "create_table_if_not_exists""""
    cursor = connection.cursor()
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            item_id INTEGER PRIMARY KEY,
            name TEXT,
            quantity INTEGER,
            unit TEXT,
            low_stock_threshold INTEGER
        )
    """)
    connection.commit()

def fetch_low_stock_items(connection):
    """(1.1.3) EXACT_FUNCTION = "fetch_low_stock_items""""
    cursor = connection.cursor()
    cursor.execute("""
        SELECT item_id, name, quantity, unit, low_stock_threshold
        FROM items
        WHERE quantity < low_stock_threshold;
    """)
    return cursor.fetchall()

def update_item_quantity(connection, item_id, new_quantity):
    """(1.1.4) EXACT_FUNCTION = "update_item_quantity""""
    cursor = connection.cursor()
    cursor.execute("""
        UPDATE items
        SET quantity = quantity + ?
        WHERE item_id = ?;
    """, (new_quantity, item_id))
    connection.commit()
    return cursor.rowcount > 0

def close_connection(connection):
    """(1.1.5) EXACT_FUNCTION = "close_connection""""
    connection.close()
```
