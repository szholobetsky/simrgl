# 10_file_app.py  (235 s, prompt 1139 t, answer 781 t)
model: qwen2.5-coder:7b

## system
Write the complete file app.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of app.py:
---

### **`app.py`**

#### **Imports**
1.1.1
```python
import Flask
import request
import jsonify
import sqlite3
```

---

#### **Global Variables**
1.2.1
```python
DATABASE_URL: str = config.DATABASE_URL
```

---

#### **Database Functions**
1.3.1
```python
def create_stock_table() -> bool:
    1.3.1.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS STOCK_ITEM (" +
            "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
            "item_name TEXT NOT NULL, " +
            "quantity INTEGER NOT NULL, " +
            "unit TEXT NOT NULL, " +
            "low_stock_threshold INTEGER NOT NULL)"
        )
        connection.commit()
    return True
```

---

#### **Stock Management Functions**
1.4.1
```python
def insertStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    1.4.1.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO STOCK_ITEM (item_name, quantity, unit, low_stock_threshold) VALUES (?, ?, ?, ?)",
            (item_name, quantity, unit, low_stock_threshold)
        )
        connection.commit()
    return True
```

1.4.2
```python
def updateStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    1.4.2.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE STOCK_ITEM SET quantity = ?, unit = ?, low_stock_threshold = ? WHERE item_name = ?",
            (quantity, unit, low_stock_threshold, item_name)
        )
        connection.commit()
    return True
```

1.4.3
```python
def getStockItems() -> list[dict]:
    1.4.3.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM")
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]
```

1.4.4
```python
def getLowStockItems() -> list[dict]:
    1.4.4.1
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM WHERE quantity < low_stock_threshold"
        )
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]
```

---

#### **Flask App Initialization**
1.5.1
```python
app = Flask(__Flask__)
```

1.5.2
```python
@app.before_first_request
def initialize_database():
    1.5.2.1
    create_stock_table()
```

---

#### **Route Handlers**
1.6.1
```python
@app.route("/stock/update", methods=["POST"])
def handle_stock_update():
    1.6.1.1
    data = request.get_json()
    item_name = data["item_name"]
    quantity = data["quantity"]
    unit = data["unit"]
    low_stock_threshold = data["low_stock_threshold"]

    1.6.1.2
    if not isinstance(quantity, int) or not isinstance(low_stock_threshold, int):
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})

    1.6.1.3
    if updateStockItem(item_name, quantity, unit, low_stock_threshold):
        return jsonify({"SUCCESS": True, "MESSAGE": "VALIDATION_PASSED."})
    else:
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})
```

1.6.2
```python
@app.route("/stock/list")
def list_stock_items():
    1.6.2.1
    stock_items = getStockItems()
    return jsonify(stock_items)
```

1.6.3
```python
@app.route("/stock/low")
def list_low_stock_items():
    1.6.3.1
    low_stock_items = getLowStockItems()
    return jsonify(low_stock_items)
```

---

#### **Main Execution**
1.7.1
```python
if __name__ == "__main__":
    1.7.1.1
    app.run(debug=True)
```

## answer
```python
import Flask
import request
import jsonify
import sqlite3
import config

DATABASE_URL: str = config.DATABASE_URL

def create_stock_table() -> bool:
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "CREATE TABLE IF NOT EXISTS STOCK_ITEM (" +
            "id INTEGER PRIMARY KEY AUTOINCREMENT, " +
            "item_name TEXT NOT NULL, " +
            "quantity INTEGER NOT NULL, " +
            "unit TEXT NOT NULL, " +
            "low_stock_threshold INTEGER NOT NULL)"
        )
        connection.commit()
    return True

def insertStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "INSERT INTO STOCK_ITEM (item_name, quantity, unit, low_stock_threshold) VALUES (?, ?, ?, ?)",
            (item_name, quantity, unit, low_stock_threshold)
        )
        connection.commit()
    return True

def updateStockItem(item_name: str, quantity: int, unit: str, low_stock_threshold: int) -> bool:
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "UPDATE STOCK_ITEM SET quantity = ?, unit = ?, low_stock_threshold = ? WHERE item_name = ?",
            (quantity, unit, low_stock_threshold, item_name)
        )
        connection.commit()
    return True

def getStockItems() -> list[dict]:
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute("SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM")
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]

def getLowStockItems() -> list[dict]:
    with sqlite3.connect(DATABASE_URL) as connection:
        cursor = connection.cursor()
        cursor.execute(
            "SELECT id, item_name, quantity, unit, low_stock_threshold FROM STOCK_ITEM WHERE quantity < low_stock_threshold"
        )
        rows = cursor.fetchall()
    return [
        {
            "id": row[0],
            "item_name": row[1],
            "quantity": row[2],
            "unit": row[3],
            "low_stock_threshold": row[4]
        }
        for row in rows
    ]

app = Flask(__Flask__)

@app.before_first_request
def initialize_database():
    create_stock_table()

@app.route("/stock/update", methods=["POST"])
def handle_stock_update():
    data = request.get_json()
    item_name = data["item_name"]
    quantity = data["quantity"]
    unit = data["unit"]
    low_stock_threshold = data["low_stock_threshold"]

    if not isinstance(quantity, int) or not isinstance(low_stock_threshold, int):
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})

    if updateStockItem(item_name, quantity, unit, low_stock_threshold):
        return jsonify({"SUCCESS": True, "MESSAGE": "VALIDATION_PASSED."})
    else:
        return jsonify({"ERROR": "INVALID_INPUT_RECEIVED."})

@app.route("/stock/list")
def list_stock_items():
    stock_items = getStockItems()
    return jsonify(stock_items)

@app.route("/stock/low")
def list_low_stock_items():
    low_stock_items = getLowStockItems()
    return jsonify(low_stock_items)

if __name__ == "__main__":
    app.run(debug=True)
```
