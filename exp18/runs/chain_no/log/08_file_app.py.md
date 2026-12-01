# 08_file_app.py  (76 s, prompt 543 t, answer 221 t)
model: qwen2.5-coder:7b

## system
Write the complete file app.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of app.py:
1. **app.py**
   - `app` (Flask app instance)
   - `inventory` (Dictionary to store inventory data)
   - `update_stock` (Function to handle stock update route)
   - `if __name__ == '__main__':`
   - `NEW update_stock function to handle stock update route`
   - `NEW insert_stock function to insert stock data into the stock_item table`
   - `NEW validate_input function to validate stock item data`
   - `NEW update_stock function to handle stock update route`
   - `app`

### Steps for `app.py`

1. **1.1.1** `app` (Flask app instance)
   - Create a Flask app instance.

2. **1.1.1** `inventory` (Dictionary to store inventory data)
   - Initialize an empty dictionary to store inventory data.

3. **1.1.1** `update_stock` (Function to handle stock update route)
   - Define a route `/stock/update` that handles POST requests.

4. **1.1.3** `NEW update_stock function to handle stock update route`
   - Retrieve form data from the request.
   - Validate the input using the `validate_input` function.
   - Insert the stock data into the database using the `insert_stock` function.
   - Return a JSON response indicating success or failure.

5. **1.1.3** `NEW insert_stock function to insert stock data into the stock_item table`
   - Connect to the SQLite database.
   - Insert the stock data into the `stock_item` table.
   - Commit the changes and close the connection.

6. **1.1.3** `NEW validate_input function to validate stock item data`
   - Check if the input data is valid (e.g., non-empty strings, positive integers).
   - Return `True` if valid, `False` otherwise.

7. **1.1.3** `NEW update_stock function to handle stock update route`
   - Retrieve form data from the request.
   - Validate the input using the `validate_input` function.
   - Insert the stock data into the database using the `insert_stock` function.
   - Return a JSON response indicating success or failure.

8. **1.1.5** `app`
   - Run the Flask app if the script is executed directly.

## answer
```python
from flask import Flask, request, jsonify
import sqlite3

app = Flask(__name__)
inventory = {}

def validate_input(item_name, quantity):
    if not item_name or not quantity.isdigit() or int(quantity) <= 0:
        return False
    return True

def insert_stock(item_name, quantity):
    conn = sqlite3.connect('inventory.db')
    cursor = conn.cursor()
    cursor.execute('INSERT INTO stock_item (item_name, quantity) VALUES (?, ?)', (item_name, quantity))
    conn.commit()
    conn.close()

@app.route('/stock/update', methods=['POST'])
def update_stock():
    item_name = request.form.get('item_name')
    quantity = request.form.get('quantity')
    
    if not validate_input(item_name, quantity):
        return jsonify({'success': False, 'message': 'Invalid input'}), 400
    
    insert_stock(item_name, quantity)
    return jsonify({'success': True, 'message': 'Stock updated successfully'})

if __name__ == '__main__':
    app.run(debug=True)
```
