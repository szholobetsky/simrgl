# 14_file_styles.css  (64 s, prompt 733 t, answer 111 t)
model: qwen2.5-coder:7b

## system
Write the complete file static/styles.css from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of static/styles.css:
1. **app.py**
   - `app` (Flask app instance)
   - `inventory` (Dictionary to store inventory data)
   - `update_stock` (Function to handle stock update route)

2. **templates/add_stock.html**
   - `form` (HTML form element)
   - `input` (HTML input elements for item name, quantity, unit, and low-stock threshold)
   - `button` (HTML button element for form submission)

3. **static/styles.css**
   - CSS styles for the form

4. **database.py**
   - `create_table` (Function to create the `stock_item` table)
   - `insert_stock` (Function to insert stock data into the `stock_item` table)

### Full Signatures

1. **app.py**
   ```python
   from flask import Flask, request, jsonify

   app = Flask(__name__)
   inventory = {}

   @app.route('/stock/update', methods=['POST'])
   def update_stock():
       # Function implementation
       pass
   ```

2. **templates/add_stock.html**
   ```html
   <form action="/stock/update" method="POST">
       <input type="text" name="item_name" required>
       <input type="number" name="quantity" required>
       <input type="text" name="unit" required>
       <input type="number" name="low_stock_threshold" required>
       <button type="submit">Submit</button>
   </form>
   ```

3. **static/styles.css**
   ```css
   /* CSS styles for the form */
   ```

4. **database.py**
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
   ```

### Steps for `static/styles.css`

1. **1.1.1** Open the `static/styles.css` file.
2. **1.1.2** Add the following CSS styles for the form:
   ```css
   form {
       display: flex;
       flex-direction: column;
       max-width: 300px;
       margin: 0 auto;
   }

   input, button {
       margin: 10px 0;
       padding: 8px;
       font-size: 16px;
   }

   button {
       background-color: #4CAF50;
       color: white;
       border: none;
       cursor: pointer;
   }

   button:hover {
       background-color: #45a049;
   }
   ```
3. **1.1.3** Save the file.

## answer
```css
form {
    display: flex;
    flex-direction: column;
    max-width: 300px;
    margin: 0 auto;
}

input, button {
    margin: 10px 0;
    padding: 8px;
    font-size: 16px;
}

button {
    background-color: #4CAF50;
    color: white;
    border: none;
    cursor: pointer;
}

button:hover {
    background-color: #45a049;
}
```
