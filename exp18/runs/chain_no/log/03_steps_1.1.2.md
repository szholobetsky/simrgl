# 03_steps_1.1.2  (62 s, prompt 1317 t, answer 155 t)

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
### Files of the System

1. **app.py**
   - Contains the Flask application logic.
   - Handles routes and interacts with the SQLite database.

2. **templates/add_stock.html**
   - Contains the HTML form for adding stock.

3. **static/styles.css**
   - Contains CSS styles for the HTML form.

4. **database.py**
   - Contains functions to interact with the SQLite database.

### Stored Data

1. **stock_item**
   - Table in SQLite database.
   - Fields:
     - `id` (INTEGER, PRIMARY KEY, AUTOINCREMENT)
     - `quantity` (INTEGER, NOT NULL)
     - `unit` (TEXT, NOT NULL)
     - `low_stock_threshold` (INTEGER, NOT NULL)

### Names and Signatures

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

The part 1.1.2:
# EXAMPLE-1.1.2: HTML Form for Adding Stock

### Implementation Specification

**WHO:** USER_INTERFACE  
**WHAT:** Displays an HTML form for adding stock with fields for item name, quantity, unit of measurement, and low-stock threshold.  
**DEPENDS ON:** none  

**DESCRIPTION:**  
The HTML form for adding stock is a user interface element that allows family members or shop owners to input details about the stock they are adding. It includes fields for the item name, quantity, unit of measurement, and the low-stock threshold. The form is submitted to the `/stock/update` route via a POST request.

**Implementation Approach:**  
1. **HTML Form Creation:** Create an HTML form that includes the following fields:
   - Item Name: input field with type="text" and required.
   - Quantity: input field with type="number" and required.
   - Unit of Measurement: input field with type="text" and required.
   - Low-Stock Threshold: input field with type="number" and required.

2. **Form Submission Handling:** When the form is submitted, it should trigger a POST request to the `/stock/update` route. The form data should be included in the request body.

3. **Validation:** Before submitting the form, validate the input fields to ensure they meet the required criteria (e.g., non-empty and correct data types).

4. **Error Handling:** If any validation fails, display an error message to the user. If the form is valid, display a success message.

**Edge Cases:**  
- Empty or invalid input for any of the fields should trigger an error.
- Large numbers or non-numeric values for quantity and low-stock threshold should be handled gracefully.

**ACCEPTANCE CRITERIA:**  
- **Exact Success Condition and Response:**
  - User fills out the form with valid data and submits it.
  - The form should submit a POST request to the `/stock/update` route.
  - A success message should be displayed to the user indicating that the stock was updated successfully.

- **Exact Invalid-Input Condition and Response:**
  - User fills out the form with invalid data (e.g., empty fields, non-numeric values) and submits it.
  - The form should display an error message indicating that the input is invalid.

**BOUNDARIES:**  
- The scope does not include handling user authentication or authorization.

## answer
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
