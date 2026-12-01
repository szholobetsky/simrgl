# 06_steps_1.1.5  (119 s, prompt 1171 t, answer 459 t)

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

The part 1.1.5:
# EXAMPLE-1.1.5: Response to User

**WHO: User**

**WHAT: The user sees a confirmation message indicating that the stock has been successfully added or updated. If there are any validation errors, the user sees appropriate error messages guiding them on what needs to be corrected.**

**DEPENDS ON: none**

**DESCRIPTION:**
When the user submits the `ADD_STOCK_FORM`, the system should handle the form submission and perform the following steps:
1. **Validation**: Check the submitted values for `QUANTITY`, `UNIT`, and `LOW_STOCK_THRESHOLD` against any validation rules (e.g., `QUANTITY` must be a positive number, etc.).
2. **Update Inventory**: If the validation passes, update the `INVENTORY` with the new stock values.
3. **Generate Validation Messages**: If the validation fails, generate appropriate `VALIDATION_MESSAGES` (e.g., "Quantity must be a positive number").
4. **Display Messages**: Show the `VALIDATION_MESSAGES` to the user, either as an error message or a success message.
5. **Form Submission**: Ensure that the form submission is handled correctly, redirecting the user to the appropriate page after the action is completed.

**ACCEPTANCE CRITERIA:**
- **Success Condition**: If the form is submitted with valid data, the user should see a success message indicating that the stock has been successfully added or updated.
- **Invalid Input Condition**: If the form is submitted with invalid data, the user should see error messages guiding them on what needs to be corrected.

**BOUNDARIES:**
- **Scope Excluded**: External systems, third-party integrations, and legacy systems.

## answer
**FILE: app.py | app**

```python
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)
inventory = {}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    item_name = request.form.get('item_name')
    quantity = request.form.get('quantity')
    unit = request.form.get('unit')
    low_stock_threshold = request.form.get('low_stock_threshold')

    # Validation
    errors = []
    if not item_name:
        errors.append("Item name is required.")
    if not quantity.isdigit() or int(quantity) <= 0:
        errors.append("Quantity must be a positive number.")
    if not unit:
        errors.append("Unit is required.")
    if not low_stock_threshold.isdigit() or int(low_stock_threshold) <= 0:
        errors.append("Low stock threshold must be a positive number.")

    if errors:
        return render_template('add_stock.html', errors=errors)

    # Update inventory
    inventory[item_name] = {
        'quantity': int(quantity),
        'unit': unit,
        'low_stock_threshold': int(low_stock_threshold)
    }

    return render_template('add_stock.html', success=True)
```

**FILE: templates/add_stock.html | form**

```html
<form action="/stock/update" method="POST">
    <input type="text" name="item_name" required>
    <input type="number" name="quantity" required>
    <input type="text" name="unit" required>
    <input type="number" name="low_stock_threshold" required>
    <button type="submit">Submit</button>
</form>

{% if errors %}
    <ul>
        {% for error in errors %}
            <li>{{ error }}</li>
        {% endfor %}
    </ul>
{% endif %}

{% if success %}
    <p>Stock updated successfully!</p>
{% endif %}
```

**FILE: static/styles.css | CSS styles for the form**

```css
form {
    display: flex;
    flex-direction: column;
    max-width: 300px;
    margin: 0 auto;
}

input, button {
    margin-top: 10px;
}
```
