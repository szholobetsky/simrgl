from flask import Flask, render_template, request, redirect, url_for, flash

**add_stock function:**

`add_stock(conn: sqlite3.Connection, item_id: int, quantity: int) -> bool`
  Updates the `quantity` of an item in the `INVENTORY` table.
  1. Executes `SELECT * FROM INVENTORY WHERE id = item_id` to fetch the item.
     - If no item found, returns `False` with an error message.
  2. Validates `quantity` is positive.
     - If invalid, returns `False` with an error message.
  3. Executes `UPDATE INVENTORY SET quantity = quantity + quantity WHERE id = item_id`.
  4. Commits the transaction.
  5. Returns `True` on success.

**Route handler:**

`@app.route('/add_stock', methods=['POST'])`:
  Parses `item_id` and `quantity` from the request form.
  Calls `add_stock(conn, item_id, quantity)`.
  - If `add_stock` returns `False`, flashes an error message.
  - Redirects to `/` on success.

**Changes to existing Flask route:**

---

---

---

import sqlite3

import re

app = Flask(__name__)

app.config['DEBUG'] = False

# Initialize SQLite connection and table

def init_db():
    conn = sqlite3.connect('inventory.db')
    conn.execute('''
    CREATE TABLE IF NOT EXISTS INVENTORY (
        ID INTEGER PRIMARY KEY,
        NAME TEXT NOT NULL,
        QUANTITY INTEGER NOT NULL,
        UNIT TEXT,
        LOW_THRESHOLD INTEGER NOT NULL
    )
    ''')
    conn.commit()
    conn.close()

init_db()

# Constants for error messages

ERROR_MESSAGES = {
    'INVALID_QUANTITY': 'Quantity must be a positive integer.',
    'ITEM_NOT_FOUND': 'Item not found in inventory.',
    'INVALID_ITEM_ID': 'Invalid item ID.',
    'INVALID_LOW_THRESHOLD': 'Low threshold must be greater than 0.'

}

@app.route('/add_stock', methods=['POST'])

def add_stock():
    item_id = request.form.get('item_id')
    quantity = request.form.get('quantity')

    if not item_id or not quantity:
        flash("Missing item_id or quantity.", category="error")
        return redirect(url_for('inventory'))

    try:
        item_id = int(item_id)
        quantity = int(quantity)
    except ValueError:
        flash("Invalid item_id or quantity. Must be integers.", category="error")
        return redirect(url_for('inventory'))

    conn = sqlite3.connect('inventory.db')
    try:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM INVENTORY WHERE id = ?', (item_id,))
        item = cursor.fetchone()

        if not item:
            flash("Item not found.", category="error")
            return redirect(url_for('inventory'))

        success = add_stock(conn, item_id, quantity)
        if not success:
            return redirect(url_for('inventory'))

        conn.commit()
    except Exception as e:
        flash(f"Database error: {str(e)}", category="error")
        return redirect(url_for('inventory'))
    finally:
        conn.close()

    return redirect(url_for('inventory'))

@app.route('/')

def inventory():
    conn = sqlite3.connect('inventory.db')
    cursor = conn.cursor()
    cursor.execute('SELECT ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD FROM INVENTORY')
    items = cursor.fetchall()
    conn.close()
    return render_template('inventory.html', items=items)

@app.route('/use_stock', methods=['POST'])

def use_stock():
    item_id = request.form.get('item_id')
    quantity = request.form.get('quantity')

    # Validate inputs
    if not item_id or not quantity:
        flash(ERROR_MESSAGES['INVALID_ITEM_ID'], 'error')
        return redirect(url_for('inventory'))

    if not re.match(r'^[0-9]+$', quantity):
        flash(ERROR_MESSAGES['INVALID_QUANTITY'], 'error')
        return redirect(url_for('inventory'))

    quantity = int(quantity)

    # Fetch item from database
    conn = sqlite3.connect('inventory.db')
    cursor = conn.cursor()

    cursor.execute('SELECT QUANTITY, LOW_THRESHOLD FROM INVENTORY WHERE ID = ?', (item_id,))
    item = cursor.fetchone()

    if not item:
        flash(ERROR_MESSAGES['ITEM_NOT_FOUND'], 'error')
        return redirect(url_for('inventory'))

    current_quantity = item[0]
    low_threshold = item[1]

    if current_quantity < quantity:
        flash(ERROR_MESSAGES['INVALID_QUANTITY'], 'error')
        return redirect(url_for('inventory'))

    new_quantity = current_quantity - quantity

    # Update inventory
    cursor.execute('UPDATE INVENTORY SET QUANTITY = ? WHERE ID = ?', (new_quantity, item_id))
    conn.commit()

    conn.close()
    return redirect(url_for('inventory'))

@app.route('/shopping_list')

def shopping_list():
    conn = sqlite3.connect('inventory.db')
    cursor = conn.cursor()

    cursor.execute('SELECT ID, NAME, QUANTITY, UNIT, LOW_THRESHOLD FROM INVENTORY WHERE QUANTITY < LOW_THRESHOLD')
    items = cursor.fetchall()
    conn.close()

    return render_template('shopping_list.html', items=items)

FUNCTION: `add_stock` route handler; updates item quantity in `INVENTORY` table.
  - **Inputs:**
    - `request` (Flask request object)
    - `item_id` (int, from `request.form['item_id']`)
    - `quantity` (int, from `request.form['quantity']`)

  - **Methods:**
    `get_item(item_id: int) -> ITEM or None`
      1. Executes `SELECT * FROM INVENTORY WHERE ID = item_id`.
      2. Returns the matching `ITEM` or `None` if not found.

    `validate_item(item: ITEM) -> bool`
      1. Checks if `item.QUANTITY >= 0` and `item.LOW_THRESHOLD > 0`.
      2. Returns `True` if valid, otherwise `False`.

    `update_item_quantity(item: ITEM, quantity: int) -> bool`
      1. Updates `item.QUANTITY += quantity` in `INVENTORY`.
      2. Commits transaction.
      3. Returns `True` if successful, otherwise `False`.

  - **Steps:**
    1. Retrieve `conn` from Flask app.
    2. Fetch `item` using `get_item(item_id)`.
    3. If `item` is `None`, flash error: `"Item not found."`.
    4. If `item` is invalid, flash error: `"Invalid item data."`.
    5. If `quantity` is invalid (non-positive), flash error: `"Quantity must be > 0."`.
    6. Execute `UPDATE INVENTORY SET QUANTITY = QUANTITY + ? WHERE ID = ?` with `quantity` and `item_id`.
    7. Commit transaction.
    8. Redirect to `/inventory`.

  - **Route Definition:**
    ```python
    @app.route('/add_stock', methods=['POST'])
    def add_stock():
      item_id = request.form.get('item_id')
      quantity = request.form.get('quantity')

      if not item_id or not quantity:
        flash("Item ID and quantity are required.", "error")
        return redirect(url_for('add_stock'))

      try:
        conn = sqlite3.connect('inventory.db')
        item = get_item(int(item_id))

        if not item:
          flash("Item not found.", "error")
        elif not validate_item(item):
          flash("Invalid item data.", "error")
        elif not validate_quantity(int(quantity)):
          flash("Quantity must be > 0.", "error")
        else:
          if update_item_quantity(item, int(quantity)):
            flash("Stock added successfully.", "success")
          else:
            flash("Failed to update stock.", "error")
      except Exception as e:
        flash(f"Error: {str(e)}", "error")

      return redirect(url_for('inventory'))
    ```

METHOD: `get_item` (pseudocode for fetching a single item by ID).
  - **Inputs:**
    - `item_id` (int)

  - **Steps:**
    1. Executes `SELECT * FROM INVENTORY WHERE ID = ?` with `item_id`.
    2. Returns the first matching row as a dictionary or `None` if no match.

  - **Usage in `add_stock`:**
    ```python
    def get_item(item_id: int) -> dict or None:
      conn = sqlite3.connect('inventory.db')
      item = conn.execute('SELECT * FROM INVENTORY WHERE ID = ?', (item_id,)).fetchone()
      conn.close()
      return item
    ```
