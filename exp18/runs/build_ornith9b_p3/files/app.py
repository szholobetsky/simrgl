from flask import Flask, render_template, request, redirect, url_for
import sqlite3

app = Flask(__name__)
app.config['DEBUG'] = False

def get_db():
    conn = sqlite3.connect('inventory.db')
    conn.execute('CREATE TABLE IF NOT EXISTS INVENTORY (id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_threshold INTEGER)')
    conn.commit()
    return conn

@app.route('/')
def hello():
    return render_template('hello.html')

@app.route('/add_stock', methods=['GET', 'POST'])
def add_stock():
    conn = get_db()
    try:
        if request.method == 'POST':
            item_id = request.form.get('item_id')
            quantity = request.form.get('quantity')

            try:
                item_id_int = int(item_id)
                quantity_int = int(quantity)
            except (ValueError, TypeError):
                print(f"Error: {item_id} and {quantity} are invalid")
                return render_template('add_stock.html', error="Invalid input. Please enter valid numbers.")

            if item_id_int <= 0:
                print(f"Error: {item_id_int} is not a positive integer")
                return render_template('add_stock.html', error="Item ID must be a positive integer.")

            if quantity_int <= 0:
                print(f"Error: {quantity_int} is not a positive integer")
                return render_template('add_stock.html', error="Quantity must be a positive integer.")

            cursor = conn.execute('SELECT id, quantity FROM INVENTORY WHERE id = ?', (item_id_int,))
            row = cursor.fetchone()

            if row is None:
                print(f"Error: Item ID {item_id_int} does not exist")
                return render_template('add_stock.html', error=f"Item ID {item_id_int} does not exist.")

            new_quantity = row[1] + quantity_int
            conn.execute('UPDATE INVENTORY SET quantity = ? WHERE id = ?', (new_quantity, item_id_int))
            conn.commit()
            print(f"Stock added successfully for item {item_id_int}")
            return redirect(url_for('inventory'))

        return render_template('add_stock.html')
    finally:
        conn.close()

@app.route('/use_stock', methods=['GET', 'POST'])
def use_stock():
    conn = get_db()
    try:
        if request.method == 'POST':
            item_id = request.form.get('item_id')
            quantity = request.form.get('quantity')

            try:
                item_id_int = int(item_id)
                quantity_int = int(quantity)
            except (ValueError, TypeError):
                print(f"Error: {item_id} and {quantity} are invalid")
                return render_template('use_stock.html', error="Invalid input. Please enter valid numbers.")

            if item_id_int <= 0:
                print(f"Error: {item_id_int} is not a positive integer")
                return render_template('use_stock.html', error="Item ID must be a positive integer.")

            if quantity_int <= 0:
                print(f"Error: {quantity_int} is not a positive integer")
                return render_template('use_stock.html', error="Quantity must be a positive integer.")

            cursor = conn.execute('SELECT id, quantity FROM INVENTORY WHERE id = ?', (item_id_int,))
            row = cursor.fetchone()

            if row is None:
                print(f"Error: Item ID {item_id_int} does not exist")
                return render_template('use_stock.html', error=f"Item ID {item_id_int} does not exist.")

            if row[1] < quantity_int:
                print(f"Error: Insufficient stock for item {item_id_int}")
                return render_template('use_stock.html', error=f"Insufficient stock for item {item_id_int}.")

            new_quantity = row[1] - quantity_int
            conn.execute('UPDATE INVENTORY SET quantity = ? WHERE id = ?', (new_quantity, item_id_int))
            conn.commit()
            print(f"Stock used successfully for item {item_id_int}")
            return redirect(url_for('inventory'))

        return render_template('use_stock.html')
    finally:
        conn.close()

@app.route('/shopping_list')
def shopping_list():
    conn = get_db()
    try:
        cursor = conn.execute('SELECT id, name, quantity, unit, low_threshold FROM INVENTORY WHERE quantity < low_threshold')
        items = cursor.fetchall()
        return render_template('shopping_list.html', items=items)
    finally:
        conn.close()

@app.route('/inventory')
def inventory():
    conn = get_db()
    try:
        cursor = conn.execute('SELECT id, name, quantity, unit, low_threshold FROM INVENTORY')
        items = cursor.fetchall()
        return render_template('inventory.html', items=items)
    finally:
        conn.close()

if __name__ == '__main__':
    app.run()
