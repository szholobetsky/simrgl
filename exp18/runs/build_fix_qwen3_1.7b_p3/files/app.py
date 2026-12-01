from flask import Flask, render_template, request, redirect, url_for
import sqlite3

app = Flask(__name__)
conn = sqlite3.connect('inventory.db')
conn.execute('CREATE TABLE IF NOT EXISTS INVENTORY (id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_threshold INTEGER)')
conn.commit()

@app.route('/')
def hello():
    return render_template('hello.html')

@app.route('/add_stock', methods=['POST'])
def add_stock():
    item_id = request.form.get('item_id')
    quantity = request.form.get('quantity')

    if not item_id or not quantity:
        return redirect(url_for('hello'))

    try:
        item_id = int(item_id)
        quantity = int(quantity)
    except ValueError:
        return redirect(url_for('hello'))

    # Validate item_id and quantity
    if not validate_item_id(item_id) or not validate_quantity(quantity):
        return redirect(url_for('hello'))

    # Update inventory
    conn.execute('UPDATE INVENTORY SET quantity = quantity + ? WHERE id = ?', (quantity, item_id))
    conn.commit()

    return redirect(url_for('hello'))

def validate_item_id(item_id: int) -> bool:
    if item_id <= 0:
        return False
    return True

def validate_quantity(quantity: int) -> bool:
    if quantity <= 0:
        return False
    return True

if __name__ == '__main__':
    app.run()
