from flask import Flask, render_template, request, redirect, url_for, flash
import sqlite3

app = Flask(__name__)
app.config['DEBUG'] = False

def get_db_connection():
    conn = sqlite3.connect('inventory.db')
    conn.row_factory = sqlite3.Row
    return conn

def validate_item_id(item_id: str) -> bool:
    try:
        item_id = int(item_id)
        return item_id > 0
    except ValueError:
        return False

def validate_quantity(quantity: str) -> bool:
    try:
        quantity = int(quantity)
        return quantity > 0
    except ValueError:
        return False

@app.route('/')
def hello():
    conn = get_db_connection()
    items = conn.execute('SELECT * FROM INVENTORY').fetchall()
    conn.close()
    return render_template('inventory.html', items=items)

@app.route('/add_stock', methods=['GET', 'POST'])
def add_stock():
    if request.method == 'POST':
        item_id = request.form['item_id']
        quantity = request.form['quantity']

        if not validate_item_id(item_id):
            flash('Invalid item ID. Must be a positive integer.')
            return redirect(url_for('hello'))

        if not validate_quantity(quantity):
            flash('Invalid quantity. Must be a positive integer.')
            return redirect(url_for('hello'))

        conn = get_db_connection()
        conn.execute('UPDATE INVENTORY SET quantity = quantity + ? WHERE id = ?', (quantity, item_id))
        conn.commit()
        conn.close()

        flash('Stock added successfully.')
        return redirect(url_for('hello'))

    return render_template('add_stock.html')

@app.route('/use_stock', methods=['GET', 'POST'])
def use_stock():
    if request.method == 'POST':
        item_id = request.form['item_id']
        quantity = request.form['quantity']

        if not validate_item_id(item_id):
            flash('Invalid item ID. Must be a positive integer.')
            return redirect(url_for('hello'))

        if not validate_quantity(quantity):
            flash('Invalid quantity. Must be a positive integer.')
            return redirect(url_for('hello'))

        conn = get_db_connection()
        item = conn.execute('SELECT * FROM INVENTORY WHERE id = ?', (item_id,)).fetchone()
        if item and item['quantity'] >= int(quantity):
            conn.execute('UPDATE INVENTORY SET quantity = quantity - ? WHERE id = ?', (quantity, item_id))
            conn.commit()
            conn.close()

            flash('Stock used successfully.')
        else:
            flash('Insufficient stock or invalid item ID.')
            conn.close()

        return redirect(url_for('hello'))

    return render_template('use_stock.html')

@app.route('/shopping_list')
def shopping_list():
    conn = get_db_connection()
    items = conn.execute('SELECT * FROM INVENTORY WHERE quantity < low_threshold').fetchall()
    conn.close()
    return render_template('shopping_list.html', items=items)

if __name__ == '__main__':
    app.run()
