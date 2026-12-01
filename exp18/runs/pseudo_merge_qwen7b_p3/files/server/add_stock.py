from flask import Flask, request, redirect, render_template
import sqlite3

app = Flask(__name__)

def update_quantity(item_id, quantity):
    conn = sqlite3.connect('inventory.db')
    cursor = conn.cursor()
    cursor.execute("UPDATE inventory SET quantity = quantity + ? WHERE id = ?", (quantity, item_id))
    conn.commit()
    conn.close()

@app.route('/add_stock', methods=['POST'])
def add_stock():
    item_id = request.form.get('item_id')
    quantity = request.form.get('quantity')

    if not item_id or not quantity:
        return render_template('inventory.html', error="Item ID and quantity are required")

    try:
        quantity = int(quantity)
    except ValueError:
        return render_template('inventory.html', error="Invalid quantity")

    update_quantity(item_id, quantity)
    return redirect('/')
