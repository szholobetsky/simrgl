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
