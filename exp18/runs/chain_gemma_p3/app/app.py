from flask import Flask, render_template, request, redirect, url_for
import sqlite3
import os

# Global Variables/Setup
app = Flask(__name__)
DATABASE = "inventory.db"

def create_database():
    """
    Connects to the SQLite database and creates the INVENTORY table if it doesn't exist.
    """
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS INVENTORY (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_threshold INTEGER NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def get_db_connection():
    """
    Connects to the SQLite database and returns the connection object.
    """
    return sqlite3.connect(DATABASE)

def get_inventory_data():
    """
    Retrieves all inventory records from the INVENTORY table.
    Returns a list of tuples: (id, name, quantity, unit, low_threshold).
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, quantity, unit, low_threshold FROM INVENTORY")
    data = cursor.fetchall()
    conn.close()
    return data

def add_stock_to_inventory(item_id: str, quantity_to_add: int) -> bool:
    """
    Increments the stock quantity for a given item_id.
    Assumes the item_id already exists.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        # Update the quantity
        cursor.execute(
            "UPDATE INVENTORY SET quantity = quantity + ? WHERE id = ?",
            (quantity_to_add, item_id)
        )
        # Check if any row was actually updated
        if cursor.rowcount == 0:
            conn.rollback()
            return False # Item not found during update attempt
        
        conn.commit()
        return True
    except sqlite3.Error as e:
        conn.rollback()
        print(f"Database error during stock update: {e}")
        return False
    finally:
        conn.close()

@app.route('/', methods=['GET'])
def index():
    """
    Handles GET requests for the root path, displaying the current inventory.
    """
    inventory_data = get_inventory_data()
    # Convert list of tuples to list of dictionaries for easier template use
    inventory_list = []
    for row in inventory_data:
        inventory_list.append({
            'id': row[0],
            'name': row[1],
            'quantity': row[2],
            'unit': row[3],
            'low_threshold': row[4]
        })
    
    return render_template('index.html', inventory=inventory_list)

@app.route('/add_stock', methods=['POST'])
def add_stock_route():
    """
    Handles POST requests to add stock to an item. Performs extensive validation.
    """
    # Initialize error/success messages
    error_message = None
    success_message = None
    
    # 1. Retrieve form data
    item_id = request.form.get('item_id')
    quantity_str = request.form.get('quantity')
    
    # 2. Validation Check 1 (Presence)
    if not item_id or not quantity_str:
        error_message = "Both Item ID and Quantity are required."
        return render_template('index.html', inventory=get_inventory_data(), error_message=error_message, form_data=request.form)

    # 3. Validation Check 2 (Type/Format)
    try:
        quantity = int(quantity_str)
    except ValueError:
        error_message = "Quantity must be a valid whole number."
        return render_template('index.html', inventory=get_inventory_data(), error_message=error_message, form_data=request.form)

    # 4. Validation Check 3 (Value)
    if quantity < 0:
        error_message = "Quantity to add cannot be negative."
        return render_template('index.html', inventory=get_inventory_data(), error_message=error_message, form_data=request.form)

    # 5. Validation Check 4 (Existence)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM INVENTORY WHERE id = ?", (item_id,))
    item_exists = cursor.fetchone()
    conn.close()
    
    if not item_exists:
        error_message = f"Error: Item ID '{item_id}' does not exist in the inventory."
        return render_template('index.html', inventory=get_inventory_data(), error_message=error_message, form_data=request.form)

    # 6. Processing (All validations passed)
    if add_stock_to_inventory(item_id, quantity):
        success_message = f"Successfully added {quantity} units to item {item_id}."
        # Redirect to prevent form resubmission on refresh
        return redirect(url_for('index'))
    else:
        # This case should theoretically be caught by the existence check, 
        # but serves as a fallback for database write errors.
        error_message = "A database error occurred while updating stock. Please try again."
        return render_template('index.html', inventory=get_inventory_data(), error_message=error_message, form_data=request.form)


def __init__(self):
    """
    Initializes the Flask app and ensures the database structure exists.
    """
    # Ensure the database is set up when the module is loaded/app starts
    create_database()

def run():
    """
    Runs the Flask application.
    """
    app.run(debug=True)

if __name__ == '__main__':
    # This block ensures that if the file is run directly, the app starts.
    # In a proper deployment, Flask handles this, but for local testing:
    run()
