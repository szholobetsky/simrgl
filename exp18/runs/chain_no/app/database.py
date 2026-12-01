import sqlite3

def validate_input(quantity, unit, low_stock_threshold):
    # (1.1.3.1) Check if quantity is a positive integer
    if not isinstance(quantity, int) or quantity <= 0:
        raise ValueError("Quantity must be a positive integer")
    
    # (1.1.3.2) Check if unit is a non-empty string
    if not isinstance(unit, str) or unit.strip() == "":
        raise ValueError("Unit must be a non-empty string")
    
    # (1.1.3.3) Check if low_stock_threshold is a non-negative integer
    if not isinstance(low_stock_threshold, int) or low_stock_threshold < 0:
        raise ValueError("Low stock threshold must be a non-negative integer")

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
