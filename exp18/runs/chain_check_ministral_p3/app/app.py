from flask import Flask, render_template, request, redirect, url_for
import sqlite3 as db
from flask_wtf import FlaskForm
from wtforms import StringField, IntegerField

app = Flask(__name__)

# Database Setup
def initialize_database():
    db = db.connect("inventory.db")
    cursor = db.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS items (item_id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_stock_threshold INTEGER)")
    db.commit()

# Form Definition
class ADD_STOCK_FORM(FlaskForm):
    item_id = StringField("Item ID")
    quantity = IntegerField("Quantity")

# Route Handlers
@app.route("/", methods=["GET"])
def main_inventory_page():
    return render_template("index.html")

@app.route("/add_stock", methods=["POST"])
def add_stock_route():
    form = ADD_STOCK_FORM(request.form)
    if form.validate_on_submit():
        item_id = form.item_id.data
        quantity = form.quantity.data
        update_item_quantity(item_id, quantity)
        commit_transaction(db)
        return redirect(url_for("main_inventory_page"))
    else:
        error_message = "Invalid input. Please enter a valid item ID and quantity."
        return render_template("index.html", error_message=error_message)

# Helper Functions
def validate_form_data(form_data):
    item_id = form_data.get("item_id")
    quantity = form_data.get("quantity")
    try:
        item_id = int(item_id)
    except ValueError:
        return False
    if int(quantity) < 0:
        return False
    if not fetch_item_by_id(item_id):
        return False
    return True

def update_item_quantity(item_id, quantity):
    cursor = db.cursor()
    cursor.execute("UPDATE items SET quantity = quantity + ? WHERE item_id = ?", (quantity, item_id))

def commit_transaction(db):
    db.commit()

def fetch_item_by_id(item_id):
    cursor = db.cursor()
    cursor.execute("SELECT * FROM items WHERE item_id = ?", (item_id,))
    return cursor.fetchone()

# Initialize Database
initialize_database()

if __name__ == "__main__":
    app.run(debug=True)
