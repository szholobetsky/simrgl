from flask import Flask
import sqlite3 as db
from flask_wtf import FlaskForm
from wtforms import StringField, IntegerField

def initialize_database():
    conn = db.connect(":memory:")  # or use a file path like "inventory.db"
    cursor = conn.cursor()
    cursor.execute("CREATE TABLE IF NOT EXISTS items (item_id INTEGER PRIMARY KEY, name TEXT, quantity INTEGER, unit TEXT, low_stock_threshold INTEGER)")
    conn.commit()
    conn.close()

def define_ADD_STOCK_FORM():
    class ADD_STOCK_FORM(FlaskForm):
        item_id = StringField("Item ID")
        quantity = IntegerField("Quantity")
    return ADD_STOCK_FORM

def setup_routes(app):
    @app.route("/", methods=["GET"])
    def main_inventory_page():
        return app.render_template("index.html")

    @app.route("/add_stock", methods=["POST"])
    def add_stock_route(request):
        form = ADD_STOCK_FORM()
        if form.validate_on_submit():
            item_id = request.form.get("item_id")
            quantity = request.form.get("quantity")
            if validate_form_data(request.form):
                update_item_quantity(item_id, quantity)
                commit_transaction(db)
                return redirect_to_main_inventory_page(request)
        else:
            error_message = "Invalid form data"
            return render_error_page(request, error_message)

def validate_form_data(form_data):
    item_id = form_data.get("item_id")
    quantity = form_data.get("quantity")

    try:
        item_id_int = int(item_id)
    except ValueError:
        return False

    if int(quantity) < 0:
        return False

    return fetch_item_by_id(item_id_int) is not None

def fetch_item_by_id(item_id):
    conn = db.connect(":memory:")  # or use a file path like "inventory.db"
    cursor = conn.cursor()
    cursor.execute("SELECT item_id FROM items WHERE item_id = ?", (item_id,))
    result = cursor.fetchone()
    conn.close()
    return result

def update_item_quantity(item_id, quantity):
    conn = db.connect(":memory:")  # or use a file path like "inventory.db"
    cursor = conn.cursor()
    cursor.execute(
        "UPDATE items SET quantity = quantity + ? WHERE item_id = ?",
        (int(quantity), item_id)
    )
    conn.commit()
    conn.close()

def commit_transaction(db_connection):
    db_connection.commit()

def redirect_to_main_inventory_page(request):
    return redirect("/")

def render_error_page(request, error_message):
    return render_template("index.html", error_message=error_message)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = "your_secret_key_here"  # Required for form validation

# Initialize database and routes
initialize_database()
app.form_class = define_ADD_STOCK_FORM()
setup_routes(app)

if __name__ == "__main__":
    app.run(debug=True)
