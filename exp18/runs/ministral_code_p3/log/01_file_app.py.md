# 01_file_app.py  (17 s, prompt 2046 t, answer 629 t)
model: ministral-3:3b

## system
Write the complete file app.py from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of app.py:
**app.py** *(Exact signatures and steps)*

---

### **Imports**
1.1.1 **FILE: app.py** EXACT_FUNCTION = "import_flask", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from flask import Flask"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "Flask"`.

1.1.2 **FILE: app.py** EXACT_FUNCTION = "import_sqlite3", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "import sqlite3 as db"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "sqlite3"`.

1.1.3 **FILE: app.py** EXACT_FUNCTION = "import_flask_wtf", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from flask_wtf import FlaskForm"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "FlaskForm"`.

1.1.4 **FILE: app.py** EXACT_FUNCTION = "import_WTF", EXACT_TYPE = "import statement":
   - `EXACT_NAME = "from wtforms import StringField, IntegerField"`, `EXACT_TYPE = "import"`, `EXACT_VALUE = "WTForms"`.

---

### **Database Setup**
1.1.5 **FILE: app.py** EXACT_FUNCTION = "initialize_database", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.5.1 Opens `inventory.db` with `EXACT_NAME = "db"`, `EXACT_TYPE = "connection"`, `EXACT_METHOD = "connect"`, `EXACT_PARAMETERS = (":memory:" or file path)`.
     1.1.5.2 Calls `EXACT_FUNCTION = "create_table"`, `EXACT_TYPE = "function"`, on `EXACT_NAME = "items"`, `EXACT_TYPE = "table"`:
       - Uses `EXACT_FUNCTION = "cursor.execute"`, `EXACT_TYPE = "execute"`, `EXACT_PARAMETERS = ("CREATE TABLE IF NOT EXISTS items ("` + `"item_id INTEGER PRIMARY KEY, "` + `"name TEXT, "` + `"quantity INTEGER, "` + `"unit TEXT, "` + `"low_stock_threshold INTEGER)"`).
     1.1.5.3 Commits changes with `EXACT_FUNCTION = "db.commit"`, `EXACT_TYPE = "commit"`.

---

### **Form Definition**
1.1.6 **FILE: app.py** EXACT_FUNCTION = "define_ADD_STOCK_FORM", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.6.1 Defines `EXACT_NAME = "ADD_STOCK_FORM"`, `EXACT_TYPE = "form class"`, inheriting from `EXACT_NAME = "FlaskForm"`, `EXACT_TYPE = "class"`.
     1.1.6.2 Adds `EXACT_NAME = "item_id"`, `EXACT_TYPE = "field"`, with `EXACT_FUNCTION = "StringField"`, `EXACT_TYPE = "field type"`, `EXACT_PARAMETERS = ("Item ID",)`.
     1.1.6.3 Adds `EXACT_NAME = "quantity"`, `EXACT_TYPE = "field"`, with `EXACT_FUNCTION = "IntegerField"`, `EXACT_TYPE = "field type"`, `EXACT_PARAMETERS = ("Quantity",)`.
     1.1.6.4 Returns `EXACT_NAME = "ADD_STOCK_FORM"`, `EXACT_TYPE = "form class"`.

---

### **Route Handlers**
1.1.7 **FILE: app.py** EXACT_FUNCTION = "setup_routes", EXACT_TYPE = "function":
   - Takes no parameters.
   - Returns `None`.
   - Steps:
     1.1.7.1 Registers `EXACT_NAME = "main_inventory_page"`, `EXACT_TYPE = "route"`, with `EXACT_METHOD = "GET"`, `EXACT_PARAMETERS = ("/",)`.
     1.1.7.2 Registers `EXACT_NAME = "add_stock_route"`, `EXACT_TYPE = "route"`, with `EXACT_METHOD = "POST"`, `EXACT_PARAMETERS = ("/add_stock",)`.
     1.1.7.3 Calls `EXACT_FUNCTION = "render_template"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("index.html",)` for `EXACT_NAME = "main_inventory_page"`, `EXACT_TYPE = "route"`.

---

#### **`/add_stock` (POST) Route**
1.1.8 **FILE: app.py** EXACT_FUNCTION = "add_stock_route", EXACT_TYPE = "route handler":
   - Takes `EXACT_NAME = "request"`, `EXACT_TYPE = "request object"` as parameter.
   - Returns `None`.
   - Steps:
     1.1.8.1 Calls `EXACT_FUNCTION = "validate_form_data"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("request.form",)`.
       - Returns `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`, `EXACT_VALUE = "True"` if valid, else `EXACT_VALUE = "False"`.
     1.1.8.2 If `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`, `EXACT_VALUE = "True"`:
       1.1.8.2.1 Calls `EXACT_FUNCTION = "update_item_quantity"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("item_id", "quantity")`, where `item_id` and `quantity` are extracted from `request.form`.
       1.1.8.2.2 Calls `EXACT_FUNCTION = "commit_transaction"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("db",)`.
       1.1.8.2.3 Calls `EXACT_FUNCTION = "redirect_to_main_inventory_page"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("/",)`.
     1.1.8.3 Else (invalid form):
       1.1.8.3.1 Calls `EXACT_FUNCTION = "handle_invalid_input"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("error_message",)`.
       1.1.8.3.2 Returns `EXACT_NAME = "render_error_page"`, `EXACT_TYPE = "response"`, `EXACT_PARAMETERS = ("index.html",)` with `EXACT_NAME = "error_message"`.

---

#### **`validate_form_data`**
1.1.9 **FILE: app.py** EXACT_FUNCTION = "validate_form_data", EXACT_TYPE = "function":
   - Takes `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"` as parameter.
   - Returns `EXACT_NAME = "form_valid"`, `EXACT_TYPE = "boolean"`.
   - Steps:
     1.1.9.1 Extracts `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, `EXACT_PARAMETERS = ("item_id",)` from `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"`.
     1.1.9.2 Extracts `EXACT_NAME = "quantity"`, `EXACT_TYPE = "value"`, `EXACT_PARAMETERS = ("quantity",)` from `EXACT_NAME = "form_data"`, `EXACT_TYPE = "dict"`.
     1.1.9.3 Checks if `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, is an integer with `EXACT_FUNCTION = "int(item_id)"`, `EXACT_TYPE = "conversion"`, `EXACT_PARAMETERS = ("item_id",)`.
       - If `EXACT_FUNCTION = "int(item_id)"`, `EXACT_TYPE = "conversion"`, fails, returns `EXACT_VALUE = "False"`.
     1.1.9.4 Checks if `EXACT_NAME = "quantity"`, `EXACT_TYPE = "value"`, is a non-negative integer with `EXACT_FUNCTION = "int(quantity) >= 0"`, `EXACT_TYPE = "check"`, `EXACT_PARAMETERS = ("quantity",)`.
       - If `EXACT_FUNCTION = "int(quantity) >= 0"`, `EXACT_TYPE = "check"`, fails, returns `EXACT_VALUE = "False"`.
     1.1.9.5 Checks if `EXACT_NAME = "item_id"`, `EXACT_TYPE = "value"`, exists in `EXACT_NAME = "items"`, `EXACT_TYPE = "table"` with `EXACT_FUNCTION = "fetch_item_by_id"`, `EXACT_TYPE = "function"`, `EXACT_PARAMETERS = ("item_id",)`

## answer
```python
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
```
