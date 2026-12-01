**Pseudocode for Stock Addition Route Handler**

```python
import sqlite3
from flask import request, redirect, url_for, flash, render_template

# Constants
ITEM_ID = "item_id"
QUANTITY = "quantity"
INVENTORY_DB = "inventory.db"
REDIRECT_PATH = "/"
ERROR_MESSAGE = "Invalid input: item_id or quantity must be integers."
VALID_ITEM_ID = 1
VALID_QUANTITY = 1

def add_stock_route():
    """
    Handles POST requests to /add_stock.
    Updates the quantity of an item in the database and redirects to the inventory page.

    1. Checks if the request method is POST.
    2. Extracts `item_id` and `quantity` from POST data.
    3. Validates that both are provided and are integers.
       - If not, displays an error message on the same page.
    4. Connects to the SQLite database.
       - Opens connection to `INVENTORY_DB`.
    5. Retrieves the item with the given `item_id`.
       - If item does not exist, displays an error message.
    6. Updates the item's quantity by adding the provided `quantity`.
    7. Commits the changes to the database.
    8. Closes the database connection.
    9. Redirects to `REDIRECT_PATH`.
    """
    if request.method != "POST":
        return redirect(url_for("inventory_page"))

    item_id = request.form.get(ITEM_ID)
    quantity = request.form.get(QUANTITY)

    if not (item_id and quantity):
        flash(ERROR_MESSAGE)
        return render_template("add_stock_form.html")

    if not (ITEM_ID_VALIDATION(item_id) and QUANTITY_VALIDATION(quantity)):
        flash(ERROR_MESSAGE)
        return render_template("add_stock_form.html")

    try:
        with sqlite3.connect(INVENTORY_DB) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT QUANTITY FROM ITEM WHERE ID = ?", (item_id,))
            existing_quantity = cursor.fetchone()

            if not existing_quantity:
                flash(ERROR_MESSAGE)
                return render_template("add_stock_form.html")

            new_quantity = existing_quantity[0] + int(quantity)
            cursor.execute(
                "UPDATE ITEM SET QUANTITY = ? WHERE ID = ?",
                (new_quantity, item_id)
            )
            conn.commit()
    except Exception as e:
        flash(f"Database error: {str(e)}")
        return render_template("add_stock_form.html")

    return redirect(url_for("inventory_page"))

def ITEM_ID_VALIDATION(item_id):
    """
    Validates that `item_id` is an integer and exists in the database.

    1. Checks if `item_id` is a valid integer.
    2. Returns True if valid, False otherwise.
    """
    return item_id.isdigit() and int(item_id) > 0

def QUANTITY_VALIDATION(quantity):
    """
    Validates that `quantity` is a positive integer.

    1. Checks if `quantity` is a valid integer and positive.
    2. Returns True if valid, False otherwise.
    """
    return quantity.isdigit() and int(quantity) > 0
```

---
