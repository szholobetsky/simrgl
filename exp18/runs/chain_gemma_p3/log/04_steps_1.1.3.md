# 04_steps_1.1.3  (43 s, prompt 650 t, answer 136 t)
model: gemma4:e4b

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
Files:
app.py: Contains the Flask application setup, routes, and business logic for managing the inventory.
templates/index.html: Contains the main HTML template for displaying the inventory and the form for adding stock.

Data:
inventory: SQLite database file storing item stock information.

Cross-File References:
app.py uses templates/index.html for rendering HTML pages.
app.py uses inventory for database operations.

The part 1.1.3:
# EXAMPLE-1.1.3: SQLite Table and Columns

**WHO:** Server-side code

**WHAT:** Implement the `add_stock` action to update the `quantity` of an item in the SQLite database and redirect to the inventory page.

**DEPENDS ON:** none

**DESCRIPTION:**
The `add_stock` action will handle POST requests to the `/add_stock` route. It will update the `quantity` of the specified item by adding the provided `quantity` value. The action will include server-side validation to ensure the `item_id` and `quantity` are provided and are valid integers. If the validation fails, an error message will be displayed on the same page. Upon successful update, the user will be redirected to the main inventory page.

The implementation approach involves:
1. Parsing the incoming request to extract `item_id` and `quantity`.
2. Connecting to the SQLite database and retrieving the item with the given `item_id`.
3. Updating the `quantity` field of the item by adding the provided `quantity`.
4. Committing the changes to the database.
5. Redirecting the user to the main inventory page.

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:** The `quantity` of the specified item should be updated in the database, and the user should be redirected to the main inventory page (HTTP 302 status code with `Location: /`).
- **Exact Invalid-Input Condition and Response:** If the `item_id` is invalid or the `quantity` is not a valid integer, an error message should be displayed on the same page (HTTP 200 status code with an error message).

**BOUNDARIES:**
- **Scope Excluded:** Bulk transactions, multi-user access

## answer
app.py: Implement the `add_stock` route to handle POST requests, validate input, update item quantity in `inventory`, and redirect on success.
app.py: Add logic to parse `item_id` and `quantity` from the request for the `/add_stock` route.
app.py: Implement database connection and update query for `inventory` using `item_id` and new `quantity`.
app.py: Add error handling for invalid `item_id` or non-integer `quantity` in the `/add_stock` route.
app.py: Add redirection logic to `/` upon successful stock addition.
