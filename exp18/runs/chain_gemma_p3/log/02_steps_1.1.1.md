# 02_steps_1.1.1  (31 s, prompt 561 t, answer 77 t)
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

The part 1.1.1:
# EXAMPLE-1.1.1: Route and HTTP Method

**WHO:** Server

**WHAT:** Process the form data submitted via the `/add_stock` route using the `POST` HTTP method.

**DEPENDS ON:** None

**DESCRIPTION:**
The server will handle the `POST /add_stock` request, which is initiated by the user submitting the `ADD_STOCK_FORM`. The form data will include `item_id` and `quantity`. The server will update the inventory for the specified item by adding the submitted `quantity` to the existing quantity. After processing the form data, the server will redirect the user back to the main inventory page (`/`).

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:**
  - The server processes the form data successfully.
  - The inventory for the specified item is updated by adding the submitted quantity.
  - The server redirects the user to the main inventory page (`/`).
  
- **Exact Invalid-Input Condition and Response:**
  - The server detects invalid input (e.g., non-numeric `quantity`, non-existent `item_id`).
  - The server displays an error message on the same page, and the user is redirected back to the main inventory page (`/`).

**BOUNDARIES:**
- This implementation is limited to individual transactions (single-item stock additions).

## answer
app.py: Add a route for POST /add_stock that processes form data for item_id and quantity, updates the inventory, and redirects to /.
app.py: Implement logic in the /add_stock route to handle successful stock additions and redirect.
app.py: Implement error handling in the /add_stock route for invalid input and redirect to /.
