# 05_steps_1.1.4  (41 s, prompt 602 t, answer 134 t)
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

The part 1.1.4:
# EXAMPLE-1.1.4: Server-Side Processing

**WHO:** Server-Side Processor

**WHAT:** Processes the `add_stock` action by updating the inventory for a specified item.

**DEPENDS ON:** None

**DESCRIPTION:**  
The server-side processor receives a `POST` request to `/add_stock` with the form data containing `item_id` and `quantity`. It validates the input to ensure `item_id` is a valid integer and `quantity` is a non-negative integer. If the validation fails, it displays an error message on the same page. If validation passes, it updates the inventory by adding the specified quantity to the existing stock of the item with the given ID. After the update, it redirects the user to the main inventory page.

**ACCEPTANCE CRITERIA:**  
- **Exact success condition and response:**  
  - Input: `POST /add_stock` with `item_id=1` and `quantity=5`.  
  - Expected result: The quantity of item with ID 1 in the database is updated by adding 5, and the user is redirected to the main inventory page (`/`).

- **Exact invalid-input condition and response:**  
  - Input: `POST /add_stock` with `item_id=1` and `quantity=-2`.  
  - Expected result: An error message is displayed on the same page, indicating that the quantity cannot be negative.

**BOUNDARIES:**  
- **Scope excluded:** Bulk transactions, multi-user access.

## answer
app.py: Implement the logic for handling POST requests to `/add_stock` to update item stock.
app.py: Add input validation for `item_id` (integer) and `quantity` (non-negative integer) in the `/add_stock` route.
app.py: Update the SQLite database by adding the received `quantity` to the existing stock for the given `item_id`.
app.py: Redirect the user to the main inventory page (`/`) upon successful stock addition.
templates/index.html: Add the necessary form structure and error message display area for the `/add_stock` action.
