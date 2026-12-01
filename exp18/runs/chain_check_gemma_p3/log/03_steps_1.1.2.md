# 03_steps_1.1.2  (48 s, prompt 721 t, answer 150 t)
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

The part 1.1.2:
# EXAMPLE-1.1.2: HTML Page or Form

**WHO:** Developer  
**WHAT:** Implement the HTML form for adding stock, which submits data to the `/add_stock` route using the `POST` method.  
**DEPENDS ON:** None  

**DESCRIPTION:**
The HTML form for adding stock will include a text field for entering the item ID and a number input for specifying the quantity of items to add. The form will be submitted to the `/add_stock` route using the `POST` method. The form submission will trigger the `add_stock` action, which will update the item's quantity in the inventory database. After the update, the user will be redirected to the main inventory page.

- **Form Fields:**
  - **Item ID:** Text field, required. Must be a valid integer.
  - **Quantity:** Number input, required. Must be a valid integer greater than 0.

- **Validation:**
  - **Client-Side Validation:** Check if the item ID and quantity are valid integers and that the quantity is greater than 0.
  - **Server-Side Validation:** Ensure that the item ID exists in the database and that the quantity is a valid integer.

- **Error Handling:**
  - If the item ID is invalid or not found, display an error message on the same page.
  - If the quantity is invalid (non-integer or less than 1), display an error message on the same page.
  - If the update is successful, redirect the user to the main inventory page.

**ACCEPTANCE CRITERIA:**
- **Success Condition:**
  - The form is submitted with valid item ID and quantity.
  - The server updates the inventory with the new quantity.
  - The user is redirected to the main inventory page with a success message.

- **Invalid-Input Condition:**
  - The form is submitted with an invalid item ID or quantity.
  - The user remains on the same page with an error message indicating the issue.

**BOUNDARIES:**
- **Out of Scope:** Bulk transactions, multi-user access.

## answer
templates/index.html: Add the HTML form for adding stock, submitting to `/add_stock` via POST.
app.py: Implement the `/add_stock` route to handle POST requests from the new form.
app.py: Add server-side validation for item ID existence and quantity validity in the `/add_stock` route.
app.py: Implement the logic to update the item's quantity in the `inventory` database upon successful form submission.
app.py: Implement redirection to the main inventory page upon successful stock addition.
templates/index.html: Add client-side validation attributes (e.g., `required`, `type="number"`) to the stock addition form fields.
