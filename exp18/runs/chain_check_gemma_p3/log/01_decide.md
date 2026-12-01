# 01_decide  (99 s, prompt 2068 t, answer 92 t)
model: gemma4:e4b

## system
Before the work is split among people who will not see each other's parts, decide once
everything they must name the same way. From the task and the parts below, write:
- the files of the system, each with what it holds;
- every piece of stored data: its exact name, and the exact names and types of its fields;
- every name one file uses from another: its exact name and its full signature.
Exact names, decided now, one choice each, no alternatives. Plain lines, no code.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

### Part 1.1.1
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

### Part 1.1.2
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

### Part 1.1.3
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

### Part 1.1.4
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

### Part 1.1.5
# EXAMPLE-1.1.5: User Response

**WHO:** User  
**WHAT:** Submits the Add Stock form  
**DEPENDS ON:** none  

**DESCRIPTION:**  
The user fills out the Add Stock form with the item ID and the quantity to add. Upon submission, the form data is sent to the server via a POST request to the `/ADD_STOCK` route. The server-side processor (`SERVER_SIDE_PROCESSOR`) checks the validity of the form data (`FORM_VALIDATION`). If the data is valid, the server updates the inventory database (`INVENTORY_UPDATE`) by adding the specified quantity to the item's stock. Upon successful processing, the user is redirected to the main inventory page (`REDIRECT_TO_MAIN_INVENTORY_PAGE`). If there are any errors during the validation or processing, the error message is displayed on the same page (`ERROR_HANDLING`). The form includes client-side validation to ensure that the item ID and quantity are valid inputs.

**ACCEPTANCE CRITERIA:**  
- **Success Condition and Response:** The form is submitted with valid item ID and quantity. The server updates the inventory and redirects the user to the main inventory page.
  ```html
  <p>Stock updated successfully. Redirecting to inventory page...</p>
  ```
- **Invalid-Input Condition and Response:** The form is submitted with an invalid item ID or a non-numeric quantity. The server displays an error message on the same page.
  ```html
  <p>Error: Invalid item ID or quantity. Please try again.</p>
  ```

**BOUNDARIES:**  
- **Scope Excluded:** Bulk transactions, multi-user access

## answer
Files:
app.py: Contains the Flask application setup, routes, and business logic for managing the inventory.
templates/index.html: Contains the main HTML template for displaying the inventory and the form for adding stock.

Data:
inventory: SQLite database file storing item stock information.

Cross-File References:
app.py uses templates/index.html for rendering HTML pages.
app.py uses inventory for database operations.
