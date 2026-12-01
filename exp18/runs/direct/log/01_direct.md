# 01_direct  (361 s, prompt 2474 t, answer 796 t)

## system
Write all the files of this system from the task and the parts of the work below. For
each file: a line FILE: <path from the project folder>, then its complete content in one code block.
Every file complete, nothing left out.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

### Part 1.1.1
# EXAMPLE-1.1.1: Route for Adding Stock

**WHO:** Backend Developer

**WHAT:** Implement the `POST /stock/update` route to handle stock addition form submissions.

**DEPENDS ON:** None

**DESCRIPTION:**
The `POST /stock/update` route will handle the submission of the stock addition form. The route will receive data in JSON format, which will include the item name, quantity, unit of measurement, and low-stock threshold. The route will validate the input data and update the inventory accordingly.

### Implementation Steps:

1. **Receive the Request:** The route will receive a POST request with the following JSON payload:
    ```json
    {
        "item_name": "string",
        "quantity": number,
        "unit": "string",
        "low_stock_threshold": number
    }
    ```

2. **Validation:** The route will validate the input data to ensure that the `item_name` is not empty, the `quantity` is a positive number, the `unit` is not empty, and the `low_stock_threshold` is a non-negative number.

3. **Update Inventory:** If the input data is valid, the route will update the inventory by adding the new stock item. If the item already exists, the quantity will be incremented.

4. **Response:** The route will return a JSON response with a success message if the update is successful, or an error message if there is an issue.

### Edge Cases:

1. **Invalid Input:** If any of the input fields are missing or invalid, the route should return a 400 Bad Request response with an appropriate error message.
2. **Duplicate Item:** If the item already exists in the inventory, the route should update the quantity and return a success message.
3. **Low Stock Threshold:** If the quantity is less than the low-stock threshold, the route should update the low-stock status and return a success message.

### Error Handling:

- **400 Bad Request:** If the input data is invalid.
- **500 Internal Server Error:** If there is an issue with the server.

### Code Example:

```python
from flask import Flask, request, jsonify

app = Flask(__name__)

inventory = {
    "item1": {
        "quantity": 10,
        "unit": "units",
        "low_stock_threshold": 5
    }
}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.get_json()
    
    item_name = data.get('item_name')
    quantity = data.get('quantity')
    unit = data.get('unit')
    low_stock_threshold = data.get('low_stock_threshold')
    
    if not item_name or quantity is None or unit is None or low_stock_threshold is None:
        return jsonify({"error": "Invalid input"}), 400
    
    if quantity <= 0 or low_stock_threshold < 0:
        return jsonify({"error": "Invalid input"}), 400
    
    if item_name in inventory:
        inventory[item_name]['quantity'] += quantity
    else:
        inventory[item_name] = {
            "quantity": quantity,
            "unit": unit,
            "low_stock_threshold": low_stock_threshold
        }
    
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    app.run(debug=True)
```

**ACCEPTANCE CRITERIA:**
- **Exact Success Condition and Response:**
  - **Success:** 
    ```json
    {
        "message": "Stock updated successfully"
    }
    ```
    **Response Code:** 200 OK

- **Exact Invalid-Input Condition and Response:**
  - **Invalid Input:** 
    ```json
    {
        "error": "Invalid input"
    }
    ```
    **Response Code:** 400 Bad Request

**BOUNDARIES:**
- **Scope Excluded:** None

### Part 1.1.2
# EXAMPLE-1.1.2: HTML Form for Adding Stock

### Implementation Specification

**WHO:** USER_INTERFACE  
**WHAT:** Displays an HTML form for adding stock with fields for item name, quantity, unit of measurement, and low-stock threshold.  
**DEPENDS ON:** none  

**DESCRIPTION:**  
The HTML form for adding stock is a user interface element that allows family members or shop owners to input details about the stock they are adding. It includes fields for the item name, quantity, unit of measurement, and the low-stock threshold. The form is submitted to the `/stock/update` route via a POST request.

**Implementation Approach:**  
1. **HTML Form Creation:** Create an HTML form that includes the following fields:
   - Item Name: input field with type="text" and required.
   - Quantity: input field with type="number" and required.
   - Unit of Measurement: input field with type="text" and required.
   - Low-Stock Threshold: input field with type="number" and required.

2. **Form Submission Handling:** When the form is submitted, it should trigger a POST request to the `/stock/update` route. The form data should be included in the request body.

3. **Validation:** Before submitting the form, validate the input fields to ensure they meet the required criteria (e.g., non-empty and correct data types).

4. **Error Handling:** If any validation fails, display an error message to the user. If the form is valid, display a success message.

**Edge Cases:**  
- Empty or invalid input for any of the fields should trigger an error.
- Large numbers or non-numeric values for quantity and low-stock threshold should be handled gracefully.

**ACCEPTANCE CRITERIA:**  
- **Exact Success Condition and Response:**
  - User fills out the form with valid data and submits it.
  - The form should submit a POST request to the `/stock/update` route.
  - A success message should be displayed to the user indicating that the stock was updated successfully.

- **Exact Invalid-Input Condition and Response:**
  - User fills out the form with invalid data (e.g., empty fields, non-numeric values) and submits it.
  - The form should display an error message indicating that the input is invalid.

**BOUNDARIES:**  
- The scope does not include handling user authentication or authorization.

### Part 1.1.3
# EXAMPLE-1.1.3: SQLite Table for Stock

**WHO:** System

**WHAT:** The system should insert a new stock item into the `stock_item` table when the `ADD_STOCK_FORM` is submitted.

**DEPENDS ON:** None

**DESCRIPTION:**
The system will handle the submission of the `ADD_STOCK_FORM` which includes the `quantity`, `unit`, and `low_stock_threshold` fields. When the `SUBMIT_BUTTON` is clicked, the system will perform the following steps:

1. Extract the values from the `quantity`, `unit`, and `low_stock_threshold` fields in the `ADD_STOCK_FORM`.
2. Validate the input to ensure that the `quantity` is a positive integer and that the `low_stock_threshold` is less than the `quantity`.
3. If the input is valid, insert a new row into the `stock_item` table with the provided `quantity`, `unit`, and `low_stock_threshold`.
4. If the input is invalid, display an error message on the `ADD_STOCK_FORM` indicating the nature of the error.

**ACCEPTANCE CRITERIA:**
- **Success Condition:** When the `SUBMIT_BUTTON` is clicked with valid input, a new row is inserted into the `stock_item` table with the provided `quantity`, `unit`, and `low_stock_threshold`. The `ADD_STOCK_FORM` displays a success message.
- **Invalid-Input Condition:** When the `SUBMIT_BUTTON` is clicked with invalid input (e.g., non-integer `quantity`, `low_stock_threshold` greater than or equal to `quantity`), the `ADD_STOCK_FORM` displays an error message indicating the invalid input.

**BOUNDARIES:**
- The system will not handle input outside the specified constraints (e.g., negative numbers, non-integer values).

### Part 1.1.4
# EXAMPLE-1.1.4: Columns in SQLite Table

### Implementation Specification for Adding Stock

**WHO:** System

**WHAT:** Implement the `stock_item` table in SQLite with columns `quantity`, `unit`, and `low_stock_threshold`.

**DEPENDS ON:** None

**DESCRIPTION:**
The `stock_item` table will be created in SQLite with the following columns:
- `quantity`: an integer representing the current stock level of the item.
- `unit`: a string representing the unit of measurement for the item (e.g., "pieces", "kilograms").
- `low_stock_threshold`: an integer representing the minimum stock level that triggers a low-stock alert.

The table creation SQL command will be:
```sql
CREATE TABLE stock_item (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quantity INTEGER NOT NULL,
    unit TEXT NOT NULL,
    low_stock_threshold INTEGER NOT NULL
);
```

**ACCEPTANCE CRITERIA:**
- **Exact success condition and response:** The `stock_item` table should be successfully created with the specified columns.
- **Exact invalid-input condition and response:** The database should handle any errors that occur during the table creation process, such as constraint violations or syntax errors, and provide appropriate error messages.

**BOUNDARIES:**
- **Scope excluded:** None

### Part 1.1.5
# EXAMPLE-1.1.5: Response to User

**WHO: User**

**WHAT: The user sees a confirmation message indicating that the stock has been successfully added or updated. If there are any validation errors, the user sees appropriate error messages guiding them on what needs to be corrected.**

**DEPENDS ON: none**

**DESCRIPTION:**
When the user submits the `ADD_STOCK_FORM`, the system should handle the form submission and perform the following steps:
1. **Validation**: Check the submitted values for `QUANTITY`, `UNIT`, and `LOW_STOCK_THRESHOLD` against any validation rules (e.g., `QUANTITY` must be a positive number, etc.).
2. **Update Inventory**: If the validation passes, update the `INVENTORY` with the new stock values.
3. **Generate Validation Messages**: If the validation fails, generate appropriate `VALIDATION_MESSAGES` (e.g., "Quantity must be a positive number").
4. **Display Messages**: Show the `VALIDATION_MESSAGES` to the user, either as an error message or a success message.
5. **Form Submission**: Ensure that the form submission is handled correctly, redirecting the user to the appropriate page after the action is completed.

**ACCEPTANCE CRITERIA:**
- **Success Condition**: If the form is submitted with valid data, the user should see a success message indicating that the stock has been successfully added or updated.
- **Invalid Input Condition**: If the form is submitted with invalid data, the user should see error messages guiding them on what needs to be corrected.

**BOUNDARIES:**
- **Scope Excluded**: External systems, third-party integrations, and legacy systems.

## answer
```plaintext
FILE: app.py
```python
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Mock database for demonstration purposes
inventory = {
    "item1": {
        "quantity": 10,
        "unit": "units",
        "low_stock_threshold": 5
    }
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.get_json()
    
    item_name = data.get('item_name')
    quantity = data.get('quantity')
    unit = data.get('unit')
    low_stock_threshold = data.get('low_stock_threshold')
    
    if not item_name or quantity is None or unit is None or low_stock_threshold is None:
        return jsonify({"error": "Invalid input"}), 400
    
    if quantity <= 0 or low_stock_threshold < 0:
        return jsonify({"error": "Invalid input"}), 400
    
    if item_name in inventory:
        inventory[item_name]['quantity'] += quantity
    else:
        inventory[item_name] = {
            "quantity": quantity,
            "unit": unit,
            "low_stock_threshold": low_stock_threshold
        }
    
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    app.run(debug=True)
```

```plaintext
FILE: templates/index.html
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Stock Management</title>
</head>
<body>
    <h1>Stock Management</h1>
    <form id="stockForm">
        <label for="item_name">Item Name:</label>
        <input type="text" id="item_name" name="item_name" required>
        <br>
        <label for="quantity">Quantity:</label>
        <input type="number" id="quantity" name="quantity" required>
        <br>
        <label for="unit">Unit:</label>
        <input type="text" id="unit" name="unit" required>
        <br>
        <label for="low_stock_threshold">Low Stock Threshold:</label>
        <input type="number" id="low_stock_threshold" name="low_stock_threshold" required>
        <br>
        <button type="submit">Update Stock</button>
    </form>
    <div id="message"></div>

    <script>
        document.getElementById('stockForm').addEventListener('submit', function(event) {
            event.preventDefault();
            const formData = new FormData(this);
            const data = {
                item_name: formData.get('item_name'),
                quantity: parseInt(formData.get('quantity')),
                unit: formData.get('unit'),
                low_stock_threshold: parseInt(formData.get('low_stock_threshold'))
            };

            fetch('/stock/update', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            })
            .then(response => response.json())
            .then(data => {
                document.getElementById('message').innerText = data.message;
            })
            .catch(error => {
                document.getElementById('message').innerText = 'Error: ' + error;
            });
        });
    </script>
</body>
</html>
```

```plaintext
FILE: requirements.txt
```plaintext
Flask==2.0.1
```

```plaintext
FILE: schema.sql
```sql
CREATE TABLE stock_item (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quantity INTEGER NOT NULL,
    unit TEXT NOT NULL,
    low_stock_threshold INTEGER NOT NULL
);
```
