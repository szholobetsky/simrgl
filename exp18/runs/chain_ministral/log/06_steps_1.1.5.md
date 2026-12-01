# 06_steps_1.1.5  (45 s, prompt 1456 t, answer 238 t)
model: ministral-3:3b

## system
Split this one part of the work into small steps. One line per step:
FILE: <a file from the decisions> | <what this step adds to that file, by the decided names>
Only files and names from the decisions; a name that is not there only when nothing decided fits,
marked NEW. Output only the lines.

## user
Task:
a very simple Flask web app in Python with one SQLite file and no other services where a family or a small shop keeps track of its stock: items with a quantity and a unit and a low-stock threshold; adding stock and using it up; a shopping list of everything that runs low. It starts with pip install flask and python app.py. Exactly three features.

The decisions:
**System Files:**

1. **`app.py`**
   - Imports: `Flask`, `request`, `jsonify`
   - Contains:
     - Flask app instance
     - SQLite database connection (placeholder for future implementation)
     - Route definitions (`/stock/update`, `/stock/list`, `/stock/low`)
     - Database operations for stock management

2. **`config.py`**
   - Contains:
     - Database connection details (e.g., `DATABASE_URL`)

3. **`templates/index.html`**
   - Contains:
     - HTML form for adding stock (`ADD_STOCK_FORM`)
     - Display logic for low-stock alerts (`LOW_STOCK_ALERTS`)

4. **`static/js/script.js`**
   - Contains:
     - Client-side validation for the `ADD_STOCK_FORM`
     - AJAX handling for form submission

---

**Stored Data:**

### Database Schema (`stock_item` Table)
- **`id`** (Integer, Primary Key, Auto-increment)
  - Type: `INTEGER`
  - Description: Unique identifier for each stock item.

- **`item_name`** (String)
  - Type: `TEXT`
  - Description: Name of the stock item.

- **`quantity`** (Integer)
  - Type: `INTEGER`
  - Description: Current stock quantity.

- **`unit`** (String)
  - Type: `TEXT`
  - Description: Unit of measurement (e.g., "units", "kg").

- **`low_stock_threshold`** (Integer)
  - Type: `INTEGER`
  - Description: Minimum quantity threshold for low-stock alerts.

---

**File References:**

1. **`app.py` → `config.py`**
   - `DATABASE_URL` (String)
     - Type: `str`
     - Description: Path to SQLite database file.

2. **`app.py` → `templates/index.html`**
   - `ADD_STOCK_FORM` (HTML element)
     - Type: `string` (HTML markup)
     - Description: Form for adding/updating stock.

3. **`app.py` → `static/js/script.js`**
   - `validateStockForm` (Function)
     - Type: `function`
     - Description: Client-side validation for the `ADD_STOCK_FORM`.

4. **`app.py` → `stock_item` Table**
   - `insertStockItem` (Function)
     - Type: `function`
     - Description: Inserts a new stock item into the database.
     - Signature: `insertStockItem(item_name, quantity, unit, low_stock_threshold) -> bool`

   - `updateStockItem` (Function)
     - Type: `function`
     - Description: Updates an existing stock item.
     - Signature: `updateStockItem(item_name, quantity, unit, low_stock_threshold) -> bool`

   - `getStockItems` (Function)
     - Type: `function`
     - Description: Retrieves all stock items.
     - Signature: `getStockItems() -> list[dict]`

   - `getLowStockItems` (Function)
     - Type: `function`
     - Description: Retrieves items below their low-stock threshold.
     - Signature: `getLowStockItems() -> list[dict]`

5. **`templates/index.html` → `ADD_STOCK_FORM`**
   - `item_name` (Input field)
     - Type: `string`
     - Description: Item name input.

   - `quantity` (Input field)
     - Type: `number`
     - Description: Quantity input.

   - `unit` (Input field)
     - Type: `string`
     - Description: Unit input.

   - `low_stock_threshold` (Input field)
     - Type: `number`
     - Description: Low-stock threshold input.

6. **`templates/index.html` → `LOW_STOCK_ALERTS`**
   - Type: `list[dict]`
   - Description: List of items with low stock, returned from `getLowStockItems()`.

---
**Data Flow:**
- User submits `ADD_STOCK_FORM` → `script.js` validates input → `app.py` processes via `updateStockItem` → SQLite updates `stock_item` table.
- Database queries (`getStockItems`, `getLowStockItems`) populate `LOW_STOCK_ALERTS` in `index.html`.

The part 1.1.5:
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
**`app.py`**
- Imports `jsonify` for successful response formatting with status code `200` and message `"Stock updated successfully"`.
- Returns `{"success": True, "message": "Stock updated successfully"}` for successful form submission.

**`static/js/script.js`**
- Defines `VALIDATION_MESSAGES` as an empty array by default.
- Adds `validateStockForm()` function to:
  - Check `quantity` is a positive number, appends `"Quantity must be a positive number"` if invalid.
  - Check `low_stock_threshold` is a positive number, appends `"Threshold must be a positive number"` if invalid.
  - Returns `VALIDATION_MESSAGES` if validation fails, otherwise returns `null`.

**`templates/index.html`**
- Adds `NEW` `<div id="validation-messages" class="messages"></div>` for displaying `VALIDATION_MESSAGES`.
- Appends each message from `VALIDATION_MESSAGES` to this div using JavaScript.
- Appends a success message `"Stock updated successfully"` to the same div if `success` is `True`.
