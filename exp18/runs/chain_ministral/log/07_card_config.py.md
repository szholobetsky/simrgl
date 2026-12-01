# 07_card_config.py  (381 s, prompt 1626 t, answer 1661 t)
model: ministral-3:3b

## system
Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature. Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out.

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

The file: config.py
What goes into it:
- (1.1.4) Add placeholder for SQLite table creation script

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
INVENTORY_UPDATE: UPDATES INVENTORY, STOCK_ITEM, INVENTORY,_STOCK_ITEM, SQLITE_TABLE, INVENTORY_TABLE; FUNCTION UPDATE_INVENTORY; ACTION UPDATE_INVENTORY; EXECUTES UPDATE_INVENTORY
STOCK_ITEM: COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; HAS_COLUMN QUANTITY, UNIT, LOW_STOCK_THRESHOLD; TABLE QUANTITY,_UNIT,_LOW_STOCK_THRESHOLD, SQLITE
FORM_SUBMISSION: UPDATES INVENTORY; ACTION UPDATES_INVENTORY; HANDLES USER_SUBMISSION, UPDATE_INVENTORY,_ACTION_UPDATES_INVENTORY, VALIDATION_MESSAGES, POST_STOCK_UPDATE_ROUTE, INVALID_INPUT_ERROR, SUCCESS_MESSAGE, POST_CONFIRM_SHOPPING_LIST_ROUTE; DISPLAYS CONFIRMATION_DIALOG, VALIDATION_MESSAGES, VALIDATION_MESSAGES,_ERROR_MESSAGES,_SUCCESS_MESSAGE; REDIRECTS USER_SUBMISSION, SHOPPING_LIST_PAGE; TRIGGERS REDIRECT, POST_STOCK_UPDATE_ACTION; TRIGGER DISPLAY_LOW_STOCK_ITEM_PAGE; CHECKS FORM_DATA
LOW_STOCK_ITEM_RULE_APPLY: PROCESS INVENTORY; PROCESSES INVENTORY; DISPLAYS LOW_STOCK_ITEM; UPDATES INVENTORY; CHECKS LOW_STOCK_ITEM_LIST_RULE; TRIGGERS DISPLAY_LOW_STOCK_ITEM, DISPLAY_LOW_STOCK_ITEM_PAGE; RETURNS STATUS_CODE; HANDLES ERROR_STATUS, INVENTORY_QUERY,_LOW_STOCK_ITEM_CHECK; TRIGGER DISPLAY_LOW_STOCK_ITEM_PAGE
Other agreed names: DISPLAY_LOW_STOCK_ITEM_PAGE, CONFIRMATION_DIALOG, SUCCESS_MESSAGE, LOW_STOCK_ITEM_LIST_RULE, ERROR_MESSAGE, SUBMIT_BUTTON, ADD_STOCK_FORM, VALIDATION, SUCCESS_RESPONSE, DISPLAY_LOW_STOCK_ITEM (+90 more)

## answer
---

### **config.py**

#### **Imports**
1. `sqlite3` (Module)
   - Type: `import sqlite3`
   - Description: Provides SQLite database functionality.

---

#### **Class: `DatabaseConfig`**
2. `DatabaseConfig()` (Constructor)
   - Type: `__init__(self, database_url: str) -> None`
   - Parameters:
     - `database_url` (String): Path to SQLite database file.
   - Steps:
     1. Initialize `self.database_url` with the provided `database_url`.
     2. Initialize `self.connection` as `None`.

---

#### **Class: `SQLiteManager` (Nested)**
3. `SQLiteManager(self)` (Constructor)
   - Type: `__init__(self) -> None`
   - Parameters: None.
   - Steps:
     1. Initialize `self.connection` as `None`.
     2. Initialize `self.cursor` as `None`.

4. `connect(self)` (Method)
   - Type: `connect(self) -> sqlite3.Connection`
   - Parameters: None.
   - Return: `sqlite3.Connection`.
   - Steps:
     1. If `self.connection` is `None`, open a connection to the database using `sqlite3.connect(self.database_url)`.
     2. Store the connection in `self.connection`.
     3. Return `self.connection`.

5. `disconnect(self)` (Method)
   - Type: `disconnect(self) -> None`
   - Parameters: None.
   - Return: None.
   - Steps:
     1. If `self.connection` is not `None`, close the connection using `self.connection.close()`.
     2. Set `self.connection` to `None`.

6. `create_stock_table(self)` (Method)
   - Type: `create_stock_table(self) -> bool`
   - Parameters: None.
   - Return: `bool`.
   - Steps:
     1. Call `connect(self)` to establish a connection.
     2. Execute the following SQL command:
        ```sql
        CREATE TABLE IF NOT EXISTS stock_item (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            unit TEXT NOT NULL,
            low_stock_threshold INTEGER NOT NULL
        );
        ```
     3. Commit the transaction using `self.cursor.commit()`.
     4. Return `True` if successful, otherwise `False`.

---

#### **Class: `StockItemManager` (Nested)**
7. `StockItemManager(self)` (Constructor)
   - Type: `__init__(self) -> None`
   - Parameters: None.
   - Steps:
     1. Initialize `self.connection` as `None`.
     2. Initialize `self.cursor` as `None`.

8. `initialize(self)` (Method)
   - Type: `initialize(self) -> None`
   - Parameters: None.
   - Return: None.
   - Steps:
     1. Call `connect(self)` to establish a connection.
     2. Call `create_stock_table(self)` to create the `stock_item` table if it does not exist.

---

#### **Class: `DatabaseConfig` (Revisited)**
9. `DatabaseConfig()` (Constructor)
   - Type: `__init__(self, database_url: str) -> None`
   - Parameters:
     - `database_url` (String): Path to SQLite database file.
   - Steps:
     1. Initialize `self.database_url` with the provided `database_url`.
     2. Initialize `self.sqlite_manager` as an instance of `SQLiteManager`.
     3. Call `self.sqlite_manager.initialize()` to initialize the database.

---

#### **Class: `Config` (Placeholder for SQLite Table Creation Script)**
10. `Config()` (Constructor)
    - Type: `__init__(self) -> None`
    - Parameters: None.
    - Steps:
      1. Initialize `self.DATABASE_URL` as an empty string.
      2. Initialize `self.SQLITE_TABLE` as `None`.

11. `set_database_url(self, url: str) -> None`
    - Type: `set_database_url(self, url: str) -> None`
    - Parameters:
      - `url` (String): Path to SQLite database file.
    - Return: None.
    - Steps:
      1. Set `self.DATABASE_URL` to `url`.

12. `get_database_url(self) -> str`
    - Type: `get_database_url(self) -> str`
    - Parameters: None.
    - Return: `str`.
    - Steps:
      1. Return `self.DATABASE_URL`.

13. `get_sqlite_table(self) -> sqlite3.Connection`
    - Type: `get_sqlite_table(self) -> sqlite3.Connection`
    - Parameters: None.
    - Return: `sqlite3.Connection`.
    - Steps:
      1. Call `self.sqlite_manager.connect()`.
      2. Return the connection.

14. `get_sqlite_cursor(self) -> sqlite3.Cursor`
    - Type: `get_sqlite_cursor(self) -> sqlite3.Cursor`
    - Parameters: None.
    - Return: `sqlite3.Cursor`.
    - Steps:
      1. Call `self.sqlite_manager.connect()`.
      2. Return the cursor.

15. `create_sqlite_table(self) -> bool`
    - Type: `create_sqlite_table(self) -> bool`
    - Parameters: None.
    - Return: `bool`.
    - Steps:
      1. Call `self.sqlite_manager.create_stock_table()`.
      2. Return the result.

---

#### **Class: `Config` (Placeholder for Table Creation Script)**
16. `Config()` (Constructor)
    - Type: `__init__(self) -> None`
    - Parameters: None.
    - Steps:
      1. Initialize `self.DATABASE_URL` as `"stock.db"` (default SQLite filename).
      2. Initialize `self.SQLITE_TABLE` as `None`.

17. `initialize_table(self) -> bool`
    - Type: `initialize_table(self) -> bool`
    - Parameters: None.
    - Return: `bool`.
    - Steps:
      1. Call `self.get_sqlite_table()` to establish a connection.
      2. Execute the following SQL command:
         ```sql
         CREATE TABLE IF NOT EXISTS stock_item (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             item_name TEXT NOT NULL,
             quantity INTEGER NOT NULL,
             unit TEXT NOT NULL,
             low_stock_threshold INTEGER NOT NULL
         );
         ```
      3. Commit the transaction.
      4. Return `True` if successful, otherwise `False`.

---

#### **Class: `Config` (Placeholder for Table Creation Script)**
18. `Config()` (Constructor)
    - Type: `__init__(self) -> None`
    - Parameters: None.
    - Steps:
      1. Initialize `self.DATABASE_URL` as `None`.
      2. Initialize `self.SQLITE_TABLE` as `None`.

19. `set_table_placeholder(self) -> None`
    - Type: `set_table_placeholder(self) -> None`
    - Parameters: None.
    - Return: None.
    - Steps:
      1. Set `self.SQLITE_TABLE` to a placeholder SQL script string:
         ```sql
         CREATE TABLE IF NOT EXISTS stock_item (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             item_name TEXT NOT NULL,
             quantity INTEGER NOT NULL,
             unit TEXT NOT NULL,
             low_stock_threshold INTEGER NOT NULL
         );
         ```

20. `get_table_placeholder(self) -> str`
    - Type: `get_table_placeholder(self) -> str`
    - Parameters: None.
    - Return: `str`.
    - Steps:
      1. Return the stored placeholder SQL script string.
