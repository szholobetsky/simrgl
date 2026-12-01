# 09_card_index.html  (39 s, prompt 962 t, answer 29 t)
model: gemma4:e4b

## system
Write the card of ONE file: everything needed to write this file without seeing anything else.
EVERY function, method, class, route or handler in it with its FULL signature: exact name, every
parameter with its type, the return type. No signature may lack a parameter or a type.
What it uses from other files, each with that thing's full signature, written as
<that file's or class's name>.<member>(<arguments>). Its imports.
Under each signature: numbered steps of what it does, every check and every value exact.
Signatures and steps only. No code: not one line of it, nothing written out.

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

The file: templates/index.html
What goes into it:
- (1.1.2) Add the HTML form for adding stock, submitting to /add_stock via POST.
- (1.1.2) Add client-side validation attributes (e.g., required, type="number") to the stock addition form fields.
- (1.1.4) Add the necessary form structure and error message display area for the /add_stock action.
- (1.1.5) Add the "Add Stock" form structure for user input.
- (1.1.5) Add client-side validation messages for the "Add Stock" form.

Agreed so far (facts of the earlier parts -- keep these exact names, never invent a synonym for one of them):
ADD_STOCK: ROUTE POST /add_stock, POST /ADD_STOCK; OUT redirect /; SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE; UPDATES INVENTORY_DB; PERFORMS UPDATE_QUANTITY; AFFECTS INVENTORY_DB; TRIGGERS ADD_STOCK_ACTION
FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, SERVER
ADD_STOCK_FORM: SUBMITS_TO /ADD_STOCK, ADD_STOCK_ROUTE, USE_STOCK_ROUTE
ERROR_MESSAGE: DISPLAYS_ON SAME_PAGE; SHOWS_ON SAME_PAGE; DISPLAYS INVALID_INPUT; DISPLAYED_IF INVALID_INPUT; LOGGED_FOR FURTHER_INVESTIGATION
FORM_VALIDATION_CLIENT_SIDE: CHECKS USER_INPUT
FORM_VALIDATION: CHECKS USER_INPUT, CLIENT_SIDE_VALIDATION, SERVER_SIDE_VALIDATION
CLIENT_SIDE_VALIDATION: CHECKS USER_INPUT, ITEM_ID, QUANTITY, USER_INPUT, ITEM_ID, QUANTITY, INPUT
ADD_STOCK_ACTION: PERFORMS UPDATE_QUANTITY; USES ITEM_ID, QUANTITY, ITEM_ID, QUANTITY; UPDATES INVENTORY_DB
VALIDATION: CHECKS USER_INPUT, CLIENT_SIDE_VALIDATION, SERVER_SIDE_VALIDATION, FORM_DATA
USER: SUBMITS_FORM ADD_STOCK_FORM, USE_STOCK_FORM; CLICKS SUBMIT_BUTTON; SUBMITS FORM, ACTION; NAVIGATES_TO SHOPPING_LIST_PAGE
ACTION: IS_ONE_OF ADD_STOCK, USE_STOCK
ERROR: DISPLAYS_ON SAME_PAGE; LOGGED FOR_FURTHER_INVESTIGATION
RESPONSES: FORMAT HTML
Other agreed names: USER_INPUT, DISPLAY_ERROR_MESSAGE, SUBMIT_BUTTON, ADD_STOCK_ROUTE, QUANTITY, UPDATE_QUANTITY, ITEM_ID, SERVER_SIDE_PROCESSOR, INVENTORY_DB, FORM_DATA, SERVER_SIDE_VALIDATION, SERVER, INVALID_INPUT, INVALID_INPUT_RESPONSE (+79 more)

## answer
File: templates/index.html

Functions/Methods/Classes: None

Imports: None

Signatures: None

Steps: None
