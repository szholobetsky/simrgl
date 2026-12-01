## spec 1.1.3
What this file is for: Main Flask application, initializes SQLite database, handles routes.
FUNCTION: handle_add_stock()
INPUT: item_id (INT), quantity (INT)
RESULT: Redirect to / or error message

What this file is for: Main Flask application, initializes SQLite database, handles routes.
FUNCTION: handle_add_stock()
INPUT: item_id (INT), quantity (INT)
RESULT: Redirect to / or error message

FUNCTION: handle_use_stock()
INPUT: item_id (INT), quantity (INT)
RESULT: Redirect to / or error message

FUNCTION: handle_shopping_list()
INPUT: -
RESULT: Page with list of items with quantity < low_threshold

FUNCTION: validate_quantity()
INPUT: quantity (INT)
RESULT: Validated quantity (INT) or error message

FUNCTION: validate_item_id()
INPUT: item_id (INT)
RESULT: Validated item_id (INT) or error message

FUNCTION: handle_redirect()
INPUT: redirect_url (STR)
RESULT: Redirect to specified URL

FUNCTION: handle_error()
INPUT: error_message (STR)
RESULT: Render error message on same page

FUNCTION: handle_request()
INPUT: request (REQ)
RESULT: Render appropriate response (HTML, redirect, error)
