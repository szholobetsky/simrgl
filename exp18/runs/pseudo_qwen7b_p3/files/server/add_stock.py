The server endpoint for adding stock to an item.
ITEM_ID = "item_id"
QUANTITY = "quantity"
ERROR_MESSAGE = "Error: Invalid input"

add_stock(item_id: ITEM_ID, quantity: QUANTITY) -> None
  Validates the input and updates the inventory.
  1. if not item_id.isdigit() or not quantity.isdigit():
     displays ERROR_MESSAGE on the same page
     redirects to /
  2. calls inventory.py: update_quantity(item_id, quantity)
  3. redirects to /
