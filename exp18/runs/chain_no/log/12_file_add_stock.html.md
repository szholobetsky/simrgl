# 12_file_add_stock.html  (47 s, prompt 373 t, answer 100 t)
model: qwen2.5-coder:7b

## system
Write the complete file templates/add_stock.html from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of templates/add_stock.html:
1. **templates/add_stock.html**
   - `form` (HTML form element)
   - `input` (HTML input elements for item name, quantity, unit, and low-stock threshold)
   - `button` (HTML button element for form submission)
   - `error_message` (HTML element to display error messages)

### Full Signatures

1. **templates/add_stock.html**
   ```html
   <form action="/stock/update" method="POST">
       <input type="text" name="item_name" required>
       <input type="number" name="quantity" required>
       <input type="text" name="unit" required>
       <input type="number" name="low_stock_threshold" required>
       <button type="submit">Submit</button>
       <div id="error_message" style="color: red;"></div>
   </form>
   ```

### Steps

1. **(1.1.3) NEW error_message variable to display error messages**
   - Add a new `div` element with the id `error_message` to the form.
   - Set the initial style of the `error_message` to be red to indicate an error.

2. **(1.1.5) form**
   - Ensure the form has the correct action and method attributes.
   - Include input fields for item name, quantity, unit, and low-stock threshold.
   - Include a submit button to submit the form.
   - Include the `error_message` div to display any error messages.

## answer
```html
<form action="/stock/update" method="POST">
    <input type="text" name="item_name" required>
    <input type="number" name="quantity" required>
    <input type="text" name="unit" required>
    <input type="number" name="low_stock_threshold" required>
    <button type="submit">Submit</button>
    <div id="error_message" style="color: red;"></div>
</form>
```
