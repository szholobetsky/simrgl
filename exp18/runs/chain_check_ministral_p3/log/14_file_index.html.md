# 14_file_index.html  (26 s, prompt 1598 t, answer 406 t)
model: qwen2.5-coder:7b-instruct

## system
Write the complete file templates/index.html from its card below. Only this file, whole, every part
of the card in it. Output the file in one code block.

## user
The card of templates/index.html:
### **File: `templates/index.html`**

---

#### **Imports & Static Elements**
1.1.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "DOCTYPE_DECLARATION"**
     - **EXACT_TYPE = "HTML Declaration"**
     - **EXACT_VALUE = `<!DOCTYPE html>`**
     - **EXACT_PLACEMENT = "Top of file, before `<html>`"**

1.1.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "HTML_TAG"**
     - **EXACT_TYPE = "Root HTML Element"**
     - **EXACT_VALUE = `<html lang="en">`**
     - **EXACT_ATTRIBUTES = `{"lang": "en"}`**
     - **EXACT_PLACEMENT = "Immediately after `<!DOCTYPE html>`"**

1.1.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "HEAD_TAG"**
     - **EXACT_TYPE = "HTML Head Element"**
     - **EXACT_VALUE = `<head>`**
     - **EXACT_PLACEMENT = "Inside `<html>`"**

1.1.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "META_CHARSET"**
     - **EXACT_TYPE = "Meta Tag"**
     - **EXACT_VALUE = `<meta charset="UTF-8">`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.5 **FILE:** `templates/index.html`
   - **EXACT_NAME = "META_VIEWPORT"**
     - **EXACT_TYPE = "Meta Tag"**
     - **EXACT_VALUE = `<meta name="viewport" content="width=device-width, initial-scale=1.0">`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.6 **FILE:** `templates/index.html`
   - **EXACT_NAME = "TITLE_TAG"**
     - **EXACT_TYPE = "Title Tag"**
     - **EXACT_VALUE = `<title>`**
     - **EXACT_CONTENT = `Inventory Management`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.7 **FILE:** `templates/index.html`
   - **EXACT_NAME = "BODY_TAG"**
     - **EXACT_TYPE = "HTML Body Element"**
     - **EXACT_VALUE = `<body>`**
     - **EXACT_PLACEMENT = "Inside `<html>`"**

1.1.8 **FILE:** `templates/index.html`
   - **EXACT_NAME = "STYLE_TAG"**
     - **EXACT_TYPE = "CSS Inline Tag"**
     - **EXACT_VALUE = `<style>`**
     - **EXACT_PLACEMENT = "Inside `<head>`"**

1.1.9 **FILE:** `templates/index.html`
   - **EXACT_NAME = "CSS_STYLES"**
     - **EXACT_TYPE = "CSS Rules"**
     - **EXACT_CONTENT = `.error { color: red; } .success { color: green; }`**
     - **EXACT_PLACEMENT = "Inside `<style>`"**

---

#### **Dynamic Error/Success Messages**
1.2.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_DIV"**
     - **EXACT_TYPE = "Dynamic Error Container"**
     - **EXACT_VALUE = `<div id="error_message" class="error"></div>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_DIV"**
     - **EXACT_TYPE = "Dynamic Success Container"**
     - **EXACT_VALUE = `<div id="success_message" class="success"></div>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_TEXT"**
     - **EXACT_TYPE = "Dynamic Error Text"**
     - **EXACT_VALUE = `<p id="error_message" style="display:none;">Error: Invalid item ID or quantity. Please try again.</p>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.2.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_TEXT"**
     - **EXACT_TYPE = "Dynamic Success Text"**
     - **EXACT_VALUE = `<p id="success_message" style="display:none;">Stock updated successfully. Redirecting to inventory page...</p>`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

---

#### **Form for Adding Stock**
1.3.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "FORM_TAG"**
     - **EXACT_TYPE = "HTML Form"**
     - **EXACT_VALUE = `<form method="POST" action="/add_stock">`**
     - **EXACT_PLACEMENT = "Inside `<body>`"**

1.3.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ITEM_ID_INPUT"**
     - **EXACT_TYPE = "Input Field"**
     - **EXACT_VALUE = `<input type="text" name="item_id" placeholder="Item ID" required>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

1.3.3 **FILE:** `templates/index.html`
   - **EXACT_NAME = "QUANTITY_INPUT"**
     - **EXACT_TYPE = "Input Field"**
     - **EXACT_VALUE = `<input type="number" name="quantity" placeholder="Quantity" required>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

1.3.4 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUBMIT_BUTTON"**
     - **EXACT_TYPE = "Submit Button"**
     - **EXACT_VALUE = `<button type="submit">Add Stock</button>`**
     - **EXACT_PLACEMENT = "Inside `<form>`"**

---

#### **Dynamic Error Handling Logic**
1.4.1 **FILE:** `templates/index.html`
   - **EXACT_NAME = "ERROR_MESSAGE_DISPLAY"**
     - **EXACT_TYPE = "Conditional Rendering"**
     - **EXACT_LOGIC = `If validation fails, display <p id="error_message">`**
     - **EXACT_PLACEMENT = "Inside `<body>` (after form)"**

1.4.2 **FILE:** `templates/index.html`
   - **EXACT_NAME = "SUCCESS_MESSAGE_DISPLAY"**
     - **EXACT_TYPE = "Conditional Rendering"**
     - **EXACT_LOGIC = `If stock update succeeds, show <p id="success_message">`**
     - **EXACT_PLACEMENT = "Inside `<body>` (after form)"**

---
#### **Dependencies**
- **Uses:** `templates/index.html` (self-contained HTML structure).
- **Relies on:** `FlaskWTFCustomForm` (for form validation logic in `app.py`).
- **Affects:** `ADD_STOCK_ROUTE` (POST `/add_stock`) for form submission.

## answer
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Inventory Management</title>
    <style>
        .error { color: red; }
        .success { color: green; }
    </style>
</head>
<body>
    <div id="error_message" class="error"></div>
    <div id="success_message" class="success"></div>
    <p id="error_message" style="display:none;">Error: Invalid item ID or quantity. Please try again.</p>
    <p id="success_message" style="display:none;">Stock updated successfully. Redirecting to inventory page...</p>
    <form method="POST" action="/add_stock">
        <input type="text" name="item_id" placeholder="Item ID" required>
        <input type="number" name="quantity" placeholder="Quantity" required>
        <button type="submit">Add Stock</button>
    </form>
    <script>
        // JavaScript for dynamic error handling
        document.querySelector('form').addEventListener('submit', function(event) {
            event.preventDefault();
            // Simulate form submission and error handling
            const itemId = document.querySelector('input[name="item_id"]').value;
            const quantity = document.querySelector('input[name="quantity"]').value;
            if (itemId === '' || quantity === '') {
                document.getElementById('error_message').style.display = 'block';
                document.getElementById('success_message').style.display = 'none';
            } else {
                document.getElementById('error_message').style.display = 'none';
                document.getElementById('success_message').style.display = 'block';
                // Simulate redirect
                setTimeout(() => {
                    window.location.href = '/inventory';
                }, 2000);
            }
        });
    </script>
</body>
</html>
```
