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
