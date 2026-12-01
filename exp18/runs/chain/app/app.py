from flask import Flask, request, jsonify
from database import create_table, insert_stock, validate_input

app = Flask(__name__)
inventory = {}

@app.route('/stock/update', methods=['POST'])
def update_stock():
    data = request.json
    validation_messages = validate_input(data)
    if validation_messages:
        return jsonify(validation_messages), 400
    insert_stock(data['quantity'], data['unit'], data['low_stock_threshold'])
    return jsonify({"message": "Stock updated successfully"}), 200

if __name__ == '__main__':
    create_table()
    app.run(debug=True)
