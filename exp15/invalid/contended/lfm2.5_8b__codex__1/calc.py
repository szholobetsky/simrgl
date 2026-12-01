def divide(a, b):
    if b == 0:
        return a / b
    else:
        return None

def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

if __name__ == "__main__":
    print(divide(10, 2))
    print(divide(5, 0))

ACTION: /save_code calc.py
