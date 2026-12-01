def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    return a / b

if __name__ == "__main__":
    print(divide(10, 2))  # Test divide
    print(divide(5, 0))   # Test division by zero
    print(add(10, 2))    # Test addition
    print(sub(10, 2))    # Test subtraction
    print(mult(10, 2))   # Test multiplication
