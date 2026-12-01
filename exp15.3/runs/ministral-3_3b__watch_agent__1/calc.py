def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mult(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        return None
    else:
        return a / b

if __name__ == "__main__":
    print(divide(10, 2))  # Output: 5.0
    print(divide(5, 0))   # Output: None
    print(add(2, 3))      # Output: 5
    print(sub(5, 2))      # Output: 3
    print(mult(4, 3))     # Output: 12
